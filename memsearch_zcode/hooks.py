"""Hook entry points and their background workers.

ZCode runs ``command`` hooks inline and waits for them to exit, so an entry
point must answer immediately. Anything slow (indexing, summarizing) is handed
to a detached worker whose standard streams point at the plugin log rather than
at the hook's pipes.

=============  ===============================================  ==================
Hook           What it does                                     Speed
=============  ===============================================  ==================
UserPromptSubmit  Recalls memories for the prompt (vector +   ~1-2 s, blocking
                  ripgrep) and injects them as context.
Stop           Starts a worker that summarizes the turn into    Returns at once
               memory and refreshes the vector index.
SessionStart   Injects a short capability hint and starts a   Returns at once
               worker that indexes memory and prepares rg.
=============  ===============================================  ==================
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from .capture import capture_turn, index_memory, prepare_ripgrep
from .config import Config, load_config
from .hookio import emit_hook_output, log, read_hook_input
from .paths import (
    collection_for,
    log_path,
    memsearch_dir_for,
    memory_dir_for,
    plugin_root,
    resolve_project_dir,
)
from .recall import (
    RecallOptions,
    RecallState,
    filter_for_injection,
    fit_results,
    format_context,
    run_recall,
)
from .session import session_db_path

# A bare slash command ("/compact", "/clear") is not a question to recall for.
SLASH_COMMAND_RE = re.compile(r"^/[^\s/]+(\s|$)")
SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
# Long pasted content adds keywords but no focus; recall uses the beginning.
MAX_QUERY_CHARS = 2000

HOOK_COMMANDS = {"prompt-submit", "stop", "session-start"}

HINT_TEMPLATE = (
    "[memsearch-zcode] Cross-session memory for this project is active. On every prompt, "
    "related memories from earlier sessions are recalled automatically (memsearch vector "
    "search plus ripgrep over the raw Markdown). To go deeper - expand a memory, read the "
    "raw notes, or trace an anchor like `<!-- session:... turn:... db:... -->` back to the "
    "original conversation - use the `memory-recall` skill. Raw memories: {memory_dir} "
    "(collection: {collection})"
)


def _disabled() -> bool:
    """Nested-call guard shared with the other memsearch hook suites."""
    return os.environ.get("MEMSEARCH_DISABLE") == "1"


def _project_dir(payload: Dict) -> Path:
    for key in ("CLAUDE_PROJECT_DIR", "ZCODE_PROJECT_DIR"):
        value = (os.environ.get(key) or "").strip()
        if value and Path(value).is_dir():
            return resolve_project_dir(Path(value))
    return resolve_project_dir(Path(payload.get("cwd") or os.getcwd()))


def _session_id(payload: Dict) -> str:
    if payload.get("session_id"):
        return payload["session_id"]
    for key in ("ZCODE_SESSION_ID", "CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID"):
        value = (os.environ.get(key) or "").strip()
        if value:
            return value
    return ""


def _worker_env() -> Dict[str, str]:
    env = dict(os.environ)
    root = str(plugin_root())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def spawn_worker(command: str, *args: str) -> bool:
    """Start a detached ``python -m memsearch_zcode <command>`` worker."""
    try:
        target = log_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        options: Dict[str, object] = {}
        if os.name == "nt":
            options["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0x8)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
            )
        else:
            options["start_new_session"] = True
        with target.open("a", encoding="utf-8") as handle:
            # Every stream is redirected: the hook runner keeps no open pipe
            # to this child and can collect the hook's output right away.
            subprocess.Popen(
                [sys.executable, "-B", "-m", "memsearch_zcode", command, *args],
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                cwd=str(plugin_root()),
                env=_worker_env(),
                **options,  # type: ignore[arg-type]
            )
        return True
    except OSError as error:
        log(f"could not start {command} worker: {error}")
        return False


# ---------------------------------------------------------------------------
# UserPromptSubmit: recall and inject
# ---------------------------------------------------------------------------

def should_recall(prompt: str, config: Config) -> Tuple[bool, str]:
    text = (prompt or "").strip()
    if len("".join(text.split())) < config.recall_min_query_chars:
        return False, "prompt below the minimum length"
    if SLASH_COMMAND_RE.match(text):
        return False, "slash command"
    return True, ""


def clean_query(prompt: str) -> str:
    """Strip injected blocks from the prompt and keep it to a usable query."""
    text = SYSTEM_REMINDER_RE.sub(" ", prompt or "")
    text = HTML_COMMENT_RE.sub(" ", text)
    text = " ".join(text.split())
    return text[:MAX_QUERY_CHARS]


def recall_for_prompt(prompt: str, project_dir: Path, session_id: str) -> str:
    """Return the additional context for one prompt, or ``""`` when nothing fits."""
    project_dir = resolve_project_dir(Path(project_dir))
    config = load_config(project_dir)
    if not config.auto_recall:
        return ""
    allowed, reason = should_recall(prompt, config)
    if not allowed:
        return ""

    options = RecallOptions(
        top_k=config.recall_top_k,
        text_top_k=config.recall_text_top_k,
        vector_timeout=config.recall_timeout_ms / 1000.0,
        text_timeout=config.recall_timeout_ms / 1000.0,
        budget=config.recall_timeout_ms / 1000.0,
    )
    started = time.monotonic()
    result = run_recall(clean_query(prompt), project_dir, options)
    relevant = filter_for_injection(result["results"], config.recall_min_vector_score)
    results = relevant

    state: Optional[RecallState] = None
    if config.recall_dedup_session and session_id:
        memsearch_dir = memsearch_dir_for(project_dir)
        state = RecallState.load(RecallState.path_for(memsearch_dir, session_id))
        results = [item for item in results if state.is_new(item)]

    # Only what fits the budget is injected, so only that is recorded as seen.
    results = fit_results(results, config.recall_max_chars, config.recall_result_chars)
    context = format_context(results, config.recall_max_chars, config.recall_result_chars)

    # Counts and channel status only: the prompt itself never reaches the log.
    vector = result["channels"]["vector"]
    text = result["channels"]["text"]
    log(
        f"recall: {len(results)} memories injected of {len(relevant)} relevant candidates "
        f"(vector {vector.get('status')}, text {text.get('status')}/{text.get('tool')}) "
        f"in {int((time.monotonic() - started) * 1000)} ms"
    )
    if state is not None and results:
        state.remember(results)
    return context


def prompt_submit() -> None:
    payload = read_hook_input()
    context = ""
    try:
        if not _disabled():
            context = recall_for_prompt(
                payload.get("prompt") or "", _project_dir(payload), _session_id(payload)
            )
    except Exception as error:  # noqa: BLE001 - never block the prompt
        log(f"prompt-submit hook error: {error!r}")
    emit_hook_output(payload.get("hook_event_name") or "UserPromptSubmit", context)


# ---------------------------------------------------------------------------
# Stop: capture the turn
# ---------------------------------------------------------------------------

def stop() -> None:
    payload = read_hook_input()
    try:
        if not _disabled():
            project_dir = _project_dir(payload)
            config = load_config(project_dir)
            session_id = _session_id(payload)
            if config.capture and session_id and session_db_path().exists():
                spawn_worker("stop-worker", session_id, str(project_dir))
            elif config.capture and session_id:
                log(f"stop: session database not found at {session_db_path()}; turn not captured")
    except Exception as error:  # noqa: BLE001
        log(f"stop hook error: {error!r}")
    emit_hook_output()


def stop_worker(session_id: str, project_dir: str) -> None:
    try:
        config = load_config(Path(project_dir))
        if not config.capture:
            return
        log(f"stop: {capture_turn(session_id, Path(project_dir), config)}")
    except Exception as error:  # noqa: BLE001
        log(f"stop worker error: {error!r}")


# ---------------------------------------------------------------------------
# SessionStart: hint, index, ripgrep
# ---------------------------------------------------------------------------

def session_start() -> None:
    payload = read_hook_input()
    context = ""
    try:
        if not _disabled():
            project_dir = _project_dir(payload)
            config = load_config(project_dir)
            memsearch_dir = memsearch_dir_for(project_dir)
            source = (payload.get("source") or "").strip()
            session_id = _session_id(payload)
            if source == "compact" and session_id:
                # The memories injected before the compaction are no longer in
                # the context; let relevant ones be injected again.
                RecallState.clear(memsearch_dir, session_id)
            if config.index_on_start and source != "compact":
                spawn_worker("start-worker", str(project_dir))
            if config.inject_hint:
                context = HINT_TEMPLATE.format(
                    memory_dir=memory_dir_for(memsearch_dir),
                    collection=collection_for(project_dir, memsearch_dir),
                )
    except Exception as error:  # noqa: BLE001
        log(f"session-start hook error: {error!r}")
    emit_hook_output(payload.get("hook_event_name") or "SessionStart", context)


def start_worker(project_dir: str) -> None:
    try:
        project = resolve_project_dir(Path(project_dir))
        config = load_config(project)
        memsearch_dir = memsearch_dir_for(project)
        memory_dir_for(memsearch_dir).mkdir(parents=True, exist_ok=True)
        prepare_ripgrep(config)
        log(f"session-start index: {index_memory(memsearch_dir, project, config)}")
    except Exception as error:  # noqa: BLE001
        log(f"start worker error: {error!r}")
