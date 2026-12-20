"""Capture: summarize the finished turn into memory and refresh the index.

After a turn ends the Stop hook extracts the transcript of that turn from the
session database, asks memsearch to summarize it, and appends the summary to
``<project>/.memsearch/memory/YYYY-MM-DD.md`` in the format every memsearch
platform plugin uses::

    ## Session 21:07
    ### 21:07
    <!-- session:<id> turn:<id> db:<path> -->
    - what happened, as third-person notes

The anchor comment lets the recall skill trace a memory back to the original
conversation. The vector index is refreshed right after the write so the new
summary is searchable in the same session; the ripgrep channel reads the raw
Markdown and finds it immediately either way.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from .config import Config
from .hookio import log
from .paths import (
    collection_for,
    memsearch_dir_for,
    memory_dir_for,
    resolve_project_dir,
    state_dir_for,
)
from .recall import _augmented_env, resolve_memsearch_cmd
from .ripgrep import RipgrepError, ensure_ripgrep, resolve_ripgrep
from .session import extract_last_turn, session_db_path

FALLBACK_SUMMARY = (
    "- Memory summary unavailable: summarizer failed or timed out; transcript "
    "content was omitted. Use the transcript anchor for progressive disclosure."
)
INDEX_DESCRIPTION = "ZCode session memories"
SERVER_URI_PREFIXES = ("http", "tcp", "unix:")


class FileLock:
    """Non-blocking advisory lock; ``acquired`` tells whether it was obtained."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.acquired = False
        self._handle = None

    def __enter__(self) -> "FileLock":
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a")
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.acquired = True
        except OSError:
            self.acquired = False
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None
        self.acquired = False


def summarize(transcript: str, config: Config, project_dir: Path,
              env: Optional[Dict[str, str]] = None) -> Tuple[str, str]:
    """Summarize one turn with memsearch's plugin summarizer.

    Returns ``(summary, status)``. memsearch only knows its built-in platform
    names, so the request is routed through the ``claude-code`` slot (the name
    is configurable) and the agent is presented under ``config.agent_name``.
    When no memsearch-managed provider is configured, or the call fails, a
    placeholder is returned so the anchor is still recorded.
    """
    command = resolve_memsearch_cmd(None, env) + [
        "summarize", "--plugin", config.summarize_plugin, "--agent-name", config.agent_name,
    ]
    child_env = _augmented_env(env)
    # Nested-call guard shared with the other memsearch hook suites.
    child_env["MEMSEARCH_DISABLE"] = "1"
    try:
        completed = subprocess.run(
            command,
            input=transcript,
            cwd=str(project_dir) if Path(project_dir).is_dir() else None,
            capture_output=True,
            text=True,
            timeout=config.summarize_timeout_s,
            env=child_env,
        )
    except subprocess.TimeoutExpired:
        return FALLBACK_SUMMARY, f"timed out after {config.summarize_timeout_s}s"
    except OSError as error:
        return FALLBACK_SUMMARY, f"failed to start: {error}"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        if completed.returncode == 2 and "native summarization" in detail:
            return FALLBACK_SUMMARY, (
                "no memsearch-managed summarize provider configured "
                f"(set plugins.{config.summarize_plugin}.summarize.provider)"
            )
        return FALLBACK_SUMMARY, f"exit {completed.returncode}: {detail[:300]}"
    summary = (completed.stdout or "").strip()
    if not summary:
        return FALLBACK_SUMMARY, "summarizer returned nothing"
    return summary, "ok"


def write_memory(memsearch_dir: Path, session_id: str, turn_id: str, db_path: Path,
                 summary: str, now: Optional[time.struct_time] = None) -> Path:
    """Append one turn summary to today's memory file."""
    memory_dir = memory_dir_for(memsearch_dir)
    memory_dir.mkdir(parents=True, exist_ok=True)
    current = time.localtime() if now is None else now
    memory_file = memory_dir / (time.strftime("%Y-%m-%d", current) + ".md")
    clock = time.strftime("%H:%M", current)

    block = ""
    existing = ""
    if memory_file.exists():
        try:
            existing = memory_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            existing = ""
    # A session heading is written once per session per day.
    if not session_id or f"session:{session_id}" not in existing:
        block += f"\n## Session {clock}\n"
    block += f"### {clock}\n"
    block += f"<!-- session:{session_id} turn:{turn_id} db:{db_path} -->\n"
    block += summary.rstrip() + "\n\n"
    with memory_file.open("a", encoding="utf-8") as handle:
        handle.write(block)
    return memory_file


def milvus_mode(collection: str, env: Optional[Dict[str, str]] = None,
                cwd: Optional[Path] = None, timeout: float = 20.0) -> Tuple[bool, bool]:
    """Return ``(supported, lite)``.

    ``supported`` is False when the memsearch CLI cannot be run or predates the
    ``--default-collection`` flag. ``lite`` is True for the embedded Milvus
    store, the only mode where a one-off ``memsearch index`` makes sense; a
    Milvus server is kept current by ``memsearch watch`` instead.
    """
    command = resolve_memsearch_cmd(None, env) + [
        "config", "get", "milvus.uri", "--default-collection", collection,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None and Path(cwd).is_dir() else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_augmented_env(env),
        )
    except (OSError, subprocess.SubprocessError):
        return False, False
    output = (completed.stdout or "").strip()
    if completed.returncode != 0 or not output or output.startswith("Error"):
        return False, False
    uri = output.splitlines()[-1].strip()
    return True, not uri.startswith(SERVER_URI_PREFIXES)


def index_memory(memsearch_dir: Path, project_dir: Path, config: Config,
                 env: Optional[Dict[str, str]] = None) -> str:
    """Run one incremental ``memsearch index``; returns a short status text."""
    project_dir = Path(project_dir)
    memory_dir = memory_dir_for(memsearch_dir)
    if not any(memory_dir.glob("*.md")):
        return "skipped: no memory files"
    collection = collection_for(project_dir, memsearch_dir, env)
    supported, lite = milvus_mode(collection, env, cwd=project_dir)
    if not supported:
        return "skipped: memsearch CLI unavailable or missing --default-collection support"
    if not lite:
        return "skipped: Milvus server mode is kept current by `memsearch watch`"

    with FileLock(state_dir_for(memsearch_dir) / "index.lock") as lock:
        if not lock.acquired:
            return "skipped: another index run is in progress"
        command = resolve_memsearch_cmd(None, env) + [
            "index", str(memory_dir),
            "--default-collection", collection,
            "--description", INDEX_DESCRIPTION,
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=str(project_dir) if project_dir.is_dir() else None,
                capture_output=True,
                text=True,
                timeout=config.index_timeout_s,
                env=_augmented_env(env),
            )
        except subprocess.TimeoutExpired:
            return f"timed out after {config.index_timeout_s}s"
        except OSError as error:
            return f"failed to start: {error}"
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            return f"failed: {detail[:300]}"
        lines = [line for line in (completed.stdout or "").strip().splitlines() if line.strip()]
        return "ok" + (f": {lines[-1].strip()}" if lines else "")


def prepare_ripgrep(config: Config, env: Optional[Dict[str, str]] = None) -> str:
    """Resolve ripgrep, downloading a verified copy when allowed; never raises."""
    existing = resolve_ripgrep(env)
    if existing:
        return existing
    if not config.ripgrep_download:
        log("ripgrep not found and automatic download is disabled; recall uses the Python fallback")
        return ""
    try:
        result = ensure_ripgrep(env)
    except (OSError, RipgrepError, ValueError, subprocess.SubprocessError) as error:
        log(f"ripgrep not found and download failed: {error}; recall uses the Python fallback")
        return ""
    log(f"downloaded ripgrep {result.get('version', '')} to {result['path']}")
    return str(result["path"])


def capture_turn(session_id: str, project_dir: Path, config: Config,
                 env: Optional[Dict[str, str]] = None) -> str:
    """The Stop worker: summarize the last turn, append it, refresh the index.

    Returns a short status text for the log. Consecutive Stop events are
    serialized with a lock, and a turn is summarized at most once.
    """
    project_dir = resolve_project_dir(Path(project_dir))
    memsearch_dir = memsearch_dir_for(project_dir, env)
    state_dir = state_dir_for(memsearch_dir)
    memory_dir_for(memsearch_dir).mkdir(parents=True, exist_ok=True)

    with FileLock(state_dir / "stop.lock") as lock:
        if not lock.acquired:
            return "skipped: a previous summary is still running"
        db_path = session_db_path(env)
        parsed = extract_last_turn(session_id, db_path)
        if parsed["skip"]:
            return f"skipped: {parsed['reason'] or 'nothing to summarize'}"

        state_file = state_dir / "last-turn"
        key = f"{parsed['session_id']}:{parsed['turn_id']}"
        try:
            if state_file.read_text(encoding="utf-8").strip() == key:
                return "skipped: turn already summarized"
        except OSError:
            pass

        summary, status = summarize(parsed["transcript"], config, project_dir, env)
        if status != "ok":
            log(f"summarize {status}")
        memory_file = write_memory(
            memsearch_dir, parsed["session_id"], parsed["turn_id"], db_path, summary
        )
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            state_file.write_text(key, encoding="utf-8")
        except OSError:
            pass

        result = f"wrote {memory_file}"
        if config.index_on_stop:
            result += f"; index {index_memory(memsearch_dir, project_dir, config, env)}"
        return result
