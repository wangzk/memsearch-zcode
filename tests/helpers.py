"""Shared fixtures for the memsearch-zcode tests.

Tests never touch the real ``~/.memsearch`` or a real project memory store:
every helper works inside a temporary directory and talks to a fake memsearch
CLI whose behaviour is steered by ``FAKE_MEMSEARCH_*`` environment variables.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

FAKE_MEMSEARCH = '''#!{python}
import json, os, sys, time

args = sys.argv[1:]
log = os.environ.get("FAKE_MEMSEARCH_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(args) + "\\n")

if not args or args[0] == "--version":
    print("memsearch, version 0.0.0-test")
    sys.exit(0)
if args[0] == "search":
    delay = float(os.environ.get("FAKE_MEMSEARCH_SEARCH_DELAY") or 0)
    if delay:
        time.sleep(delay)
    if os.environ.get("FAKE_MEMSEARCH_SEARCH_FAIL"):
        print("boom", file=sys.stderr)
        sys.exit(1)
    path = os.environ.get("FAKE_MEMSEARCH_RESULTS")
    data = json.load(open(path, encoding="utf-8")) if path and os.path.exists(path) else []
    print(json.dumps(data, ensure_ascii=False))
    sys.exit(0)
if args[0] == "summarize":
    lines = [line for line in sys.stdin.read().splitlines() if line.strip()]
    mode = os.environ.get("FAKE_MEMSEARCH_SUMMARIZE", "ok")
    if mode == "native":
        print("Plugin 'claude-code' is configured for native summarization; no provider selected.", file=sys.stderr)
        sys.exit(2)
    if mode == "fail":
        print("summarizer exploded", file=sys.stderr)
        sys.exit(1)
    if mode == "slow":
        time.sleep(30)
    first = lines[1] if len(lines) > 1 else "(empty)"
    print("- User asked: " + first[:60])
    print("- ZCode did something about it")
    sys.exit(0)
if args[0] == "config" and len(args) > 2 and args[1] == "get":
    key = args[2]
    values = {{
        "milvus.uri": os.environ.get("FAKE_MEMSEARCH_URI", "~/.memsearch/milvus.db"),
        "plugins.claude-code.summarize.provider": os.environ.get("FAKE_MEMSEARCH_PROVIDER", "test-provider"),
    }}
    if key in values:
        print(values[key])
        sys.exit(0)
    print("Error: 'Unknown config key: " + key + "'")
    sys.exit(0)
if args[0] == "index":
    folder = args[1]
    files = [name for name in os.listdir(folder) if name.endswith(".md")]
    print("Indexed {{}} chunks from {{}} files.".format(len(files) * 3, len(files)))
    sys.exit(0)
print("fake memsearch: unsupported command " + repr(args), file=sys.stderr)
sys.exit(64)
'''


def write_text(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def make_executable(path: Path, body: str, python_shebang: bool = False) -> Path:
    shebang = f"#!{PYTHON}\n" if python_shebang else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(shebang + textwrap.dedent(body), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def install_fake_memsearch(root: Path) -> Path:
    return make_executable(root / "bin" / "memsearch", FAKE_MEMSEARCH.format(python=PYTHON),
                           python_shebang=True)


def isolated_env(root: Path, **overrides: str) -> Dict[str, str]:
    """A child-process environment that points every plugin path at ``root``."""
    keep = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("MEMSEARCH_", "ZCODE_", "CLAUDE_"))
    }
    fake = install_fake_memsearch(root)
    env = {
        **keep,
        "HOME": str(root / "home"),
        "PATH": str(fake.parent) + os.pathsep + keep.get("PATH", os.defpath),
        "MEMSEARCH_DIR": str(root / "store"),
        "MEMSEARCH_CMD": str(fake),
        "MEMSEARCH_ZCODE_LOG": str(root / "plugin.log"),
        "ZCODE_PLUGIN_DATA": str(root / "data"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "FAKE_MEMSEARCH_LOG": str(root / "memsearch.log"),
    }
    env.update(overrides)
    (root / "home").mkdir(parents=True, exist_ok=True)
    return env


def fake_calls(root: Path) -> List[List[str]]:
    log = root / "memsearch.log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_hook(command: str, payload: Dict, env: Dict[str, str], cwd: Optional[Path] = None,
             raw_stdin: Optional[str] = None, timeout: float = 60) -> subprocess.CompletedProcess:
    data = raw_stdin if raw_stdin is not None else json.dumps(payload)
    return subprocess.run(
        [PYTHON, "-B", "-m", "memsearch_zcode", command],
        input=data,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd or PLUGIN_ROOT),
        env={**env, "PYTHONPATH": str(PLUGIN_ROOT)},
    )


def hook_output(result: subprocess.CompletedProcess) -> Dict:
    return json.loads(result.stdout.strip() or "{}")


def wait_for(condition, timeout: float = 20.0, interval: float = 0.1) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(interval)
    return condition()


def build_session_db(path: Path, session_id: str, directory: str,
                     turns: List[List[Dict[str, str]]]) -> Path:
    """Create a session database with ZCode's layout.

    ``turns`` is a list of turns; each turn is a list of messages given as
    ``{"role": "user"|"assistant", "text": ..., "turn": ...}``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.executescript(
        """
        CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT, parent_id TEXT, title TEXT);
        CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER,
            time_updated INTEGER, data TEXT, sequence INTEGER);
        CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,
            time_created INTEGER, time_updated INTEGER, data TEXT, sequence INTEGER);
        """
    )
    cur.execute("INSERT INTO session (id, directory, parent_id) VALUES (?, ?, NULL)",
                (session_id, directory))
    sequence = 0
    part_id = 0
    for turn in turns:
        turn_id = turn[0]["turn"] if turn else ""
        for index, message in enumerate(turn):
            sequence += 1
            message_id = f"msg-{sequence}"
            real_user = message["role"] == "user" and not message.get("synthetic")
            data = {
                "role": message["role"],
                "semantics": {
                    "origin": "real_user" if real_user else "agent_runtime",
                    "kind": "user_prompt" if real_user else (
                        "assistant_response" if message["role"] == "assistant" else "system_reminder"
                    ),
                },
                "anchor": {"turnId": message.get("turn", turn_id)},
            }
            cur.execute(
                "INSERT INTO message (id, session_id, time_created, time_updated, data, sequence) "
                "VALUES (?, ?, 1, 1, ?, ?)",
                (message_id, session_id, json.dumps(data), sequence),
            )
            part_id += 1
            cur.execute(
                "INSERT INTO part (id, message_id, session_id, time_created, time_updated, data, sequence) "
                "VALUES (?, ?, ?, 1, 1, ?, 0)",
                (f"part-{part_id}", message_id, session_id,
                 json.dumps({"type": "text", "text": message["text"],
                             "synthetic": bool(message.get("synthetic"))})),
            )
            # Every real user prompt is followed by an injected runtime reminder in ZCode.
            if real_user:
                sequence += 1
                cur.execute(
                    "INSERT INTO message (id, session_id, time_created, time_updated, data, sequence) "
                    "VALUES (?, ?, 1, 1, ?, ?)",
                    (f"msg-{sequence}", session_id,
                     json.dumps({"role": "user", "semantics": {"origin": "agent_runtime",
                                                               "kind": "system_reminder"},
                                 "anchor": {"turnId": turn_id}}), sequence),
                )
    con.commit()
    con.close()
    return path
