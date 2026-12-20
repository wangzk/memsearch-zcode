"""Reading hook payloads and writing hook output in ZCode's hook contract.

Every hook reads one JSON object on stdin and may answer with

    {"hookSpecificOutput": {"hookEventName": "...", "additionalContext": "..."}}

or ``{}`` when it has nothing to add. Hooks must never block the session: every
entry point catches its own errors and exits 0.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, Optional

MAX_INPUT_BYTES = 1024 * 1024


def _read_stdin(timeout: float) -> bytes:
    stream = sys.stdin.buffer
    try:
        if os.name != "posix":
            return stream.read(MAX_INPUT_BYTES)
        try:
            if sys.stdin.isatty():
                return b""
        except (OSError, ValueError):
            return b""
        import select

        fd = stream.fileno()
        deadline = time.monotonic() + max(0.0, timeout)
        data = b""
        while len(data) < MAX_INPUT_BYTES:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ready, _, _ = select.select([fd], [], [], min(remaining, 0.5))
            if not ready:
                continue
            chunk = os.read(fd, min(65536, MAX_INPUT_BYTES - len(data)))
            if not chunk:
                break
            data += chunk
        return data
    except (OSError, ValueError, AttributeError):
        return b""


def normalize_payload(data: Dict) -> Dict:
    """Expose snake_case aliases for the fields the plugin reads."""
    out = dict(data)

    def pick(*names: str):
        for name in names:
            value = out.get(name)
            if isinstance(value, str) and value:
                return value
        return ""

    out["session_id"] = pick("session_id", "sessionId")
    out["cwd"] = pick("cwd")
    out["prompt"] = pick("prompt")
    out["source"] = pick("source")
    out["hook_event_name"] = pick("hook_event_name", "hookEventName")
    return out


def read_hook_input(timeout: float = 2.0) -> Dict:
    """Return the normalized stdin payload, or an empty dict when unavailable."""
    raw = _read_stdin(timeout)
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return {}
    return normalize_payload(data) if isinstance(data, dict) else {}


def emit_hook_output(event: Optional[str] = None,
                     additional_context: Optional[str] = None) -> None:
    """Print the hook response. Without context the hook answers ``{}``."""
    if not additional_context:
        print("{}")
        return
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": event,
            "additionalContext": additional_context,
        }
    }, ensure_ascii=False))


def log(message: str, path=None) -> None:
    """Append one timestamped line to the plugin log; never raises."""
    try:
        target = path
        if target is None:
            from .paths import log_path

            target = log_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > 1024 * 1024:
            os.replace(target, target.with_suffix(target.suffix + ".1"))
        with target.open("a", encoding="utf-8") as handle:
            handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    except OSError:
        pass
