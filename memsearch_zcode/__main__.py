"""Command line entry: ``python -m memsearch_zcode <command>``.

Hook commands (used by ``hooks/*.sh``)::

    session-start    SessionStart hook
    prompt-submit    UserPromptSubmit hook
    stop             Stop hook
    start-worker     background worker of session-start
    stop-worker      background worker of stop

Manual commands::

    doctor           check the environment
    recall ...       run the two-channel recall (same options as the skill script)
    version          print the plugin version
"""

from __future__ import annotations

import sys
from typing import List, Optional

from . import __version__
from .hookio import emit_hook_output, log
from . import doctor, hooks, recall

HOOK_COMMANDS = {"session-start", "prompt-submit", "stop", "start-worker", "stop-worker"}

USAGE = __doc__


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else ""
    try:
        if command == "session-start":
            hooks.session_start()
            return 0
        if command == "prompt-submit":
            hooks.prompt_submit()
            return 0
        if command == "stop":
            hooks.stop()
            return 0
        if command == "stop-worker":
            if len(args) < 3:
                return 2
            hooks.stop_worker(args[1], args[2])
            return 0
        if command == "start-worker":
            if len(args) < 2:
                return 2
            hooks.start_worker(args[1])
            return 0
        if command == "recall":
            return recall.main(args[1:])
        if command == "doctor":
            return doctor.main(args[1:])
        if command in ("version", "--version"):
            print(__version__)
            return 0
    except Exception as error:  # noqa: BLE001 - a hook must never break the session
        log(f"{command or 'memsearch_zcode'} failed: {error!r}")
        if command in {"session-start", "prompt-submit", "stop"}:
            emit_hook_output()
            return 0
        print(f"memsearch-zcode: {command} failed: {error}", file=sys.stderr)
        return 1
    print(USAGE.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
