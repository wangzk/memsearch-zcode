#!/usr/bin/env python3
"""Render the original conversation around a memory anchor.

A memory written by memsearch-zcode starts with

    <!-- session:<id> turn:<id> db:<path> -->

This script opens that session database read-only and prints the turns around
the anchored one:

    python3 parse_session.py --db "<path>" --session <id> --turn <id> --context 1

``--context 0`` prints only the target turn; omit ``--turn`` to see the latest
turns of the session.
"""

import argparse
import sys
from pathlib import Path

# This file lives in <plugin>/skills/memory-recall/scripts/.
PLUGIN_ROOT = Path(__file__).resolve().parents[3]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from memsearch_zcode.session import render_turns  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Render ZCode session turns around a memory anchor.")
    parser.add_argument("--db", required=True, help="Path of the session database (the anchor's db: value).")
    parser.add_argument("--session", required=True, help="Session id (the anchor's session: value).")
    parser.add_argument("--turn", default="", help="Turn id to center on (the anchor's turn: value).")
    parser.add_argument("--context", type=int, default=0, help="Turns to show before and after the target.")
    args = parser.parse_args(argv)
    print(render_turns(
        args.session,
        turn_id=args.turn or None,
        context=max(0, args.context),
        db_path=Path(args.db).expanduser(),
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
