#!/usr/bin/env python3
"""Two-channel memory recall: memsearch vector search + ripgrep keyword search.

Used by the memory-recall skill and safe to run by hand:

    python3 recall.py --query "config-merger 深合并" --top-k 5 --format text

Run with ``--help`` for all options (``--no-vector``, ``--no-rg``, ``--cwd``,
``--format json|text|context``, ...).
"""

import sys
from pathlib import Path

# This file lives in <plugin>/skills/memory-recall/scripts/.
PLUGIN_ROOT = Path(__file__).resolve().parents[3]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from memsearch_zcode.recall import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
