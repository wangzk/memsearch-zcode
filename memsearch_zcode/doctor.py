"""Environment check: what is installed, configured and where things live.

``python3 -m memsearch_zcode doctor`` never changes anything. ``fail`` marks a
problem that disables a whole feature, ``warn`` a degraded setup that still
works.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from .capture import milvus_mode
from .config import DEFAULTS, load_config
from .paths import (
    collection_for,
    memsearch_dir_for,
    memory_dir_for,
    plugin_data_dir,
    resolve_project_dir,
)
from .recall import _augmented_env, resolve_memsearch_cmd
from .ripgrep import resolve_ripgrep
from .session import session_db_path

OK = "ok"
WARN = "warn"
FAIL = "fail"
MIN_PYTHON = (3, 9)


def _run(command: List[str], cwd: Optional[Path] = None,
         timeout: float = 30.0) -> Optional[subprocess.CompletedProcess]:
    try:
        return subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None and Path(cwd).is_dir() else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_augmented_env(os.environ),
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _first_line(completed: Optional[subprocess.CompletedProcess]) -> str:
    if completed is None:
        return ""
    return (completed.stdout or completed.stderr or "").strip().splitlines()[0] if (completed.stdout or completed.stderr).strip() else ""


def collect(cwd: Path) -> List[Dict[str, str]]:
    """Return the checks as ``{"name", "status", "detail"}`` rows."""
    rows: List[Dict[str, str]] = []

    def add(name: str, status: str, detail: str) -> None:
        rows.append({"name": name, "status": status, "detail": detail})

    if sys.version_info >= MIN_PYTHON:
        add("python", OK, f"{sys.version.split()[0]} ({sys.executable})")
    else:
        add("python", FAIL, f"{sys.version.split()[0]}: memsearch-zcode needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+")

    project_dir = resolve_project_dir(Path(cwd))
    memsearch_dir = memsearch_dir_for(project_dir)
    memory_dir = memory_dir_for(memsearch_dir)
    files = sorted(memory_dir.glob("*.md")) if memory_dir.is_dir() else []
    add(
        "memory store",
        OK if files else WARN,
        f"{memory_dir} ({len(files)} memory files)"
        + ("" if files else "; created when the first turn is captured"),
    )
    collection = collection_for(project_dir, memsearch_dir)
    add("collection", OK, collection)

    command = resolve_memsearch_cmd()
    completed = _run(command + ["--version"], cwd=project_dir)
    memsearch_ok = bool(completed and completed.returncode == 0)
    if memsearch_ok:
        add("memsearch CLI", OK, f"{_first_line(completed)} ({command[0]})")
    else:
        add(
            "memsearch CLI", FAIL,
            f"not runnable: {' '.join(command)}; install with `uv tool install \"memsearch[onnx]\"`",
        )

    config = load_config(project_dir)
    if memsearch_ok:
        key = f"plugins.{config.summarize_plugin}.summarize.provider"
        completed = _run(command + ["config", "get", key], cwd=project_dir)
        provider = (completed.stdout or "").strip() if completed else ""
        if completed and completed.returncode == 0 and provider and not provider.startswith("Error"):
            if provider == "native":
                add("summarize provider", WARN, f"{key} is \"native\"; set a memsearch-managed provider")
            else:
                add("summarize provider", OK, f"{key} = {provider}")
        else:
            add(
                "summarize provider", WARN,
                f"not configured; turn summaries are placeholders until you run "
                f"`memsearch config set {key} <provider>` and define `[llm.providers.<provider>]`",
            )

        supported, lite = milvus_mode(collection, cwd=project_dir)
        completed = _run(command + ["config", "get", "milvus.uri"], cwd=project_dir)
        uri = (completed.stdout or "").strip() if completed else ""
        if not supported:
            add(
                "vector index", WARN,
                "memsearch CLI cannot resolve milvus.uri; vector recall and indexing are "
                "unavailable, the ripgrep channel still works",
            )
        elif lite:
            add("vector index", OK, f"embedded Milvus ({uri}); indexed on session start and after each turn")
        else:
            add("vector index", OK, f"Milvus server ({uri}); kept current by `memsearch watch`")
    else:
        add("summarize provider", WARN, "skipped: memsearch CLI is not runnable")
        add("vector index", WARN, "skipped: memsearch CLI is not runnable")

    rg = resolve_ripgrep()
    if rg:
        completed = _run([rg, "--version"])
        version = _first_line(completed) if completed and completed.returncode == 0 else ""
        add("ripgrep", OK if version else WARN, f"{version or 'unusable'} ({rg})")
    else:
        add(
            "ripgrep", WARN,
            "not found; recall uses the Python keyword fallback"
            + (" (automatic download is enabled)" if config.ripgrep_download else " (automatic download is disabled)"),
        )

    db = session_db_path()
    add("session database", OK if db.exists() else WARN, f"{db}" + ("" if db.exists() else " (not found; turn capture is skipped)"))

    overrides = [f"{key}={value}" for key, value in config.as_dict().items() if value != DEFAULTS.get(key)]
    source = f" (from {', '.join(str(path) for path in config.sources)})" if config.sources else ""
    add("settings", OK, ", ".join(overrides) if overrides else f"all defaults{source}")
    for warning in config.warnings:
        add("settings", WARN, warning)
    add("plugin data", OK, str(plugin_data_dir()))
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check the memsearch-zcode environment.")
    parser.add_argument("--cwd", default=os.getcwd(), help="Project directory to inspect.")
    parser.add_argument("--json", action="store_true", help="Print the checks as JSON.")
    args = parser.parse_args(argv)
    rows = collect(Path(args.cwd))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        width = max(len(row["name"]) for row in rows)
        for row in rows:
            print(f"{row['name'].ljust(width)}  [{row['status']}]  {row['detail']}")
    return 1 if any(row["status"] == FAIL for row in rows) else 0
