"""Filesystem layout shared by the hooks and the recall script.

Memory lives in ``<project>/.memsearch/memory/YYYY-MM-DD.md`` and stays
compatible with the other memsearch platform plugins, so the same store can be
shared with Claude Code, Codex, OpenCode and DeepSeek Harness. Plugin state
(locks, per-session bookkeeping) is kept in a hidden subdirectory so it never
mixes with the memory files that get indexed and searched.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Optional

STATE_DIR_NAME = ".zcode-plugin"
MEMORY_DIR_NAME = "memory"


def home() -> Path:
    return Path.home()


def home_dir(env: Optional[Dict[str, str]] = None) -> Path:
    """Home directory of ``env``; the process home when ``env`` omits it."""
    env = os.environ if env is None else env
    value = (env.get("HOME") or env.get("USERPROFILE") or "").strip()
    return Path(value).expanduser() if value else Path.home()


def which(name: str, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Find an executable on the ``PATH`` of ``env``.

    ``shutil.which`` always reads the process environment; hooks are invoked
    with their own environment, so the lookup has to honour the given one. An
    empty ``PATH`` means nothing is searched: it must not fall back to the
    process ``PATH``, or a test or a hardened environment would still see the
    system binaries.
    """
    env = os.environ if env is None else env
    if "PATH" in env:
        search_path = env["PATH"]
    else:
        search_path = os.environ.get("PATH") or os.defpath
    # Empty entries would mean the current directory; skip them.
    folders = [part for part in search_path.split(os.pathsep) if part]
    found = shutil.which(name, path=os.pathsep.join(folders)) if folders else None
    if found:
        return found
    # Directories that common installers use but minimal environments omit.
    user_home = home_dir(env)
    for folder in (user_home / ".local" / "bin", user_home / ".cargo" / "bin"):
        candidate = folder / name
        try:
            if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
                return str(candidate)
        except OSError:
            continue
    return None


def resolve_project_dir(cwd: Path) -> Path:
    """Return the git root that contains ``cwd``, or ``cwd`` outside a repo.

    The capture hooks and the recall must agree on this directory: it decides
    where memory files are written and which Milvus collection is used.
    """
    path = Path(cwd).expanduser()
    try:
        current = path.resolve()
    except OSError:
        current = path.absolute()
    probe = current
    while True:
        # A worktree or submodule has a `.git` file instead of a directory.
        if (probe / ".git").exists():
            return probe
        parent = probe.parent
        if parent == probe:
            return current
        probe = parent


def memsearch_dir_for(project_dir: Path, env: Optional[Dict[str, str]] = None) -> Path:
    """Memory directory: ``MEMSEARCH_DIR`` when set (a shared store), else per project."""
    env = os.environ if env is None else env
    explicit = (env.get("MEMSEARCH_DIR") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return Path(project_dir) / ".memsearch"


def memory_dir_for(memsearch_dir: Path) -> Path:
    return Path(memsearch_dir) / MEMORY_DIR_NAME


def state_dir_for(memsearch_dir: Path) -> Path:
    return Path(memsearch_dir) / STATE_DIR_NAME


def plugin_root() -> Path:
    return Path(__file__).resolve().parent.parent


def plugin_data_dir(env: Optional[Dict[str, str]] = None) -> Path:
    """Persistent plugin directory, used for the auto-downloaded ripgrep.

    ZCode passes ``ZCODE_PLUGIN_DATA`` to plugin hooks. Outside a plugin hook
    (manual runs) fall back to a directory under ``~/.memsearch`` so nothing is
    ever written into the plugin's own code directory.
    """
    env = os.environ if env is None else env
    for key in ("ZCODE_PLUGIN_DATA", "CLAUDE_PLUGIN_DATA"):
        value = (env.get(key) or "").strip()
        if value:
            return Path(value)
    return home() / ".memsearch" / "memsearch-zcode"


def log_path(env: Optional[Dict[str, str]] = None) -> Path:
    env = os.environ if env is None else env
    override = (env.get("MEMSEARCH_ZCODE_LOG") or "").strip()
    if override:
        return Path(override).expanduser()
    return home() / ".memsearch" / "memsearch-zcode.log"


def derive_collection(path: Path) -> str:
    """Mirror upstream ``derive-collection.sh``: ``ms_<sanitized basename>_<8 hex>``."""
    project = str(Path(path).resolve())
    if os.name == "nt":
        project = project.replace("\\", "/")
    sanitized = re.sub(r"[^a-z0-9]", "_", Path(project).name.lower())
    sanitized = re.sub(r"_+", "_", sanitized).strip("_")[:40]
    digest = hashlib.sha256(project.encode("utf-8")).hexdigest()[:8]
    return f"ms_{sanitized}_{digest}"


def collection_for(project_dir: Path, memsearch_dir: Path,
                   env: Optional[Dict[str, str]] = None) -> str:
    """Collection name, derived from the same directory the capture hooks use."""
    env = os.environ if env is None else env
    explicit = (env.get("MEMSEARCH_COLLECTION") or "").strip()
    if explicit:
        return explicit
    if (env.get("MEMSEARCH_DIR") or "").strip():
        return derive_collection(memsearch_dir)
    return derive_collection(project_dir)
