"""Plugin settings.

Precedence, lowest to highest: built-in defaults, the user config file, the
project config file, environment variables. Every setting is optional; the
plugin works with the defaults alone.

Config files are JSON objects keyed by setting name, for example
``{"auto_recall": false}``:

- user:    ``~/.memsearch/zcode-plugin.json`` (override with ``MEMSEARCH_ZCODE_CONFIG``)
- project: ``<project>/.memsearch/zcode-plugin.json``

Environment variables use the ``MEMSEARCH_ZCODE_`` prefix and the upper-case
setting name, for example ``MEMSEARCH_ZCODE_AUTO_RECALL=0``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

ENV_PREFIX = "MEMSEARCH_ZCODE_"
CONFIG_FILE_NAME = "zcode-plugin.json"

TRUE_WORDS = {"1", "true", "yes", "on"}
FALSE_WORDS = {"0", "false", "no", "off"}

DEFAULTS: Dict[str, Any] = {
    # UserPromptSubmit: automatic recall and injection.
    "auto_recall": True,
    "recall_top_k": 3,
    "recall_text_top_k": 3,
    "recall_min_vector_score": 0.7,
    "recall_min_query_chars": 4,
    "recall_max_chars": 4000,
    "recall_result_chars": 1200,
    "recall_timeout_ms": 6000,
    "recall_dedup_session": True,
    # Stop: capture the turn and refresh the vector index.
    "capture": True,
    "summarize_plugin": "claude-code",
    "agent_name": "ZCode",
    "summarize_timeout_s": 110,
    "index_on_stop": True,
    "index_timeout_s": 120,
    # SessionStart: one-off index and the capability hint.
    "index_on_start": True,
    "inject_hint": True,
    # ripgrep provisioning when no rg binary is found.
    "ripgrep_download": True,
}


class Config:
    """Resolved settings with attribute and item access."""

    def __init__(self, values: Dict[str, Any], warnings: Optional[List[str]] = None,
                 sources: Optional[List[Path]] = None) -> None:
        self._values = values
        self.warnings: List[str] = list(warnings or [])
        self.sources: List[Path] = list(sources or [])

    def __contains__(self, key: object) -> bool:
        return key in self._values

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    def __getattr__(self, key: str) -> Any:
        # Guard private names: looking up ``_values`` before ``__init__`` ran
        # would otherwise recurse through this method without an end.
        if key.startswith("_"):
            raise AttributeError(key)
        try:
            return self._values[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._values)


def coerce(key: str, default: Any, raw: Any) -> tuple:
    """Coerce ``raw`` to the type of ``default``; return ``(ok, value)``."""
    expected = type(default)
    if isinstance(raw, bool) and expected is not bool:
        return False, default
    if expected is bool:
        if isinstance(raw, bool):
            return True, raw
        if isinstance(raw, str):
            text = raw.strip().lower()
            if text in TRUE_WORDS:
                return True, True
            if text in FALSE_WORDS:
                return True, False
        return False, default
    if expected is int:
        if isinstance(raw, bool):
            return False, default
        if isinstance(raw, int):
            return True, raw
        if isinstance(raw, float) and raw.is_integer():
            return True, int(raw)
        if isinstance(raw, str):
            try:
                return True, int(raw.strip())
            except ValueError:
                return False, default
        return False, default
    if expected is float:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return True, float(raw)
        if isinstance(raw, str):
            try:
                return True, float(raw.strip())
            except ValueError:
                return False, default
        return False, default
    if isinstance(raw, str):
        return True, raw
    return False, default


def _read_json_object(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def user_config_path(env: Optional[Dict[str, str]] = None) -> Path:
    env = os.environ if env is None else env
    override = (env.get(ENV_PREFIX + "CONFIG") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".memsearch" / CONFIG_FILE_NAME


def project_config_path(project_dir: Path) -> Path:
    return Path(project_dir) / ".memsearch" / CONFIG_FILE_NAME


def load_config(project_dir: Optional[Path] = None,
                env: Optional[Dict[str, str]] = None) -> Config:
    """Resolve settings from defaults, config files and the environment."""
    env = os.environ if env is None else env
    values: Dict[str, Any] = dict(DEFAULTS)
    warnings: List[str] = []
    sources: List[Path] = []

    candidates: List[Path] = []
    user_path = user_config_path(env)
    if user_path.is_file():
        candidates.append(user_path)
    if project_dir is not None:
        project_path = project_config_path(project_dir)
        if project_path.is_file() and project_path != user_path:
            candidates.append(project_path)

    for path in candidates:
        data = _read_json_object(path)
        if data is None:
            warnings.append(f"config file is unreadable or not a JSON object: {path}")
            continue
        sources.append(path)
        for key, raw in data.items():
            if key not in DEFAULTS:
                warnings.append(f"unknown setting {key!r} in {path}")
                continue
            ok, value = coerce(key, DEFAULTS[key], raw)
            if ok:
                values[key] = value
            else:
                warnings.append(f"invalid value for {key!r} in {path}; keeping default")

    for key, default in DEFAULTS.items():
        raw = env.get(ENV_PREFIX + key.upper())
        if raw is None:
            continue
        ok, value = coerce(key, default, raw)
        if ok:
            values[key] = value
        else:
            warnings.append(f"invalid value for {ENV_PREFIX}{key.upper()}; keeping default")

    return Config(values, warnings, sources)
