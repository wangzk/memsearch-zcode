"""Reading turns from ZCode's session database.

ZCode stores each session in ``~/.zcode/cli/db/db.sqlite``:

- ``session``  session metadata (``id``, ``directory``);
- ``message``  one row per message; ``data`` holds ``role``,
               ``semantics.origin`` (``real_user`` / ``agent_runtime``) and
               ``anchor.turnId``;
- ``part``     message content; ``type`` ``text`` parts carry the visible text
               (``synthetic`` marks text injected by the runtime).

Two readers are built on top of it:

- :func:`extract_last_turn`: the transcript of the turn that just ended, which
  the Stop hook summarizes into memory;
- :func:`render_turns`: the original conversation around a memory anchor, used
  by the recall skill to drill back into what actually happened.

The database is opened read-only. Its layout is an implementation detail of
ZCode rather than a public API: when it changes, both readers degrade to
"nothing found" instead of raising.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DB_PATH = Path("~/.zcode/cli/db/db.sqlite").expanduser()
MAX_CHARS = 30000
UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I
)


def session_db_path(env: Optional[Dict[str, str]] = None) -> Path:
    env = os.environ if env is None else env
    override = (env.get("MEMSEARCH_ZCODE_SESSION_DB") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path(DEFAULT_DB_PATH)


def normalize_session_id(raw: str) -> str:
    """Accept ``sess_<uuid>``, ``model-io-sess_<uuid>`` or a bare uuid."""
    match = UUID_RE.search(raw or "")
    return match.group(0) if match else (raw or "")


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)


def _find_session(cur: sqlite3.Cursor, sid: str) -> Optional[Tuple[str, Optional[str]]]:
    if not sid:
        return None
    return cur.execute(
        "SELECT id, directory FROM session WHERE id = ? OR id LIKE ?",
        (sid, f"%{sid}%"),
    ).fetchone()


def _message_texts(cur: sqlite3.Cursor, message_id: str) -> List[str]:
    """Visible text parts of a message; synthetic runtime text is skipped."""
    try:
        parts = cur.execute(
            "SELECT data FROM part WHERE message_id = ? ORDER BY sequence",
            (message_id,),
        ).fetchall()
    except sqlite3.Error:
        return []
    texts: List[str] = []
    for (payload,) in parts:
        try:
            part = json.loads(payload)
        except ValueError:
            continue
        if (
            isinstance(part, dict)
            and part.get("type") == "text"
            and not part.get("synthetic")
            and str(part.get("text", "")).strip()
        ):
            texts.append(str(part["text"]).strip())
    return texts


def _load_messages(cur: sqlite3.Cursor, session_id: str) -> List[Tuple[str, Dict[str, Any]]]:
    try:
        rows = cur.execute(
            "SELECT id, data FROM message WHERE session_id = ? ORDER BY sequence",
            (session_id,),
        ).fetchall()
    except sqlite3.Error:
        return []
    parsed: List[Tuple[str, Dict[str, Any]]] = []
    for message_id, data in rows:
        try:
            message = json.loads(data)
        except ValueError:
            continue
        if isinstance(message, dict):
            parsed.append((message_id, message))
    return parsed


def extract_last_turn(session_id_raw: str,
                      db_path: Optional[Path] = None,
                      max_chars: int = MAX_CHARS) -> Dict[str, Any]:
    """Return the transcript of the last user turn of a session.

    Result: ``{session_id, turn_id, directory, transcript, skip, reason}``.
    The transcript runs from the last real user message to the end of the
    session, formatted as ``[User]:`` / ``[Assistant]:`` blocks.
    """
    out: Dict[str, Any] = {
        "session_id": "",
        "turn_id": "",
        "directory": "",
        "transcript": "",
        "skip": True,
        "reason": "",
    }
    path = Path(db_path) if db_path is not None else session_db_path()
    if not path.exists():
        out["reason"] = "session database not found"
        return out

    sid = normalize_session_id(session_id_raw)
    try:
        con = _connect(path)
    except sqlite3.Error:
        out["reason"] = "session database not readable"
        return out
    try:
        cur = con.cursor()
        row = _find_session(cur, sid)
        if not row:
            out["reason"] = "session not found"
            return out
        session_id, directory = row
        out["session_id"] = session_id
        out["directory"] = directory or ""

        parsed = _load_messages(cur, session_id)
        if not parsed:
            out["reason"] = "session has no messages"
            return out

        # The last real user message (origin=real_user, kind=user_prompt).
        start = None
        for index in range(len(parsed) - 1, -1, -1):
            semantics = parsed[index][1].get("semantics") or {}
            if (
                parsed[index][1].get("role") == "user"
                and semantics.get("origin") == "real_user"
                and semantics.get("kind") == "user_prompt"
            ):
                start = index
                break
        if start is None:
            out["reason"] = "no real user message"
            return out

        # The turn id comes from the last message's anchor.
        out["turn_id"] = str(((parsed[-1][1].get("anchor") or {}).get("turnId")) or "")

        lines = ["=== Transcript of a conversation between User and ZCode ==="]
        for message_id, message in parsed[start:]:
            role = message.get("role", "")
            if role not in ("user", "assistant"):
                continue
            # Keep only real user messages; assistant messages are all kept.
            if role == "user":
                semantics = message.get("semantics") or {}
                if semantics.get("origin") != "real_user":
                    continue
            texts = _message_texts(cur, message_id)
            if texts:
                lines.append(f"[{role.capitalize()}]: " + "\n".join(texts))

        transcript = "\n\n".join(lines)
        if len(transcript) > max_chars:
            half = max_chars // 2
            transcript = (
                transcript[:half]
                + "\n\n[... middle of the transcript truncated ...]\n\n"
                + transcript[-half:]
            )
        if len(transcript) < 30:
            out["reason"] = "empty turn"
            return out

        out["transcript"] = transcript
        out["skip"] = False
        return out
    except sqlite3.Error as error:
        out["reason"] = f"session database error: {error}"
        return out
    finally:
        con.close()


def render_turns(session_id_raw: str,
                 turn_id: Optional[str] = None,
                 context: int = 0,
                 db_path: Optional[Path] = None,
                 max_message_chars: int = 3000,
                 max_total_chars: int = 60000) -> str:
    """Render the original conversation around one turn.

    With ``turn_id`` the target turn is shown together with ``context`` turns
    before and after it; without it the last ``context + 1`` turns are shown.
    """
    path = Path(db_path) if db_path is not None else session_db_path()
    if not path.exists():
        return f"Session database not found: {path}"
    sid = normalize_session_id(session_id_raw)
    try:
        con = _connect(path)
    except sqlite3.Error as error:
        return f"Session database not readable: {error}"
    try:
        cur = con.cursor()
        row = _find_session(cur, sid)
        if not row:
            return f"Session not found: {session_id_raw}"
        session_id = row[0]
        parsed = _load_messages(cur, session_id)
    finally:
        con.close()

    # Group messages by turn, in order of first appearance.
    turns: List[Tuple[str, List[Tuple[str, Dict[str, Any]]]]] = []
    index_of: Dict[str, int] = {}
    for message_id, message in parsed:
        turn = str(((message.get("anchor") or {}).get("turnId")) or "")
        if turn not in index_of:
            index_of[turn] = len(turns)
            turns.append((turn, []))
        turns[index_of[turn]][1].append((message_id, message))
    if not turns:
        return "Session has no messages."

    if turn_id:
        if turn_id not in index_of:
            recent = ", ".join(name for name, _messages in turns[-5:] if name) or "(none)"
            return f"Turn {turn_id} not found in session {session_id}. Recent turns: {recent}"
        center = index_of[turn_id]
        window = list(range(max(0, center - context), min(len(turns), center + context + 1)))
    else:
        window = list(range(max(0, len(turns) - (context + 1)), len(turns)))

    try:
        con = _connect(path)
    except sqlite3.Error as error:
        return f"Session database not readable: {error}"
    try:
        cur = con.cursor()
        blocks: List[str] = []
        used = 0
        for position in window:
            name, messages = turns[position]
            title = f"=== Turn {name or '(unknown)'}"
            if turn_id and name == turn_id:
                title += "  [target]"
            body: List[str] = [title + " ==="]
            for message_id, message in messages:
                role = message.get("role", "")
                if role not in ("user", "assistant"):
                    continue
                if role == "user" and (message.get("semantics") or {}).get("origin") != "real_user":
                    continue
                texts = _message_texts(cur, message_id)
                if not texts:
                    continue
                text = "\n".join(texts)
                if len(text) > max_message_chars:
                    text = text[:max_message_chars].rstrip() + "\n… (truncated)"
                body.append(f"[{role.capitalize()}]: {text}")
            block = "\n\n".join(body)
            if used + len(block) > max_total_chars and blocks:
                blocks.append("… (output truncated)")
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)
    finally:
        con.close()
