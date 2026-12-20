import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

from helpers import build_session_db

from memsearch_zcode.session import (
    extract_last_turn,
    normalize_session_id,
    render_turns,
    session_db_path,
)

SESSION = str(uuid.uuid4())
TURNS = [
    [
        {"role": "user", "text": "First question about alpha", "turn": "turn-1"},
        {"role": "assistant", "text": "First answer", "turn": "turn-1"},
    ],
    [
        {"role": "user", "text": "Second question about beta", "turn": "turn-2"},
        {"role": "assistant", "text": "Second answer part A", "turn": "turn-2"},
        {"role": "user", "text": "runtime reminder", "synthetic": True, "turn": "turn-2"},
        {"role": "assistant", "text": "Second answer part B", "turn": "turn-2"},
    ],
]


class NormalizeTests(unittest.TestCase):
    def test_session_id_shapes(self):
        self.assertEqual(normalize_session_id(f"sess_{SESSION}"), SESSION)
        self.assertEqual(normalize_session_id(f"model-io-sess_{SESSION}"), SESSION)
        self.assertEqual(normalize_session_id(SESSION), SESSION)
        self.assertEqual(normalize_session_id("custom-id"), "custom-id")
        self.assertEqual(normalize_session_id(""), "")

    def test_db_path_override(self):
        self.assertEqual(session_db_path({}), Path("~/.zcode/cli/db/db.sqlite").expanduser())
        self.assertEqual(session_db_path({"MEMSEARCH_ZCODE_SESSION_DB": "~/x.db"}),
                         Path.home() / "x.db")


class ExtractLastTurnTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-session-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.db = build_session_db(self.tmp / "db.sqlite", SESSION, "/proj", TURNS)

    def test_transcript_of_the_last_turn(self):
        parsed = extract_last_turn("sess_" + SESSION, self.db)
        self.assertFalse(parsed["skip"])
        self.assertEqual(parsed["session_id"], SESSION)
        self.assertEqual(parsed["turn_id"], "turn-2")
        self.assertEqual(parsed["directory"], "/proj")
        self.assertTrue(parsed["transcript"].startswith("=== Transcript of a conversation"))
        self.assertIn("[User]: Second question about beta", parsed["transcript"])
        self.assertIn("[Assistant]: Second answer part A", parsed["transcript"])
        self.assertIn("Second answer part B", parsed["transcript"])
        self.assertNotIn("First question", parsed["transcript"])
        self.assertNotIn("runtime reminder", parsed["transcript"])

    def test_truncated_transcript_keeps_head_and_tail(self):
        long_turns = [[{"role": "user", "text": "x" * 5000, "turn": "t"},
                       {"role": "assistant", "text": "y" * 5000, "turn": "t"}]]
        other = build_session_db(self.tmp / "long.sqlite", "long-session", "/proj", long_turns)
        parsed = extract_last_turn("long-session", other, max_chars=1000)
        self.assertFalse(parsed["skip"])
        self.assertLessEqual(len(parsed["transcript"]), 1100)
        self.assertIn("truncated", parsed["transcript"])
        self.assertTrue(parsed["transcript"].rstrip().endswith("y"))

    def test_without_a_real_user_message(self):
        turns = [[{"role": "assistant", "text": "only an answer", "turn": "t"}]]
        other = build_session_db(self.tmp / "assistant.sqlite", "a-session", "/proj", turns)
        parsed = extract_last_turn("a-session", other)
        self.assertTrue(parsed["skip"])
        self.assertEqual(parsed["reason"], "no real user message")

    def test_missing_database_and_unknown_session(self):
        parsed = extract_last_turn("any", self.tmp / "missing.sqlite")
        self.assertTrue(parsed["skip"])
        self.assertEqual(parsed["reason"], "session database not found")
        parsed = extract_last_turn("no-such-session", self.db)
        self.assertEqual(parsed["reason"], "session not found")

    def test_unreadable_database(self):
        broken = self.tmp / "broken.sqlite"
        broken.write_bytes(b"this is not a database" * 100)
        parsed = extract_last_turn("any", broken)
        self.assertTrue(parsed["skip"])
        self.assertTrue(parsed["reason"].startswith("session database"))


class RenderTurnsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-render-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.db = build_session_db(self.tmp / "db.sqlite", SESSION, "/proj", TURNS)

    def test_target_turn_only(self):
        text = render_turns(SESSION, turn_id="turn-1", db_path=self.db)
        self.assertIn("=== Turn turn-1  [target] ===", text)
        self.assertIn("[User]: First question about alpha", text)
        self.assertNotIn("Second question", text)

    def test_context_turns_around_the_target(self):
        text = render_turns(SESSION, turn_id="turn-2", context=1, db_path=self.db)
        self.assertIn("=== Turn turn-1 ===", text)
        self.assertIn("=== Turn turn-2  [target] ===", text)
        self.assertIn("Second answer part B", text)
        self.assertLess(text.index("First question"), text.index("Second question"))
        self.assertNotIn("runtime reminder", text)

    def test_latest_turns_without_a_target(self):
        text = render_turns(SESSION, context=0, db_path=self.db)
        self.assertNotIn("[target]", text)
        self.assertNotIn("First question", text)
        self.assertIn("Second question", text)

    def test_unknown_turn_and_session(self):
        text = render_turns(SESSION, turn_id="turn-9", db_path=self.db)
        self.assertIn("not found", text)
        self.assertIn("turn-2", text)  # recent turns are listed to help
        self.assertTrue(render_turns("no-such-session", db_path=self.db).startswith("Session not found"))


if __name__ == "__main__":
    unittest.main()
