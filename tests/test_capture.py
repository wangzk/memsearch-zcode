import os
import shutil
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

from helpers import build_session_db, fake_calls, install_fake_memsearch

from memsearch_zcode.capture import (
    FALLBACK_SUMMARY,
    FileLock,
    capture_turn,
    index_memory,
    milvus_mode,
    prepare_ripgrep,
    summarize,
    write_memory,
)
from memsearch_zcode.config import DEFAULTS, Config
from memsearch_zcode.paths import derive_collection

SESSION = str(uuid.uuid4())  # ZCode session ids are sess_<uuid>


class FileLockTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-lock-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_second_lock_is_refused_until_the_first_is_released(self):
        path = self.tmp / "x.lock"
        with FileLock(path) as first:
            self.assertTrue(first.acquired)
            with FileLock(path) as second:
                self.assertFalse(second.acquired)
        with FileLock(path) as third:
            self.assertTrue(third.acquired)
        self.assertFalse(third.acquired)


class SummarizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-summarize-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        fake = install_fake_memsearch(self.tmp)
        self.env = {"MEMSEARCH_CMD": str(fake), "HOME": str(self.tmp)}
        self.config = Config(dict(DEFAULTS))

    def summarize(self, **extra):
        return summarize("=== Transcript ===\n[User]: why is the build red\n[Assistant]: ran tests",
                         self.config, self.tmp, {**self.env, **extra})

    def test_summary_from_memsearch(self):
        summary, status = self.summarize()
        self.assertEqual(status, "ok")
        self.assertEqual(summary.splitlines()[0], "- User asked: [User]: why is the build red")

    def test_native_mode_reports_the_missing_provider(self):
        summary, status = self.summarize(FAKE_MEMSEARCH_SUMMARIZE="native")
        self.assertEqual(summary, FALLBACK_SUMMARY)
        self.assertIn("no memsearch-managed summarize provider", status)

    def test_failure_timeout_and_missing_cli(self):
        summary, status = self.summarize(FAKE_MEMSEARCH_SUMMARIZE="fail")
        self.assertEqual(summary, FALLBACK_SUMMARY)
        self.assertIn("exit 1", status)
        self.config.summarize_timeout_s = 1
        summary, status = self.summarize(FAKE_MEMSEARCH_SUMMARIZE="slow")
        self.assertIn("timed out", status)
        self.env["MEMSEARCH_CMD"] = str(self.tmp / "missing")
        summary, status = self.summarize()
        self.assertIn("failed to start", status)


class WriteMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-write-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.store = self.tmp / ".memsearch"

    def test_entries_and_session_heading(self):
        noon = time.strptime("2026-03-05 12:00", "%Y-%m-%d %H:%M")
        later = time.strptime("2026-03-05 12:30", "%Y-%m-%d %H:%M")
        path = write_memory(self.store, "sess_1", "turn_1", Path("/db.sqlite"), "- first\n", noon)
        self.assertEqual(path, self.store / "memory" / "2026-03-05.md")
        write_memory(self.store, "sess_1", "turn_2", Path("/db.sqlite"), "- second\n", later)
        write_memory(self.store, "sess_2", "turn_3", Path("/db.sqlite"), "- other session\n", later)
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count("## Session "), 2)          # one per session
        self.assertEqual(text.count("### "), 3)                  # one per entry
        self.assertIn("### 12:00\n<!-- session:sess_1 turn:turn_1 db:/db.sqlite -->\n- first\n", text)
        self.assertIn("### 12:30\n<!-- session:sess_1 turn:turn_2 db:/db.sqlite -->\n- second\n", text)
        self.assertLess(text.index("- first"), text.index("- second"))


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-index-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        fake = install_fake_memsearch(self.tmp)
        self.project = self.tmp / "project"
        (self.project / ".git").mkdir(parents=True)
        self.store = self.tmp / "store"
        self.env = {"MEMSEARCH_CMD": str(fake), "MEMSEARCH_DIR": str(self.store),
                    "MEMSEARCH_ZCODE_LOG": str(self.tmp / "log"), "FAKE_MEMSEARCH_LOG": str(self.tmp / "memsearch.log")}
        self.config = Config(dict(DEFAULTS))

    def test_milvus_mode(self):
        self.assertEqual(milvus_mode("ms_x", self.env, self.project), (True, True))
        self.assertEqual(milvus_mode("ms_x", {**self.env, "FAKE_MEMSEARCH_URI": "http://host:19530"}, self.project),
                         (True, False))
        self.assertEqual(milvus_mode("ms_x", {**self.env, "MEMSEARCH_CMD": str(self.tmp / "none")}), (False, False))

    def test_nothing_to_index(self):
        self.assertEqual(index_memory(self.store, self.project, self.config, self.env),
                         "skipped: no memory files")

    def test_server_mode_is_left_to_watch(self):
        (self.store / "memory").mkdir(parents=True)
        (self.store / "memory" / "2026-01-01.md").write_text("# Notes\n", encoding="utf-8")
        env = {**self.env, "FAKE_MEMSEARCH_URI": "tcp://host:19530"}
        self.assertIn("Milvus server mode", index_memory(self.store, self.project, self.config, env))
        # Only the mode probe ran; the index command was never issued.
        self.assertEqual([call for call in fake_calls(self.tmp) if call[0] == "index"], [])

    def test_index_runs_in_lite_mode(self):
        (self.store / "memory").mkdir(parents=True)
        (self.store / "memory" / "2026-01-01.md").write_text("# Notes\n", encoding="utf-8")
        status = index_memory(self.store, self.project, self.config, self.env)
        self.assertTrue(status.startswith("ok: Indexed"), status)
        index_calls = [call for call in fake_calls(self.tmp) if call[0] == "index"]
        self.assertEqual(len(index_calls), 1)
        # With MEMSEARCH_DIR set, the collection follows the shared store directory.
        self.assertEqual(index_calls[0], [
            "index", str(self.store / "memory"),
            "--default-collection", derive_collection(self.store),
            "--description", "ZCode session memories",
        ])


class CaptureTurnTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-capture-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.project = self.tmp / "project"
        (self.project / ".git").mkdir(parents=True)
        self.store = self.tmp / "store"
        self.db = build_session_db(
            self.tmp / "db.sqlite", SESSION, str(self.project),
            [[{"role": "user", "text": "How was the build fixed?", "turn": "turn-1"},
              {"role": "assistant", "text": "Reordered the tasks.", "turn": "turn-1"}]],
        )
        fake = install_fake_memsearch(self.tmp)
        self.env = {"MEMSEARCH_CMD": str(fake), "MEMSEARCH_DIR": str(self.store),
                    "MEMSEARCH_ZCODE_SESSION_DB": str(self.db), "HOME": str(self.tmp),
                    "FAKE_MEMSEARCH_LOG": str(self.tmp / "memsearch.log")}
        self.config = Config(dict(DEFAULTS))
        patcher = mock.patch.dict(os.environ, {"MEMSEARCH_ZCODE_LOG": str(self.tmp / "log")})
        patcher.start()
        self.addCleanup(patcher.stop)

    def memory_files(self):
        return sorted((self.store / "memory").glob("*.md"))

    def test_turn_is_captured_once_and_indexed(self):
        status = capture_turn("sess_" + SESSION, self.project, self.config, self.env)
        self.assertTrue(status.startswith("wrote "), status)
        self.assertIn("index ok: Indexed", status)
        memory = self.memory_files()
        self.assertEqual(len(memory), 1)
        text = memory[0].read_text(encoding="utf-8")
        self.assertEqual(text.count("## Session "), 1)
        self.assertIn(f"<!-- session:{SESSION} turn:turn-1 db:{self.db} -->", text)
        self.assertIn("- User asked: [User]: How was the build fixed?", text)
        self.assertEqual((self.store / ".zcode-plugin" / "last-turn").read_text(encoding="utf-8"),
                         f"{SESSION}:turn-1")

        again = capture_turn("sess_" + SESSION, self.project, self.config, self.env)
        self.assertEqual(again, "skipped: turn already summarized")
        self.assertEqual(len(self.memory_files()), 1)

    def test_index_can_be_turned_off(self):
        self.config.index_on_stop = False
        status = capture_turn("sess_" + SESSION, self.project, self.config, self.env)
        self.assertTrue(status.startswith("wrote "))
        self.assertNotIn("index", status)
        self.assertEqual([call for call in fake_calls(self.tmp) if call[0] == "index"], [])

    def test_placeholder_is_written_when_summarizing_fails(self):
        status = capture_turn("sess_" + SESSION, self.project, self.config,
                              {**self.env, "FAKE_MEMSEARCH_SUMMARIZE": "fail"})
        self.assertTrue(status.startswith("wrote "), status)
        text = self.memory_files()[0].read_text(encoding="utf-8")
        self.assertIn(FALLBACK_SUMMARY, text)
        self.assertIn(f"<!-- session:{SESSION} turn:turn-1", text)  # the anchor survives

    def test_unknown_session(self):
        status = capture_turn("sess_" + str(uuid.uuid4()), self.project, self.config, self.env)
        self.assertEqual(status, "skipped: session not found")


class PrepareRipgrepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-prepare-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "empty").mkdir()
        patcher = mock.patch.dict(os.environ, {
            "MEMSEARCH_ZCODE_LOG": str(self.tmp / "log"), "PATH": str(self.tmp / "empty"),
            "ZCODE_PLUGIN_DATA": str(self.tmp / "data"), "ZCODE_RG_BINARY": "",
        })
        patcher.start()
        self.addCleanup(patcher.stop)

    def log_text(self):
        return (self.tmp / "log").read_text(encoding="utf-8")

    def test_no_download_when_disabled(self):
        config = Config({**DEFAULTS, "ripgrep_download": False})
        self.assertEqual(prepare_ripgrep(config), "")
        self.assertIn("Python fallback", self.log_text())

    def test_download_failure_is_logged_not_raised(self):
        with mock.patch("memsearch_zcode.capture.ensure_ripgrep", side_effect=OSError("offline")):
            self.assertEqual(prepare_ripgrep(Config(dict(DEFAULTS))), "")
        self.assertIn("download failed: offline", self.log_text())

    def test_existing_binary_is_reused(self):
        fake = self.tmp / "rg"
        fake.write_text("#!/bin/sh\n", encoding="utf-8")
        fake.chmod(0o755)
        with mock.patch.dict(os.environ, {"ZCODE_RG_BINARY": str(fake)}):
            self.assertEqual(prepare_ripgrep(Config(dict(DEFAULTS))), str(fake))


if __name__ == "__main__":
    unittest.main()
