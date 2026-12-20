import contextlib
import io
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from helpers import install_fake_memsearch

from memsearch_zcode import recall
from memsearch_zcode.paths import derive_collection
from memsearch_zcode.recall import (
    CONTEXT_HEADER,
    RecallOptions,
    RecallState,
    discover_memory_files,
    extract_keywords,
    filter_for_injection,
    format_context,
    is_strong_keyword,
    merge_results,
    parse_sections,
    result_fingerprint,
    run_recall,
    text_search,
)
from memsearch_zcode.ripgrep import resolve_ripgrep

STORE = """\
# Notes

## Session 10:00

### 10:00
<!-- session:s1 turn:t1 db:/x/db.sqlite -->
- Fixed the zqx-widget loader so it retries on timeout.

### 10:30
- The test suite was run; a flaky test failed in the parser.

## Session 11:00

### 11:00
- test for the widget passed; discussed the release plan.
"""

STORE_DAY2 = """\
# More

### 08:00
- a unit test was added for the scheduler

### 09:00
- test coverage improved after another test was added for the exporter.

### 09:30
<!-- session:s2 turn:t2 db:/x/db.sqlite -->
- 深合并 修复了 config-merger 的 no-op 问题

### 10:00
- the test runner config was changed
"""

# Sections in the store: eleven, five of which mention "test".
RG = os.environ.get("ZCODE_RG_BINARY") or resolve_ripgrep({})


def make_store(root: Path) -> Path:
    memory = root / ".memsearch" / "memory"
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "2026-01-01.md").write_text(STORE, encoding="utf-8")
    (memory / "2026-01-02.md").write_text(STORE_DAY2, encoding="utf-8")
    return memory


class KeywordTests(unittest.TestCase):
    def test_latin_tokens_and_stopwords(self):
        keywords = extract_keywords("How did we fix the config-merger no-op bug?")
        self.assertEqual(keywords, ["fix", "config-merger", "no-op", "bug"])

    def test_chinese_run_is_split_and_expanded_to_bigrams(self):
        keywords = extract_keywords("为什么上次的深合并修复没有生效")
        self.assertIn("深合并修复没有生效", keywords)
        self.assertIn("修复", keywords)
        self.assertIn("合并", keywords)
        self.assertNotIn("为什么", keywords)
        self.assertNotIn("上次", keywords)

    def test_short_and_empty_queries(self):
        self.assertEqual(extract_keywords(""), [])
        # Without any topical token the whole query is the keyword (reference behaviour).
        self.assertEqual(extract_keywords("的 了"), ["的 了"])
        self.assertEqual(extract_keywords("ok"), ["ok"])
        self.assertEqual(len(extract_keywords(" ".join(f"word{index}" for index in range(50)), 32)), 32)

    def test_strong_keywords(self):
        self.assertTrue(is_strong_keyword("config-merger.ts"))
        self.assertTrue(is_strong_keyword("hooks"))
        self.assertTrue(is_strong_keyword("深合并"))
        self.assertFalse(is_strong_keyword("fix"))
        self.assertFalse(is_strong_keyword("修复"))


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-discover-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cwd = self.tmp / "group" / "project"
        for name in ("root", "extra", "deep", "parent", "ignored"):
            self.write(self.cwd / self.folder_for(name) / f"{name}.md")

    @staticmethod
    def folder_for(name):
        return {
            "root": ".memsearch/memory",
            "extra": "memory",
            "deep": "nested/subproject/.memsearch/memory",
            "parent": "../.memsearch/memory",
            "ignored": "node_modules/dep/.memsearch/memory",
        }[name]

    def write(self, relative):
        path = self.cwd / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {path.stem}\n", encoding="utf-8")
        return path.resolve()

    def test_scopes(self):
        files, dirs = discover_memory_files(self.cwd)
        names = {path.stem for path in files}
        self.assertEqual(names, {"root", "extra", "deep", "parent"})
        self.assertIn((self.cwd / ".memsearch/memory").resolve(), dirs)

    def test_project_root_store_is_included_from_a_subdirectory(self):
        (self.cwd / ".git").mkdir()
        files, _dirs = discover_memory_files(self.cwd / "nested", self.cwd)
        self.assertIn((self.cwd / ".memsearch/memory/root.md").resolve(), files)
        # A directory is never listed twice.
        files_again, dirs_again = discover_memory_files(self.cwd, self.cwd)
        self.assertEqual(len(dirs_again), len(set(dirs_again)))
        self.assertEqual(len(files_again), len(set(files_again)))

    def test_memsearch_dir_override(self):
        shared = self.tmp / "shared"
        (shared / "memory").mkdir(parents=True)
        (shared / "memory" / "shared.md").write_text("# shared\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"MEMSEARCH_DIR": str(shared)}):
            files, _dirs = discover_memory_files(self.cwd)
        self.assertIn((shared / "memory/shared.md").resolve(), files)

    def test_empty_project(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertEqual(discover_memory_files(empty), ([], []))


class SectionTests(unittest.TestCase):
    def test_parse_sections(self):
        sections = parse_sections(["intro", "# Title", "text", "## Sub ##", "more"])
        self.assertEqual([section["heading"] for section in sections], ["", "Title", "Sub"])
        self.assertEqual([(section["start_line"], section["end_line"]) for section in sections],
                         [(1, 1), (2, 3), (4, 5)])


class TextSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-text-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.memory = make_store(self.tmp)
        self.files = sorted(self.memory.glob("*.md"))
        self.day1 = str((self.memory / "2026-01-01.md").resolve())
        self.day2 = str((self.memory / "2026-01-02.md").resolve())

    def search(self, keywords, top_k=5, tool="python"):
        if tool == "rg":
            if not RG:
                self.skipTest("ripgrep is not available")
            results, status = text_search(keywords, self.files, top_k, 20, rg_path=RG)
            self.assertEqual(status["tool"], "rg")
        else:
            results, status = text_search(keywords, self.files, top_k, 20, force_fallback=True)
            self.assertEqual(status["tool"], "python-fallback")
        self.assertEqual(status["status"], "ok")
        self.assertEqual(status["error"], None)
        self.assertEqual(status["warnings"], [])
        return results, status

    def both(self, keywords, top_k=5):
        return self.search(keywords, top_k, "python")[0], self.search(keywords, top_k, "rg")[0]

    def test_unique_identifier_finds_its_section(self):
        python_results, rg_results = self.both(["zqx-widget"])
        for results in (python_results, rg_results):
            self.assertEqual(len(results), 1)
            hit = results[0]
            self.assertEqual(hit["source"], self.day1)
            self.assertEqual(hit["heading"], "10:00")
            self.assertEqual(hit["start_line"], 5)
            self.assertIn("zqx-widget", hit["content"])
            self.assertEqual(hit["strong_keywords"], ["zqx-widget"])
            self.assertEqual(hit["common_keywords"], [])

    def test_common_keyword_is_flagged_and_rare_one_stays_strong(self):
        python_results, rg_results = self.both(["test", "exporter"])
        for results in (python_results, rg_results):
            top = results[0]
            self.assertEqual(top["source"], self.day2)
            self.assertIn("exporter", top["strong_keywords"])
            self.assertIn("test", top["common_keywords"])
            self.assertNotIn("test", top["strong_keywords"])
            for hit in results:
                self.assertNotIn("test", hit["strong_keywords"])

    def test_results_are_ranked_by_strong_keywords_and_trimmed(self):
        results, status = self.search(["widget", "zqx"], top_k=1, tool="python")
        self.assertEqual(len(results), 1)
        self.assertEqual(status["count"], 1)
        self.assertEqual(results[0]["heading"], "10:00")
        self.assertTrue(results[0]["snippet"].startswith("L7:"))

    def test_chinese_keywords(self):
        python_results, rg_results = self.both(["深合并", "修复"])
        for results in (python_results, rg_results):
            self.assertEqual(results[0]["source"], self.day2)
            self.assertEqual(results[0]["strong_keywords"], ["深合并"])

    def test_no_match_and_no_keywords(self):
        self.assertEqual(self.search(["nothing-here"])[0], [])
        results, status = text_search([], self.files, 5, 20, force_fallback=True)
        self.assertEqual((results, status["count"]), ([], 0))

    def test_rg_and_python_fallback_agree(self):
        if not RG:
            self.skipTest("ripgrep is not available")
        for keywords in (["test"], ["zqx-widget", "test"], ["深合并", "no-op"], ["config-merger"]):
            python_results, rg_results = self.both(keywords)
            self.assertEqual([hit["source"] for hit in python_results], [hit["source"] for hit in rg_results], keywords)
            self.assertEqual([hit["start_line"] for hit in python_results], [hit["start_line"] for hit in rg_results], keywords)

    def test_store_without_files(self):
        results, status = text_search(["x"], [], 5, 20, force_fallback=True)
        self.assertEqual(results, [])
        self.assertEqual(status["tool"], "none")


class MergeTests(unittest.TestCase):
    def item(self, **overrides):
        base = {"source": "/m/a.md", "heading": "10:00", "heading_level": 3, "start_line": 5,
                "end_line": 7, "content": "- Fixed the zqx-widget loader.", "chunk_hash": "abc",
                "vector_score": 0.9}
        base.update(overrides)
        return base

    def text_item(self, **overrides):
        base = {"source": "/m/a.md", "heading": "10:00", "heading_level": 3, "start_line": 5,
                "end_line": 7, "content": "### 10:00\n- Fixed the zqx-widget loader.",
                "snippet": "L6: - Fixed", "matches": [], "matched_keywords": ["zqx-widget"],
                "strong_keywords": ["zqx-widget"], "common_keywords": [], "text_score": 0.8}
        base.update(overrides)
        return base

    def test_same_section_from_both_channels_is_merged(self):
        merged = merge_results([self.item()], [self.text_item()])
        self.assertEqual(len(merged), 1)
        hit = merged[0]
        self.assertEqual(hit["retrieval"], ["vector", "text"])
        self.assertEqual(hit["vector_score"], 0.9)
        self.assertEqual(hit["text_score"], 0.8)
        self.assertEqual(hit["score"], 0.95)  # the better channel, plus the agreement bonus
        self.assertEqual(hit["chunk_hash"], "abc")
        self.assertEqual(hit["strong_keywords"], ["zqx-widget"])
        self.assertEqual(hit["snippet"], "L6: - Fixed")

    def test_distinct_results_keep_their_channel_and_sort_by_score(self):
        merged = merge_results(
            [self.item(vector_score=0.6), self.item(source="/m/b.md", heading="11:00", start_line=9, end_line=10, vector_score=0.99, content="other")],
            [self.text_item(source="/m/c.md", heading="09:00", start_line=1, end_line=2, text_score=0.7,
                            content="### 09:00\ntext only", matched_keywords=["hooks"], strong_keywords=["hooks"])],
        )
        self.assertEqual([hit["retrieval"] for hit in merged], [["vector"], ["text"], ["vector"]])
        self.assertEqual([hit["vector_score"] for hit in merged], [0.99, None, 0.6])
        self.assertEqual(merged[1]["strong_keywords"], ["hooks"])

    def test_fingerprint_is_stable_and_content_sensitive(self):
        first = result_fingerprint(self.item())
        self.assertEqual(first, result_fingerprint(self.item()))
        self.assertNotEqual(first, result_fingerprint(self.item(content="changed")))


class InjectionTests(unittest.TestCase):
    def result(self, **overrides):
        base = {"source": "/m/a.md", "heading": "10:00", "start_line": 5, "end_line": 8,
                "content": "body", "retrieval": ["vector"], "vector_score": 0.9,
                "text_score": None, "score": 0.9, "strong_keywords": []}
        base.update(overrides)
        return base

    def test_filter_keeps_relevant_results_only(self):
        results = [
            self.result(source="/m/low.md", vector_score=0.5),                                   # noise
            self.result(source="/m/both.md", retrieval=["vector", "text"], text_score=0.7,
                        strong_keywords=["zqx-widget"], score=0.95),
            self.result(source="/m/weak.md", retrieval=["text"], vector_score=None, text_score=0.8,
                        strong_keywords=[], score=0.8),                                          # common words only
            self.result(source="/m/strong.md", retrieval=["text"], vector_score=None, text_score=0.6,
                        strong_keywords=["config-merger"], score=0.6),
            self.result(source="/m/vec.md", vector_score=0.75),
        ]
        kept = filter_for_injection(results, 0.7)
        self.assertEqual([hit["source"] for hit in kept], ["/m/both.md", "/m/vec.md", "/m/strong.md"])

    def test_format_context(self):
        self.assertEqual(format_context([]), "")
        results = [
            self.result(retrieval=["vector", "text"], text_score=0.8, strong_keywords=["zqx-widget", "loader"]),
            self.result(source="/m/long.md", heading="", start_line=None, end_line=None,
                        retrieval=["text"], vector_score=None, content="x" * 5000),
        ]
        text = format_context(results, max_chars=4000, result_chars=1200)
        self.assertTrue(text.startswith(CONTEXT_HEADER))
        self.assertIn("[1] /m/a.md:5-8 (10:00)  [vector 0.90; rg zqx-widget, loader]", text)
        self.assertIn("[2] /m/long.md  [rg]", text)
        self.assertIn("truncated; read the file for the rest", text)
        self.assertLessEqual(len(text), 4000)

    def test_format_context_budget_drops_whole_results_and_always_keeps_one(self):
        results = [self.result(source=f"/m/{index}.md", content="y" * 900) for index in range(5)]
        # The header plus two 900-character results fit; the third would not.
        text = format_context(results, max_chars=2900)
        self.assertEqual(text.count("\n["), 2)
        self.assertIn("/m/0.md", text)
        self.assertIn("/m/1.md", text)
        self.assertNotIn("/m/2.md", text)
        self.assertLessEqual(len(text), 2900)
        tiny = format_context(results, max_chars=10)
        self.assertTrue(tiny.startswith(CONTEXT_HEADER))
        self.assertEqual(tiny.count("\n["), 1)


class RecallStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-state-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.store = self.tmp / ".memsearch"
        self.path = RecallState.path_for(self.store, "sess_abc/../x")
        self.assertEqual(self.path.parent, self.store / ".zcode-plugin" / "recall")
        self.assertNotIn("/", self.path.name)

    def test_remember_load_and_clear(self):
        item = {"source": "/m/a.md", "heading": "h", "content": "body"}
        state = RecallState.load(self.path)
        self.assertTrue(state.is_new(item))
        state.remember([item])
        self.assertFalse(state.is_new(item))
        self.assertFalse(RecallState.load(self.path).is_new(item))
        RecallState.clear(self.store, "sess_abc/../x")
        self.assertTrue(RecallState.load(self.path).is_new(item))

    def test_old_state_files_are_swept(self):
        old = self.path.parent / "sess_old.json"
        old.parent.mkdir(parents=True)
        old.write_text("{}", encoding="utf-8")
        os.utime(old, (1, 1))
        RecallState(self.path).remember([{"source": "/m/a.md", "heading": "", "content": "c"}])
        self.assertFalse(old.exists())

    def test_unreadable_state_is_treated_as_empty(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{broken", encoding="utf-8")
        state = RecallState.load(self.path)
        self.assertEqual(state.injected, {})


class RunRecallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-run-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.project = self.tmp / "project"
        (self.project / ".git").mkdir(parents=True)
        self.memory = make_store(self.project)
        self.day1 = str((self.memory / "2026-01-01.md").resolve())
        self.results_file = self.tmp / "vector.json"
        self.results_file.write_text("[]", encoding="utf-8")
        self.fake = str(install_fake_memsearch(self.tmp))
        self.env = {"MEMSEARCH_DIR": "", "MEMSEARCH_CMD": self.fake,
                    "FAKE_MEMSEARCH_RESULTS": str(self.results_file), "HOME": str(self.tmp)}

    def vector(self, score=0.91):
        self.results_file.write_text(json.dumps([
            {"source": self.day1, "heading": "10:00", "start_line": 5, "end_line": 7,
             "content": "- Fixed the zqx-widget loader so it retries on timeout.",
             "score": score, "chunk_hash": "abc123"},
        ]), encoding="utf-8")

    def test_both_channels_are_merged(self):
        self.vector()
        payload = run_recall("How was the zqx-widget fixed?", self.project / "sub",
                             RecallOptions(rg_path="", force_fallback=True), env=self.env)
        self.assertEqual(payload["channels"]["vector"]["status"], "ok")
        self.assertEqual(payload["channels"]["text"]["status"], "ok")
        self.assertEqual(payload["project_dir"], str(self.project.resolve()))
        # The collection follows the capture directory, so hooks and skill agree.
        self.assertEqual(payload["collection"], derive_collection(self.project.resolve()))
        self.assertEqual(len(payload["results"]), 1)
        hit = payload["results"][0]
        self.assertEqual(hit["retrieval"], ["vector", "text"])
        self.assertEqual(hit["chunk_hash"], "abc123")
        self.assertEqual(hit["strong_keywords"], ["zqx-widget", "fixed"])  # "how/was" are stopwords
        self.assertLess(payload["elapsed_ms"], 20000)

    def test_vector_failure_leaves_the_text_channel(self):
        payload = run_recall("zqx-widget retry", self.project,
                             RecallOptions(memsearch_cmd=str(self.tmp / "missing"), force_fallback=True),
                             env=self.env)
        self.assertEqual(payload["channels"]["vector"]["status"], "unavailable")
        self.assertEqual(payload["channels"]["text"]["status"], "ok")
        self.assertEqual([hit["retrieval"] for hit in payload["results"]], [["text"]])

    def test_channels_can_be_disabled(self):
        options = RecallOptions(no_vector=True, no_text=True)
        payload = run_recall("anything", self.project, options, env=self.env)
        self.assertEqual(payload["channels"]["vector"]["status"], "disabled")
        self.assertEqual(payload["channels"]["text"]["status"], "disabled")
        self.assertEqual(payload["results"], [])

    def test_budget_stops_a_slow_vector_channel(self):
        self.vector()
        slow = {**self.env, "FAKE_MEMSEARCH_SEARCH_DELAY": "5"}
        started = time.monotonic()
        payload = run_recall("zqx-widget", self.project, RecallOptions(budget=1.0, force_fallback=True), env=slow)
        self.assertLess(time.monotonic() - started, 4)
        self.assertEqual(payload["channels"]["vector"]["status"], "error")
        self.assertIn("timed out", payload["channels"]["vector"]["error"])
        self.assertEqual(payload["channels"]["text"]["status"], "ok")

    def test_empty_store_does_not_fail(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        payload = run_recall("anything at all", empty, RecallOptions(force_fallback=True), env=self.env)
        self.assertEqual(payload["results"], [])
        self.assertEqual(payload["channels"]["text"]["tool"], "none")


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = recall.main(argv)
        return status, buffer.getvalue()

    def test_text_and_json_formats(self):
        tmp = Path(tempfile.mkdtemp(prefix="msz-cli-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        make_store(tmp)
        argv = ["--query", "zqx-widget", "--cwd", str(tmp), "--no-vector", "--no-rg"]
        status, text = self.run_cli(argv + ["--format", "text"])
        self.assertEqual(status, 0)
        self.assertTrue(text.startswith("Query: zqx-widget"))
        self.assertIn("Text:   ok", text)
        self.assertIn("zqx-widget loader", text)
        status, payload = self.run_cli(argv)
        self.assertEqual(status, 0)
        data = json.loads(payload)
        self.assertEqual(data["channels"]["vector"]["status"], "disabled")
        self.assertEqual(data["channels"]["text"]["tool"], "python-fallback")
        self.assertEqual(data["results"][0]["strong_keywords"], ["zqx-widget"])


if __name__ == "__main__":
    unittest.main()
