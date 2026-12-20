"""End-to-end tests: the real entry points as ZCode would run them.

Each test starts ``python -m memsearch_zcode <hook>`` as a child process, pipes
a hook payload on stdin and reads the JSON answer from stdout, against a fake
memsearch CLI and a temporary memory store.
"""

import json
import shutil
import subprocess
import tempfile
import time
import unittest
import uuid
from pathlib import Path

from helpers import (
    FAKE_MEMSEARCH,
    PLUGIN_ROOT,
    PYTHON,
    build_session_db,
    fake_calls,
    hook_output,
    isolated_env,
    make_executable,
    run_hook,
    wait_for,
)

from memsearch_zcode.paths import derive_collection

MEMORY = """\
# Notes

### 10:00
<!-- session:old turn:t-old db:/old/db.sqlite -->
- Fixed the zqx-widget loader so it retries on timeout.
"""
BASH = shutil.which("bash")


class HookCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-hooks-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.project = self.tmp / "project"
        (self.project / ".git").mkdir(parents=True)
        self.store = self.tmp / "store"
        (self.store / "memory").mkdir(parents=True)
        self.fixture = self.store / "memory" / "2026-01-01.md"
        self.fixture.write_text(MEMORY, encoding="utf-8")
        self.env = isolated_env(self.tmp)
        self.results = self.tmp / "vector.json"
        self.env["FAKE_MEMSEARCH_RESULTS"] = str(self.results)
        self.set_vector([])
        self.session = "sess_" + str(uuid.uuid4())

    def set_vector(self, items):
        self.results.write_text(json.dumps(items), encoding="utf-8")

    def invoke(self, command, payload, env=None, raw_stdin=None):
        result = run_hook(command, payload, env or self.env, raw_stdin=raw_stdin)
        self.assertEqual(result.returncode, 0, result.stderr)
        return hook_output(result)

    def prompt(self, text, session=None, env=None):
        result = run_hook("prompt-submit", {
            "hook_event_name": "UserPromptSubmit",
            "session_id": session or self.session,
            "cwd": str(self.project),
            "prompt": text,
        }, env or self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return hook_output(result)

    def context(self, output):
        return output["hookSpecificOutput"]["additionalContext"]

    def state_files(self):
        recall = self.store / ".zcode-plugin" / "recall"
        return sorted(recall.glob("*.json")) if recall.is_dir() else []

    def captured_files(self):
        return [path for path in (self.store / "memory").glob("*.md") if path != self.fixture]

    def session_db(self):
        session_uuid = self.session[len("sess_"):]
        return build_session_db(
            self.tmp / "db.sqlite", session_uuid, str(self.project),
            [[{"role": "user", "text": "How was the build fixed?", "turn": "turn-1"},
              {"role": "assistant", "text": "Reordered the tasks.", "turn": "turn-1"}]],
        )


class PromptSubmitTests(HookCase):
    def test_text_channel_memory_is_injected(self):
        output = self.prompt("How was the zqx-widget loader fixed?")
        self.assertEqual(output["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
        context = self.context(output)
        self.assertIn("[memsearch-zcode]", context)
        self.assertIn("- Fixed the zqx-widget loader so it retries on timeout.", context)
        self.assertIn(f"{self.fixture}:3", context)
        self.assertIn("rg zqx-widget, loader", context)
        self.assertEqual(len(self.state_files()), 1)

    def test_from_a_subdirectory_of_the_project(self):
        nested = self.project / "packages" / "core"
        nested.mkdir(parents=True)
        output = self.invoke("prompt-submit", {
            "session_id": self.session, "cwd": str(nested), "prompt": "zqx-widget retry",
        })
        self.assertIn("zqx-widget loader", self.context(output))

    def test_same_memory_is_not_injected_twice_in_one_session(self):
        self.assertIn("zqx-widget", self.context(self.prompt("How was the zqx-widget fixed?")))
        self.assertEqual(self.prompt("And the zqx-widget retry again?"), {})
        other = self.prompt("Tell me about the zqx-widget", session="sess_" + str(uuid.uuid4()))
        self.assertIn("zqx-widget", self.context(other))
        self.assertEqual(len(self.state_files()), 2)

    def test_prompts_that_should_not_trigger_a_recall(self):
        for prompt in ("ok", "   ", "继续", "/compact", "/memory-recall zqx-widget"):
            self.assertEqual(self.prompt(prompt), {}, prompt)
        self.assertEqual(self.state_files(), [])

    def test_irrelevant_prompt_injects_nothing(self):
        self.assertEqual(self.prompt("What is the capital of France"), {})

    def test_vector_channel_threshold(self):
        item = {"source": str(self.fixture), "heading": "10:00", "start_line": 3, "end_line": 5,
                "content": "- Fixed the zqx-widget loader so it retries on timeout."}
        self.set_vector([{**item, "score": 0.93, "chunk_hash": "abc"}])
        context = self.context(self.prompt("What is the capital of France"))
        self.assertIn("[vector 0.93]", context)
        self.assertNotIn("rg ", context)
        self.set_vector([{**item, "score": 0.5, "chunk_hash": "abc"}])
        self.assertEqual(self.prompt("What is the capital of France"), {})

    def test_settings_from_the_environment_and_config_files(self):
        self.assertEqual(self.prompt("How was the zqx-widget fixed?", env={
            **self.env, "MEMSEARCH_ZCODE_AUTO_RECALL": "0",
        }), {})
        (self.project / ".memsearch").mkdir(exist_ok=True)
        (self.project / ".memsearch" / "zcode-plugin.json").write_text('{"auto_recall": false}', encoding="utf-8")
        self.assertEqual(self.prompt("How was the zqx-widget fixed?"), {})
        # The environment still wins over the project file.
        self.assertIn("zqx-widget", self.context(self.prompt("How was the zqx-widget fixed?", env={
            **self.env, "MEMSEARCH_ZCODE_AUTO_RECALL": "1",
        })))

    def test_dedup_can_be_turned_off(self):
        env = {**self.env, "MEMSEARCH_ZCODE_RECALL_DEDUP_SESSION": "0"}
        self.assertIn("zqx-widget", self.context(self.prompt("How was the zqx-widget fixed?", env=env)))
        self.assertIn("zqx-widget", self.context(self.prompt("How was the zqx-widget fixed?", env=env)))
        self.assertEqual(self.state_files(), [])

    def test_nested_call_guard_and_broken_input(self):
        env = {**self.env, "MEMSEARCH_DISABLE": "1"}
        self.assertEqual(self.prompt("How was the zqx-widget fixed?", env=env), {})
        self.assertEqual(self.state_files(), [])
        self.assertEqual(self.invoke("prompt-submit", None, raw_stdin="this is not json"), {})
        self.assertEqual(self.invoke("prompt-submit", None, raw_stdin=""), {})

    def test_recall_log_reports_counts_but_not_the_prompt(self):
        self.prompt("How was the zqx-widget loader fixed?")
        log = Path(self.env["MEMSEARCH_ZCODE_LOG"]).read_text(encoding="utf-8")
        self.assertIn("recall: 1 memories injected of 1 relevant candidates", log)
        self.assertIn("vector ok", log)
        self.assertIn("text ok", log)
        self.assertNotIn("zqx-widget", log)  # conversation content never reaches the log


class StopTests(HookCase):
    def test_returns_at_once_and_captures_the_turn_in_the_background(self):
        db = self.session_db()
        env = {**self.env, "MEMSEARCH_ZCODE_SESSION_DB": str(db)}
        started = time.monotonic()
        output = self.invoke("stop", {
            "hook_event_name": "Stop", "session_id": self.session, "cwd": str(self.project),
            "responsePreview": "Reordered the tasks.", "stopHookActive": False, "toolCallCount": 1,
        }, env)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(output, {})
        self.assertTrue(wait_for(lambda: self.captured_files()))
        text = self.captured_files()[0].read_text(encoding="utf-8")
        session_uuid = self.session[len("sess_"):]
        self.assertIn(f"<!-- session:{session_uuid} turn:turn-1 db:{db} -->", text)
        self.assertIn("- User asked: [User]: How was the build fixed?", text)
        # The vector index is refreshed right after the write.
        self.assertTrue(wait_for(lambda: any(call[0] == "index" for call in fake_calls(self.tmp))))

    def test_session_id_from_the_environment_aliases(self):
        db = self.session_db()
        env = {**self.env, "MEMSEARCH_ZCODE_SESSION_DB": str(db), "CLAUDE_SESSION_ID": self.session}
        output = self.invoke("stop", {"cwd": str(self.project)}, env)  # no session_id in the payload
        self.assertEqual(output, {})
        self.assertTrue(wait_for(lambda: self.captured_files()))

    def test_without_a_session_database_nothing_is_captured(self):
        env = {**self.env, "MEMSEARCH_ZCODE_SESSION_DB": str(self.tmp / "missing.sqlite")}
        self.assertEqual(self.invoke("stop", {"session_id": self.session, "cwd": str(self.project)}, env), {})
        time.sleep(1.5)
        self.assertEqual(self.captured_files(), [])
        self.assertIn("session database not found", Path(self.env["MEMSEARCH_ZCODE_LOG"]).read_text(encoding="utf-8"))

    def test_capture_can_be_disabled(self):
        env = {**self.env, "MEMSEARCH_ZCODE_SESSION_DB": str(self.session_db()),
               "MEMSEARCH_ZCODE_CAPTURE": "0"}
        self.assertEqual(self.invoke("stop", {"session_id": self.session, "cwd": str(self.project)}, env), {})
        time.sleep(1.5)
        self.assertEqual(self.captured_files(), [])

    def test_without_a_session_id_nothing_is_started(self):
        env = {**self.env, "MEMSEARCH_ZCODE_SESSION_DB": str(self.session_db())}
        self.assertEqual(self.invoke("stop", {"cwd": str(self.project)}, env), {})
        time.sleep(1.5)
        self.assertEqual(self.captured_files(), [])


class SessionStartTests(HookCase):
    def start(self, source, env=None):
        return self.invoke("session-start", {
            "hook_event_name": "SessionStart", "session_id": self.session,
            "cwd": str(self.project), "source": source,
        }, env)

    def test_hint_and_background_index(self):
        output = self.start("startup")
        self.assertEqual(output["hookSpecificOutput"]["hookEventName"], "SessionStart")
        context = self.context(output)
        self.assertIn("[memsearch-zcode]", context)
        self.assertIn(f"Raw memories: {self.store / 'memory'}", context)
        self.assertIn("collection: " + derive_collection(self.store), context)
        self.assertTrue(wait_for(lambda: any(call[0] == "index" for call in fake_calls(self.tmp))))

    def test_compaction_resets_the_recall_state(self):
        self.prompt("How was the zqx-widget fixed?")
        self.assertEqual(len(self.state_files()), 1)
        output = self.start("compact")
        self.assertIn("[memsearch-zcode]", self.context(output))
        self.assertEqual(self.state_files(), [])
        # Compaction does not trigger an index run.
        time.sleep(1)
        self.assertEqual([call for call in fake_calls(self.tmp) if call[0] == "index"], [])
        # The memory can be injected again in the same session.
        self.assertIn("zqx-widget", self.context(self.prompt("How was the zqx-widget fixed?")))

    def test_hint_and_index_can_be_disabled(self):
        env = {**self.env, "MEMSEARCH_ZCODE_INJECT_HINT": "0", "MEMSEARCH_ZCODE_INDEX_ON_START": "0"}
        self.assertEqual(self.start("resume", env), {})
        time.sleep(1)
        self.assertEqual(fake_calls(self.tmp), [])


class ShellWrapperTests(HookCase):
    def tool_path(self):
        """A PATH that has the shell utilities but no interpreter."""
        folder = self.tmp / "tools"
        folder.mkdir()
        for name in ("dirname", "head", "sed"):
            source = shutil.which(name)
            if source:
                (folder / name).symlink_to(source)
        return str(folder)

    def wrapper(self, name, payload, env):
        script = PLUGIN_ROOT / "hooks" / f"{name}.sh"
        data = json.dumps(payload) if isinstance(payload, dict) else (payload or "")
        return subprocess.run([BASH, str(script)], input=data, capture_output=True, text=True,
                              env=env, timeout=60, cwd="/")

    @unittest.skipUnless(BASH, "bash is required")
    def test_wrapper_matches_the_python_entry(self):
        env = {**self.env, "ZCODE_PLUGIN_ROOT": str(PLUGIN_ROOT)}
        result = self.wrapper("user-prompt-submit", {
            "session_id": self.session, "cwd": str(self.project), "prompt": "How was the zqx-widget fixed?",
        }, env)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = hook_output(result)
        self.assertEqual(output["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
        self.assertIn("zqx-widget", output["hookSpecificOutput"]["additionalContext"])

    @unittest.skipUnless(BASH, "bash is required")
    def test_without_any_interpreter_the_hook_still_answers(self):
        env = {key: value for key, value in self.env.items() if key != "PATH"}
        env.update({"PATH": self.tool_path(), "ZCODE_PLUGIN_ROOT": str(PLUGIN_ROOT)})
        for name in ("session-start", "user-prompt-submit", "stop"):
            result = self.wrapper(name, {"session_id": self.session, "cwd": str(self.project),
                                         "prompt": "How was the zqx-widget fixed?", "source": "startup"}, env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "{}", name)

    @unittest.skipUnless(BASH, "bash is required")
    def test_falls_back_to_the_interpreter_of_the_memsearch_launcher(self):
        launcher = make_executable(
            Path(self.env["HOME"]) / ".local" / "bin" / "memsearch",
            FAKE_MEMSEARCH.format(python=PYTHON), python_shebang=True,
        )
        env = {key: value for key, value in self.env.items() if key not in ("PATH", "MEMSEARCH_CMD")}
        env.update({"PATH": self.tool_path(), "MEMSEARCH_CMD": str(launcher),
                    "ZCODE_PLUGIN_ROOT": str(PLUGIN_ROOT)})
        result = self.wrapper("user-prompt-submit", {
            "session_id": self.session, "cwd": str(self.project), "prompt": "How was the zqx-widget fixed?",
        }, env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("zqx-widget", hook_output(result)["hookSpecificOutput"]["additionalContext"])

    @unittest.skipUnless(BASH, "bash is required")
    def test_explicit_interpreter_override(self):
        env = {**self.env, "ZCODE_PLUGIN_ROOT": str(PLUGIN_ROOT),
               "MEMSEARCH_ZCODE_PYTHON": PYTHON, "PATH": self.tool_path()}
        result = self.wrapper("stop", {"session_id": self.session, "cwd": str(self.project)}, env)
        self.assertEqual(hook_output(result), {})


class SkillScriptTests(HookCase):
    def test_recall_script_runs_from_any_directory(self):
        script = PLUGIN_ROOT / "skills" / "memory-recall" / "scripts" / "recall.py"
        result = subprocess.run(
            [PYTHON, "-B", str(script), "--query", "zqx-widget", "--cwd", str(self.project),
             "--no-vector", "--no-rg", "--format", "json"],
            capture_output=True, text=True, timeout=60, cwd="/",
            env={**self.env, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["channels"]["text"]["status"], "ok")
        self.assertEqual(payload["results"][0]["strong_keywords"], ["zqx-widget"])

    def test_parse_session_script(self):
        db = self.session_db()
        script = PLUGIN_ROOT / "skills" / "memory-recall" / "scripts" / "parse_session.py"
        session_uuid = self.session[len("sess_"):]
        result = subprocess.run(
            [PYTHON, "-B", str(script), "--db", str(db), "--session", "sess_" + session_uuid,
             "--turn", "turn-1", "--context", "0"],
            capture_output=True, text=True, timeout=60, cwd="/",
            env={**self.env, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("=== Turn turn-1  [target] ===", result.stdout)
        self.assertIn("[User]: How was the build fixed?", result.stdout)

    def test_doctor_reports_the_fake_environment(self):
        result = run_hook("doctor", None, self.env)
        self.assertEqual(result.returncode, 0, result.stdout)
        report = result.stdout
        for expected in ("memsearch CLI", "ripgrep", "memory store", "session database"):
            self.assertIn(expected, report)
        self.assertIn("msz-hooks-", report)


if __name__ == "__main__":
    unittest.main()
