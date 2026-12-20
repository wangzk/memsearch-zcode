import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from memsearch_zcode.config import DEFAULTS, ENV_PREFIX, coerce, load_config


class CoerceTests(unittest.TestCase):
    def test_bool_words(self):
        self.assertEqual(coerce("a", True, "0"), (True, False))
        self.assertEqual(coerce("a", True, "off"), (True, False))
        self.assertEqual(coerce("a", True, "yes"), (True, True))
        self.assertEqual(coerce("a", True, True), (True, True))
        self.assertEqual(coerce("a", True, "maybe"), (False, True))
        # A number is not a boolean.
        self.assertEqual(coerce("a", True, 1), (False, True))

    def test_numbers_and_strings(self):
        self.assertEqual(coerce("n", 3, "7"), (True, 7))
        self.assertEqual(coerce("n", 3, 2.0), (True, 2))
        self.assertEqual(coerce("n", 3, 2.5), (False, 3))
        self.assertEqual(coerce("n", 3, "x"), (False, 3))
        self.assertEqual(coerce("n", 3, True), (False, 3))
        self.assertEqual(coerce("f", 0.7, "0.9"), (True, 0.9))
        self.assertEqual(coerce("f", 0.7, 1), (True, 1.0))
        self.assertEqual(coerce("s", "a", "b"), (True, "b"))
        self.assertEqual(coerce("s", "a", 3), (False, "a"))


class LoadConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-config-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.user = self.tmp / "user.json"
        self.project = self.tmp / "project"
        (self.project / ".memsearch").mkdir(parents=True)
        self.base_env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIX)}
        self.base_env[ENV_PREFIX + "CONFIG"] = str(self.user)

    def load(self, user=None, project_file=None, **env_extra):
        if user is not None:
            self.user.write_text(json.dumps(user), encoding="utf-8")
        if project_file is not None:
            (self.project / ".memsearch" / "zcode-plugin.json").write_text(
                json.dumps(project_file), encoding="utf-8")
        env = {**self.base_env, **env_extra}
        return load_config(self.project, env)

    def test_defaults_when_nothing_is_configured(self):
        config = self.load()
        self.assertEqual(config.as_dict(), DEFAULTS)
        self.assertEqual(config.warnings, [])
        self.assertEqual(config.sources, [])

    def test_precedence_defaults_user_project_env(self):
        config = self.load(
            user={"recall_top_k": 7, "auto_recall": False, "recall_max_chars": 1000},
            project_file={"recall_top_k": 9, "inject_hint": "no"},
            **{ENV_PREFIX + "RECALL_TOP_K": "2"},
        )
        self.assertEqual(config.recall_top_k, 2)        # environment wins
        self.assertIs(config.auto_recall, False)         # user file
        self.assertIs(config.inject_hint, False)         # project file
        self.assertEqual(config.recall_max_chars, 1000)
        self.assertEqual(config.sources, [self.user, self.project / ".memsearch" / "zcode-plugin.json"])

    def test_invalid_values_keep_defaults_and_warn(self):
        config = self.load(
            user={"recall_top_k": "many", "no_such_setting": 1},
            **{ENV_PREFIX + "RECALL_MIN_VECTOR_SCORE": "high"},
        )
        self.assertEqual(config.recall_top_k, DEFAULTS["recall_top_k"])
        self.assertEqual(config.recall_min_vector_score, DEFAULTS["recall_min_vector_score"])
        self.assertEqual(len(config.warnings), 3)

    def test_unreadable_file_is_reported(self):
        self.user.write_text("{not json", encoding="utf-8")
        config = self.load()
        self.assertEqual(config.as_dict(), DEFAULTS)
        self.assertTrue(any("unreadable" in warning for warning in config.warnings))

    def test_each_load_gets_its_own_values(self):
        first = self.load()
        first.recall_top_k = 99
        self.assertEqual(self.load().recall_top_k, DEFAULTS["recall_top_k"])

    def test_unknown_attribute_raises(self):
        config = self.load()
        with self.assertRaises(AttributeError):
            config.not_a_setting
        with self.assertRaises(AttributeError):
            config._missing  # no recursion for private names


if __name__ == "__main__":
    unittest.main()
