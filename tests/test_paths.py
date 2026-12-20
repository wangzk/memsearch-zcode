import shutil
import tempfile
import unittest
from pathlib import Path

from memsearch_zcode.paths import (
    collection_for,
    derive_collection,
    memsearch_dir_for,
    memory_dir_for,
    plugin_root,
    resolve_project_dir,
    state_dir_for,
)


class ProjectDirTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-paths-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_git_root_of_a_nested_directory(self):
        (self.tmp / ".git").mkdir()
        nested = self.tmp / "packages" / "core" / "src"
        nested.mkdir(parents=True)
        self.assertEqual(resolve_project_dir(nested), self.tmp.resolve())

    def test_git_file_marks_a_worktree_root(self):
        worktree = self.tmp / "worktree"
        (worktree / "sub").mkdir(parents=True)
        (worktree / ".git").write_text("gitdir: /elsewhere/main/.git/worktrees/x\n", encoding="utf-8")
        self.assertEqual(resolve_project_dir(worktree / "sub"), worktree.resolve())

    def test_outside_a_repository_the_directory_itself(self):
        plain = self.tmp / "plain" / "deeper"
        plain.mkdir(parents=True)
        self.assertEqual(resolve_project_dir(plain), plain.resolve())
        # The temporary root is not inside a git repository either.
        self.assertEqual(resolve_project_dir(self.tmp), self.tmp.resolve())

    def test_missing_directory_does_not_raise(self):
        self.assertEqual(resolve_project_dir(self.tmp / "nope"), (self.tmp / "nope").resolve())


class CollectionTests(unittest.TestCase):
    def test_format_matches_derive_collection_script(self):
        # The same mapping as upstream scripts/derive-collection.sh, so stores
        # written by another memsearch plugin keep their collection. The
        # expected value was produced by that script for the same path.
        self.assertEqual(derive_collection(Path("/home/alice/projects/widget")), "ms_widget_6a13b5c1")
        name = derive_collection(Path("/tmp/My Project.dir"))
        self.assertTrue(name.startswith("ms_my_project_dir_"))
        self.assertEqual(len(name.rsplit("_", 1)[1]), 8)

    def test_derivation_follows_the_capture_directory(self):
        project = Path("/tmp/proj")
        self.assertEqual(collection_for(project, Path("/x"), {"MEMSEARCH_DIR": ""}), derive_collection(project))
        store = Path("/tmp/shared-store")
        self.assertEqual(
            collection_for(project, store, {"MEMSEARCH_DIR": str(store)}), derive_collection(store))
        self.assertEqual(
            collection_for(project, store, {"MEMSEARCH_COLLECTION": "ms_explicit"}), "ms_explicit")


class LayoutTests(unittest.TestCase):
    def test_directories(self):
        project = Path("/tmp/proj")
        self.assertEqual(memsearch_dir_for(project), project / ".memsearch")
        shared = Path("/tmp/shared")
        self.assertEqual(memsearch_dir_for(project, {"MEMSEARCH_DIR": str(shared)}), shared)
        self.assertEqual(memory_dir_for(project / ".memsearch"), project / ".memsearch" / "memory")
        self.assertEqual(
            state_dir_for(project / ".memsearch"), project / ".memsearch" / ".zcode-plugin")

    def test_plugin_root_contains_the_package(self):
        root = plugin_root()
        self.assertTrue((root / "memsearch_zcode" / "__main__.py").is_file())
        self.assertTrue((root / ".zcode-plugin" / "plugin.json").is_file())


if __name__ == "__main__":
    unittest.main()
