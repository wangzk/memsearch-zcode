import io
import os
import shutil
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from memsearch_zcode import ripgrep
from memsearch_zcode.ripgrep import (
    DEFAULT_RIPGREP_VERSION,
    RipgrepError,
    _extract_binary,
    ensure_ripgrep,
    local_ripgrep_path,
    normalize_arch,
    resolve_ripgrep,
    ripgrep_release_info,
    ripgrep_target,
    verify_checksum,
)

FAKE_BINARY = b"#!/bin/sh\necho ripgrep 16.0.0\n"


class TargetTests(unittest.TestCase):
    def test_platform_mapping(self):
        self.assertEqual(ripgrep_target("linux", "x64")["triple"], "x86_64-unknown-linux-musl")
        self.assertEqual(ripgrep_target("linux", "arm64")["triple"], "aarch64-unknown-linux-musl")
        self.assertEqual(ripgrep_target("darwin", "arm64")["triple"], "aarch64-apple-darwin")
        self.assertEqual(ripgrep_target("win32", "x64")["ext"], "zip")
        self.assertEqual(ripgrep_target("win32", "ia32")["triple"], "i686-pc-windows-msvc")
        with self.assertRaises(RipgrepError):
            ripgrep_target("plan9", "mips")

    def test_arch_aliases(self):
        self.assertEqual(normalize_arch("x86_64"), "x64")
        self.assertEqual(normalize_arch("AMD64"), "x64")
        self.assertEqual(normalize_arch("aarch64"), "arm64")
        self.assertEqual(normalize_arch("armv7l"), "arm")
        self.assertEqual(normalize_arch("riscv64"), "riscv64")

    def test_release_info(self):
        info = ripgrep_release_info("v16.0.0", "linux", "x64")
        self.assertEqual(info["version"], "16.0.0")
        self.assertEqual(info["filename"], "ripgrep-16.0.0-x86_64-unknown-linux-musl.tar.gz")
        self.assertEqual(info["url"], f"{ripgrep.DEFAULT_RIPGREP_RELEASE_BASE}/16.0.0/{info['filename']}")
        self.assertEqual(info["checksum_url"], info["url"] + ".sha256")
        self.assertEqual(DEFAULT_RIPGREP_VERSION, "16.0.0")
        mirror = ripgrep_release_info("14.1.1", "win32", "x64", "https://mirror.example/rg")
        self.assertEqual(mirror["url"], "https://mirror.example/rg/14.1.1/ripgrep-14.1.1-x86_64-pc-windows-msvc.zip")


class ResolveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-resolve-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.empty = self.tmp / "empty-path"
        self.empty.mkdir()
        patcher = mock.patch.dict(os.environ, {"PATH": str(self.empty), "HOME": str(self.tmp)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.data = self.tmp / "data"

    def executable(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n", encoding="utf-8")
        path.chmod(0o755)
        return str(path)

    def test_nothing_available(self):
        self.assertIsNone(resolve_ripgrep({}, self.data, "linux"))
        # An explicitly empty PATH must not fall back to the process PATH.
        self.assertIsNone(resolve_ripgrep({"PATH": ""}, self.data, "linux"))
        self.assertEqual(local_ripgrep_path(self.data, "win32").name, "rg.exe")

    def test_order_explicit_bundled_local_path(self):
        explicit = self.executable(self.tmp / "custom-rg")
        bundled = self.executable(self.tmp / "zcode-rg")
        local = self.executable(local_ripgrep_path(self.data, "linux"))
        self.assertEqual(resolve_ripgrep({}, self.data, "linux"), local)
        self.assertEqual(resolve_ripgrep({"ZCODE_RG_BINARY": bundled}, self.data, "linux"), bundled)
        self.assertEqual(resolve_ripgrep({"ZCODE_RG_BINARY": bundled, "MEMSEARCH_RG": explicit}, self.data, "linux"),
                         explicit)
        # An explicit path that does not exist is skipped, not fatal.
        self.assertEqual(resolve_ripgrep({"MEMSEARCH_RG": str(self.tmp / "missing")}, self.data, "linux"), local)

    def test_path_is_last(self):
        self.assertIsNone(resolve_ripgrep({}, self.data, "linux"))
        self.executable(self.empty / "rg")
        self.assertEqual(resolve_ripgrep({}, self.data, "linux"), str(self.empty / "rg"))


class ChecksumTests(unittest.TestCase):
    def test_verify(self):
        import hashlib
        digest = hashlib.sha256(b"archive").hexdigest()
        verify_checksum(b"archive", f"{digest}  ripgrep-x.tar.gz\n", "ripgrep-x.tar.gz")
        verify_checksum(b"archive", f"{digest} *ripgrep-x.tar.gz\n", "ripgrep-x.tar.gz")
        verify_checksum(b"archive", f"{digest}\n", "ripgrep-x.tar.gz")  # single-asset file
        with self.assertRaises(RipgrepError):
            verify_checksum(b"other", f"{digest}  ripgrep-x.tar.gz\n", "ripgrep-x.tar.gz")
        with self.assertRaises(RipgrepError):
            verify_checksum(b"archive", "not a checksum", "ripgrep-x.tar.gz")

    def test_picks_the_line_of_the_named_asset(self):
        import hashlib
        wanted = hashlib.sha256(b"wanted").hexdigest()
        other = hashlib.sha256(b"other").hexdigest()
        text = f"{other}  ripgrep-a.tar.gz\n{wanted}  ripgrep-b.tar.gz\n"
        verify_checksum(b"wanted", text, "ripgrep-b.tar.gz")
        with self.assertRaises(RipgrepError):
            verify_checksum(b"other", text, "ripgrep-b.tar.gz")
        # A file that names other assets has no word on this one.
        with self.assertRaises(RipgrepError):
            verify_checksum(b"wanted", text, "ripgrep-c.tar.gz")

    def test_real_release_checksum_layout(self):
        # Shape of the official BurntSushi/ripgrep `.sha256` asset.
        import hashlib
        digest = hashlib.sha256(b"archive").hexdigest()
        line = f"{digest}  ripgrep-16.0.0-x86_64-unknown-linux-musl.tar.gz\n"
        verify_checksum(b"archive", line, "ripgrep-16.0.0-x86_64-unknown-linux-musl.tar.gz")
        with self.assertRaises(RipgrepError):
            verify_checksum(b"archive", line, "ripgrep-16.0.0-aarch64-apple-darwin.tar.gz")


class ExtractTests(unittest.TestCase):
    def tar_gz(self, members):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
        return buffer.getvalue()

    def test_reads_only_the_binary(self):
        archive = self.tar_gz({"ripgrep-16.0.0/README.md": b"docs", "ripgrep-16.0.0/x86_64/rg": FAKE_BINARY})
        self.assertEqual(_extract_binary(archive, "tar.gz", "linux"), FAKE_BINARY)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("ripgrep/rg.exe", b"MZ fake")
            bundle.writestr("ripgrep/README.md", b"docs")
        self.assertEqual(_extract_binary(buffer.getvalue(), "zip", "win32"), b"MZ fake")

    def test_missing_binary_and_unsupported_archive(self):
        archive = self.tar_gz({"ripgrep/README.md": b"docs"})
        with self.assertRaises(RipgrepError):
            _extract_binary(archive, "tar.gz", "linux")
        with self.assertRaises(RipgrepError):
            _extract_binary(b"", "tar.xz", "linux")


class EnsureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="msz-ensure-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data = self.tmp / "data"
        self.env = {"PATH": str(self.tmp), "HOME": str(self.tmp)}
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
            info = tarfile.TarInfo("ripgrep-16.0.0/x86_64-unknown-linux-musl/rg")
            info.size = len(FAKE_BINARY)
            info.mode = 0o755
            bundle.addfile(info, io.BytesIO(FAKE_BINARY))
        self.archive = buffer.getvalue()
        import hashlib
        self.checksum_text = f"{hashlib.sha256(self.archive).hexdigest()}  ripgrep-16.0.0-x86_64-unknown-linux-musl.tar.gz\n"

    def fake_fetch(self, requests, corrupt=False):
        def fetch(url, timeout, headers=None):
            requests.append(url)
            if url.endswith(".sha256"):
                return (self.checksum_text if not corrupt else "0" * 64 + "\n").encode("utf-8")
            return self.archive
        return fetch

    def test_existing_binary_is_not_downloaded_again(self):
        existing = self.data / "bin" / "rg"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(FAKE_BINARY)
        existing.chmod(0o755)
        self.assertEqual(ensure_ripgrep(self.env, self.data, "linux", "x64"),
                         {"path": str(existing), "downloaded": False})

    def test_downloads_verifies_and_installs(self):
        requests = []
        with mock.patch.object(ripgrep, "_resolve_github_api_assets",
                               return_value=("https://api/asset", "https://api/asset.sha256", {})), \
                mock.patch.object(ripgrep, "_fetch", self.fake_fetch(requests)):
            result = ensure_ripgrep(self.env, self.data, "linux", "x64")
        self.assertEqual(result, {"path": str(local_ripgrep_path(self.data, "linux")),
                                  "downloaded": True, "version": "16.0.0"})
        self.assertEqual(requests, ["https://api/asset", "https://api/asset.sha256"])
        installed = Path(result["path"])
        self.assertEqual(installed.read_bytes(), FAKE_BINARY)
        self.assertTrue(os.access(installed, os.X_OK))
        self.assertFalse(list(installed.parent.glob("*.tmp-*")))  # no leftover temporary file

    def test_public_urls_when_the_api_is_unreachable(self):
        requests = []
        with mock.patch.object(ripgrep, "_resolve_github_api_assets", side_effect=OSError("blocked")), \
                mock.patch.object(ripgrep, "_fetch", self.fake_fetch(requests)):
            ensure_ripgrep(self.env, self.data, "linux", "x64")
        self.assertTrue(requests[0].startswith(ripgrep.DEFAULT_RIPGREP_RELEASE_BASE))
        self.assertEqual(requests[1], requests[0] + ".sha256")

    def test_checksum_mismatch_installs_nothing(self):
        with mock.patch.object(ripgrep, "_resolve_github_api_assets",
                               return_value=("https://api/asset", "https://api/asset.sha256", {})), \
                mock.patch.object(ripgrep, "_fetch", self.fake_fetch([], corrupt=True)):
            with self.assertRaises(RipgrepError):
                ensure_ripgrep(self.env, self.data, "linux", "x64")
        self.assertFalse(local_ripgrep_path(self.data, "linux").exists())

    def test_download_failure_propagates_as_ripgrep_error_or_oserror(self):
        with mock.patch.object(ripgrep, "_resolve_github_api_assets", side_effect=OSError("blocked")), \
                mock.patch.object(ripgrep, "_fetch", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                ensure_ripgrep(self.env, self.data, "linux", "x64")


if __name__ == "__main__":
    unittest.main()
