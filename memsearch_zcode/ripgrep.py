"""ripgrep discovery and provisioning.

The text recall channel works best with ripgrep. It is resolved in this order:

1. ``MEMSEARCH_RG``: an explicit executable path;
2. ``ZCODE_RG_BINARY``: the ripgrep bundled with ZCode, which ZCode passes to
   hook subprocesses, so most installations need nothing else;
3. ``<plugin data>/bin/rg``: a copy previously downloaded by this module;
4. ``rg`` on ``PATH`` (plus ``~/.local/bin`` and ``~/.cargo/bin``, which minimal
   hook environments often lack).

When none exists, :func:`ensure_ripgrep` downloads the official
BurntSushi/ripgrep release for the current platform, verifies the published
SHA-256 checksum and installs the binary under the plugin data directory. A
failure never breaks recall: the caller falls back to the pure-Python keyword
search. Ported from the ``ripgrep.js`` loader of wangzk/memsearch-with-rg.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform as platform_module
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, Optional
from urllib import request as urllib_request

from .paths import plugin_data_dir, which

DEFAULT_RIPGREP_VERSION = "16.0.0"
DEFAULT_RIPGREP_RELEASE_BASE = "https://github.com/BurntSushi/ripgrep/releases/download"
DEFAULT_GITHUB_API_BASE = "https://api.github.com"

RIPGREP_TARGETS = {
    "linux-x64": {"triple": "x86_64-unknown-linux-musl", "ext": "tar.gz"},
    "linux-arm64": {"triple": "aarch64-unknown-linux-musl", "ext": "tar.gz"},
    "linux-arm": {"triple": "armv7-unknown-linux-musleabihf", "ext": "tar.gz"},
    "linux-ia32": {"triple": "i686-unknown-linux-gnu", "ext": "tar.gz"},
    "darwin-x64": {"triple": "x86_64-apple-darwin", "ext": "tar.gz"},
    "darwin-arm64": {"triple": "aarch64-apple-darwin", "ext": "tar.gz"},
    "win32-x64": {"triple": "x86_64-pc-windows-msvc", "ext": "zip"},
    "win32-arm64": {"triple": "aarch64-pc-windows-msvc", "ext": "zip"},
    "win32-ia32": {"triple": "i686-pc-windows-msvc", "ext": "zip"},
}

_ARCH_ALIASES = {
    "x86_64": "x64", "amd64": "x64",
    "aarch64": "arm64", "arm64": "arm64",
    "armv7l": "arm", "armv6l": "arm",
    "i686": "ia32", "i386": "ia32", "x86": "ia32",
}


class RipgrepError(Exception):
    """Raised when ripgrep cannot be provisioned."""


def normalize_arch(machine: str) -> str:
    return _ARCH_ALIASES.get(str(machine).lower(), str(machine).lower())


def current_arch() -> str:
    return normalize_arch(platform_module.machine() or sys.platform)


def ripgrep_target(platform: Optional[str] = None, arch: Optional[str] = None) -> Dict[str, str]:
    platform = platform or sys.platform
    arch = arch or current_arch()
    target = RIPGREP_TARGETS.get(f"{platform}-{arch}")
    if not target:
        raise RipgrepError(f"no ripgrep release target for platform={platform} arch={arch}")
    return dict(target)


def ripgrep_release_info(version: Optional[str] = None, platform: Optional[str] = None,
                         arch: Optional[str] = None,
                         release_base: Optional[str] = None) -> Dict[str, str]:
    clean_version = re.sub(r"^v", "", str(version or DEFAULT_RIPGREP_VERSION))
    target = ripgrep_target(platform, arch)
    filename = f"ripgrep-{clean_version}-{target['triple']}.{target['ext']}"
    base = str(release_base or DEFAULT_RIPGREP_RELEASE_BASE).rstrip("/")
    url = f"{base}/{clean_version}/{filename}"
    return {
        "version": clean_version,
        "triple": target["triple"],
        "ext": target["ext"],
        "filename": filename,
        "url": url,
        "checksum_url": f"{url}.sha256",
    }


def local_ripgrep_path(data_dir: Optional[Path] = None,
                       platform: Optional[str] = None) -> Path:
    platform = platform or sys.platform
    name = "rg.exe" if platform == "win32" else "rg"
    return Path(data_dir if data_dir is not None else plugin_data_dir()) / "bin" / name


def _is_executable_file(candidate: Path, platform: Optional[str] = None) -> bool:
    platform = platform or sys.platform
    try:
        if not candidate.is_file():
            return False
        if platform == "win32":
            return True
        return os.access(candidate, os.X_OK)
    except OSError:
        return False


def resolve_ripgrep(env: Optional[Dict[str, str]] = None, data_dir: Optional[Path] = None,
                    platform: Optional[str] = None) -> Optional[str]:
    """Find a usable ripgrep without downloading; ``None`` when there is none."""
    env = os.environ if env is None else env
    platform = platform or sys.platform
    explicit = (env.get("MEMSEARCH_RG") or "").strip()
    if explicit:
        try:
            parts = shlex.split(explicit)
        except ValueError:
            parts = [explicit]
        if parts:
            candidate = Path(parts[0]).expanduser()
            if _is_executable_file(candidate, platform):
                return str(candidate)
    # ZCode ships its own ripgrep and exposes it to hook subprocesses.
    bundled = (env.get("ZCODE_RG_BINARY") or "").strip()
    if bundled and _is_executable_file(Path(bundled), platform):
        return bundled
    local = local_ripgrep_path(data_dir, platform)
    if _is_executable_file(local, platform):
        return str(local)
    return which("rg", env)


def _fetch(url: str, timeout: float, headers: Optional[Dict[str, str]] = None) -> bytes:
    request = urllib_request.Request(
        url, headers={"User-Agent": "memsearch-zcode", **(headers or {})}
    )
    with urllib_request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.read()


def _github_auth_headers(env: Dict[str, str]) -> Dict[str, str]:
    token = (env.get("GITHUB_TOKEN") or env.get("GH_TOKEN") or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _resolve_github_api_assets(info: Dict[str, str], timeout: float,
                              env: Dict[str, str]) -> tuple:
    """Resolve the release assets through the GitHub API.

    The asset endpoints redirect to the release CDN, which also works on
    networks where the ``github.com`` download URL is unreachable.
    """
    url = f"{DEFAULT_GITHUB_API_BASE}/repos/BurntSushi/ripgrep/releases/tags/{info['version']}"
    auth = _github_auth_headers(env)
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        **auth,
    }
    release = json.loads(_fetch(url, timeout, headers).decode("utf-8"))
    assets = {
        asset.get("name"): asset
        for asset in (release.get("assets") or [])
        if isinstance(asset, dict)
    }
    archive = assets.get(info["filename"])
    checksum = assets.get(info["filename"] + ".sha256")
    if not archive or not checksum or not archive.get("url") or not checksum.get("url"):
        raise RipgrepError(
            f"GitHub release {info['version']} does not publish {info['filename']} and its .sha256"
        )
    download_headers = {"Accept": "application/octet-stream", **auth}
    return archive["url"], checksum["url"], download_headers


def verify_checksum(archive: bytes, checksum_text: str, filename: str) -> None:
    """Check ``archive`` against the published ``<filename>.sha256`` content.

    A checksum file that names its assets (``<hash>  <file>``, one or more
    lines) must contain a line for ``filename``. A file that is only a bare
    hash has nothing to match against and is taken as is.
    """
    expected = ""
    named = False
    for line in checksum_text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and re.fullmatch(r"[a-fA-F0-9]{64}", parts[0]):
            named = True
            if parts[-1].lstrip("*") == filename:
                expected = parts[0].lower()
                break
    if not expected and not named:
        match = re.search(r"\b[a-fA-F0-9]{64}\b", checksum_text)
        expected = match.group(0).lower() if match else ""
    if not expected:
        raise RipgrepError(f"no SHA-256 checksum for {filename} in the published checksum file")
    actual = hashlib.sha256(archive).hexdigest()
    if actual != expected:
        raise RipgrepError(f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}")


def _extract_binary(archive: bytes, ext: str, platform: str) -> bytes:
    """Return the ``rg`` binary from the release archive without extracting to disk."""
    wanted = "rg.exe" if platform == "win32" else "rg"
    with io.BytesIO(archive) as handle:
        if ext == "tar.gz":
            with tarfile.open(fileobj=handle, mode="r:gz") as bundle:
                for member in bundle.getmembers():
                    if member.isfile() and os.path.basename(member.name) == wanted:
                        extracted = bundle.extractfile(member)
                        if extracted is not None:
                            return extracted.read()
        elif ext == "zip":
            with zipfile.ZipFile(handle) as bundle:
                for name in bundle.namelist():
                    if name.replace("\\", "/").rsplit("/", 1)[-1] == wanted:
                        return bundle.read(name)
        else:
            raise RipgrepError(f"unsupported ripgrep archive type: {ext}")
    raise RipgrepError(f"downloaded archive does not contain {wanted}")


def _install_binary(binary: bytes, destination: Path, platform: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp-{os.getpid()}")
    temporary.write_bytes(binary)
    if platform != "win32":
        temporary.chmod(temporary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    try:
        os.replace(temporary, destination)
    except OSError:
        # Windows does not replace a running executable.
        destination.unlink(missing_ok=True)
        os.replace(temporary, destination)


def ensure_ripgrep(env: Optional[Dict[str, str]] = None, data_dir: Optional[Path] = None,
                   platform: Optional[str] = None, arch: Optional[str] = None,
                   timeout: float = 60.0) -> Dict[str, object]:
    """Return a usable ripgrep, downloading a verified release copy when needed."""
    env = os.environ if env is None else env
    platform = platform or sys.platform
    arch = arch or current_arch()
    if data_dir is None:
        data_dir = plugin_data_dir(env)
    data_dir = Path(data_dir)

    existing = resolve_ripgrep(env, data_dir, platform)
    if existing:
        return {"path": existing, "downloaded": False}

    version = (env.get("MEMSEARCH_RG_VERSION") or "").strip() or DEFAULT_RIPGREP_VERSION
    custom_base = (env.get("MEMSEARCH_RG_RELEASE_BASE") or "").strip()
    info = ripgrep_release_info(version, platform, arch, custom_base or None)

    archive_url, checksum_url, headers = info["url"], info["checksum_url"], {}
    if not custom_base:
        try:
            archive_url, checksum_url, headers = _resolve_github_api_assets(info, timeout, env)
        except (OSError, ValueError, RipgrepError):
            # Fall back to the public release download URLs below.
            pass
    try:
        archive = _fetch(archive_url, timeout, headers)
        checksum = _fetch(checksum_url, timeout, headers)
    except OSError:
        if archive_url == info["url"]:
            raise
        archive = _fetch(info["url"], timeout)
        checksum = _fetch(info["checksum_url"], timeout)

    verify_checksum(archive, checksum.decode("utf-8", errors="replace"), info["filename"])
    binary = _extract_binary(archive, info["ext"], platform)
    destination = local_ripgrep_path(data_dir, platform)
    _install_binary(binary, destination, platform)

    check = subprocess.run(
        [str(destination), "--version"], capture_output=True, text=True, timeout=10
    )
    if check.returncode != 0:
        raise RipgrepError(f"downloaded ripgrep failed to start: {check.stderr.strip()}")
    return {"path": str(destination), "downloaded": True, "version": info["version"]}
