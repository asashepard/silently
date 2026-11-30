"""Automatic GitHub Releases update checker, SHA-256 verifier, and safe install handoff."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Callable
from urllib.parse import urlsplit
import webbrowser
import zipfile

import silently as _silently_pkg
from silently import paths

DEFAULT_RELEASE_API_URL = "https://api.github.com/repos/asashepard/silently/releases/latest"
DEFAULT_RELEASE_PAGE_URL = "https://github.com/asashepard/silently/releases/latest"
CHECK_INTERVAL_S = 6 * 3600
STARTUP_DELAY_S = 4.0
MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024  # 512 MB
MAX_CHECKSUM_BYTES = 64 * 1024
MAX_NOTES_CHARS = 2000

_SEMVER_RE = re.compile(
    r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:\.(0|[1-9]\d*))?(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_SHA256_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_ALLOWED_ASSET_HOSTS = {
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
}
_STRIP_RELAUNCH_ENV = {
    "SILENTLY_FROZEN",
    "SILENTLY_FROZEN_EXE",
    "SILENTLY_VERSION_OVERRIDE",
    "SILENTLY_UPDATE_API_URL",
    "SILENTLY_DISABLE_AUTO_UPDATE_CHECK",
    "SILENTLY_UPDATE_NO_REGISTER",
    "SILENTLY_WORKER_LOG",
    "PYTHONHOME",
    "PYTHONPATH",
    "TCL_LIBRARY",
    "TK_LIBRARY",
}


def parse_semver(s: str) -> tuple | None:
    """Parse a SemVer tag like 'v1.2.3' or 'v1.2.3-beta.2' into a comparable tuple."""
    if not isinstance(s, str):
        return None
    m = _SEMVER_RE.match(s.strip())
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    fourth = int(m.group(4)) if m.group(4) is not None else 0
    pre = m.group(5)
    if not pre:
        return (major, minor, patch, fourth, 1, ())
    pre_parts: list[tuple[int, int | str]] = []
    for tok in pre.split("."):
        if tok.isdigit():
            pre_parts.append((0, int(tok)))
        else:
            pre_parts.append((1, tok))
    return (major, minor, patch, fourth, 0, tuple(pre_parts))


def _norm_ver(s: str) -> str:
    s = str(s or "").strip()
    return s[1:] if s.startswith(("v", "V")) else s


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False) or os.environ.get("SILENTLY_FROZEN") == "1" or paths.IS_FROZEN)


def _api_override() -> str:
    return os.environ.get("SILENTLY_UPDATE_API_URL", "").strip()


def _release_api_url() -> str:
    ovr = _api_override()
    if ovr and _is_allowed_url(ovr):
        return ovr
    return DEFAULT_RELEASE_API_URL


def _is_allowed_url(url: str) -> bool:
    """Validate that an update API or asset URL points strictly to our GitHub repo/CDN (or pinned local mock)."""
    if not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw or any(ord(c) < 32 for c in raw):
        return False
    parsed = urlsplit(raw)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if not host or ".." in path.split("/"):
        return False
    if parsed.scheme == "https":
        if host == "api.github.com":
            return path.startswith("/repos/asashepard/silently/releases")
        if host == "github.com":
            return path.startswith("/asashepard/silently/releases/")
        if host in _ALLOWED_ASSET_HOSTS:
            return True
        return False
    ovr = _api_override()
    if ovr.startswith("http://127.0.0.1:"):
        ovr_port = urlsplit(ovr).port
        if parsed.scheme == "http" and host == "127.0.0.1" and ovr_port and parsed.port == ovr_port:
            return True
    return False


def _is_allowed_release_page(url: str) -> bool:
    if not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw or any(ord(c) < 32 for c in raw):
        return False
    parsed = urlsplit(raw)
    path = parsed.path or ""
    return (
        parsed.scheme == "https"
        and (parsed.hostname or "").lower() == "github.com"
        and ".." not in path.split("/")
        and path.startswith("/asashepard/silently/releases")
    )


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensure every HTTP redirect target satisfies the GitHub / local-test URL allowlist."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_allowed_url(newurl):
            raise urllib.error.URLError(f"Blocked unsafe redirect target: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_allowed(url: str, headers: dict[str, str] | None = None, timeout: float = 5.0):
    if not _is_allowed_url(url):
        raise ValueError(f"Blocked untrusted update URL: {url}")
    req = urllib.request.Request(url, headers=headers or {})
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    return opener.open(req, timeout=timeout)


def _expected_asset_name() -> str:
    if sys.platform == "win32":
        return "Silently-Setup.exe"
    if sys.platform == "darwin":
        return "Silently-macOS.dmg"
    return ""


def _parse_sha256sums(text: str, asset_name: str) -> str:
    for line in text.splitlines():
        m = _SHA256_LINE_RE.match(line)
        if not m:
            continue
        digest, name = m.group(1).lower(), m.group(2).strip()
        if name == asset_name or os.path.basename(name) == asset_name:
            return digest
    return ""


def _open_browser_url(url: str) -> None:
    if sys.platform == "win32":
        os.startfile(url)
    elif sys.platform == "darwin":
        subprocess.Popen(
            ["open", url],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        webbrowser.open(url)


class UpdateManager:
    """Checks GitHub Releases, verifies downloads via SHA-256, and orchestrates safe install handoff."""

    def __init__(
        self,
        *,
        data_dir: str | None = None,
        before_install: Callable[[], None] | None = None,
        request_quit: Callable[[], None] | None = None,
        on_change: Callable[[dict], None] | None = None,
        can_install: Callable[[], str | None] | None = None,
        setup_port_fn: Callable[[], int] | None = None,
    ):
        self._data_dir = data_dir
        self._before_install = before_install
        self._request_quit = request_quit
        self._on_change = on_change
        self._can_install = can_install
        self._setup_port_fn = setup_port_fn

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._bg_thread: threading.Thread | None = None
        self._install_thread: threading.Thread | None = None
        self._installing = False

        self._last_checked_at: float = 0.0
        self._latest_version: str = ""
        self._release_url: str = ""
        self._release_notes: str = ""
        self._published_at: str = ""
        self._asset_name: str = ""
        self._asset_url: str = ""
        self._asset_size: int = 0
        self._asset_sha256: str = ""
        self._dismissed_version: str = ""

        self._phase: str = "idle"
        self._progress_pct: int = 0
        self._downloaded_bytes: int = 0
        self._total_bytes: int = 0
        self._error: str = ""
        self._message: str = ""

        self._load_state()
        self._cleanup_completed_installers()

    def _cleanup_completed_installers(self) -> None:
        """Reclaim disk space from previously downloaded installers once running >= that version."""
        try:
            udir = self.updates_dir
            if not os.path.isdir(udir):
                return
            for name in os.listdir(udir):
                if name.endswith(".part"):
                    try:
                        os.remove(os.path.join(udir, name))
                    except OSError:
                        pass
                elif name.startswith(("Silently-Setup-", "Silently-macOS-")) and not self._is_update_available_locked():
                    try:
                        os.remove(os.path.join(udir, name))
                    except OSError:
                        pass
        except Exception:
            pass

    @property
    def current_version(self) -> str:
        ovr = os.environ.get("SILENTLY_VERSION_OVERRIDE", "").strip()
        return ovr or str(getattr(_silently_pkg, "__version__", "0.1.0"))

    @property
    def state_path(self) -> str:
        base = self._data_dir or os.environ.get("SILENTLY_DATA_DIR") or paths.DATA_DIR
        return os.path.join(base, "update_state.json")

    @property
    def updates_dir(self) -> str:
        base = self._data_dir or os.environ.get("SILENTLY_DATA_DIR") or paths.DATA_DIR
        return os.path.join(base, "updates")

    def _is_update_available_locked(self) -> bool:
        cur = parse_semver(self.current_version)
        rem = parse_semver(self._latest_version)
        return bool(cur is not None and rem is not None and rem > cur)

    def _is_dismissed_locked(self) -> bool:
        if not self._dismissed_version or not self._latest_version:
            return False
        cur_d = parse_semver(self._dismissed_version)
        lat = parse_semver(self._latest_version)
        if cur_d is not None and lat is not None:
            return cur_d == lat
        return _norm_ver(self._dismissed_version) == _norm_ver(self._latest_version)

    def _load_state(self) -> None:
        path = self.state_path
        if not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
        except Exception:
            return
        with self._lock:
            self._last_checked_at = float(data.get("last_checked_at") or 0.0)
            self._latest_version = str(data.get("latest_version") or "")
            self._release_url = str(data.get("release_url") or "")
            self._release_notes = str(data.get("release_notes") or "")[:MAX_NOTES_CHARS]
            self._published_at = str(data.get("published_at") or "")
            self._asset_name = str(data.get("asset_name") or "")
            self._asset_url = str(data.get("asset_url") or "")
            self._asset_size = int(data.get("asset_size") or 0)
            self._asset_sha256 = str(data.get("asset_sha256") or "")
            self._dismissed_version = str(data.get("dismissed_version") or "")
            if self._asset_url and not _is_allowed_url(self._asset_url):
                self._asset_url = ""
            if self._release_url and not _is_allowed_release_page(self._release_url):
                self._release_url = DEFAULT_RELEASE_PAGE_URL
            if self._is_update_available_locked():
                self._phase = "available"
            elif self._latest_version:
                self._phase = "up_to_date"
            else:
                self._phase = "idle"

    def _save_state_locked(self) -> None:
        path = self.state_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "last_checked_at": self._last_checked_at,
            "latest_version": self._latest_version,
            "release_url": self._release_url,
            "release_notes": self._release_notes[:MAX_NOTES_CHARS],
            "published_at": self._published_at,
            "asset_name": self._asset_name,
            "asset_url": self._asset_url,
            "asset_size": self._asset_size,
            "asset_sha256": self._asset_sha256,
            "dismissed_version": self._dismissed_version,
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)

    def status(self) -> dict:
        with self._lock:
            return {
                "current_version": self.current_version,
                "latest_version": self._latest_version,
                "update_available": self._is_update_available_locked(),
                "dismissed": self._is_dismissed_locked(),
                "dismissed_version": self._dismissed_version,
                "phase": self._phase,
                "progress_pct": self._progress_pct,
                "downloaded_bytes": self._downloaded_bytes,
                "total_bytes": self._total_bytes,
                "release_url": self._release_url,
                "release_notes": self._release_notes,
                "published_at": self._published_at,
                "asset_name": self._asset_name,
                "asset_size": self._asset_size,
                "asset_sha256": self._asset_sha256,
                "last_checked_at": self._last_checked_at,
                "is_frozen": _is_frozen(),
                "error": self._error,
                "message": self._message,
            }

    def _notify(self) -> None:
        cb = self._on_change
        if cb is None:
            return
        try:
            cb(self.status())
        except Exception:
            pass

    def start_background(self) -> None:
        with self._lock:
            if self._bg_thread is not None and self._bg_thread.is_alive():
                return
            self._stop_event.clear()
            t = threading.Thread(target=self._run_bg, daemon=True, name="silently-updater")
            self._bg_thread = t
            t.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            t = self._bg_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)

    def _run_bg(self) -> None:
        if self._stop_event.wait(STARTUP_DELAY_S):
            return
        while not self._stop_event.is_set():
            try:
                self.check(force=False)
            except Exception:
                pass
            if self._stop_event.wait(CHECK_INTERVAL_S):
                break

    def check(self, force: bool = False) -> dict:
        with self._lock:
            if self._installing or self._phase in ("downloading", "verifying", "installing"):
                return self.status()
            now = time.time()
            if not force and self._last_checked_at > 0 and (now - self._last_checked_at) < CHECK_INTERVAL_S:
                return self.status()
            prev_phase = self._phase if self._phase in ("available", "up_to_date") else "idle"
            self._phase = "checking"
            self._error = ""
            if force:
                self._message = "Checking for updates..."
        self._notify()

        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Silently-Desktop/{self.current_version}",
        }
        api_url = _release_api_url()
        try:
            with _open_allowed(api_url, headers=headers, timeout=5.0) as resp:
                raw = resp.read(2 * 1024 * 1024)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Invalid release response")
        except urllib.error.HTTPError as e:
            with self._lock:
                if e.code == 404:
                    self._last_checked_at = time.time()
                    self._latest_version = ""
                    self._asset_url = ""
                    self._asset_sha256 = ""
                    self._phase = "up_to_date" if force else "idle"
                    self._error = ""
                    self._message = "You're up to date." if force else ""
                    self._save_state_locked()
                elif e.code == 403 and not force:
                    self._last_checked_at = time.time()
                    self._phase = prev_phase
                    self._error = ""
                    self._save_state_locked()
                else:
                    if not force:
                        self._phase = prev_phase
                        self._error = ""
                    else:
                        self._phase = "available" if self._is_update_available_locked() else "idle"
                        self._error = "Offline · could not reach GitHub Releases" if e.code != 403 else "GitHub rate limit reached · try again later"
                        self._message = ""
            self._notify()
            return self.status()
        except Exception:
            with self._lock:
                if not force:
                    self._phase = prev_phase
                    self._error = ""
                else:
                    self._phase = "available" if self._is_update_available_locked() else "idle"
                    self._error = "Offline · could not reach GitHub Releases"
                    self._message = ""
            self._notify()
            return self.status()

        if data.get("draft") or data.get("prerelease"):
            with self._lock:
                self._last_checked_at = time.time()
                self._latest_version = ""
                self._asset_url = ""
                self._asset_sha256 = ""
                self._phase = "up_to_date" if force else "idle"
                self._error = ""
                self._message = "You're up to date." if force else ""
                self._save_state_locked()
            self._notify()
            return self.status()

        tag_name = str(data.get("tag_name") or "").strip()
        remote_ver = parse_semver(tag_name)
        current_ver = parse_semver(self.current_version)
        clean_ver = _norm_ver(tag_name) if remote_ver is not None else ""

        rel_url_raw = str(data.get("html_url") or "").strip()
        rel_url = rel_url_raw if _is_allowed_release_page(rel_url_raw) else DEFAULT_RELEASE_PAGE_URL

        expected_name = _expected_asset_name()
        assets = data.get("assets") if isinstance(data.get("assets"), list) else []
        chosen = None
        sums_asset = None
        for a in assets:
            if not isinstance(a, dict):
                continue
            aname = str(a.get("name") or "")
            if expected_name and aname == expected_name and chosen is None:
                chosen = a
            elif aname == "SHA256SUMS.txt" and sums_asset is None:
                sums_asset = a

        asset_name = ""
        asset_url = ""
        asset_size = 0
        asset_sha256 = ""
        if chosen is not None:
            cand_url = str(chosen.get("browser_download_url") or "").strip()
            if _is_allowed_url(cand_url):
                asset_name = str(chosen.get("name") or "")
                asset_url = cand_url
                asset_size = int(chosen.get("size") or 0)
                digest = str(chosen.get("digest") or "").strip()
                m_dig = re.fullmatch(r"sha256:([0-9a-fA-F]{64})", digest)
                if m_dig:
                    asset_sha256 = m_dig.group(1).lower()

        if asset_url and not asset_sha256 and sums_asset is not None:
            sums_url = str(sums_asset.get("browser_download_url") or "").strip()
            if _is_allowed_url(sums_url):
                try:
                    with _open_allowed(sums_url, headers={"User-Agent": headers["User-Agent"]}, timeout=5.0) as sr:
                        sums_raw = sr.read(MAX_CHECKSUM_BYTES + 1)
                    if len(sums_raw) <= MAX_CHECKSUM_BYTES:
                        asset_sha256 = _parse_sha256sums(sums_raw.decode("utf-8", errors="replace"), asset_name)
                except Exception:
                    pass

        with self._lock:
            self._last_checked_at = time.time()
            self._latest_version = clean_ver
            self._release_url = rel_url
            self._release_notes = str(data.get("body") or "")[:MAX_NOTES_CHARS]
            self._published_at = str(data.get("published_at") or "")
            self._asset_name = asset_name
            self._asset_url = asset_url
            self._asset_size = asset_size
            self._asset_sha256 = asset_sha256
            self._error = ""
            if remote_ver is not None and current_ver is not None and remote_ver > current_ver:
                if force:
                    self._dismissed_version = ""
                self._phase = "available"
                self._message = f"Silently {clean_ver} is available."
            else:
                self._phase = "up_to_date"
                self._message = "You're up to date." if force else ""
            self._save_state_locked()
            self._cleanup_completed_installers()

        self._notify()
        return self.status()

    def dismiss(self, version: str = "") -> dict:
        with self._lock:
            target = _norm_ver(version) or self._latest_version
            if target:
                self._dismissed_version = target
                self._save_state_locked()
        self._notify()
        return self.status()

    def start_install(self) -> dict:
        with self._lock:
            if self._installing or self._phase in ("downloading", "verifying", "installing"):
                return self.status()

            if callable(self._can_install):
                blocker = self._can_install()
                if blocker:
                    self._phase = "error"
                    self._error = str(blocker)
                    self._message = ""
                    self._notify()
                    return self.status()

            if not _is_frozen():
                rel_url = self._release_url if _is_allowed_release_page(self._release_url) else DEFAULT_RELEASE_PAGE_URL
                try:
                    _open_browser_url(rel_url)
                except Exception as e:
                    self._phase = "error"
                    self._error = f"Could not open release page: {e}"
                    self._notify()
                    return self.status()
                self._error = ""
                self._message = "Opened latest release on GitHub (update CLI installs via git pull)."
                self._notify()
                return self.status()

            if not self._is_update_available_locked():
                self._error = "No newer version is available to install."
                self._notify()
                return self.status()

            if not self._asset_url or not _is_allowed_url(self._asset_url):
                self._phase = "error"
                self._error = "No verified update installer is available for this platform."
                self._message = ""
                self._notify()
                return self.status()

            if not re.fullmatch(r"[0-9a-fA-F]{64}", self._asset_sha256 or ""):
                self._phase = "error"
                self._error = "Release is missing SHA-256 verification metadata. Download manually from GitHub Releases."
                self._message = ""
                self._notify()
                return self.status()

            self._installing = True
            self._phase = "downloading"
            self._progress_pct = 0
            self._downloaded_bytes = 0
            self._total_bytes = int(self._asset_size or 0)
            self._error = ""
            self._message = f"Downloading Silently {self._latest_version}..."

            t = threading.Thread(target=self._run_install, daemon=True, name="silently-update-install")
            self._install_thread = t
            t.start()

        self._notify()
        return self.status()

    def _cleanup_updates_dir(self, updates_dir: str) -> None:
        os.makedirs(updates_dir, exist_ok=True)
        if os.name != "nt":
            os.chmod(updates_dir, 0o700)
        for name in os.listdir(updates_dir):
            if name.endswith(".part") or name.startswith("Silently-Setup") or name.startswith("Silently-macOS"):
                try:
                    os.remove(os.path.join(updates_dir, name))
                except OSError:
                    pass

    def _run_install(self) -> None:
        part_path = ""
        try:
            with self._lock:
                asset_url = self._asset_url
                asset_name = self._asset_name
                expected_sha = self._asset_sha256.lower()
                latest_ver = self._latest_version or "latest"
                expected_size = int(self._asset_size or 0)

            updates_dir = self.updates_dir
            self._cleanup_updates_dir(updates_dir)

            ver_safe = re.sub(r"[^0-9A-Za-z._-]", "", latest_ver) or "latest"
            if sys.platform == "win32":
                final_name = f"Silently-Setup-{ver_safe}.exe"
            elif sys.platform == "darwin":
                final_name = f"Silently-macOS-{ver_safe}.dmg"
            else:
                raise RuntimeError(f"Automatic install is not supported on {sys.platform}.")

            part_name = f"{asset_name or final_name}.part"
            part_path = os.path.join(updates_dir, part_name)
            final_path = os.path.join(updates_dir, final_name)

            sha = hashlib.sha256()
            downloaded = 0
            last_notify = 0.0
            last_pct = -1

            headers = {"User-Agent": f"Silently-Desktop/{self.current_version}"}
            with _open_allowed(asset_url, headers=headers, timeout=20.0) as resp:
                cl_raw = resp.headers.get("Content-Length")
                try:
                    cl = int(cl_raw) if cl_raw else 0
                except ValueError:
                    cl = 0
                if cl > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError("Update installer exceeds maximum allowed size (512 MB).")
                total = cl or expected_size

                with open(part_path, "wb") as out:
                    while True:
                        chunk = resp.read(64 * 1024)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > MAX_DOWNLOAD_BYTES:
                            raise RuntimeError("Update installer exceeds maximum allowed size (512 MB).")
                        sha.update(chunk)
                        out.write(chunk)

                        cur_total = max(total, downloaded)
                        pct = min(99, int(downloaded * 100 / cur_total)) if cur_total > 0 else 0
                        with self._lock:
                            self._downloaded_bytes = downloaded
                            self._total_bytes = cur_total
                            self._progress_pct = pct
                        now = time.monotonic()
                        if pct >= last_pct + 2 or now - last_notify >= 0.15:
                            last_pct = pct
                            last_notify = now
                            self._notify()

            with self._lock:
                self._phase = "verifying"
                self._progress_pct = 100
                self._downloaded_bytes = downloaded
                self._total_bytes = max(self._total_bytes, downloaded)
                self._message = "Verifying download..."
            self._notify()

            if cl > 0 and downloaded != cl:
                raise RuntimeError("Update download was interrupted before completion.")
            if expected_size > 0 and downloaded != expected_size:
                raise RuntimeError("Downloaded update size did not match release metadata.")
            if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or sha.hexdigest().lower() != expected_sha:
                raise RuntimeError("Downloaded update failed SHA-256 verification.")

            if sys.platform == "win32":
                with open(part_path, "rb") as f:
                    magic = f.read(2)
                if magic != b"MZ":
                    raise RuntimeError("Downloaded update is not a valid Windows executable.")
                if zipfile.is_zipfile(part_path):
                    with zipfile.ZipFile(part_path, "r") as zf:
                        bad = zf.testzip()
                        if bad is not None:
                            raise RuntimeError(f"Downloaded installer archive is corrupted ({bad}).")
            elif sys.platform == "darwin":
                if os.path.getsize(part_path) <= 64 * 1024:
                    raise RuntimeError("Downloaded macOS disk image is incomplete.")

            os.replace(part_path, final_path)
            part_path = ""

            with self._lock:
                self._phase = "installing"
                self._message = "Saving active session and restarting..."
            self._notify()

            if callable(self._before_install):
                self._before_install()

            if sys.platform == "win32":
                install_dir = os.path.dirname(os.path.abspath(os.environ.get("SILENTLY_FROZEN_EXE") or sys.executable))
                cmd = [
                    final_path,
                    "/VERYSILENT",
                    "/SUPPRESSMSGBOXES",
                    "/NORESTART",
                    f"/DIR={install_dir}",
                    "--relaunch",
                ]
                setup_port = int(self._setup_port_fn() or 0) if callable(self._setup_port_fn) else 0
                if setup_port and setup_port != 8780:
                    cmd.append(f"--relaunch-port={setup_port}")
                if os.environ.get("SILENTLY_UPDATE_NO_REGISTER") == "1":
                    cmd.append("--no-register")

                clean_env = {k: v for k, v in os.environ.items() if k.upper() not in _STRIP_RELAUNCH_ENV and k not in _STRIP_RELAUNCH_ENV}
                DETACHED_PROCESS = 0x00000008
                CREATE_NEW_PROCESS_GROUP = 0x00000200
                CREATE_BREAKAWAY_FROM_JOB = 0x01000000
                base_flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
                popen_kw: dict = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                    "close_fds": True,
                    "env": clean_env,
                }
                try:
                    subprocess.Popen(cmd, creationflags=base_flags | CREATE_BREAKAWAY_FROM_JOB, **popen_kw)
                except OSError:
                    subprocess.Popen(cmd, creationflags=base_flags, **popen_kw)

                time.sleep(0.9)
                if callable(self._request_quit):
                    self._request_quit()
            elif sys.platform == "darwin":
                clean_env = {k: v for k, v in os.environ.items() if k not in _STRIP_RELAUNCH_ENV}
                subprocess.Popen(
                    ["open", final_path],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=clean_env,
                )
                with self._lock:
                    self._phase = "ready_to_mount"
                    self._message = (
                        "Opening Silently-macOS.dmg and closing Silently so you can drag the new app "
                        "to Applications (your access code and recordings stay intact)."
                    )
                self._notify()
                time.sleep(1.0)
                if callable(self._request_quit):
                    self._request_quit()
        except Exception as e:
            if part_path and os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            with self._lock:
                self._phase = "error"
                self._error = str(e)
                self._message = ""
            self._notify()
        finally:
            with self._lock:
                self._installing = False
