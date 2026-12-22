"""Native standalone app window manager for Silently.

Three-tier fallback:
1. `pywebview` native WebView2 (Windows) / WKWebView (macOS) when installed,
   hiding to tray on close and opening external https:// links in the system browser.
2. Zero-dependency chromeless native app window via Microsoft Edge / Google Chrome /
   Brave `--app=http://127.0.0.1:{port}/?desktop=1` with a dedicated profile directory
   and HWND tracking/focusing.
3. System default browser via `webbrowser.open(...)`.
"""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from typing import Callable
from urllib.parse import urlsplit

from silently import config, paths
from silently.desktop import icons

if sys.platform == "win32":
    from ctypes import wintypes

LOCAL_APP_PORTS = frozenset({8780, 8771, 8790, 8797})
_ENROLL_TITLES = (
    "Silently \u00b7 Typing Test",
    "Silently \u00b7 Speech Practice",
    "Silent typing test",
    "Silent Speech Practice",
)


def is_local_app_url(url: str, server_port: int | None = None) -> bool:
    """Return True if `url` targets a local Silently HTTP/UI port on 127.0.0.1/localhost."""
    parsed = urlsplit(str(url or "").strip())
    if parsed.scheme != "http":
        return False
    if (parsed.hostname or "").lower() not in ("127.0.0.1", "localhost"):
        return False
    allowed = set(LOCAL_APP_PORTS)
    if server_port:
        allowed.add(int(server_port))
    eff_port = parsed.port if parsed.port is not None else 80
    return eff_port in allowed


def has_pywebview() -> bool:
    """Return True if `pywebview` (`webview`) is importable in this Python environment."""
    return importlib.util.find_spec("webview") is not None


def find_app_browser() -> str | None:
    """Locate Microsoft Edge, Google Chrome, or Brave for chromeless `--app` mode."""
    if sys.platform == "win32":
        candidates: list[str] = []
        roots = [
            os.environ.get("ProgramFiles(x86)", ""),
            os.environ.get("ProgramFiles", ""),
            os.environ.get("LocalAppData", ""),
        ]
        rel_paths = (
            os.path.join("Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join("Google", "Chrome", "Application", "chrome.exe"),
            os.path.join("BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
        )
        for root in roots:
            if not root:
                continue
            for rel in rel_paths:
                candidates.append(os.path.join(root, rel))

        try:
            import winreg

            for exe_name in ("msedge.exe", "chrome.exe", "brave.exe"):
                subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
                for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                    try:
                        with winreg.OpenKey(hive, subkey) as k:
                            val, _ = winreg.QueryValueEx(k, "")
                            if val:
                                candidates.append(str(val).strip('"'))
                    except OSError:
                        pass
        except Exception:
            pass

        for cmd_name in ("msedge", "chrome", "brave"):
            found = shutil.which(cmd_name)
            if found:
                candidates.append(found)

        for path in candidates:
            if path and os.path.isfile(path):
                return path
        return None

    if sys.platform == "darwin":
        home = os.path.expanduser("~")
        mac_paths = (
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            f"{home}/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            f"{home}/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            f"{home}/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        )
        for path in mac_paths:
            if os.path.isfile(path):
                return path
        return None

    for cmd_name in ("microsoft-edge", "google-chrome", "chromium", "chromium-browser", "brave-browser"):
        found = shutil.which(cmd_name)
        if found:
            return found
    return None


_BG_LIGHT = "#fafaf8"
_BG_DARK = "#0b0c0e"


def _detect_window_bg_color() -> str:
    """Choose a startup WebView background color matching user/OS light or dark mode."""
    try:
        cfg_path = getattr(config, "CONFIG_PATH", "")
        if cfg_path and os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                theme = str(raw.get("theme") or "").strip().lower()
                if theme == "light":
                    return _BG_LIGHT
                if theme == "dark":
                    return _BG_DARK
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import winreg

            subkey = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as k:
                val, _ = winreg.QueryValueEx(k, "AppsUseLightTheme")
                return _BG_LIGHT if int(val) != 0 else _BG_DARK
        except Exception:
            return _BG_LIGHT

    if sys.platform == "darwin":
        try:
            res = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True,
                text=True,
                timeout=0.35,
            )
            if res.returncode == 0 and "dark" in (res.stdout or "").lower():
                return _BG_DARK
            return _BG_LIGHT
        except Exception:
            return _BG_LIGHT

    return _BG_LIGHT


class _JsBridge:
    """JavaScript API exposed to `pywebview` for opening external URLs in default browser."""

    def open_external(self, url: str) -> None:
        parsed = urlsplit(str(url or "").strip())
        if parsed.scheme in ("http", "https") and parsed.netloc:
            webbrowser.open(url)


class AppWindow:
    """Controller for the Silently standalone desktop window."""

    def __init__(
        self,
        port: int = 8780,
        *,
        title: str = "Silently",
        width: int = 960,
        height: int = 820,
        min_size: tuple[int, int] = (720, 600),
        prefer_pywebview: bool = True,
        on_first_hide_to_tray: Callable[[], None] | None = None,
    ):
        self._port = int(port)
        self._title = title
        self._width = int(width)
        self._height = int(height)
        self._min_size = min_size
        self._url = f"http://127.0.0.1:{self._port}/?desktop=1"
        self._use_pywebview = bool(prefer_pywebview and has_pywebview())
        self._on_first_hide_to_tray = on_first_hide_to_tray
        self._notified_hide_to_tray = False

        self._lock = threading.Lock()
        self._quitting = False
        self._webview_window = None
        self._webview_started = False
        self._app_proc: subprocess.Popen | None = None
        self._app_hwnd: int = 0
        self._app_pid: int = 0
        self._hicon_small: int = 0
        self._hicon_big: int = 0

    @property
    def url(self) -> str:
        return self._url

    @property
    def uses_pywebview(self) -> bool:
        return self._use_pywebview

    @property
    def app_pid(self) -> int | None:
        """Return the active desktop app window PID when known, else None."""
        if self._use_pywebview:
            return os.getpid()
        with self._lock:
            proc = self._app_proc
            hwnd = self._app_hwnd
        if proc is not None and proc.poll() is None:
            return int(proc.pid)
        if sys.platform == "win32" and hwnd:
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.IsWindow.argtypes = [wintypes.HWND]
                user32.IsWindow.restype = wintypes.BOOL
                user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
                user32.GetWindowThreadProcessId.restype = wintypes.DWORD
                if user32.IsWindow(wintypes.HWND(hwnd)):
                    pid = wintypes.DWORD()
                    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
                    if pid.value:
                        return int(pid.value)
            except Exception:
                pass
        return None

    def show(self) -> None:
        """Open the standalone window, or bring an existing one to the foreground."""
        if self._use_pywebview:
            self._show_pywebview()
            return
        browser = find_app_browser()
        if browser:
            self._show_chromium_app(browser)
            return
        webbrowser.open(self._url)

    def run_blocking(self, start_hidden: bool = False) -> None:
        """Run `pywebview.start(...)` on the main thread when `uses_pywebview` is True."""
        if not self._use_pywebview:
            return
        import webview

        win = self._ensure_pywebview_window(hidden=start_hidden)
        self._webview_started = True

        kwargs: dict = {}
        try:
            sig = inspect.signature(webview.start)
            if sys.platform != "darwin" and "icon" in sig.parameters:
                ico = icons.ensure_ico_path()
                if ico:
                    kwargs["icon"] = ico
        except Exception:
            pass

        try:
            webview.start(**kwargs)
        finally:
            self._webview_started = False
            self._webview_window = None

    def close_for_quit(self) -> None:
        """Permanently close the app window as part of application exit."""
        with self._lock:
            self._quitting = True
            win = self._webview_window
            hwnd = self._app_hwnd
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass
        elif sys.platform == "win32" and hwnd:
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.IsWindow.argtypes = [wintypes.HWND]
                user32.IsWindow.restype = wintypes.BOOL
                user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
                user32.PostMessageW.restype = wintypes.BOOL
                if user32.IsWindow(wintypes.HWND(hwnd)):
                    user32.PostMessageW(wintypes.HWND(hwnd), 0x0010, 0, 0)  # WM_CLOSE
            except Exception:
                pass
        if sys.platform == "win32":
            icons.destroy_win32_hicon(self._hicon_small)
            icons.destroy_win32_hicon(self._hicon_big)
            self._hicon_small = 0
            self._hicon_big = 0

    # ------------------------------------------------------------------ Tier 1: pywebview

    def _ensure_pywebview_window(self, hidden: bool = False):
        import webview

        with self._lock:
            if self._webview_window is not None:
                return self._webview_window

        win = webview.create_window(
            self._title,
            self._url,
            width=self._width,
            height=self._height,
            min_size=self._min_size,
            hidden=hidden,
            background_color=_detect_window_bg_color(),
            js_api=_JsBridge(),
        )

        def on_closing():
            fire_hint = False
            with self._lock:
                if self._quitting:
                    return True
                if not self._notified_hide_to_tray:
                    self._notified_hide_to_tray = True
                    fire_hint = True
            try:
                win.hide()
            except Exception:
                pass
            if fire_hint and self._on_first_hide_to_tray is not None:
                cb = self._on_first_hide_to_tray
                threading.Thread(target=cb, name="silently-hide-hint", daemon=True).start()
            return False

        def on_loaded():
            try:
                cur = str(win.get_current_url() or "")
            except Exception:
                cur = ""
            if cur:
                u = urlsplit(cur)
                if u.scheme in ("http", "https") and not is_local_app_url(cur, self._port):
                    webbrowser.open(cur)
                    try:
                        win.load_url(self._url)
                    except Exception:
                        pass
                    return
            allowed_ports_js = json.dumps(sorted(set(LOCAL_APP_PORTS) | {int(self._port)}))
            js = (
                "(() => {"
                "  if (window.__silentlyExtHooked) return;"
                "  window.__silentlyExtHooked = true;"
                f"  const LOCAL_PORTS = new Set({allowed_ports_js});"
                "  document.addEventListener('click', (e) => {"
                "    const a = e.target && e.target.closest ? e.target.closest('a[href]') : null;"
                "    if (!a) return;"
                "    const href = a.getAttribute('href') || '';"
                "    if (!href || href.startsWith('#')) return;"
                "    try {"
                "      const u = new URL(href, window.location.href);"
                "      const portNum = u.port ? parseInt(u.port, 10) : (u.protocol === 'http:' ? 80 : 443);"
                "      const local = u.protocol === 'http:' && "
                "        (u.hostname === '127.0.0.1' || u.hostname === 'localhost') && "
                "        LOCAL_PORTS.has(portNum);"
                "      const forceExt = a.target === '_blank' || a.getAttribute('data-external') === '1';"
                "      if (!local || forceExt) {"
                "        e.preventDefault();"
                "        if (window.pywebview && window.pywebview.api && window.pywebview.api.open_external) {"
                "          window.pywebview.api.open_external(u.href);"
                "        }"
                "      }"
                "    } catch (_) {}"
                "  }, true);"
                "})();"
            )
            try:
                win.evaluate_js(js)
            except Exception:
                pass

        win.events.closing += on_closing
        win.events.loaded += on_loaded

        with self._lock:
            self._webview_window = win
        return win

    def _show_pywebview(self) -> None:
        win = self._ensure_pywebview_window(hidden=False)
        if not self._webview_started:
            return
        try:
            win.show()
        except Exception:
            pass
        try:
            win.restore()
        except Exception:
            pass

    # ------------------------------------------------------------------ Tier 2: Chromium --app

    def _show_chromium_app(self, browser: str) -> None:
        if sys.platform == "win32":
            hwnd = self._find_win32_app_hwnd()
            if hwnd:
                self._focus_win32_hwnd(hwnd)
                return

        profile_dir = os.path.join(paths.DATA_DIR, "app-window-profile")
        os.makedirs(profile_dir, exist_ok=True)
        cmd = [
            browser,
            f"--app={self._url}",
            f"--window-size={self._width},{self._height}",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        popen_kwargs: dict = {}
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(cmd, **popen_kwargs)
        with self._lock:
            self._app_proc = proc
            self._app_pid = int(proc.pid)

        if sys.platform == "win32":
            threading.Thread(target=self._watch_spawned_hwnd, daemon=True).start()

    def _watch_spawned_hwnd(self) -> None:
        for _ in range(25):
            hwnd = self._find_win32_app_hwnd()
            if hwnd:
                with self._lock:
                    self._app_hwnd = hwnd
                self._apply_win32_window_icon(hwnd)
                return
            time.sleep(0.2)

    def _apply_win32_window_icon(self, hwnd: int) -> None:
        if sys.platform != "win32" or not hwnd:
            return
        try:
            if not self._hicon_small:
                self._hicon_small = icons.get_tray_hicon(32)
            if not self._hicon_big:
                self._hicon_big = icons.get_tray_hicon(64)
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.SendMessageTimeoutW.argtypes = [
                wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t),
            ]
            user32.SendMessageTimeoutW.restype = ctypes.c_ssize_t
            res = ctypes.c_size_t()
            WM_SETICON = 0x0080
            user32.SendMessageTimeoutW(wintypes.HWND(hwnd), WM_SETICON, 0, self._hicon_small, 2, 250, ctypes.byref(res))
            user32.SendMessageTimeoutW(wintypes.HWND(hwnd), WM_SETICON, 1, self._hicon_big, 2, 250, ctypes.byref(res))
        except Exception:
            pass

    def _find_win32_app_hwnd(self) -> int:
        if sys.platform != "win32":
            return 0
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD

        def is_app_window(hwnd_val: int) -> tuple[bool, int]:
            if not hwnd_val or not user32.IsWindow(wintypes.HWND(hwnd_val)) or not user32.IsWindowVisible(wintypes.HWND(hwnd_val)):
                return False, 0
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(wintypes.HWND(hwnd_val), cls_buf, 128)
            if cls_buf.value != "Chrome_WidgetWin_1":
                return False, 0
            title_buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(wintypes.HWND(hwnd_val), title_buf, 256)
            t = title_buf.value.strip()
            if not t:
                return False, 0
            # Regular tabbed browsers append " - Microsoft Edge" / " - Google Chrome" / " - Brave"
            if any(sfx in t for sfx in ("- Microsoft Edge", "- Google Chrome", "- Brave")):
                return False, 0
            matches_title = t.startswith(self._title) or t in _ENROLL_TITLES
            if not matches_title:
                return False, 0
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(wintypes.HWND(hwnd_val), ctypes.byref(pid))
            return True, int(pid.value)

        with self._lock:
            cached = self._app_hwnd
            tracked_proc = self._app_proc
            tracked_pid = self._app_pid if (tracked_proc is not None and tracked_proc.poll() is None) else 0
        if cached and is_app_window(cached)[0]:
            return cached

        candidates: list[tuple[int, int]] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def enum_cb(hwnd, _lparam):
            ok, pid = is_app_window(int(hwnd))
            if ok:
                candidates.append((int(hwnd), pid))
            return True

        user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        cb = WNDENUMPROC(enum_cb)
        user32.EnumWindows(cb, 0)
        if candidates:
            chosen = candidates[0][0]
            if tracked_pid:
                for hwnd_cand, pid_cand in candidates:
                    if pid_cand == tracked_pid:
                        chosen = hwnd_cand
                        break
            with self._lock:
                self._app_hwnd = chosen
            return chosen
        return 0

    def _focus_win32_hwnd(self, hwnd: int) -> None:
        if sys.platform != "win32" or not hwnd:
            return
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        user32.AttachThreadInput.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.BringWindowToTop.argtypes = [wintypes.HWND]
        user32.BringWindowToTop.restype = wintypes.BOOL
        user32.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
        user32.AllowSetForegroundWindow.restype = wintypes.BOOL
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        SW_SHOW = 5
        SW_RESTORE = 9
        user32.AllowSetForegroundWindow(0xFFFFFFFF)  # ASFW_ANY
        target = wintypes.HWND(hwnd)
        user32.ShowWindow(target, SW_RESTORE if user32.IsIconic(target) else SW_SHOW)

        fg = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        cur_tid = kernel32.GetCurrentThreadId()
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        try:
            user32.BringWindowToTop(target)
            user32.SetForegroundWindow(target)
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
