"""Native System Tray / Menu Bar controller for Silently.

- Windows: pure-Python `ctypes` Win32 `Shell_NotifyIconW` tray icon with
  `TaskbarCreated` Explorer-restart recovery, 32-bit alpha HICONs, and native
  popup menu with checkmarks. Zero external dependencies.
- macOS / Linux: `pystray` + `PIL` menu bar icon (when installed).
"""

from __future__ import annotations

import ctypes
import sys
import threading
import webbrowser
from typing import Callable

if sys.platform == "win32":
    from ctypes import wintypes

from silently.desktop import icons

DASHBOARD_URL = "https://silently.sh/dashboard"

_ID_BAND_STATUS = 1000
_ID_OPEN = 1001
_ID_START_LIVE = 1002
_ID_PAUSE_RESUME = 1003
_ID_STOP_LIVE = 1004
_ID_TOGGLE_TYPER = 1005
_ID_TOGGLE_PILL = 1006
_ID_TOGGLE_MIC = 1007
_ID_DASHBOARD = 1008
_ID_QUIT = 1009
_ID_UPDATE = 1010
_ID_START_FAST = 1011
_ID_START_PERSONAL = 1012
_ID_SWITCH_ENGINE = 1013
_ID_REBOOT_BAND = 1014
_ID_CHECK_UPDATES = 1015


class TrayController:
    """Thread-safe System Tray / Menu Bar icon controller."""

    def __init__(
        self,
        *,
        on_open: Callable[[], None],
        on_quit: Callable[[], None],
        on_start_dictating: Callable[[], None] | None = None,
        on_start_fast: Callable[[], None] | None = None,
        on_start_personal: Callable[[], None] | None = None,
        on_switch_engine: Callable[[str], None] | None = None,
        on_stop_dictating: Callable[[], None] | None = None,
        on_toggle_pause_resume: Callable[[bool], None] | None = None,
        on_toggle_typer: Callable[[bool], None] | None = None,
        on_toggle_pill: Callable[[bool], None] | None = None,
        on_toggle_mic: Callable[[bool], None] | None = None,
        on_reboot_band: Callable[[], None] | None = None,
        on_check_updates: Callable[[], None] | None = None,
        on_open_dashboard: Callable[[], None] | None = None,
    ):
        self._on_open = on_open
        self._on_quit = on_quit
        self._on_start_dictating = on_start_dictating
        self._on_start_fast = on_start_fast or on_start_dictating
        self._on_start_personal = on_start_personal or on_start_dictating
        self._on_switch_engine = on_switch_engine
        self._on_stop_dictating = on_stop_dictating
        self._on_toggle_pause_resume = on_toggle_pause_resume
        self._on_toggle_typer = on_toggle_typer
        self._on_toggle_pill = on_toggle_pill
        self._on_toggle_mic = on_toggle_mic
        self._on_reboot_band = on_reboot_band
        self._on_check_updates = on_check_updates or on_open
        self._on_open_dashboard = on_open_dashboard or (lambda: webbrowser.open(DASHBOARD_URL))

        self._lock = threading.Lock()
        self._state: dict = {
            "live_running": False,
            "mic_running": False,
            "paused": False,
            "handsfree": True,
            "phase": "offline",
            "engine": "auto",
            "speech_style": "whisper",
            "band": {},
            "has_fast_stt": False,
            "typer_enabled": True,
            "pill_enabled": True,
            "last_error": "",
            "version": "",
            "update": {},
        }
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Win32 state
        self._hwnd: int = 0
        self._icon_added: bool = False
        self._wndproc_ref = None
        self._hicons: dict[str | None, int] = {}
        self._current_badge: str | None = "__unset__"  # type: ignore[assignment]
        self._current_tip: str = ""
        self._pending_balloon: tuple[str, str] | None = None

        # pystray state (macOS / Linux)
        self._pystray_icon = None
        self._pystray_detached: bool = False
        self._gcd_callbacks: set = set()

    @property
    def hwnd(self) -> int:
        return self._hwnd

    @property
    def icon_added(self) -> bool:
        return self._icon_added

    def _snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    @staticmethod
    def _band_status_line(st: dict) -> str:
        band = st.get("band") if isinstance(st.get("band"), dict) else {}
        if band.get("pdm") == "err":
            return "Band Mic Error"
        batt = band.get("battery")
        connected = bool(band.get("connected")) or batt is not None
        if not connected:
            return "Band · Standby"
        bid = str(band.get("id") or "").strip()
        prefix = f"Band {bid}" if bid else "Band"
        ps = str(band.get("power_state") or "").lower()
        if ps == "charging" and batt is not None:
            return f"{prefix} · Charging ({batt}%)"
        if ps == "usb_full":
            return f"{prefix} · Charged (USB)"
        if batt is not None:
            return f"{prefix} · {batt}%"
        return f"{prefix} · Connected"

    @staticmethod
    def _battery_tip_part(band: dict) -> str:
        if not isinstance(band, dict):
            return ""
        batt = band.get("battery")
        ps = str(band.get("power_state") or "").lower()
        if ps == "charging" and batt is not None:
            return f"Charging ({batt}%)"
        if ps == "usb_full":
            return "Charged (USB)"
        if batt is not None:
            return f"{batt}%"
        return ""

    @staticmethod
    def _band_is_connected(st: dict) -> bool:
        band = st.get("band") if isinstance(st.get("band"), dict) else {}
        return bool(
            band.get("connected")
            or band.get("battery") is not None
            or st.get("live_running")
            or st.get("mic_running")
        )

    def _badge_and_tip(self, st: dict) -> tuple[str | None, str]:
        live_active = bool(st.get("live_running"))
        mic_active = bool(st.get("mic_running"))
        phase = str(st.get("phase") or "offline").lower()
        paused = bool(st.get("paused"))
        handsfree = bool(st.get("handsfree", True))
        band = st.get("band") if isinstance(st.get("band"), dict) else {}
        engine = str(st.get("engine") or "").strip().lower()
        batt_part = self._battery_tip_part(band)
        suffix = f" · {batt_part}" if batt_part else ""

        if band.get("pdm") == "err":
            return "error", "Silently · Band Mic Error"

        if live_active:
            if phase == "error" or st.get("last_error"):
                return "error", "Silently · Check band connection"
            if phase == "reading":
                return "reading", f"Silently · Transcribing...{suffix}"
            if phase == "holding":
                return "holding", f"Silently · Listening (Push-to-talk){suffix}"
            if phase == "listening" or (not paused and handsfree and phase != "paused"):
                mode_label = (
                    "Fast Mode" if engine == "fast"
                    else ("Personal Voice" if engine == "personal" else "Dictating")
                )
                return "listening", f"Silently · {mode_label}{suffix}"
            return None, f"Silently · Paused{suffix}"

        if mic_active:
            return "mic", f"Silently · Wireless Mic live{suffix}"

        if batt_part:
            return None, f"Silently · {batt_part}"
        if st.get("has_fast_stt"):
            return None, "Silently · Ready (Fast Mode)"
        return None, "Silently · Idle"

    def update_state(self, state: dict | None) -> None:
        """Update tray state from any thread and refresh icon/tooltip if changed."""
        if not isinstance(state, dict):
            return
        with self._lock:
            merged = dict(self._state)
            merged.update(state)
            if isinstance(state.get("mic"), dict):
                merged["mic_running"] = bool(state["mic"].get("running"))
            if "running" in state and "live_running" not in state:
                merged["live_running"] = bool(state["running"])
            self._state = merged

        if sys.platform == "win32":
            hwnd = self._hwnd
            if hwnd:
                ctypes.WinDLL("user32", use_last_error=True).PostMessageW(
                    wintypes.HWND(hwnd), 0x8001, 0, 0  # WM_APP + 1
                )
        elif self._pystray_icon is not None:
            self._refresh_pystray()

    def show_notification(self, title: str, message: str) -> None:
        """Show a non-intrusive tray balloon/notification from any thread."""
        if sys.platform == "win32":
            with self._lock:
                self._pending_balloon = (title[:63], message[:255])
            hwnd = self._hwnd
            if hwnd:
                ctypes.WinDLL("user32", use_last_error=True).PostMessageW(
                    wintypes.HWND(hwnd), 0x8003, 0, 0  # WM_APP + 3
                )
        elif self._pystray_icon is not None:
            def do_notify() -> None:
                cur_icon = self._pystray_icon
                if cur_icon is not None:
                    try:
                        cur_icon.notify(message, title)
                    except Exception:
                        pass

            if sys.platform == "darwin" and self._pystray_detached:
                self._run_on_macos_main_queue(do_notify)
            else:
                do_notify()

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready_event.wait(timeout=timeout)

    def start(self, detached: bool = False) -> None:
        """Start the system tray / menu bar controller."""
        self._stop_event.clear()
        if sys.platform == "win32":
            if self._thread is not None and self._thread.is_alive():
                return
            t = threading.Thread(target=self._run_win32, name="silently-tray", daemon=True)
            self._thread = t
            t.start()
        else:
            self._start_pystray(detached=detached)

    def stop(self) -> None:
        """Remove tray icon and stop event loop cleanly."""
        self._stop_event.set()
        if sys.platform == "win32":
            hwnd = self._hwnd
            if hwnd:
                try:
                    ctypes.WinDLL("user32", use_last_error=True).PostMessageW(
                        wintypes.HWND(hwnd), 0x8002, 0, 0  # WM_APP + 2
                    )
                except Exception:
                    pass
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=3.0)
        elif self._pystray_icon is not None:
            try:
                self._pystray_icon.stop()
            except Exception:
                pass
            self._pystray_icon = None

    def _dispatch(self, fn: Callable | None, *args) -> None:
        if fn is None:
            return
        threading.Thread(target=self._safe_call, args=(fn, *args), daemon=True).start()

    def _safe_call(self, fn: Callable, *args) -> None:
        try:
            fn(*args)
        except (Exception, SystemExit) as e:
            msg = str(e).strip() or "Action failed"
            self.show_notification("Silently", msg)

    def _handle_command(self, cmd_id: int) -> None:
        st = self._snapshot()
        if cmd_id == _ID_OPEN:
            self._dispatch(self._on_open)
        elif cmd_id == _ID_START_LIVE:
            self._dispatch(self._on_start_dictating)
        elif cmd_id == _ID_START_FAST:
            self._dispatch(self._on_start_fast)
        elif cmd_id == _ID_START_PERSONAL:
            self._dispatch(self._on_start_personal)
        elif cmd_id == _ID_SWITCH_ENGINE:
            cur_eng = str(st.get("engine") or "personal").strip().lower()
            target_eng = "personal" if cur_eng == "fast" else "fast"
            if self._on_switch_engine is not None:
                self._dispatch(self._on_switch_engine, target_eng)
            elif target_eng == "fast":
                self._dispatch(self._on_start_fast)
            else:
                self._dispatch(self._on_start_personal)
        elif cmd_id == _ID_PAUSE_RESUME:
            paused_mode = bool(st.get("paused")) or not bool(st.get("handsfree", True)) or st.get("phase") == "paused"
            self._dispatch(self._on_toggle_pause_resume, bool(paused_mode))
        elif cmd_id == _ID_STOP_LIVE:
            self._dispatch(self._on_stop_dictating)
        elif cmd_id == _ID_TOGGLE_TYPER:
            self._dispatch(self._on_toggle_typer, not bool(st.get("typer_enabled", True)))
        elif cmd_id == _ID_TOGGLE_PILL:
            self._dispatch(self._on_toggle_pill, not bool(st.get("pill_enabled", True)))
        elif cmd_id == _ID_TOGGLE_MIC:
            self._dispatch(self._on_toggle_mic, not bool(st.get("mic_running", False)))
        elif cmd_id == _ID_REBOOT_BAND:
            self._dispatch(self._on_reboot_band)
        elif cmd_id == _ID_DASHBOARD:
            self._dispatch(self._on_open_dashboard)
        elif cmd_id == _ID_CHECK_UPDATES:
            self._dispatch(self._on_check_updates)
        elif cmd_id == _ID_UPDATE:
            self._dispatch(self._on_open)
        elif cmd_id == _ID_QUIT:
            self._dispatch(self._on_quit)

    @staticmethod
    def _update_item_label(st: dict) -> str | None:
        upd = st.get("update")
        if not isinstance(upd, dict) or not upd.get("update_available") or upd.get("dismissed"):
            return None
        ver = str(upd.get("latest_version") or "").strip().lstrip("v")
        return f"Update Available (v{ver})..." if ver else "Update Available..."

    def _populate_win32_menu(self, user32, hmenu: int, st: dict) -> None:
        MF_STRING = 0x0000
        MF_GRAYED = 0x0001
        MF_CHECKED = 0x0008
        MF_UNCHECKED = 0x0000
        MF_SEPARATOR = 0x0800

        user32.AppendMenuW(hmenu, MF_STRING | MF_GRAYED, _ID_BAND_STATUS, self._band_status_line(st))
        user32.AppendMenuW(hmenu, MF_STRING, _ID_OPEN, "Open Silently")
        user32.SetMenuDefaultItem(hmenu, _ID_OPEN, 0)

        upd_label = self._update_item_label(st)
        if upd_label:
            user32.AppendMenuW(hmenu, MF_STRING, _ID_UPDATE, upd_label)

        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)

        if st.get("live_running"):
            paused_mode = (
                bool(st.get("paused"))
                or not bool(st.get("handsfree", True))
                or st.get("phase") == "paused"
            )
            label = "Resume Hands-Free" if paused_mode else "Pause Listening"
            user32.AppendMenuW(hmenu, MF_STRING, _ID_PAUSE_RESUME, label)
            cur_eng = str(st.get("engine") or "personal").strip().lower()
            switch_label = "Switch to Personal Voice" if cur_eng == "fast" else "Switch to Fast Mode"
            user32.AppendMenuW(hmenu, MF_STRING, _ID_SWITCH_ENGINE, switch_label)
            user32.AppendMenuW(hmenu, MF_STRING, _ID_STOP_LIVE, "Stop Dictating")
        else:
            user32.AppendMenuW(hmenu, MF_STRING, _ID_START_FAST, "Start Fast Mode (Instant)")
            user32.AppendMenuW(hmenu, MF_STRING, _ID_START_PERSONAL, "Start Personal Voice")

        typer_flag = MF_STRING | (MF_CHECKED if st.get("typer_enabled", True) else MF_UNCHECKED)
        pill_flag = MF_STRING | (MF_CHECKED if st.get("pill_enabled", True) else MF_UNCHECKED)
        mic_flag = MF_STRING | (MF_CHECKED if st.get("mic_running") else MF_UNCHECKED)

        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
        user32.AppendMenuW(hmenu, typer_flag, _ID_TOGGLE_TYPER, "Type into Active Apps")
        user32.AppendMenuW(hmenu, pill_flag, _ID_TOGGLE_PILL, "Show Floating Pill")
        user32.AppendMenuW(hmenu, mic_flag, _ID_TOGGLE_MIC, "Wireless Microphone (Teams / Zoom)")
        if self._band_is_connected(st):
            user32.AppendMenuW(hmenu, MF_STRING, _ID_REBOOT_BAND, "Restart Band")
        user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
        user32.AppendMenuW(hmenu, MF_STRING, _ID_DASHBOARD, "Account & Credits...")
        user32.AppendMenuW(hmenu, MF_STRING, _ID_CHECK_UPDATES, "Check for Updates...")
        user32.AppendMenuW(hmenu, MF_STRING, _ID_QUIT, "Quit")

    # ------------------------------------------------------------------ Win32 native tray

    def _run_win32(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
                ("hIconSm", wintypes.HICON),
            ]

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.ULONG),
                ("Data2", wintypes.USHORT),
                ("Data3", wintypes.USHORT),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class NOTIFYICONDATAW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("hWnd", wintypes.HWND),
                ("uID", wintypes.UINT),
                ("uFlags", wintypes.UINT),
                ("uCallbackMessage", wintypes.UINT),
                ("hIcon", wintypes.HICON),
                ("szTip", wintypes.WCHAR * 128),
                ("dwState", wintypes.DWORD),
                ("dwStateMask", wintypes.DWORD),
                ("szInfo", wintypes.WCHAR * 256),
                ("uTimeoutOrVersion", wintypes.UINT),
                ("szInfoTitle", wintypes.WCHAR * 64),
                ("dwInfoFlags", wintypes.DWORD),
                ("guidItem", GUID),
                ("hBalloonIcon", wintypes.HICON),
            ]

        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wintypes.ATOM
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.UnregisterClassW.restype = wintypes.BOOL
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL
        user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
        user32.RegisterWindowMessageW.restype = wintypes.UINT
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = wintypes.BOOL
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.TranslateMessage.restype = wintypes.BOOL
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.restype = LRESULT
        user32.PostQuitMessage.argtypes = [ctypes.c_int]
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostMessageW.restype = wintypes.BOOL
        user32.CreatePopupMenu.argtypes = []
        user32.CreatePopupMenu.restype = wintypes.HMENU
        user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
        user32.AppendMenuW.restype = wintypes.BOOL
        user32.SetMenuDefaultItem.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.UINT]
        user32.SetMenuDefaultItem.restype = wintypes.BOOL
        user32.TrackPopupMenu.argtypes = [
            wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, wintypes.HWND, ctypes.c_void_p,
        ]
        user32.TrackPopupMenu.restype = wintypes.BOOL
        user32.DestroyMenu.argtypes = [wintypes.HMENU]
        user32.DestroyMenu.restype = wintypes.BOOL
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
        user32.SetTimer.restype = ctypes.c_size_t
        user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
        user32.KillTimer.restype = wintypes.BOOL
        user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowW.restype = wintypes.HWND
        shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
        shell32.Shell_NotifyIconW.restype = wintypes.BOOL
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE

        NIM_ADD = 0x00000000
        NIM_MODIFY = 0x00000001
        NIM_DELETE = 0x00000002
        NIF_MESSAGE = 0x00000001
        NIF_ICON = 0x00000002
        NIF_TIP = 0x00000004
        NIF_INFO = 0x00000010
        NIIF_NONE = 0x00000000

        WM_NULL = 0x0000
        WM_DESTROY = 0x0002
        WM_CLOSE = 0x0010
        WM_TIMER = 0x0113
        WM_LBUTTONUP = 0x0202
        WM_RBUTTONUP = 0x0205
        WM_CONTEXTMENU = 0x007B
        WM_TRAY = 0x0400 + 20
        WM_TRAY_UPDATE = 0x8001
        WM_TRAY_QUIT = 0x8002
        WM_TRAY_BALLOON = 0x8003
        TIMER_RETRY_ADD = 1

        MF_STRING = 0x0000
        MF_CHECKED = 0x0008
        MF_UNCHECKED = 0x0000
        MF_SEPARATOR = 0x0800
        TPM_RIGHTBUTTON = 0x0002
        TPM_RETURNCMD = 0x0100
        TPM_NONOTIFY = 0x0080

        sm_icon = user32.GetSystemMetrics(49)  # SM_CXSMICON
        icon_px = max(16, sm_icon) if sm_icon else 32

        def get_hicon(badge: str | None) -> int:
            h = self._hicons.get(badge)
            if not h:
                h = icons.get_tray_hicon(icon_px, badge=badge)
                self._hicons[badge] = h
            return h

        def build_nid(hwnd: int, badge: str | None, tip: str, flags: int) -> NOTIFYICONDATAW:
            nid = NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            nid.hWnd = hwnd
            nid.uID = 1
            nid.uFlags = flags
            nid.uCallbackMessage = WM_TRAY
            nid.hIcon = get_hicon(badge)
            nid.szTip = tip[:127]
            return nid

        def add_or_sync_icon(hwnd: int, is_add: bool) -> bool:
            badge, tip = self._badge_and_tip(self._snapshot())
            self._current_badge = badge
            self._current_tip = tip
            nid = build_nid(hwnd, badge, tip, NIF_MESSAGE | NIF_ICON | NIF_TIP)
            ok = bool(shell32.Shell_NotifyIconW(NIM_ADD if is_add else NIM_MODIFY, ctypes.byref(nid)))
            return ok

        def sync_if_changed(hwnd: int) -> None:
            if not self._icon_added:
                return
            badge, tip = self._badge_and_tip(self._snapshot())
            if badge == self._current_badge and tip == self._current_tip:
                return
            self._current_badge = badge
            self._current_tip = tip
            nid = build_nid(hwnd, badge, tip, NIF_ICON | NIF_TIP)
            shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))

        def show_balloon(hwnd: int) -> None:
            with self._lock:
                pending = self._pending_balloon
                self._pending_balloon = None
            if not pending or not self._icon_added:
                return
            title, msg = pending
            badge, tip = self._badge_and_tip(self._snapshot())
            nid = build_nid(hwnd, badge, tip, NIF_INFO)
            nid.szInfoTitle = title[:63]
            nid.szInfo = msg[:255]
            nid.dwInfoFlags = NIIF_NONE
            shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))

        def show_context_menu(hwnd: int) -> None:
            st = self._snapshot()
            hmenu = user32.CreatePopupMenu()
            if not hmenu:
                return
            try:
                self._populate_win32_menu(user32, hmenu, st)

                pt = wintypes.POINT()
                user32.GetCursorPos(ctypes.byref(pt))
                user32.SetForegroundWindow(hwnd)
                cmd = int(
                    user32.TrackPopupMenu(
                        hmenu,
                        TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                        pt.x,
                        pt.y,
                        0,
                        hwnd,
                        None,
                    )
                )
                user32.PostMessageW(hwnd, WM_NULL, 0, 0)
            finally:
                user32.DestroyMenu(hmenu)

            if cmd:
                self._handle_command(cmd)

        taskbar_msg = int(user32.RegisterWindowMessageW("TaskbarCreated"))
        hinst = kernel32.GetModuleHandleW(None)
        class_name = f"SilentlyTrayWnd_{id(self)}"

        def wndproc(hwnd, msg, wparam, lparam):
            if taskbar_msg and msg == taskbar_msg:
                self._icon_added = add_or_sync_icon(hwnd, is_add=True)
                if self._icon_added:
                    user32.KillTimer(hwnd, TIMER_RETRY_ADD)
                return 0
            if msg == WM_TIMER and int(wparam) == TIMER_RETRY_ADD:
                if not self._icon_added and user32.FindWindowW("Shell_TrayWnd", None):
                    self._icon_added = add_or_sync_icon(hwnd, is_add=True)
                    if self._icon_added:
                        user32.KillTimer(hwnd, TIMER_RETRY_ADD)
                return 0
            if msg == WM_TRAY:
                ev = int(lparam) & 0xFFFF
                if ev == WM_LBUTTONUP:
                    self._handle_command(_ID_OPEN)
                elif ev in (WM_RBUTTONUP, WM_CONTEXTMENU):
                    show_context_menu(hwnd)
                return 0
            if msg == WM_TRAY_UPDATE:
                sync_if_changed(hwnd)
                return 0
            if msg == WM_TRAY_BALLOON:
                show_balloon(hwnd)
                return 0
            if msg in (WM_TRAY_QUIT, WM_CLOSE):
                user32.KillTimer(hwnd, TIMER_RETRY_ADD)
                if self._icon_added:
                    nid = NOTIFYICONDATAW()
                    nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
                    nid.hWnd = hwnd
                    nid.uID = 1
                    shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                    self._icon_added = False
                user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                user32.PostQuitMessage(0)
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc_ref = WNDPROC(wndproc)
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = class_name

        atom = user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._ready_event.set()
            return

        hwnd = 0
        try:
            # Top-level hidden window (not HWND_MESSAGE) so TaskbarCreated broadcasts arrive
            hwnd = int(
                user32.CreateWindowExW(
                    0, class_name, "Silently Tray", 0,
                    0, 0, 0, 0, None, None, hinst, None,
                )
                or 0
            )
            self._hwnd = hwnd
            if hwnd:
                self._icon_added = add_or_sync_icon(hwnd, is_add=True)
                if not self._icon_added:
                    user32.SetTimer(hwnd, TIMER_RETRY_ADD, 2500, None)
            self._ready_event.set()
            if not hwnd:
                return

            msg = wintypes.MSG()
            while not self._stop_event.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            self._ready_event.set()
            if hwnd and self._icon_added:
                nid = NOTIFYICONDATAW()
                nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
                nid.hWnd = hwnd
                nid.uID = 1
                shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                self._icon_added = False
            if hwnd and user32.IsWindow(wintypes.HWND(hwnd)):
                user32.DestroyWindow(wintypes.HWND(hwnd))
            self._hwnd = 0
            for h in self._hicons.values():
                icons.destroy_win32_hicon(h)
            self._hicons.clear()
            user32.UnregisterClassW(class_name, hinst)
            self._wndproc_ref = None

    # ------------------------------------------------------------------ pystray (macOS / Linux)

    def _start_pystray(self, detached: bool = False) -> None:
        try:
            import pystray
        except ImportError:
            self._ready_event.set()
            return

        img = icons.load_pil_icon(64, badge=None)
        if img is None:
            self._ready_event.set()
            return

        def is_live(_item=None) -> bool:
            return bool(self._snapshot().get("live_running"))

        def is_paused(_item=None) -> bool:
            st = self._snapshot()
            return bool(st.get("paused")) or not bool(st.get("handsfree", True)) or st.get("phase") == "paused"

        def pause_label(_item=None) -> str:
            return "Resume Hands-Free" if is_paused() else "Pause Listening"

        def has_update(_item=None) -> bool:
            upd = self._snapshot().get("update")
            return bool(isinstance(upd, dict) and upd.get("update_available") and not upd.get("dismissed"))

        def update_label(_item=None) -> str:
            upd = self._snapshot().get("update") or {}
            ver = str(upd.get("latest_version") or "").strip().lstrip("v")
            return f"Update Available (v{ver})..." if ver else "Update Available..."

        def band_status_label(_item=None) -> str:
            return self._band_status_line(self._snapshot())

        def band_connected(_item=None) -> bool:
            return self._band_is_connected(self._snapshot())

        def switch_engine_label(_item=None) -> str:
            cur_eng = str(self._snapshot().get("engine") or "personal").strip().lower()
            return "Switch to Personal Voice" if cur_eng == "fast" else "Switch to Fast Mode"

        menu = pystray.Menu(
            pystray.MenuItem(band_status_label, None, enabled=False),
            pystray.MenuItem("Open Silently", lambda _i, _m: self._handle_command(_ID_OPEN), default=True),
            pystray.MenuItem(
                update_label,
                lambda _i, _m: self._handle_command(_ID_UPDATE),
                visible=has_update,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Start Fast Mode (Instant)",
                lambda _i, _m: self._handle_command(_ID_START_FAST),
                visible=lambda item: not is_live(),
            ),
            pystray.MenuItem(
                "Start Personal Voice",
                lambda _i, _m: self._handle_command(_ID_START_PERSONAL),
                visible=lambda item: not is_live(),
            ),
            pystray.MenuItem(
                pause_label,
                lambda _i, _m: self._handle_command(_ID_PAUSE_RESUME),
                visible=is_live,
            ),
            pystray.MenuItem(
                switch_engine_label,
                lambda _i, _m: self._handle_command(_ID_SWITCH_ENGINE),
                visible=is_live,
            ),
            pystray.MenuItem(
                "Stop Dictating",
                lambda _i, _m: self._handle_command(_ID_STOP_LIVE),
                visible=is_live,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Type into Active Apps",
                lambda _i, _m: self._handle_command(_ID_TOGGLE_TYPER),
                checked=lambda item: bool(self._snapshot().get("typer_enabled", True)),
            ),
            pystray.MenuItem(
                "Show Floating Pill",
                lambda _i, _m: self._handle_command(_ID_TOGGLE_PILL),
                checked=lambda item: bool(self._snapshot().get("pill_enabled", True)),
            ),
            pystray.MenuItem(
                "Wireless Microphone (Teams / Zoom)",
                lambda _i, _m: self._handle_command(_ID_TOGGLE_MIC),
                checked=lambda item: bool(self._snapshot().get("mic_running")),
            ),
            pystray.MenuItem(
                "Restart Band",
                lambda _i, _m: self._handle_command(_ID_REBOOT_BAND),
                visible=band_connected,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Account & Credits...", lambda _i, _m: self._handle_command(_ID_DASHBOARD)),
            pystray.MenuItem("Check for Updates...", lambda _i, _m: self._handle_command(_ID_CHECK_UPDATES)),
            pystray.MenuItem("Quit", lambda _i, _m: self._handle_command(_ID_QUIT)),
        )

        icon = pystray.Icon("silently", img, "Silently · Idle", menu)
        self._pystray_icon = icon
        self._pystray_detached = detached
        self._icon_added = True
        self._ready_event.set()
        if detached:
            icon.run_detached()
        else:
            t = threading.Thread(target=icon.run, name="silently-pystray", daemon=True)
            self._thread = t
            t.start()

    def _run_on_macos_main_queue(self, fn: Callable[[], None]) -> None:
        try:
            from PyObjCTools import AppHelper

            AppHelper.callAfter(fn)
            return
        except Exception:
            pass
        try:
            libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            main_q = ctypes.addressof(ctypes.c_char.in_dll(libsystem, "_dispatch_main_q"))
            cb_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
            dispatch_async_f = libsystem.dispatch_async_f
            dispatch_async_f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, cb_type]
            dispatch_async_f.restype = None

            holder: list = []

            def _trampoline(_ctx: int | None) -> None:
                try:
                    fn()
                finally:
                    with self._lock:
                        if holder:
                            self._gcd_callbacks.discard(holder[0])

            cb = cb_type(_trampoline)
            holder.append(cb)
            with self._lock:
                self._gcd_callbacks.add(cb)
            dispatch_async_f(main_q, None, cb)
        except Exception:
            fn()

    def _refresh_pystray(self) -> None:
        icon = self._pystray_icon
        if icon is None:
            return

        def do_update() -> None:
            cur_icon = self._pystray_icon
            if cur_icon is None:
                return
            badge, tip = self._badge_and_tip(self._snapshot())
            if badge != self._current_badge:
                img = icons.load_pil_icon(64, badge=badge)
                if img is not None:
                    cur_icon.icon = img
                self._current_badge = badge
            if tip != self._current_tip:
                cur_icon.title = tip
                self._current_tip = tip
            try:
                cur_icon.update_menu()
            except Exception:
                pass

        if sys.platform == "darwin" and self._pystray_detached:
            self._run_on_macos_main_queue(do_update)
        else:
            do_update()
