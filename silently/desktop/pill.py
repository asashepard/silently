"""Wispr Flow-style non-activating floating dictation pill for Silently.

- Windows (`win32`): native Win32 layered window (`WS_EX_LAYERED | WS_EX_TOOLWINDOW |
  WS_EX_TOPMOST | WS_EX_NOACTIVATE`) updated via `UpdateLayeredWindow` with per-pixel
  8-bit alpha anti-aliased NumPy SDF rendering, persistent GDI resources (zero handle
  leaks), multi-monitor work-area dragging, and `WM_MOUSEACTIVATE -> MA_NOACTIVATE`.
- macOS (`darwin`) / Linux: borderless `tkinter` `Canvas` capsule with
  `NSApplicationActivationPolicyAccessory` Dock-icon suppression on macOS,
  `.AppleSystemUIFont` resolution, and parent-exit orphan prevention.
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import re
import sys
import threading
import time
from typing import Callable

import numpy as np

from silently.desktop.icons import _MARK_RECTS, _MARK_VIEWBOX

if sys.platform == "win32":
    from ctypes import wintypes

# Palette matching silently.sh / setup.html
CHROMA_KEY = "#010203"
PILL_BG = "#0c0c0e"
PILL_BORDER = "#272930"
INK_PRIMARY = "#f4f4f2"
INK_SOFT = "#9b9ba2"
TEAL = "#2dd4bf"
BLUE = "#2563eb"
BLUE_HI = "#60a5fa"
BLUE_TEXT = "#93c5fd"
MUTED_BAR = "#63636b"
ERR_TEXT = "#f87171"
WARN_TEXT = "#f59e0b"

_PILL_CMD_PAUSE_RESUME = 2001
_PILL_CMD_SWITCH_ENGINE = 2002
_PILL_CMD_STOP = 2003
_PILL_CMD_OPEN = 2004
_PILL_CMD_HIDE = 2005

PILL_MIN_W = 208
PILL_MAX_W = 340
PILL_H = 38
CANVAS_PAD = 2
BOTTOM_MARGIN = 56
PREVIEW_TTL_SEC = 2.2
FRAME_MS = 33  # ~30 fps

_HOTKEY_LABELS = {
    "ralt": "Right Option" if sys.platform == "darwin" else "Right Alt",
    "right_alt": "Right Alt",
    "left_alt": "Left Alt",
    "right_option": "Right Option",
    "left_option": "Left Option",
    "ctrl_space": "Ctrl+Space",
    "right_ctrl": "Right Ctrl",
    "left_ctrl": "Left Ctrl",
    "right_shift": "Right Shift",
    "left_shift": "Left Shift",
    "right_cmd": "Right Cmd",
    "left_cmd": "Left Cmd",
    "caps_lock": "Caps Lock",
    "fn": "Fn",
    "space": "Space",
    "off": "",
}


def _hex_rgb(color: str) -> tuple[int, int, int]:
    h = color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def format_hotkey(hotkey: str | None) -> str:
    raw = (hotkey or "").strip()
    if not raw:
        return "Right Option" if sys.platform == "darwin" else "Right Alt"
    low = raw.lower().replace("-", "_").replace(" ", "_")
    if low in _HOTKEY_LABELS:
        return _HOTKEY_LABELS[low]
    return " ".join(
        part.upper() if len(part) <= 3 and part.startswith("f") and part[1:].isdigit() else part.capitalize()
        for part in low.split("_")
        if part
    )


def _hide_macos_dock_icon() -> None:
    """Set `NSApplicationActivationPolicyAccessory` (1) on macOS before creating Tk/Cocoa UI."""
    if sys.platform != "darwin":
        return
    try:
        ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        msg_send_addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        if not msg_send_addr:
            return
        msg_send_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(msg_send_addr)
        msg_send_policy = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long
        )(msg_send_addr)

        ns_app_cls = objc.objc_getClass(b"NSApplication")
        if not ns_app_cls:
            return
        sel_shared = objc.sel_registerName(b"sharedApplication")
        app = msg_send_id(ns_app_cls, sel_shared)
        if not app:
            return
        sel_policy = objc.sel_registerName(b"setActivationPolicy:")
        msg_send_policy(app, sel_policy, 1)  # NSApplicationActivationPolicyAccessory
    except Exception:
        pass


# ---------------------------------------------------------------------- Cached Win32 API bindings

if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _LRESULT = ctypes.c_ssize_t
    _WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", _WNDPROC),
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

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [
            ("bmiHeader", _BITMAPINFOHEADER),
            ("bmiColors", wintypes.DWORD * 3),
        ]

    class _BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_ubyte),
            ("BlendFlags", ctypes.c_ubyte),
            ("SourceConstantAlpha", ctypes.c_ubyte),
            ("AlphaFormat", ctypes.c_ubyte),
        ]

    class _SIZE(ctypes.Structure):
        _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]

    class _MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.DefWindowProcW.restype = _LRESULT
    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wintypes.ATOM
    _user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    _user32.UnregisterClassW.restype = wintypes.BOOL
    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsWindow.restype = wintypes.BOOL
    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    _user32.LoadCursorW.restype = wintypes.HANDLE
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
    ]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT), ctypes.POINTER(_SIZE),
        wintypes.HDC, ctypes.POINTER(wintypes.POINT), wintypes.COLORREF,
        ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
    ]
    _user32.UpdateLayeredWindow.restype = wintypes.BOOL
    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = wintypes.BOOL
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.TranslateMessage.restype = wintypes.BOOL
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.restype = _LRESULT
    _user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL
    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
    _user32.SetTimer.restype = ctypes.c_size_t
    _user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
    _user32.KillTimer.restype = wintypes.BOOL
    _user32.GetDC.argtypes = [wintypes.HWND]
    _user32.GetDC.restype = wintypes.HDC
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.ReleaseDC.restype = ctypes.c_int
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.SetCapture.argtypes = [wintypes.HWND]
    _user32.SetCapture.restype = wintypes.HWND
    _user32.ReleaseCapture.argtypes = []
    _user32.ReleaseCapture.restype = wintypes.BOOL
    _user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    _user32.MonitorFromPoint.restype = wintypes.HANDLE
    _user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MONITORINFO)]
    _user32.GetMonitorInfoW.restype = wintypes.BOOL
    _user32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
    _user32.SystemParametersInfoW.restype = wintypes.BOOL
    _user32.DrawTextW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), wintypes.UINT]
    _user32.DrawTextW.restype = ctypes.c_int
    _user32.CreatePopupMenu.argtypes = []
    _user32.CreatePopupMenu.restype = wintypes.HMENU
    _user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
    _user32.AppendMenuW.restype = wintypes.BOOL
    _user32.TrackPopupMenu.argtypes = [
        wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, wintypes.HWND, ctypes.c_void_p,
    ]
    _user32.TrackPopupMenu.restype = wintypes.BOOL
    _user32.DestroyMenu.argtypes = [wintypes.HMENU]
    _user32.DestroyMenu.restype = wintypes.BOOL
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL

    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _gdi32.DeleteDC.restype = wintypes.BOOL
    _gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
    ]
    _gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL
    _gdi32.CreateFontW.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR,
    ]
    _gdi32.CreateFontW.restype = wintypes.HFONT
    _gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
    _gdi32.SetBkMode.restype = ctypes.c_int
    _gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    _gdi32.SetTextColor.restype = wintypes.COLORREF
    _gdi32.GetDeviceCaps.argtypes = [wintypes.HDC, ctypes.c_int]
    _gdi32.GetDeviceCaps.restype = ctypes.c_int
    _gdi32.GdiFlush.argtypes = []
    _gdi32.GdiFlush.restype = wintypes.BOOL

    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    def _win32_dpi_scale() -> float:
        try:
            if hasattr(_user32, "GetDpiForSystem"):
                _user32.GetDpiForSystem.argtypes = []
                _user32.GetDpiForSystem.restype = wintypes.UINT
                dpi = int(_user32.GetDpiForSystem())
                if dpi > 0:
                    return max(1.0, min(2.5, dpi / 96.0))
        except Exception:
            pass
        try:
            dc = _user32.GetDC(None)
            dpi = int(_gdi32.GetDeviceCaps(dc, 88))  # LOGPIXELSX
            _user32.ReleaseDC(None, dc)
            if dpi > 0:
                return max(1.0, min(2.5, dpi / 96.0))
        except Exception:
            pass
        return 1.0

    def _win32_work_area(x: int | None = None, y: int | None = None) -> tuple[int, int, int, int]:
        """Return `(left, top, right, bottom)` work area for the monitor containing `(x, y)`."""
        pt = wintypes.POINT(0 if x is None else int(x), 0 if y is None else int(y))
        flags = 1 if (x is None or y is None) else 2  # MONITOR_DEFAULTTOPRIMARY : MONITOR_DEFAULTTONEAREST
        hmon = _user32.MonitorFromPoint(pt, flags)
        if hmon:
            mi = _MONITORINFO()
            mi.cbSize = ctypes.sizeof(_MONITORINFO)
            if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                w = mi.rcWork
                return int(w.left), int(w.top), int(w.right), int(w.bottom)
        rect = wintypes.RECT()
        if _user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
            return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
        return 0, 0, 1920, 1032

    def _create_top_down_dib(hdc: int, w: int, h: int) -> tuple[int, int]:
        bi = _BITMAPINFO()
        bi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bi.bmiHeader.biWidth = w
        bi.bmiHeader.biHeight = -h  # Top-down
        bi.bmiHeader.biPlanes = 1
        bi.bmiHeader.biBitCount = 32
        bi.bmiHeader.biCompression = 0  # BI_RGB
        bits_ptr = ctypes.c_void_p()
        hbmp = int(_gdi32.CreateDIBSection(hdc, ctypes.byref(bi), 0, ctypes.byref(bits_ptr), None, 0) or 0)
        if not hbmp or not bits_ptr.value:
            raise ctypes.WinError(ctypes.get_last_error())
        return hbmp, int(bits_ptr.value)


def _capsule_polygon(x0: float, y0: float, x1: float, y1: float, steps: int = 18) -> list[float]:
    """Return flat `[x, y, ...]` coordinates for a smooth capsule polygon (Tk fallback)."""
    r = max(1.0, (y1 - y0) * 0.5)
    cy = (y0 + y1) * 0.5
    lx = x0 + r
    rx = x1 - r
    if rx < lx:
        lx = rx = (x0 + x1) * 0.5
    pts: list[float] = []
    for i in range(steps + 1):
        ang = -math.pi * 0.5 + math.pi * (i / steps)
        pts.extend((rx + r * math.cos(ang), cy + r * math.sin(ang)))
    for i in range(steps + 1):
        ang = math.pi * 0.5 + math.pi * (i / steps)
        pts.extend((lx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _sanitize_pill_error(raw: str) -> str:
    """Keep pill error text concise and free of raw tracebacks, JSON blobs, or stack frames."""
    text = str(raw or "").strip()
    if not text:
        return "Check band connection"
    low = text.lower()
    if "pdm=err" in low or "band microphone error" in low:
        return "Band mic error"
    if "402" in low or "insufficient credit" in low or "out of credit" in low:
        return "Out of Cloud credits"
    if "401" in low or "invalid access code" in low or "invalid token" in low:
        return "Check access code"
    if "bluetooth" in low and any(k in low for k in ("unauthorized", "not authorized", "permission")):
        return "Enable Bluetooth access"
    if "bluetooth" in low and any(k in low for k in ("turned off", "powered off", "powered_off")):
        return "Bluetooth is off"
    if "band signal lost" in low or ("couldn't find" in low and "bluetooth" in low):
        return "Band signal lost"
    if "traceback" in low or "file \"" in low:
        return "Session error · Open app"
    # Take first non-empty line, strip JSON blocks and exception prefixes
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"\{[^{}]*\}", "", line)
    for prefix in ("RuntimeError:", "ValueError:", "OSError:", "Exception:", "SystemExit:"):
        if line.startswith(prefix):
            line = line[len(prefix):].strip()
    line = " ".join(line.split()).strip(" :-")
    if not line or line.startswith("{"):
        return "Check band connection"
    return line[:48]


class FloatingPill:
    """Thread-safe controller for the floating dictation pill."""

    def __init__(
        self,
        on_open_window: Callable[[], None] | None = None,
        on_toggle_pause_resume: Callable[[bool], None] | None = None,
        on_switch_engine: Callable[[str], None] | None = None,
        on_stop_dictating: Callable[[], None] | None = None,
        on_hide_pill: Callable[[], None] | None = None,
    ):
        self._on_open_window = on_open_window
        self._on_toggle_pause_resume = on_toggle_pause_resume
        self._on_switch_engine = on_switch_engine
        self._on_stop_dictating = on_stop_dictating
        self._on_hide_pill = on_hide_pill
        self._lock = threading.Lock()
        self._state: dict = {
            "connected": False,
            "running": False,
            "live_running": False,
            "mic_running": False,
            "paused": False,
            "handsfree": True,
            "phase": "offline",
            "engine": "personal",
            "speech_style": "whisper",
            "band": {},
            "level": 0.0,
            "last_text": "",
            "last_text_at": 0.0,
            "pill_enabled": True,
            "ptt_hotkey": "",
            "last_error": "",
        }
        self._seen_text_key: tuple[str, float] = ("", 0.0)
        self._text_seen_mono: float = 0.0
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._hwnd: int = 0
        self._scale: float = 1.0
        self._visible: bool = False
        self._cur_w: float = float(PILL_MIN_W)
        self._smooth_level: float = 0.0
        self._anchor_cx: float | None = None
        self._anchor_cy: float | None = None

        # Win32 layered renderer state
        self._wndproc_ref = None
        self._mem_dc: int = 0
        self._mem_bmp: int = 0
        self._mem_orig_bmp: int = 0
        self._mem_bits: int = 0
        self._mem_size: tuple[int, int] = (0, 0)
        self._text_dc: int = 0
        self._text_bmp: int = 0
        self._text_orig_bmp: int = 0
        self._text_bits: int = 0
        self._text_size: tuple[int, int] = (0, 0)
        self._hfont: int = 0
        self._orig_font: int = 0
        self._dragging: bool = False
        self._drag_start_pt: tuple[int, int] = (0, 0)
        self._drag_orig_center: tuple[float, float] = (0.0, 0.0)
        self._last_win_pos: tuple[int, int, int, int] = (0, 0, 0, 0)

        # Tk fallback state (macOS / Linux)
        self._root = None
        self._canvas = None
        self._tk_font = None
        self._offset_x: int = 0
        self._offset_y: int = 0
        self._drag_orig_ox: int = 0
        self._drag_orig_oy: int = 0
        self._last_geom: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def hwnd(self) -> int:
        return self._hwnd

    @property
    def visible(self) -> bool:
        return self._visible

    def update_state(self, state: dict | None) -> None:
        """Push latest desktop status dict from any thread."""
        if not isinstance(state, dict):
            return
        with self._lock:
            merged = dict(self._state)
            merged.update(state)
            if isinstance(state.get("mic"), dict):
                merged["mic_running"] = bool(state["mic"].get("running"))
            if "running" in state and "live_running" not in state:
                merged["live_running"] = bool(state["running"])
            text = str(merged.get("last_text") or "").strip()
            text_at = float(merged.get("last_text_at") or 0.0)
            key = (text, text_at)
            if text and key != self._seen_text_key:
                self._seen_text_key = key
                self._text_seen_mono = time.monotonic()
            elif not text:
                self._seen_text_key = ("", 0.0)
                self._text_seen_mono = 0.0
            self._state = merged

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready_event.wait(timeout=timeout)

    def start_thread(self) -> threading.Thread:
        """Run the pill message loop on a dedicated daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop_event.clear()
        self._ready_event.clear()
        t = threading.Thread(target=self.run_mainloop, name="silently-pill", daemon=True)
        self._thread = t
        t.start()
        return t

    def stop(self) -> None:
        """Signal the pill loop to exit cleanly (thread-safe)."""
        self._stop_event.set()
        if sys.platform == "win32":
            hwnd = self._hwnd
            if hwnd:
                try:
                    _user32.PostMessageW(wintypes.HWND(hwnd), 0x8002, 0, 0)  # WM_APP + 2
                except Exception:
                    pass

    def run_mainloop(self) -> None:
        """Run the platform-native pill event loop until `stop()` is called."""
        self._stop_event.clear()
        if sys.platform == "win32":
            self._run_win32_loop()
        else:
            self._run_tk_loop()

    # ------------------------------------------------------------------ Shared display state

    def _compute_display(self, st: dict, now_mono: float, now_wall: float) -> tuple[bool, str, str, str, float]:
        """Return `(should_show, label_text, label_color, mode_kind, raw_level)`."""
        pill_enabled = bool(st.get("pill_enabled", True))
        live_active = bool(st.get("live_running") or st.get("running"))
        mic_active = bool(st.get("mic_running"))
        should_show = pill_enabled and (live_active or mic_active)
        if not should_show:
            return False, "", INK_SOFT, "offline", 0.0

        band = st.get("band") if isinstance(st.get("band"), dict) else {}
        if band.get("pdm") == "err":
            return True, "Band mic error", ERR_TEXT, "error", 0.0

        phase = str(st.get("phase") or "offline").lower()
        engine = str(st.get("engine") or "").strip().lower()
        level = max(0.0, min(1.0, float(st.get("level") or 0.0)))
        last_text = " ".join(str(st.get("last_text") or "").split())
        last_text_at = float(st.get("last_text_at") or 0.0)

        batt = band.get("battery")
        low_batt = bool(
            band.get("low_battery")
            and not band.get("vbus")
            and batt is not None
            and int(batt) < 15
        )

        showing_preview = False
        if last_text:
            if last_text_at > 1_000_000_000.0:
                showing_preview = (now_wall - last_text_at) < PREVIEW_TTL_SEC
            elif self._text_seen_mono > 0.0:
                showing_preview = (now_mono - self._text_seen_mono) < PREVIEW_TTL_SEC

        if not live_active and mic_active:
            mode_kind = "listening"
            if showing_preview:
                return True, last_text, INK_PRIMARY, mode_kind, level
            if low_batt:
                return True, f"Low battery · {int(batt)}%", WARN_TEXT, mode_kind, level
            return True, "Wireless Mic · Live", TEAL, mode_kind, level

        if phase == "error" or st.get("last_error"):
            mode_kind = "error"
            default_label = _sanitize_pill_error(str(st.get("last_error") or ""))
            default_color = ERR_TEXT
        elif phase == "reading":
            mode_kind = "reading"
            default_label, default_color = "Transcribing...", BLUE_TEXT
        elif phase == "holding":
            mode_kind = "holding"
            default_label, default_color = "Listening...", TEAL
        elif phase == "listening" or (live_active and not st.get("paused") and st.get("handsfree", True) and phase != "paused"):
            mode_kind = "listening"
            if low_batt:
                default_label, default_color = f"Low battery · {int(batt)}%", WARN_TEXT
            else:
                default_label = "Fast · Listening" if engine == "fast" else "Listening"
                default_color = "#e4e4e7"
        elif phase == "paused" or st.get("paused") or not st.get("handsfree", True):
            mode_kind = "paused"
            if low_batt:
                default_label, default_color = f"Low battery · {int(batt)}%", WARN_TEXT
            else:
                hk = format_hotkey(st.get("ptt_hotkey"))
                default_label = f"Hold {hk} to talk" if hk else "Paused"
                default_color = INK_SOFT
        else:
            mode_kind = "paused"
            default_label = f"Low battery · {int(batt)}%" if low_batt else "Silently ready"
            default_color = WARN_TEXT if low_batt else INK_SOFT

        if showing_preview:
            return True, last_text, INK_PRIMARY, mode_kind, level
        return True, default_label, default_color, mode_kind, level

    def _fit_text(self, text: str, max_text_px: float, measure_fn: Callable[[str], float]) -> tuple[str, float]:
        w = float(measure_fn(text))
        if w <= max_text_px:
            return text, w
        ellipsis = "…"
        lo, hi = 0, len(text)
        best = ellipsis
        best_w = float(measure_fn(ellipsis))
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = text[:mid].rstrip() + ellipsis
            cw = float(measure_fn(cand))
            if cw <= max_text_px:
                best, best_w = cand, cw
                lo = mid + 1
            else:
                hi = mid - 1
        return best, best_w

    def _fire_open_window(self) -> None:
        cb = self._on_open_window
        if cb is not None:
            threading.Thread(target=cb, name="pill-open-window", daemon=True).start()

    def _dispatch_cb(self, cb: Callable | None, *args) -> None:
        if cb is None:
            return
        threading.Thread(target=cb, args=args, name="pill-action", daemon=True).start()

    def _handle_context_cmd(self, cmd_id: int) -> None:
        with self._lock:
            st = dict(self._state)
        if cmd_id == _PILL_CMD_PAUSE_RESUME:
            paused_mode = bool(st.get("paused")) or not bool(st.get("handsfree", True)) or st.get("phase") == "paused"
            self._dispatch_cb(self._on_toggle_pause_resume, bool(paused_mode))
        elif cmd_id == _PILL_CMD_SWITCH_ENGINE:
            cur_eng = str(st.get("engine") or "personal").strip().lower()
            target_eng = "personal" if cur_eng == "fast" else "fast"
            self._dispatch_cb(self._on_switch_engine, target_eng)
        elif cmd_id == _PILL_CMD_STOP:
            self._dispatch_cb(self._on_stop_dictating)
        elif cmd_id == _PILL_CMD_OPEN:
            self._fire_open_window()
        elif cmd_id == _PILL_CMD_HIDE:
            self._dispatch_cb(self._on_hide_pill)

    def _win32_show_context_menu(self, hwnd: int) -> None:
        with self._lock:
            st = dict(self._state)
        hmenu = _user32.CreatePopupMenu()
        if not hmenu:
            return
        MF_STRING = 0x0000
        MF_SEPARATOR = 0x0800
        TPM_RIGHTBUTTON = 0x0002
        TPM_RETURNCMD = 0x0100
        TPM_NONOTIFY = 0x0080
        WM_NULL = 0x0000
        cmd = 0
        try:
            live_active = bool(st.get("live_running") or st.get("running"))
            if live_active:
                paused_mode = bool(st.get("paused")) or not bool(st.get("handsfree", True)) or st.get("phase") == "paused"
                _user32.AppendMenuW(
                    hmenu,
                    MF_STRING,
                    _PILL_CMD_PAUSE_RESUME,
                    "Resume Hands-Free" if paused_mode else "Pause Listening",
                )
                cur_eng = str(st.get("engine") or "personal").strip().lower()
                _user32.AppendMenuW(
                    hmenu,
                    MF_STRING,
                    _PILL_CMD_SWITCH_ENGINE,
                    "Switch to Personal Voice" if cur_eng == "fast" else "Switch to Fast Mode",
                )
            _user32.AppendMenuW(hmenu, MF_STRING, _PILL_CMD_STOP, "Stop")
            _user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(hmenu, MF_STRING, _PILL_CMD_OPEN, "Open Silently")
            _user32.AppendMenuW(hmenu, MF_STRING, _PILL_CMD_HIDE, "Hide Pill")

            pt = wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
            _user32.SetForegroundWindow(hwnd)
            cmd = int(
                _user32.TrackPopupMenu(
                    hmenu,
                    TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                    pt.x,
                    pt.y,
                    0,
                    hwnd,
                    None,
                )
            )
            _user32.PostMessageW(hwnd, WM_NULL, 0, 0)
        finally:
            _user32.DestroyMenu(hmenu)
        if cmd:
            self._handle_context_cmd(cmd)

    # ------------------------------------------------------------------ Win32 UpdateLayeredWindow engine

    def _win32_init_gdi(self) -> None:
        s = _win32_dpi_scale()
        self._scale = s
        self._cur_w = PILL_MIN_W * s

        screen_dc = _user32.GetDC(None)
        try:
            self._mem_dc = int(_gdi32.CreateCompatibleDC(screen_dc) or 0)
            self._text_dc = int(_gdi32.CreateCompatibleDC(screen_dc) or 0)
        finally:
            _user32.ReleaseDC(None, screen_dc)

        font_px = max(11, round(12.5 * s))
        self._hfont = int(
            _gdi32.CreateFontW(
                -font_px, 0, 0, 0, 500, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI"
            )
            or 0
        )
        if self._hfont and self._text_dc:
            self._orig_font = int(_gdi32.SelectObject(self._text_dc, self._hfont) or 0)
            _gdi32.SetBkMode(self._text_dc, 1)  # TRANSPARENT
            _gdi32.SetTextColor(self._text_dc, 0x00FFFFFF)

        # Single reusable text DIB sized for maximum pill dimensions
        max_w = round((PILL_MAX_W + 2 * CANVAS_PAD) * s)
        max_h = round((PILL_H + 2 * CANVAS_PAD) * s)
        bmp, bits = _create_top_down_dib(self._text_dc, max_w, max_h)
        self._text_bmp = bmp
        self._text_bits = bits
        self._text_orig_bmp = int(_gdi32.SelectObject(self._text_dc, bmp) or 0)
        self._text_size = (max_w, max_h)

    def _win32_cleanup_gdi(self) -> None:
        if self._text_dc:
            if self._orig_font:
                _gdi32.SelectObject(self._text_dc, self._orig_font)
                self._orig_font = 0
            if self._text_orig_bmp:
                _gdi32.SelectObject(self._text_dc, self._text_orig_bmp)
                self._text_orig_bmp = 0
        if self._hfont:
            _gdi32.DeleteObject(self._hfont)
            self._hfont = 0
        if self._text_bmp:
            _gdi32.DeleteObject(self._text_bmp)
            self._text_bmp = 0
            self._text_bits = 0
            self._text_size = (0, 0)
        if self._mem_dc and self._mem_orig_bmp:
            _gdi32.SelectObject(self._mem_dc, self._mem_orig_bmp)
            self._mem_orig_bmp = 0
        if self._mem_bmp:
            _gdi32.DeleteObject(self._mem_bmp)
            self._mem_bmp = 0
            self._mem_bits = 0
            self._mem_size = (0, 0)
        if self._text_dc:
            _gdi32.DeleteDC(self._text_dc)
            self._text_dc = 0
        if self._mem_dc:
            _gdi32.DeleteDC(self._mem_dc)
            self._mem_dc = 0

    def _win32_ensure_mem_dib(self, w: int, h: int) -> None:
        if self._mem_bmp and self._mem_size == (w, h):
            return
        if self._mem_bmp:
            if self._mem_orig_bmp:
                _gdi32.SelectObject(self._mem_dc, self._mem_orig_bmp)
                self._mem_orig_bmp = 0
            _gdi32.DeleteObject(self._mem_bmp)
            self._mem_bmp = 0
            self._mem_bits = 0
        bmp, bits = _create_top_down_dib(self._mem_dc, w, h)
        self._mem_bmp = bmp
        self._mem_bits = bits
        self._mem_orig_bmp = int(_gdi32.SelectObject(self._mem_dc, bmp) or 0)
        self._mem_size = (w, h)

    def _win32_measure_text(self, text: str) -> float:
        if not text or not self._text_dc:
            return 0.0
        rc = wintypes.RECT(0, 0, 0, 0)
        _user32.DrawTextW(self._text_dc, text, len(text), ctypes.byref(rc), 0x0C20)  # CALCRECT | NOPREFIX | SINGLELINE
        return float(max(0, rc.right - rc.left))

    def _win32_anchor_coords(self, win_w: int, win_h: int) -> tuple[int, int]:
        s = self._scale
        if self._anchor_cx is None or self._anchor_cy is None:
            left, top, right, bottom = _win32_work_area()
            self._anchor_cx = (left + right) * 0.5
            self._anchor_cy = bottom - round((BOTTOM_MARGIN + PILL_H * 0.5) * s)
        else:
            left, top, right, bottom = _win32_work_area(round(self._anchor_cx), round(self._anchor_cy))

        x = round(self._anchor_cx - win_w * 0.5)
        y = round(self._anchor_cy - win_h * 0.5)
        x = max(left + 4, min(right - win_w - 4, x))
        y = max(top + 4, min(bottom - win_h - 4, y))
        return x, y

    def _win32_render_frame(
        self,
        win_w: int,
        win_h: int,
        win_x: int,
        win_y: int,
        label_text: str,
        label_color: str,
        mode_kind: str,
        now_mono: float,
    ) -> None:
        hwnd = self._hwnd
        if not hwnd:
            return
        self._win32_ensure_mem_dib(win_w, win_h)
        s = self._scale
        pad = CANVAS_PAD * s
        w = self._cur_w
        h = PILL_H * s

        # Coordinate grids in pixel space (pixel center at i + 0.5)
        xs = np.arange(win_w, dtype=np.float32)[None, :]
        ys = np.arange(win_h, dtype=np.float32)[:, None]
        cx_g = xs + 0.5
        cy_g = ys + 0.5

        r_cap = h * 0.5
        cy_cap = pad + r_cap
        lx_cap = pad + r_cap
        rx_cap = pad + w - r_cap
        if rx_cap < lx_cap:
            lx_cap = rx_cap = pad + w * 0.5

        dx_seg = np.maximum(0.0, np.maximum(lx_cap - cx_g, cx_g - rx_cap))
        dy_seg = cy_g - cy_cap
        dist = np.hypot(dx_seg, dy_seg) - r_cap

        border_px = max(1.0, 1.0 * s)
        outer_a = np.clip(0.5 - dist, 0.0, 1.0)
        inner_a = np.clip(0.5 - (dist + border_px), 0.0, 1.0)

        bg_vec = np.asarray(_hex_rgb(PILL_BG), dtype=np.float32)[None, None, :]
        border_vec = np.asarray(_hex_rgb(PILL_BORDER), dtype=np.float32)[None, None, :]
        rgb = inner_a[..., None] * bg_vec + (1.0 - inner_a[..., None]) * border_vec

        # Mini `[ ]` brand mark (13x13 DIPs)
        mark_sz = 13.0 * s
        mx0 = pad + 14.0 * s
        my0 = cy_cap - mark_sz * 0.5
        ms = mark_sz / _MARK_VIEWBOX
        mark_cov = np.zeros((win_h, win_w), dtype=np.float32)
        for rx0, ry0, rx1, ry1 in _MARK_RECTS:
            sx0, sx1 = mx0 + rx0 * ms, mx0 + rx1 * ms
            sy0, sy1 = my0 + ry0 * ms, my0 + ry1 * ms
            ox = np.clip(np.minimum(xs + 1.0, sx1) - np.maximum(xs, sx0), 0.0, 1.0)
            oy = np.clip(np.minimum(ys + 1.0, sy1) - np.maximum(ys, sy0), 0.0, 1.0)
            mark_cov += ox * oy
        mark_cov = np.clip(mark_cov, 0.0, 1.0) * inner_a
        mark_rgb = _hex_rgb(INK_SOFT if mode_kind == "paused" else INK_PRIMARY)
        mark_vec = np.asarray(mark_rgb, dtype=np.float32)[None, None, :]
        rgb = mark_cov[..., None] * mark_vec + (1.0 - mark_cov[..., None]) * rgb

        # 5-bar anti-aliased rounded voice equalizer
        eq_x0 = mx0 + mark_sz + 9.0 * s
        bar_w = 2.6 * s
        bar_r = bar_w * 0.5
        bar_gap = 2.5 * s
        max_bar_h = 16.0 * s
        min_bar_h = 3.5 * s
        weights = (0.48, 0.78, 1.0, 0.78, 0.48)

        for idx in range(5):
            bar_cx = eq_x0 + idx * (bar_w + bar_gap) + bar_r
            if mode_kind == "reading":
                wave = 0.5 + 0.5 * math.sin(now_mono * 8.5 - idx * 0.9)
                bh = min_bar_h + (max_bar_h * 0.78 - min_bar_h) * wave
                bar_col = _hex_rgb(BLUE_HI if wave > 0.6 else BLUE)
            elif mode_kind in ("listening", "holding"):
                idle_ripple = 0.12 + 0.08 * math.sin(now_mono * 4.2 + idx * 1.1)
                energetic = self._smooth_level * (0.72 + 0.28 * math.sin(now_mono * 14.0 + idx * 1.3))
                amp = min(1.0, max(idle_ripple, energetic)) * weights[idx]
                bh = min_bar_h + (max_bar_h - min_bar_h) * amp
                bar_col = _hex_rgb(TEAL)
            else:
                bh = min_bar_h + (1.2 * s if idx == 2 else 0.0)
                bar_col = _hex_rgb(MUTED_BAR)

            half_seg = max(0.0, bh * 0.5 - bar_r)
            bdx = cx_g - bar_cx
            bdy = np.maximum(0.0, np.abs(cy_g - cy_cap) - half_seg)
            bdist = np.hypot(bdx, bdy) - bar_r
            bcov = np.clip(0.5 - bdist, 0.0, 1.0) * inner_a
            bvec = np.asarray(bar_col, dtype=np.float32)[None, None, :]
            rgb = bcov[..., None] * bvec + (1.0 - bcov[..., None]) * rgb

        # Crisp Segoe UI text coverage rendered via persistent _text_dc
        if label_text and self._text_dc and self._text_bits:
            tw, th = self._text_size
            tx = round(eq_x0 + 5 * bar_w + 4 * bar_gap + 9.0 * s)
            text_buf = (ctypes.c_ubyte * (tw * th * 4)).from_address(self._text_bits)
            text_np = np.ctypeslib.as_array(text_buf).reshape((th, tw, 4))
            text_np[:win_h, :win_w, :] = 0

            rc = wintypes.RECT(tx, round(pad), max(tx + 4, win_w - round(pad + 6.0 * s)), round(pad + h))
            _user32.DrawTextW(self._text_dc, label_text, len(label_text), ctypes.byref(rc), 0x0824)  # NOPREFIX|SINGLELINE|VCENTER
            _gdi32.GdiFlush()

            tcov = text_np[:win_h, :win_w, 1].astype(np.float32) * (1.0 / 255.0) * inner_a
            tvec = np.asarray(_hex_rgb(label_color), dtype=np.float32)[None, None, :]
            rgb = tcov[..., None] * tvec + (1.0 - tcov[..., None]) * rgb

        # Premultiply BGRA for UpdateLayeredWindow (AC_SRC_ALPHA)
        mem_buf = (ctypes.c_ubyte * (win_w * win_h * 4)).from_address(self._mem_bits)
        bgra = np.ctypeslib.as_array(mem_buf).reshape((win_h, win_w, 4))
        bgra[..., 0] = np.clip(np.rint(rgb[..., 2] * outer_a), 0, 255).astype(np.uint8)
        bgra[..., 1] = np.clip(np.rint(rgb[..., 1] * outer_a), 0, 255).astype(np.uint8)
        bgra[..., 2] = np.clip(np.rint(rgb[..., 0] * outer_a), 0, 255).astype(np.uint8)
        bgra[..., 3] = np.clip(np.rint(outer_a * 255.0), 0, 255).astype(np.uint8)

        pt_dst = wintypes.POINT(win_x, win_y)
        sz = _SIZE(win_w, win_h)
        pt_src = wintypes.POINT(0, 0)
        blend = _BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        _user32.UpdateLayeredWindow(
            wintypes.HWND(hwnd),
            None,
            ctypes.byref(pt_dst),
            ctypes.byref(sz),
            wintypes.HDC(self._mem_dc),
            ctypes.byref(pt_src),
            0,
            ctypes.byref(blend),
            2,  # ULW_ALPHA
        )
        self._last_win_pos = (win_x, win_y, win_w, win_h)

    def _win32_tick(self) -> None:
        hwnd = self._hwnd
        if not hwnd:
            return
        if self._stop_event.is_set():
            _user32.PostMessageW(wintypes.HWND(hwnd), 0x8002, 0, 0)
            return

        with self._lock:
            st = dict(self._state)

        now_mono = time.monotonic()
        now_wall = time.time()
        should_show, raw_label, label_color, mode_kind, raw_level = self._compute_display(st, now_mono, now_wall)

        if not should_show:
            if self._visible:
                self._visible = False
                _user32.ShowWindow(wintypes.HWND(hwnd), 0)  # SW_HIDE
                _user32.SetTimer(wintypes.HWND(hwnd), 1, 60, None)
            return

        s = self._scale
        target_lvl = raw_level if mode_kind in ("listening", "holding") else 0.0
        if target_lvl > self._smooth_level:
            self._smooth_level += (target_lvl - self._smooth_level) * 0.45
        else:
            self._smooth_level += (target_lvl - self._smooth_level) * 0.18

        left_widgets_w = 68.0 * s
        right_pad = 16.0 * s
        max_text_px = max(60.0, PILL_MAX_W * s - left_widgets_w - right_pad)
        disp_text, text_px = self._fit_text(raw_label, max_text_px, self._win32_measure_text)

        desired_w = max(PILL_MIN_W * s, min(PILL_MAX_W * s, left_widgets_w + text_px + right_pad))
        if not self._visible or abs(desired_w - self._cur_w) < 0.8:
            self._cur_w = desired_w
        else:
            self._cur_w += (desired_w - self._cur_w) * 0.28

        pad_px = round(CANVAS_PAD * s)
        win_w = round(self._cur_w) + 2 * pad_px
        win_h = round(PILL_H * s) + 2 * pad_px
        win_x, win_y = self._win32_anchor_coords(win_w, win_h)

        self._win32_render_frame(win_w, win_h, win_x, win_y, disp_text, label_color, mode_kind, now_mono)

        if not self._visible:
            self._visible = True
            _user32.ShowWindow(wintypes.HWND(hwnd), 8)  # SW_SHOWNA
            _user32.SetWindowPos(
                wintypes.HWND(hwnd),
                wintypes.HWND(-1),  # HWND_TOPMOST
                win_x, win_y, win_w, win_h,
                0x0010 | 0x0040 | 0x0200,  # SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER
            )
            _user32.SetTimer(wintypes.HWND(hwnd), 1, FRAME_MS, None)

    def _run_win32_loop(self) -> None:
        hinst = _kernel32.GetModuleHandleW(None)
        class_name = f"SilentlyPillWnd_{id(self)}"

        WS_POPUP = 0x80000000
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_LAYERED = 0x00080000
        WS_EX_NOACTIVATE = 0x08000000
        CS_DBLCLKS = 0x0008
        IDC_ARROW = ctypes.c_void_p(32512)

        WM_DESTROY = 0x0002
        WM_CLOSE = 0x0010
        WM_MOUSEACTIVATE = 0x0021
        MA_NOACTIVATE = 3
        WM_NCHITTEST = 0x0084
        HTCLIENT = 1
        WM_TIMER = 0x0113
        WM_MOUSEMOVE = 0x0200
        WM_LBUTTONDOWN = 0x0201
        WM_LBUTTONUP = 0x0202
        WM_LBUTTONDBLCLK = 0x0203
        WM_RBUTTONUP = 0x0205
        WM_CAPTURECHANGED = 0x0215
        WM_APP_QUIT = 0x8002

        def wndproc(hwnd, msg, wparam, lparam):
            if msg == WM_MOUSEACTIVATE:
                return MA_NOACTIVATE
            if msg == WM_NCHITTEST:
                return HTCLIENT
            if msg == WM_TIMER:
                self._win32_tick()
                return 0
            if msg == WM_LBUTTONDOWN:
                pt = wintypes.POINT()
                _user32.GetCursorPos(ctypes.byref(pt))
                win_x, win_y, win_w, win_h = self._last_win_pos
                if win_w <= 0:
                    win_w = round((PILL_MIN_W + 2 * CANVAS_PAD) * self._scale)
                    win_h = round((PILL_H + 2 * CANVAS_PAD) * self._scale)
                    win_x, win_y = self._win32_anchor_coords(win_w, win_h)
                self._dragging = True
                self._drag_start_pt = (int(pt.x), int(pt.y))
                self._drag_orig_center = (win_x + win_w * 0.5, win_y + win_h * 0.5)
                _user32.SetCapture(hwnd)
                return 0
            if msg == WM_MOUSEMOVE and self._dragging:
                pt = wintypes.POINT()
                _user32.GetCursorPos(ctypes.byref(pt))
                dx = int(pt.x) - self._drag_start_pt[0]
                dy = int(pt.y) - self._drag_start_pt[1]
                _, _, win_w, win_h = self._last_win_pos
                if win_w <= 0:
                    win_w = round((PILL_MIN_W + 2 * CANVAS_PAD) * self._scale)
                    win_h = round((PILL_H + 2 * CANVAS_PAD) * self._scale)
                left, top, right, bottom = _win32_work_area(int(pt.x), int(pt.y))
                cx = self._drag_orig_center[0] + dx
                cy = self._drag_orig_center[1] + dy
                nx = max(left + 4, min(right - win_w - 4, round(cx - win_w * 0.5)))
                ny = max(top + 4, min(bottom - win_h - 4, round(cy - win_h * 0.5)))
                self._anchor_cx = nx + win_w * 0.5
                self._anchor_cy = ny + win_h * 0.5
                self._last_win_pos = (nx, ny, win_w, win_h)
                _user32.SetWindowPos(
                    hwnd,
                    wintypes.HWND(-1),
                    nx, ny, 0, 0,
                    0x0001 | 0x0010,  # SWP_NOSIZE | SWP_NOACTIVATE
                )
                return 0
            if msg in (WM_LBUTTONUP, WM_CAPTURECHANGED):
                if self._dragging:
                    self._dragging = False
                    _user32.ReleaseCapture()
                return 0
            if msg == WM_LBUTTONDBLCLK:
                if self._dragging:
                    self._dragging = False
                    _user32.ReleaseCapture()
                self._fire_open_window()
                return 0
            if msg == WM_RBUTTONUP:
                if self._dragging:
                    self._dragging = False
                    _user32.ReleaseCapture()
                self._win32_show_context_menu(hwnd)
                return 0
            if msg in (WM_APP_QUIT, WM_CLOSE):
                _user32.KillTimer(hwnd, 1)
                _user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                _user32.PostQuitMessage(0)
                return 0
            return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._win32_init_gdi()
        self._wndproc_ref = _WNDPROC(wndproc)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.style = CS_DBLCLKS
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.hCursor = _user32.LoadCursorW(None, IDC_ARROW)
        wc.lpszClassName = class_name

        atom = _user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._win32_cleanup_gdi()
            self._ready_event.set()
            return

        hwnd = 0
        try:
            ex_style = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_NOACTIVATE
            hwnd = int(
                _user32.CreateWindowExW(
                    ex_style,
                    class_name,
                    "Silently Pill",
                    WS_POPUP,
                    0, 0,
                    round((PILL_MIN_W + 2 * CANVAS_PAD) * self._scale),
                    round((PILL_H + 2 * CANVAS_PAD) * self._scale),
                    None, None, hinst, None,
                )
                or 0
            )
            self._hwnd = hwnd
            if hwnd:
                _user32.SetTimer(wintypes.HWND(hwnd), 1, 60, None)
            self._ready_event.set()
            if not hwnd:
                return

            msg = wintypes.MSG()
            while not self._stop_event.is_set() and _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            self._ready_event.set()
            self._visible = False
            if hwnd and _user32.IsWindow(wintypes.HWND(hwnd)):
                _user32.KillTimer(wintypes.HWND(hwnd), 1)
                _user32.DestroyWindow(wintypes.HWND(hwnd))
            self._hwnd = 0
            self._win32_cleanup_gdi()
            _user32.UnregisterClassW(class_name, hinst)
            self._wndproc_ref = None

    # ------------------------------------------------------------------ Tk engine (macOS / Linux)

    def _run_tk_loop(self) -> None:
        import tkinter as tk
        import tkinter.font as tkfont

        if sys.platform == "darwin":
            _hide_macos_dock_icon()

        root = tk.Tk()
        self._root = root
        try:
            root.title("Silently Pill")
            root.overrideredirect(True)
            root.resizable(False, False)
            root.wm_attributes("-topmost", True)

            try:
                self._scale = max(1.0, min(2.5, float(root.winfo_fpixels("1i")) / 96.0))
            except Exception:
                self._scale = 1.0
            s = self._scale
            self._cur_w = PILL_MIN_W * s

            bg_color = PILL_BG
            if sys.platform == "darwin":
                try:
                    root.tk.call("::tk::unsupported::MacWindowStyle", "style", root._w, "help", "noActivates")
                except Exception:
                    pass
                try:
                    root.wm_attributes("-transparent", True)
                    root.configure(bg="systemTransparent")
                    bg_color = "systemTransparent"
                except Exception:
                    root.configure(bg=PILL_BG)
            else:
                root.configure(bg=PILL_BG)

            init_w = round((PILL_MIN_W + 2 * CANVAS_PAD) * s)
            init_h = round((PILL_H + 2 * CANVAS_PAD) * s)
            canvas = tk.Canvas(root, width=init_w, height=init_h, bg=bg_color, highlightthickness=0, bd=0)
            canvas.pack(fill="both", expand=True)
            self._canvas = canvas

            font_px = -max(11, round(12.0 * s))
            if sys.platform == "darwin":
                try:
                    self._tk_font = tkfont.Font(root=root, family=".AppleSystemUIFont", size=font_px)
                except Exception:
                    self._tk_font = tkfont.Font(root=root, family="Helvetica Neue", size=font_px)
            else:
                self._tk_font = tkfont.Font(root=root, family="Sans", size=font_px)

            canvas.bind("<ButtonPress-1>", self._tk_on_press)
            canvas.bind("<B1-Motion>", self._tk_on_drag)
            canvas.bind("<Double-Button-1>", lambda _e: self._fire_open_window())
            canvas.bind("<Button-3>", self._tk_show_context_menu)
            if sys.platform == "darwin":
                canvas.bind("<Button-2>", self._tk_show_context_menu)

            self._tk_apply_geometry(self._cur_w, force=True)
            root.withdraw()
            root.update_idletasks()
            self._hwnd = int(root.winfo_id())
            self._ready_event.set()
            root.after(FRAME_MS, self._tk_tick)
            root.mainloop()
        finally:
            self._ready_event.set()
            self._tk_font = None
            self._canvas = None
            self._root = None
            self._hwnd = 0
            self._visible = False
            try:
                root.destroy()
            except Exception:
                pass
            del root
            gc.collect()

    def _tk_on_press(self, event) -> None:
        self._drag_start_pt = (int(event.x_root), int(event.y_root))
        self._drag_orig_ox = self._offset_x
        self._drag_orig_oy = self._offset_y

    def _tk_on_drag(self, event) -> None:
        self._offset_x = self._drag_orig_ox + (int(event.x_root) - self._drag_start_pt[0])
        self._offset_y = self._drag_orig_oy + (int(event.y_root) - self._drag_start_pt[1])
        self._tk_apply_geometry(self._cur_w, force=True)

    def _tk_show_context_menu(self, event) -> None:
        root = self._root
        if root is None:
            return
        import tkinter as tk

        with self._lock:
            st = dict(self._state)
        menu = tk.Menu(root, tearoff=0)
        live_active = bool(st.get("live_running") or st.get("running"))
        if live_active:
            paused_mode = bool(st.get("paused")) or not bool(st.get("handsfree", True)) or st.get("phase") == "paused"
            menu.add_command(
                label="Resume Hands-Free" if paused_mode else "Pause Listening",
                command=lambda: self._handle_context_cmd(_PILL_CMD_PAUSE_RESUME),
            )
            cur_eng = str(st.get("engine") or "personal").strip().lower()
            menu.add_command(
                label="Switch to Personal Voice" if cur_eng == "fast" else "Switch to Fast Mode",
                command=lambda: self._handle_context_cmd(_PILL_CMD_SWITCH_ENGINE),
            )
        menu.add_command(label="Stop", command=lambda: self._handle_context_cmd(_PILL_CMD_STOP))
        menu.add_separator()
        menu.add_command(label="Open Silently", command=lambda: self._handle_context_cmd(_PILL_CMD_OPEN))
        menu.add_command(label="Hide Pill", command=lambda: self._handle_context_cmd(_PILL_CMD_HIDE))
        try:
            menu.tk_popup(int(event.x_root), int(event.y_root))
        finally:
            menu.grab_release()

    def _tk_apply_geometry(self, pill_w_px: float, force: bool = False) -> None:
        root = self._root
        if root is None:
            return
        s = self._scale
        pad_px = round(CANVAS_PAD * s)
        win_w = round(pill_w_px) + 2 * pad_px
        win_h = round(PILL_H * s) + 2 * pad_px

        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        vleft = root.winfo_vrootx()
        vtop = root.winfo_vrooty()
        vw = max(sw, root.winfo_vrootwidth())
        vh = max(sh, root.winfo_vrootheight())

        cx = sw * 0.5 + self._offset_x
        cy = (sh - 44) - round((BOTTOM_MARGIN + PILL_H * 0.5) * s) + self._offset_y
        x = max(vleft + 4, min(vleft + vw - win_w - 4, round(cx - win_w * 0.5)))
        y = max(vtop + 4, min(vtop + vh - win_h - 4, round(cy - win_h * 0.5)))

        geom = (win_w, win_h, x, y)
        if not force and geom == self._last_geom:
            return
        self._last_geom = geom
        root.geometry(f"{win_w}x{win_h}+{x}+{y}")
        if self._canvas is not None:
            self._canvas.configure(width=win_w, height=win_h)

    def _tk_tick(self) -> None:
        root = self._root
        if root is None:
            return
        if self._stop_event.is_set():
            root.quit()
            return

        with self._lock:
            st = dict(self._state)

        now_mono = time.monotonic()
        now_wall = time.time()
        should_show, raw_label, label_color, mode_kind, raw_level = self._compute_display(st, now_mono, now_wall)

        if not should_show:
            if self._visible:
                self._visible = False
                root.withdraw()
            root.after(60, self._tk_tick)
            return

        s = self._scale
        target_lvl = raw_level if mode_kind in ("listening", "holding") else 0.0
        if target_lvl > self._smooth_level:
            self._smooth_level += (target_lvl - self._smooth_level) * 0.45
        else:
            self._smooth_level += (target_lvl - self._smooth_level) * 0.18

        left_widgets_w = 68.0 * s
        right_pad = 16.0 * s
        max_text_px = max(60.0, PILL_MAX_W * s - left_widgets_w - right_pad)
        disp_text, text_px = self._fit_text(
            raw_label,
            max_text_px,
            lambda t: float(self._tk_font.measure(t)) if self._tk_font else float(len(t) * 7),
        )

        desired_w = max(PILL_MIN_W * s, min(PILL_MAX_W * s, left_widgets_w + text_px + right_pad))
        if not self._visible or abs(desired_w - self._cur_w) < 0.8:
            self._cur_w = desired_w
        else:
            self._cur_w += (desired_w - self._cur_w) * 0.28

        if not self._visible:
            self._visible = True
            self._tk_apply_geometry(self._cur_w, force=True)
            root.deiconify()
        else:
            self._tk_apply_geometry(self._cur_w)

        self._tk_redraw(disp_text, label_color, mode_kind, now_mono)
        root.after(FRAME_MS, self._tk_tick)

    def _tk_redraw(self, label_text: str, label_color: str, mode_kind: str, now_mono: float) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        s = self._scale
        pad = CANVAS_PAD * s
        w = self._cur_w
        h = PILL_H * s

        canvas.delete("all")
        canvas.create_polygon(_capsule_polygon(pad, pad, pad + w, pad + h), fill=PILL_BORDER, outline="")
        canvas.create_polygon(
            _capsule_polygon(pad + 1.0 * s, pad + 1.0 * s, pad + w - 1.0 * s, pad + h - 1.0 * s),
            fill=PILL_BG,
            outline="",
        )

        cy = pad + h * 0.5
        mark_sz = 13.0 * s
        mx0 = pad + 14.0 * s
        my0 = cy - mark_sz * 0.5
        ms = mark_sz / _MARK_VIEWBOX
        mark_fill = INK_SOFT if mode_kind == "paused" else INK_PRIMARY
        for rx0, ry0, rx1, ry1 in _MARK_RECTS:
            canvas.create_rectangle(
                mx0 + rx0 * ms, my0 + ry0 * ms, mx0 + rx1 * ms, my0 + ry1 * ms, fill=mark_fill, outline=""
            )

        eq_x0 = mx0 + mark_sz + 9.0 * s
        bar_w = 2.5 * s
        bar_gap = 2.5 * s
        max_bar_h = 16.0 * s
        min_bar_h = 3.5 * s
        weights = (0.48, 0.78, 1.0, 0.78, 0.48)
        for idx in range(5):
            bx0 = eq_x0 + idx * (bar_w + bar_gap)
            bx1 = bx0 + bar_w
            if mode_kind == "reading":
                wave = 0.5 + 0.5 * math.sin(now_mono * 8.5 - idx * 0.9)
                bh = min_bar_h + (max_bar_h * 0.78 - min_bar_h) * wave
                bar_color = BLUE_HI if wave > 0.6 else BLUE
            elif mode_kind in ("listening", "holding"):
                idle_ripple = 0.12 + 0.08 * math.sin(now_mono * 4.2 + idx * 1.1)
                energetic = self._smooth_level * (0.72 + 0.28 * math.sin(now_mono * 14.0 + idx * 1.3))
                amp = min(1.0, max(idle_ripple, energetic)) * weights[idx]
                bh = min_bar_h + (max_bar_h - min_bar_h) * amp
                bar_color = TEAL
            else:
                bh = min_bar_h + (1.2 * s if idx == 2 else 0.0)
                bar_color = MUTED_BAR
            canvas.create_rectangle(bx0, cy - bh * 0.5, bx1, cy + bh * 0.5, fill=bar_color, outline="")

        tx = eq_x0 + 5 * bar_w + 4 * bar_gap + 9.0 * s
        canvas.create_text(tx, cy, text=label_text, fill=label_color, anchor="w", font=self._tk_font)


def _run_worker(port: int, use_stdin: bool) -> None:
    """Standalone helper runner for macOS pywebview mode (polls local server or reads stdin JSON)."""
    import urllib.error
    import urllib.request

    if sys.platform == "darwin":
        _hide_macos_dock_icon()

    pill_holder: list[FloatingPill] = []
    err_lock = threading.Lock()
    err_state = {"msg": "", "until": 0.0}

    def _surface_error(raw: str) -> None:
        short = _sanitize_pill_error(raw)
        with err_lock:
            err_state["msg"] = short
            err_state["until"] = time.monotonic() + 3.0
        if pill_holder:
            pill_holder[0].update_state({"last_error": short})

    def _merge_transient_error(st: dict) -> dict:
        if not isinstance(st, dict):
            return st
        with err_lock:
            msg = err_state["msg"]
            until = err_state["until"]
            if msg and time.monotonic() < until:
                if not st.get("last_error"):
                    st = dict(st)
                    st["last_error"] = msg
            elif msg:
                err_state["msg"] = ""
                err_state["until"] = 0.0
        return st

    def _post_hub(path: str, payload: dict | None = None) -> None:
        if port <= 0:
            return
        try:
            data = json.dumps(payload or {}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=data,
                headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                status = getattr(resp, "status", 200)
                if not (200 <= status < 300):
                    _surface_error(raw or f"HTTP {status}")
                    return
                if raw:
                    try:
                        obj = json.loads(raw)
                        if isinstance(obj, dict) and (obj.get("ok") is False or obj.get("error")):
                            _surface_error(str(obj.get("error") or "Action failed"))
                    except ValueError:
                        pass
        except urllib.error.HTTPError as e:
            err_text = ""
            try:
                raw = e.read().decode("utf-8", errors="replace").strip()
                obj = json.loads(raw) if raw else {}
                if isinstance(obj, dict) and obj.get("error"):
                    err_text = str(obj["error"])
                elif raw:
                    err_text = raw
            except Exception:
                pass
            _surface_error(err_text or f"HTTP {e.code}")
        except Exception as e:
            _surface_error(str(e) or "Could not reach Silently")

    def open_win() -> None:
        _post_hub("/api/window/show", {})

    def stop_active() -> None:
        _post_hub("/api/live/stop", {})
        _post_hub("/api/mic/stop", {})

    pill = FloatingPill(
        on_open_window=open_win,
        on_toggle_pause_resume=lambda hf: _post_hub("/api/desktop/settings", {"handsfree": bool(hf)}),
        on_switch_engine=lambda eng: _post_hub("/api/launch/live", {"engine": eng}),
        on_stop_dictating=stop_active,
        on_hide_pill=lambda: _post_hub("/api/desktop/settings", {"pill_enabled": False}),
    )
    pill_holder.append(pill)

    if use_stdin:
        def read_stdin():
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                if line == "__QUIT__":
                    pill.stop()
                    return
                try:
                    pill.update_state(_merge_transient_error(json.loads(line)))
                except Exception:
                    pass
            pill.stop()

        threading.Thread(target=read_stdin, daemon=True).start()
    elif port > 0:
        def poll_loop():
            url = f"http://127.0.0.1:{port}/api/desktop/status"
            consecutive_failures = 0
            while not pill._stop_event.is_set():
                if sys.platform != "win32" and os.getppid() == 1:
                    pill.stop()
                    return
                try:
                    req = urllib.request.Request(url, headers={"Host": f"127.0.0.1:{port}"})
                    with urllib.request.urlopen(req, timeout=1.0) as resp:
                        pill.update_state(_merge_transient_error(json.loads(resp.read().decode("utf-8"))))
                    consecutive_failures = 0
                except Exception:
                    consecutive_failures += 1
                    if consecutive_failures > 20:
                        pill.stop()
                        return
                time.sleep(0.15)

        threading.Thread(target=poll_loop, daemon=True).start()

    pill.run_mainloop()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Silently floating dictation pill worker")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--stdin", action="store_true")
    args = ap.parse_args()
    _run_worker(args.port, args.stdin)


if __name__ == "__main__":
    main()
