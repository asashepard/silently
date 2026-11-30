#!/usr/bin/env python3
"""Type what Silently hears into any active window (Windows and macOS).

Listens to the local Silently app on ws://127.0.0.1:8790/ui:

    silently typer                       # types into common typing-test sites
    silently typer --all                 # types into ANY foreground app (except Silently itself)
    silently typer --window slack        # types only when the window title contains 'slack'
    silently typer --plain               # lowercase, no punctuation

On macOS, grant Accessibility permission to Terminal / your Python runner in:
System Settings -> Privacy & Security -> Accessibility.
"""

import argparse
import asyncio
import ctypes
import json
import re
import subprocess
import sys
import time

SITES = ["monkeytype", "typeracer", "keybr", "10fastfingers", "typing.com", "typingtest", "speedtypingonline"]


# ------------------------------------------------------------------ platform backends

if sys.platform == "win32":
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _KEYEVENTF_KEYUP, _KEYEVENTF_UNICODE, _VK_BACK = 0x0002, 0x0004, 0x08

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _INPUT(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [("ki", _KEYBDINPUT), ("pad", ctypes.c_byte * 32)]
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]

    class _LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT
    _user32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
    _user32.GetLastInputInfo.restype = wintypes.BOOL

    def _send_win(vk=0, scan=0, flags=0):
        events = (_INPUT * 2)()
        for k, up in enumerate((0, _KEYEVENTF_KEYUP)):
            events[k].type = 1
            events[k].ki = _KEYBDINPUT(vk, scan, flags | up, 0, 0)
        if _user32.SendInput(2, events, ctypes.sizeof(_INPUT)) != 2:
            raise ctypes.WinError(ctypes.get_last_error())

    def type_text(text: str, delay: float):
        text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
        for ch in text:
            c = ord(ch)
            units = [c] if c < 0x10000 else [0xD800 + ((c - 0x10000) >> 10), 0xDC00 + ((c - 0x10000) & 0x3FF)]
            for unit in units:
                _send_win(scan=unit, flags=_KEYEVENTF_UNICODE)
            if delay > 0:
                time.sleep(delay)

    def backspace(n: int, delay: float):
        for _ in range(n):
            _send_win(vk=_VK_BACK)
            if delay > 0:
                time.sleep(delay)

    def front_title() -> str:
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(512)
        _user32.GetWindowTextW(hwnd, buf, 512)
        return buf.value

    def front_pid() -> int:
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return 0
        pid = wintypes.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def front_window_id() -> int:
        hwnd = _user32.GetForegroundWindow()
        return int(hwnd) if hwnd else 0

    def last_input_tick() -> int:
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if _user32.GetLastInputInfo(ctypes.byref(lii)):
            return int(lii.dwTime)
        return 0

    def check_accessibility() -> bool:
        return True

elif sys.platform == "darwin":
    _mac_state: dict = {"init": False}

    def _init_mac_ctypes():
        if _mac_state["init"]:
            return _mac_state
        _mac_state["init"] = True
        try:
            ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            ax = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")

            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.objc_autoreleasePoolPush.argtypes = []
            objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
            objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
            objc.objc_autoreleasePoolPop.restype = None

            msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            msg_int32 = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))

            cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p

            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None
            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_ssize_t
            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
            cf.CFNumberGetValue.restype = ctypes.c_bool
            cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ssize_t, ctypes.c_uint32]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p

            ax.AXIsProcessTrusted.argtypes = []
            ax.AXIsProcessTrusted.restype = ctypes.c_bool
            ax.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
            ax.AXUIElementCreateApplication.restype = ctypes.c_void_p
            ax.AXUIElementCopyAttributeValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            ax.AXUIElementCopyAttributeValue.restype = ctypes.c_int32

            _mac_state.update({
                "ok": True,
                "objc": objc,
                "cf": cf,
                "cg": cg,
                "ax": ax,
                "msg_id": msg_id,
                "msg_int32": msg_int32,
                "msg_cstr": msg_cstr,
                "cls_workspace": objc.objc_getClass(b"NSWorkspace"),
                "sel_shared": objc.sel_registerName(b"sharedWorkspace"),
                "sel_front": objc.sel_registerName(b"frontmostApplication"),
                "sel_pid": objc.sel_registerName(b"processIdentifier"),
                "sel_name": objc.sel_registerName(b"localizedName"),
                "sel_utf8": objc.sel_registerName(b"UTF8String"),
                "k_pid": ctypes.c_void_p.in_dll(cg, "kCGWindowOwnerPID").value,
                "k_layer": ctypes.c_void_p.in_dll(cg, "kCGWindowLayer").value,
                "k_owner": ctypes.c_void_p.in_dll(cg, "kCGWindowOwnerName").value,
                "k_title": ctypes.c_void_p.in_dll(cg, "kCGWindowName").value,
                "k_ax_focused_win": cf.CFStringCreateWithCString(None, b"AXFocusedWindow", 0x08000100),
                "k_ax_title": cf.CFStringCreateWithCString(None, b"AXTitle", 0x08000100),
            })
        except Exception:
            _mac_state["ok"] = False
        return _mac_state

    def _cf_str(cf, ptr) -> str:
        if not ptr:
            return ""
        buf = ctypes.create_string_buffer(1024)
        if cf.CFStringGetCString(ptr, buf, 1024, 0x08000100):  # kCFStringEncodingUTF8
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def _cf_int(cf, ptr) -> int | None:
        if not ptr:
            return None
        val = ctypes.c_int32(0)
        if cf.CFNumberGetValue(ptr, 3, ctypes.byref(val)):  # kCFNumberSInt32Type
            return int(val.value)
        return None

    def _frontmost_app_info() -> tuple[int, str]:
        st = _init_mac_ctypes()
        if not st.get("ok"):
            return 0, ""
        objc = st["objc"]
        pool = objc.objc_autoreleasePoolPush()
        try:
            ws = st["msg_id"](st["cls_workspace"], st["sel_shared"])
            if not ws:
                return 0, ""
            app = st["msg_id"](ws, st["sel_front"])
            if not app:
                return 0, ""
            pid = int(st["msg_int32"](app, st["sel_pid"]) or 0)
            ns_name = st["msg_id"](app, st["sel_name"])
            name = ""
            if ns_name:
                raw = st["msg_cstr"](ns_name, st["sel_utf8"])
                if raw:
                    name = raw.decode("utf-8", errors="replace")
            return pid, name
        finally:
            objc.objc_autoreleasePoolPop(pool)

    def _osascript(script: str, check: bool = True) -> str:
        p = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=5)
        if check and p.returncode != 0:
            err = (p.stderr or p.stdout or "").strip()
            if "not allowed" in err.lower() or "1002" in err or "assistive" in err.lower():
                raise RuntimeError(
                    "macOS Accessibility permission is required to type into other apps. "
                    "Enable Terminal / Python in System Settings -> Privacy & Security -> Accessibility."
                )
            raise RuntimeError(f"osascript failed (exit {p.returncode}): {err}")
        return p.stdout.strip()

    def type_text(text: str, delay: float):
        # AppleScript keystroke handles Unicode cleanly without extra dependencies
        clean = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
        esc = clean.replace("\\", "\\\\").replace('"', '\\"')
        _osascript(f'tell application "System Events" to keystroke "{esc}"')
        if delay > 0:
            time.sleep(delay)

    def backspace(n: int, delay: float):
        if n <= 0:
            return
        script = (
            'tell application "System Events"\n'
            f'  repeat {int(n)} times\n'
            '    key code 51\n'
            '  end repeat\n'
            'end tell'
        )
        _osascript(script)
        if delay > 0:
            time.sleep(delay)

    def front_pid() -> int:
        try:
            pid, _ = _frontmost_app_info()
            if pid > 0:
                return pid
            st = _init_mac_ctypes()
            if not st.get("ok"):
                return 0
            cg, cf = st["cg"], st["cf"]
            arr = cg.CGWindowListCopyWindowInfo((1 << 0) | (1 << 4), 0)
            if not arr:
                return 0
            try:
                for i in range(cf.CFArrayGetCount(arr)):
                    d = cf.CFArrayGetValueAtIndex(arr, i)
                    layer = _cf_int(cf, cf.CFDictionaryGetValue(d, st["k_layer"]))
                    if layer != 0:
                        continue
                    wpid = _cf_int(cf, cf.CFDictionaryGetValue(d, st["k_pid"]))
                    if wpid and wpid > 0:
                        return wpid
            finally:
                cf.CFRelease(arr)
        except Exception:
            pass
        return 0

    def _ax_focused_window_title(st: dict, pid: int) -> str:
        """Read focused window title via macOS Accessibility API (works without Screen Recording)."""
        if pid <= 0 or not st.get("k_ax_focused_win") or not st.get("k_ax_title"):
            return ""
        ax, cf = st["ax"], st["cf"]
        if not ax.AXIsProcessTrusted():
            return ""
        app_el = ax.AXUIElementCreateApplication(pid)
        if not app_el:
            return ""
        try:
            win_el = ctypes.c_void_p()
            if ax.AXUIElementCopyAttributeValue(app_el, st["k_ax_focused_win"], ctypes.byref(win_el)) != 0 or not win_el.value:
                return ""
            try:
                title_ref = ctypes.c_void_p()
                if ax.AXUIElementCopyAttributeValue(win_el.value, st["k_ax_title"], ctypes.byref(title_ref)) != 0 or not title_ref.value:
                    return ""
                try:
                    return _cf_str(cf, title_ref.value)
                finally:
                    cf.CFRelease(title_ref.value)
            finally:
                cf.CFRelease(win_el.value)
        finally:
            cf.CFRelease(app_el)

    def front_title() -> str:
        try:
            st = _init_mac_ctypes()
            if st.get("ok"):
                pid, owner_fallback = _frontmost_app_info()
                cg, cf = st["cg"], st["cf"]
                owner = owner_fallback
                wname = ""
                arr = cg.CGWindowListCopyWindowInfo((1 << 0) | (1 << 4), 0)
                if arr:
                    try:
                        for i in range(cf.CFArrayGetCount(arr)):
                            d = cf.CFArrayGetValueAtIndex(arr, i)
                            layer = _cf_int(cf, cf.CFDictionaryGetValue(d, st["k_layer"]))
                            if layer != 0:
                                continue
                            wpid = _cf_int(cf, cf.CFDictionaryGetValue(d, st["k_pid"]))
                            if pid and wpid != pid:
                                continue
                            owner = _cf_str(cf, cf.CFDictionaryGetValue(d, st["k_owner"])) or owner_fallback
                            wname = _cf_str(cf, cf.CFDictionaryGetValue(d, st["k_title"]))
                            break
                    finally:
                        cf.CFRelease(arr)
                if not wname and pid > 0:
                    wname = _ax_focused_window_title(st, pid)
                if owner and wname:
                    return f"{owner} - {wname}"
                if owner or wname:
                    return owner or wname
                raise RuntimeError("No frontmost window metadata")
        except Exception:
            script = (
                'tell application "System Events"\n'
                '  set p to first application process whose frontmost is true\n'
                '  set n to name of p\n'
                '  try\n'
                '    set w to name of front window of p\n'
                '    return n & " - " & w\n'
                '  on error\n'
                '    return n\n'
                '  end try\n'
                'end tell'
            )
            return _osascript(script, check=False)
        return ""

    def front_window_id() -> int:
        return front_pid()

    def last_input_tick() -> int:
        return 0

    def check_accessibility() -> bool:
        try:
            st = _init_mac_ctypes()
            if st.get("ok") and st.get("ax"):
                return bool(st["ax"].AXIsProcessTrusted())
            lib = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
            fn = lib.AXIsProcessTrusted
            fn.argtypes = []
            fn.restype = ctypes.c_bool
            return bool(fn())
        except Exception:
            return True

else:
    def type_text(text: str, delay: float):
        raise RuntimeError(f"OS typing is not supported on {sys.platform} yet.")

    def backspace(n: int, delay: float):
        raise RuntimeError(f"OS typing is not supported on {sys.platform} yet.")

    def front_title() -> str:
        return ""

    def front_pid() -> int:
        return 0

    def front_window_id() -> int:
        return 0

    def last_input_tick() -> int:
        return 0

    def check_accessibility() -> bool:
        return True


def form(text: str, plain: bool) -> str:
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "..."}))
    if plain:
        text = " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower()).split())
    return text.strip()


BLOCKED_WINDOW_TITLES = ("silently", "silent typing test", "silent speech practice")


def allowed_window(title: str, windows: list[str], allow_all: bool, own_pids=None) -> bool:
    pid = front_pid()
    if sys.platform == "darwin" and pid == 0 and not (title or "").strip():
        return False
    if own_pids and pid and pid in own_pids:
        return False
    low = (title or "").lower()
    if any(b in low for b in BLOCKED_WINDOW_TITLES):
        return False
    if allow_all:
        return True
    return any(w in low for w in windows)


async def run(args):
    from websockets.asyncio.client import connect

    windows = [w.lower() for w in (args.window or SITES)]
    tail = None
    while True:
        try:
            async with connect(f"ws://127.0.0.1:{args.port}/ui") as ws:
                target = "ANY active window (except Silently)" if args.all else ", ".join(windows)
                print(f"Connected to Silently. Typing into: {target}", flush=True)
                async for raw in ws:
                    ev = json.loads(raw)
                    kind = ev.get("type")
                    if kind in ("heard", "say_again") and ev.get("text"):
                        text = form(ev["text"], args.plain)
                        title = front_title()
                        if not text:
                            continue
                        if not allowed_window(title, windows, args.all):
                            print(f"  not typed (foreground is {title!r}): {text}", flush=True)
                            tail = None
                            continue
                        try:
                            type_text(text + " ", args.delay)
                        except Exception as e:
                            print(f"  typing failed: {e}", file=sys.stderr, flush=True)
                            tail = None
                            continue
                        time.sleep(0.04)
                        tail = {
                            "id": ev.get("id"),
                            "text": text,
                            "hwnd_id": front_window_id(),
                            "win_title": front_title(),
                            "input_tick": last_input_tick(),
                        }
                        print(f"  typed: {text}", flush=True)
                    elif kind == "revised" and tail and ev.get("id") == tail["id"] and not args.first_only:
                        new = form(ev.get("text", ""), args.plain)
                        if new == tail["text"]:
                            continue
                        cur_title = front_title()
                        cur_hwnd = front_window_id()
                        if (
                            not allowed_window(cur_title, windows, args.all)
                            or cur_hwnd != tail.get("hwnd_id")
                            or cur_title != tail.get("win_title")
                            or (sys.platform == "win32" and ((last_input_tick() - tail.get("input_tick", 0)) & 0xFFFFFFFF) > 50)
                        ):
                            tail = None
                            continue
                        old = tail["text"] + " "
                        keep = 0
                        while keep < min(len(old), len(new)) and old[keep] == new[keep]:
                            keep += 1
                        try:
                            backspace(len(old) - keep, args.delay)
                            type_text(new[keep:] + (" " if new else ""), args.delay)
                        except Exception as e:
                            print(f"  revision typing failed: {e}", file=sys.stderr, flush=True)
                            tail = None
                            continue
                        print(f"  revised: {tail['text']} -> {new}", flush=True)
                        tail["text"] = new
                        time.sleep(0.04)
                        tail["input_tick"] = last_input_tick()
        except Exception as e:
            print(f"  (waiting for Silently on port {args.port}: {e})", flush=True)
            tail = None
            await asyncio.sleep(2)


def main():
    if sys.platform not in ("win32", "darwin"):
        sys.exit(f"silently typer supports Windows and macOS (detected {sys.platform}).")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Type Silently speech into any window (Windows & macOS).")
    ap.add_argument("--all", action="store_true", help="type into any foreground app (except Silently itself)")
    ap.add_argument("--window", action="append", help="type only when foreground window title matches (repeatable)")
    ap.add_argument("--plain", action="store_true", help="lowercase, no punctuation")
    ap.add_argument("--first-only", action="store_true", help="don't backspace/retype on Claude revision")
    ap.add_argument("--delay", type=float, default=0.008, help="seconds between keystrokes (default 0.008)")
    ap.add_argument("--port", type=int, default=8790)
    try:
        asyncio.run(run(ap.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
