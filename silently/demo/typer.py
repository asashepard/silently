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

    def _send_win(vk=0, scan=0, flags=0):
        events = (_INPUT * 2)()
        for k, up in enumerate((0, _KEYEVENTF_KEYUP)):
            events[k].type = 1
            events[k].ki = _KEYBDINPUT(vk, scan, flags | up, 0, 0)
        if _user32.SendInput(2, events, ctypes.sizeof(_INPUT)) != 2:
            raise ctypes.WinError(ctypes.get_last_error())

    def type_text(text: str, delay: float):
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
        buf = ctypes.create_unicode_buffer(512)
        _user32.GetWindowTextW(hwnd, buf, 512)
        return buf.value

elif sys.platform == "darwin":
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

    def front_title() -> str:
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

else:
    def type_text(text: str, delay: float):
        raise RuntimeError(f"OS typing is not supported on {sys.platform} yet.")

    def backspace(n: int, delay: float):
        raise RuntimeError(f"OS typing is not supported on {sys.platform} yet.")

    def front_title() -> str:
        return ""


def form(text: str, plain: bool) -> str:
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "..."}))
    if plain:
        text = " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower()).split())
    return text.strip()


def allowed_window(title: str, windows: list[str], allow_all: bool) -> bool:
    low = title.lower()
    if allow_all:
        # Don't accidentally type into Silently's own UI or terminal window
        return "silently" not in low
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
                        tail = {"id": ev.get("id"), "text": text}
                        print(f"  typed: {text}", flush=True)
                    elif kind == "revised" and tail and ev.get("id") == tail["id"] and not args.first_only:
                        new = form(ev.get("text", ""), args.plain)
                        if new == tail["text"] or not allowed_window(front_title(), windows, args.all):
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
