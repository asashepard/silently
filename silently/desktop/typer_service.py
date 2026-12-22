"""Embedded desktop live-session bridge, global auto-typer, and push-to-talk hotkey monitor."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
import sys
import threading
import time
from typing import Callable, Iterable

from silently import config
from silently.demo import typer as _typer

VALID_HOTKEYS = ("ralt", "ctrl_space", "off")

if sys.platform == "win32":
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetAsyncKeyState.restype = wintypes.SHORT

    def _is_hotkey_down(hotkey: str) -> bool:
        try:
            if hotkey == "ralt":
                return bool(_user32.GetAsyncKeyState(0xA5) & 0x8000)
            if hotkey == "ctrl_space":
                return bool(_user32.GetAsyncKeyState(0x11) & 0x8000) and bool(_user32.GetAsyncKeyState(0x20) & 0x8000)
        except Exception:
            return False
        return False

    def _is_modifier_down() -> bool:
        try:
            for vk in (0x11, 0x12, 0x5B, 0x5C):
                if _user32.GetAsyncKeyState(vk) & 0x8000:
                    return True
        except Exception:
            return False
        return False

elif sys.platform == "darwin":
    _cg_fn = None
    _cg_checked = False

    def _cg_key_state():
        global _cg_fn, _cg_checked
        if not _cg_checked:
            _cg_checked = True
            try:
                lib = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
                fn = lib.CGEventSourceKeyState
                fn.argtypes = [ctypes.c_int32, ctypes.c_uint16]
                fn.restype = ctypes.c_bool
                _cg_fn = fn
            except Exception:
                _cg_fn = None
        return _cg_fn

    def _is_hotkey_down(hotkey: str) -> bool:
        fn = _cg_key_state()
        if fn is None:
            return False
        try:
            if hotkey == "ralt":
                return bool(fn(1, 61))
            if hotkey == "ctrl_space":
                return (bool(fn(1, 59)) or bool(fn(1, 62))) and bool(fn(1, 49))
        except Exception:
            return False
        return False

    def _is_modifier_down() -> bool:
        return False

else:
    def _is_hotkey_down(hotkey: str) -> bool:
        return False

    def _is_modifier_down() -> bool:
        return False


def _is_typing_test_foreground() -> bool:
    try:
        title = (_typer.front_title() or "").lower()
    except Exception:
        return False
    return (
        "silently \u00b7 typing test" in title
        or "silently \u00b7 speech practice" in title
        or "silent typing test" in title
        or "silent speech practice" in title
    )


class HotkeyMonitor:
    """Polls a global push-to-talk hotkey at 25 ms with debounce and tap cancellation."""

    POLL_INTERVAL = 0.025
    DEBOUNCE_S = 0.060
    MIN_HOLD_S = 0.350

    def __init__(
        self,
        get_hotkey: Callable[[], str],
        is_connected: Callable[[], bool],
        send_hold: Callable[[bool, bool], None],
        on_holding_change: Callable[[bool], None],
        is_blocked_window: Callable[[], bool] = _is_typing_test_foreground,
        key_down_fn: Callable[[str], bool] = _is_hotkey_down,
    ):
        self._get_hotkey = get_hotkey
        self._is_connected = is_connected
        self._send_hold = send_hold
        self._on_holding_change = on_holding_change
        self._is_blocked_window = is_blocked_window
        self._key_down = key_down_fn

        self._press_seen_at: float | None = None
        self._edge_blocked = False
        self._active_hold = False
        self._active_hotkey = ""
        self._hold_started_at = 0.0

    @property
    def active(self) -> bool:
        return self._active_hold

    def poll_once(self, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        hotkey = self._get_hotkey()
        connected = self._is_connected()

        if self._active_hold:
            should_release = (
                not connected
                or hotkey != self._active_hotkey
                or not self._key_down(self._active_hotkey)
            )
            if should_release:
                held_s = t - self._hold_started_at
                cancel = held_s < self.MIN_HOLD_S
                self._active_hold = False
                self._active_hotkey = ""
                self._press_seen_at = None
                self._edge_blocked = False
                self._on_holding_change(False)
                if connected:
                    self._send_hold(False, cancel)
            return

        if not connected or hotkey == "off":
            self._press_seen_at = None
            self._edge_blocked = False
            return

        raw = self._key_down(hotkey)
        if not raw:
            self._press_seen_at = None
            self._edge_blocked = False
            return

        if self._edge_blocked:
            return

        if self._press_seen_at is None:
            # Check foreground window ONLY on key-down edge (never while idle)
            if self._is_blocked_window():
                self._edge_blocked = True
                return
            self._press_seen_at = t
        elif t - self._press_seen_at >= self.DEBOUNCE_S:
            self._active_hold = True
            self._active_hotkey = hotkey
            self._hold_started_at = t
            self._on_holding_change(True)
            self._send_hold(True, False)

    def release_if_held(self, now: float | None = None) -> None:
        if not self._active_hold:
            return
        t = time.monotonic() if now is None else now
        held_s = t - self._hold_started_at
        cancel = held_s < self.MIN_HOLD_S
        self._active_hold = False
        self._active_hotkey = ""
        self._press_seen_at = None
        self._edge_blocked = False
        self._on_holding_change(False)
        if self._is_connected():
            self._send_hold(False, cancel)


class DesktopBridge:
    """Connects to the live WebSocket (/ui), types recognized speech, and drives global PTT."""

    def __init__(
        self,
        live_port: int = 8790,
        on_state_change: Callable[[dict], None] | None = None,
        own_pids_provider: Callable[[], Iterable[int]] | None = None,
        type_delay: float = 0.008,
    ):
        self.live_port = int(live_port)
        self.type_delay = float(type_delay)
        self._own_pids_provider = own_pids_provider

        self._lock = threading.RLock()
        self._listeners: list[Callable[[dict], None]] = []
        if on_state_change is not None:
            self._listeners.append(on_state_change)

        cfg = config.load()
        self._typer_enabled = bool(cfg.get("typer_enabled", True))
        self._typer_plain = bool(cfg.get("typer_plain", False))
        self._pill_enabled = bool(cfg.get("pill_enabled", True))
        hk = str(cfg.get("ptt_hotkey", "ralt") or "ralt")
        self._ptt_hotkey = hk if hk in VALID_HOTKEYS else "ralt"

        self._connected = False
        self._running = False
        self._paused = True
        self._handsfree = True
        self._holding = False
        self._speaking = False
        self._reading = False
        self._level = 0.0
        self._last_text = ""
        self._last_text_at = 0.0
        self._last_text_id = None
        self._last_error = ""
        self._band: dict = {}
        init_eng = str(cfg.get("recognition_engine") or "personal").strip().lower()
        self._engine: str = init_eng if init_eng in ("fast", "personal") else "personal"
        init_style = str(cfg.get("speech_style") or "whisper").strip().lower()
        self._speech_style: str = init_style if init_style in ("whisper", "dysphonic", "silent", "custom") else "whisper"
        self._accessibility_ok = _typer.check_accessibility()
        self._last_level_notify = 0.0
        self._auto_started_conn = False

        self._started = False
        self._stop_event = threading.Event()
        self._ws_thread: threading.Thread | None = None
        self._hotkey_thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws_task: asyncio.Task | None = None
        self._ws = None

        self._tail: dict | None = None
        self._type_executor: ThreadPoolExecutor | None = None

        self.hotkey_monitor = HotkeyMonitor(
            get_hotkey=self._get_ptt_hotkey,
            is_connected=self._is_connected,
            send_hold=self._send_hold_msg,
            on_holding_change=self._set_holding,
        )

    def set_own_pids_provider(self, provider: Callable[[], Iterable[int]] | None) -> None:
        with self._lock:
            self._own_pids_provider = provider

    def _get_own_pids(self) -> set[int]:
        pids = {os.getpid()}
        with self._lock:
            provider = self._own_pids_provider
        if provider is not None:
            try:
                for p in provider() or ():
                    if p:
                        pids.add(int(p))
            except Exception:
                pass
        return pids

    def _get_ptt_hotkey(self) -> str:
        with self._lock:
            return self._ptt_hotkey

    def _is_connected(self) -> bool:
        with self._lock:
            return self._connected and self._ws is not None

    @property
    def connected(self) -> bool:
        return self._is_connected()

    def _set_holding(self, down: bool) -> None:
        with self._lock:
            self._holding = bool(down)
        self._notify()

    def _send_hold_msg(self, down: bool, cancel: bool = False) -> None:
        msg: dict = {"type": "hold", "down": bool(down)}
        if not down and cancel:
            msg["cancel"] = True
        self._send_ws(msg)

    def add_listener(self, cb: Callable[[dict], None]) -> None:
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def _phase_locked(self) -> str:
        if not self._connected:
            return "offline"
        if self._reading:
            return "reading"
        if self._holding or self._speaking:
            return "holding"
        if self._running and self._handsfree and not self._paused:
            return "listening"
        return "paused"

    def status(self) -> dict:
        now = time.monotonic()
        if now - getattr(self, "_acc_checked_mono", -10.0) >= 2.0:
            acc = _typer.check_accessibility()
            with self._lock:
                self._accessibility_ok = acc
                self._acc_checked_mono = now
        with self._lock:
            return {
                "connected": self._connected,
                "running": self._running,
                "paused": self._paused,
                "handsfree": self._handsfree,
                "phase": self._phase_locked(),
                "level": round(self._level, 3),
                "last_text": self._last_text,
                "last_text_at": self._last_text_at,
                "typer_enabled": self._typer_enabled,
                "typer_plain": self._typer_plain,
                "pill_enabled": self._pill_enabled,
                "ptt_hotkey": self._ptt_hotkey,
                "accessibility_ok": self._accessibility_ok,
                "last_error": self._last_error,
                "band": dict(self._band),
                "engine": self._engine,
                "speech_style": self._speech_style,
            }

    def _notify(self) -> None:
        st = self.status()
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(dict(st))
            except Exception:
                pass

    def reload_config(self) -> dict:
        cfg = config.load()
        with self._lock:
            self._typer_enabled = bool(cfg.get("typer_enabled", True))
            self._typer_plain = bool(cfg.get("typer_plain", False))
            self._pill_enabled = bool(cfg.get("pill_enabled", True))
            hk = str(cfg.get("ptt_hotkey", "ralt") or "ralt")
            if hk in VALID_HOTKEYS:
                self._ptt_hotkey = hk
            if not self._connected:
                eng = str(cfg.get("recognition_engine") or "").strip().lower()
                if eng in ("fast", "personal"):
                    self._engine = eng
                style = str(cfg.get("speech_style") or "").strip().lower()
                if style in ("whisper", "dysphonic", "silent", "custom"):
                    self._speech_style = style
        self._notify()
        return self.status()

    def update_settings(
        self,
        *,
        typer_enabled: bool | None = None,
        typer_plain: bool | None = None,
        pill_enabled: bool | None = None,
        ptt_hotkey: str | None = None,
        handsfree: bool | None = None,
    ) -> dict:
        updates: dict = {}
        if typer_enabled is not None:
            updates["typer_enabled"] = bool(typer_enabled)
        if typer_plain is not None:
            updates["typer_plain"] = bool(typer_plain)
        if pill_enabled is not None:
            updates["pill_enabled"] = bool(pill_enabled)
        if ptt_hotkey is not None:
            if ptt_hotkey not in VALID_HOTKEYS:
                raise ValueError(f"Invalid ptt_hotkey: {ptt_hotkey!r}")
            updates["ptt_hotkey"] = ptt_hotkey

        if updates:
            config.save(updates)
            with self._lock:
                if "typer_enabled" in updates:
                    self._typer_enabled = updates["typer_enabled"]
                if "typer_plain" in updates:
                    self._typer_plain = updates["typer_plain"]
                if "pill_enabled" in updates:
                    self._pill_enabled = updates["pill_enabled"]
                if "ptt_hotkey" in updates:
                    self._ptt_hotkey = updates["ptt_hotkey"]

        if handsfree is not None:
            hf = bool(handsfree)
            with self._lock:
                connected = self._connected
                running = self._running
            if connected:
                if not running:
                    self._send_ws({"type": "start", "handsfree": hf})
                else:
                    self._send_ws({"type": "handsfree", "on": hf})

        self._notify()
        return self.status()

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop_event.clear()
            if self._type_executor is None:
                self._type_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="silently-typer")
            self._ws_thread = threading.Thread(target=self._run_ws_thread, daemon=True, name="silently-desktop-ws")
            self._hotkey_thread = threading.Thread(target=self._run_hotkey_thread, daemon=True, name="silently-desktop-hotkey")
            self._ws_thread.start()
            self._hotkey_thread.start()

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._started = False
            self._stop_event.set()
            ws_thread = self._ws_thread
            hk_thread = self._hotkey_thread
            loop = self._loop
            ws = self._ws
            executor = self._type_executor
            self._type_executor = None

        self.hotkey_monitor.release_if_held()

        if loop is not None and not loop.is_closed():
            if ws is not None:
                try:
                    asyncio.run_coroutine_threadsafe(ws.close(), loop)
                except Exception:
                    pass
            with self._lock:
                ws_task = self._ws_task
            if ws_task is not None:
                try:
                    loop.call_soon_threadsafe(ws_task.cancel)
                except Exception:
                    pass

        if hk_thread is not None and hk_thread.is_alive():
            hk_thread.join(timeout=1.0)
        if ws_thread is not None and ws_thread.is_alive():
            ws_thread.join(timeout=1.5)
        if executor is not None:
            executor.shutdown(wait=False)

        with self._lock:
            self._ws_thread = None
            self._hotkey_thread = None
            self._ws = None
            self._connected = False
            self._running = False
            self._paused = True
            self._holding = False
            self._speaking = False
            self._reading = False
            self._level = 0.0
            self._band = {}
        self._notify()

    def send_ws(self, payload: dict) -> bool:
        """Thread-safely dispatch a JSON command to the active local live WebSocket server."""
        with self._lock:
            loop = self._loop
            ws = self._ws
        if loop is None or ws is None or loop.is_closed():
            return False
        try:
            msg = json.dumps(payload, ensure_ascii=False)
            asyncio.run_coroutine_threadsafe(ws.send(msg), loop)
            return True
        except Exception:
            return False

    def _send_ws(self, payload: dict) -> bool:
        return self.send_ws(payload)

    def _run_hotkey_thread(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.hotkey_monitor.poll_once()
            except Exception:
                pass
            self._stop_event.wait(self.hotkey_monitor.POLL_INTERVAL)

    def _run_ws_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        task = loop.create_task(self._ws_loop())
        with self._lock:
            self._loop = loop
            self._ws_task = task
        try:
            loop.run_until_complete(task)
        except (asyncio.CancelledError, Exception):
            pass
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()
            except Exception:
                pass
            with self._lock:
                if self._loop is loop:
                    self._loop = None
                    self._ws_task = None

    async def _ws_loop(self) -> None:
        from websockets.asyncio.client import connect

        url = f"ws://127.0.0.1:{self.live_port}/ui"
        while not self._stop_event.is_set():
            try:
                async with connect(url, open_timeout=3.0, close_timeout=1.0) as ws:
                    with self._lock:
                        self._ws = ws
                        self._connected = True
                        self._auto_started_conn = False
                        self._last_error = ""
                    self._notify()

                    async for raw in ws:
                        if self._stop_event.is_set():
                            break
                        try:
                            ev = json.loads(raw)
                        except Exception:
                            continue
                        await self._handle_event(ev, ws)
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            finally:
                self.hotkey_monitor.release_if_held()
                was_connected = False
                with self._lock:
                    was_connected = self._connected
                    self._ws = None
                    self._connected = False
                    self._running = False
                    self._paused = True
                    self._holding = False
                    self._speaking = False
                    self._reading = False
                    self._level = 0.0
                    self._band = {}
                if was_connected:
                    self._notify()

            if self._stop_event.is_set():
                break
            await asyncio.sleep(1.0)

    def _update_mode_fields_locked(self, ev: dict) -> bool:
        changed = False
        settings = ev.get("settings") if isinstance(ev.get("settings"), dict) else {}
        eng = ev.get("engine") or settings.get("engine")
        if isinstance(eng, str):
            eng_clean = eng.strip().lower()
            if eng_clean in ("fast", "personal") and eng_clean != self._engine:
                self._engine = eng_clean
                changed = True
        style = ev.get("speech_style") or settings.get("speech_style")
        if isinstance(style, str):
            style_clean = style.strip().lower()
            if style_clean in ("whisper", "dysphonic", "silent", "custom") and style_clean != self._speech_style:
                self._speech_style = style_clean
                changed = True
        return changed

    async def _handle_event(self, ev: dict, ws) -> None:
        kind = ev.get("type")
        if kind == "band":
            band_data = {k: v for k, v in ev.items() if k != "type"}
            with self._lock:
                self._band = band_data
            self._notify()
            return

        if kind == "settings":
            with self._lock:
                self._update_mode_fields_locked(ev)
                settings = ev.get("settings") if isinstance(ev.get("settings"), dict) else {}
                if "handsfree" in settings:
                    hf = bool(settings["handsfree"])
                    self._handsfree = hf
                    self._paused = not hf
            self._notify()
            return

        if kind == "cost":
            with self._lock:
                changed = self._update_mode_fields_locked(ev)
            if changed:
                self._notify()
            return

        if kind == "hello":
            should_autostart = False
            autostart_hf = True
            with self._lock:
                self._connected = True
                self._running = bool(ev.get("running", False))
                self._handsfree = bool(ev.get("handsfree", True))
                self._paused = bool(ev.get("paused", not self._handsfree))
                self._speaking = False
                self._reading = False
                self._holding = False
                self._level = 0.0
                self._update_mode_fields_locked(ev)
                if not self._running and not self._paused and not self._auto_started_conn:
                    self._auto_started_conn = True
                    should_autostart = True
                    autostart_hf = self._handsfree
            if should_autostart:
                try:
                    await ws.send(json.dumps({"type": "start", "handsfree": autostart_hf}))
                except Exception:
                    pass
            self._notify()
            return

        if kind == "started":
            with self._lock:
                self._running = True
                self._paused = not self._handsfree
                self._speaking = False
                self._reading = False
                self._last_error = ""
                self._update_mode_fields_locked(ev)
            self._notify()
            return

        if kind == "handsfree":
            on = bool(ev.get("on", False))
            with self._lock:
                self._handsfree = on
                self._paused = not on
                if not on and not self._holding:
                    self._speaking = False
            self._notify()
            return

        if kind == "ended":
            with self._lock:
                self._running = False
                self._paused = True
                self._speaking = False
                self._reading = False
                self._holding = False
                self._level = 0.0
            self._notify()
            return

        if kind == "quitting":
            with self._lock:
                self._connected = False
                self._running = False
                self._paused = True
                self._speaking = False
                self._reading = False
                self._holding = False
                self._level = 0.0
                self._band = {}
            self._notify()
            return

        if kind == "listening":
            with self._lock:
                self._speaking = True
                self._reading = False
            self._notify()
            return

        if kind == "sent":
            with self._lock:
                self._speaking = False
                self._holding = False
                self._reading = True
            self._notify()
            return

        if kind == "level":
            above = float(ev.get("above", 0.0) or 0.0)
            lvl = max(0.0, min(1.0, above / 20.0))
            now = time.monotonic()
            with self._lock:
                prev = self._level
                self._level = lvl
                should_notify = (lvl != prev or lvl > 0.0) and (now - self._last_level_notify >= 0.055)
                if should_notify:
                    self._last_level_notify = now
            if should_notify:
                self._notify()
            return

        if kind in ("heard", "say_again"):
            text_raw = str(ev.get("text") or "")
            sid = ev.get("id")
            with self._lock:
                self._reading = False
                self._speaking = False
                if text_raw:
                    self._last_text = text_raw
                    self._last_text_at = time.time()
                    self._last_text_id = sid
                do_type = self._typer_enabled and bool(text_raw)
                plain = self._typer_plain
            if do_type:
                self._submit_typing(self._do_type, sid, text_raw, plain)
            elif text_raw:
                self._submit_typing(self._clear_tail)
            self._notify()
            return

        if kind == "revised":
            text_raw = str(ev.get("text") or "")
            sid = ev.get("id")
            with self._lock:
                if sid is not None and sid == self._last_text_id and text_raw:
                    self._last_text = text_raw
                    self._last_text_at = time.time()
                do_type = self._typer_enabled and sid is not None
                plain = self._typer_plain
            if do_type:
                self._submit_typing(self._do_revise, sid, text_raw, plain)
            self._notify()
            return

        if kind in ("dropped", "no_words", "nothing_heard"):
            with self._lock:
                self._reading = False
                self._speaking = False
            self._notify()
            return

        if kind == "error":
            with self._lock:
                self._last_error = str(ev.get("message") or ev.get("text") or "")
            self._notify()
            return

        if kind == "status":
            if ev.get("clear_error") or ev.get("band_ok"):
                with self._lock:
                    had_err = bool(self._last_error)
                    self._last_error = ""
                if had_err:
                    self._notify()
            return

    def _submit_typing(self, fn, *args) -> None:
        with self._lock:
            ex = self._type_executor
        if ex is not None:
            try:
                ex.submit(fn, *args)
            except Exception:
                pass

    def _clear_tail(self) -> None:
        self._tail = None

    def _window_allowed(self, title: str) -> bool:
        pid = _typer.front_pid()
        if sys.platform == "darwin" and pid == 0 and not (title or "").strip():
            return False
        own = self._get_own_pids()
        if pid and pid in own:
            return False
        low = (title or "").lower()
        if any(b in low for b in _typer.BLOCKED_WINDOW_TITLES):
            return False
        return _typer.allowed_window(title, [], True, own_pids=own)

    def _wait_modifiers_clear(self, timeout_s: float = 0.25) -> bool:
        if sys.platform != "win32":
            return True
        deadline = time.monotonic() + timeout_s
        while _is_modifier_down():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.025)
        return True

    def _do_type(self, sid, text_raw: str, plain: bool) -> None:
        text = _typer.form(text_raw, plain)
        if not text:
            self._tail = None
            return
        title = _typer.front_title()
        if not self._window_allowed(title):
            self._tail = None
            return
        if not self._wait_modifiers_clear():
            self._tail = None
            return
        try:
            _typer.type_text(text + " ", self.type_delay)
            time.sleep(0.04)
            self._tail = {
                "id": sid,
                "text": text,
                "hwnd_id": _typer.front_window_id(),
                "win_title": _typer.front_title(),
                "input_tick": _typer.last_input_tick(),
            }
            with self._lock:
                had_err = bool(self._last_error)
                self._last_error = ""
            if had_err:
                self._notify()
        except Exception as e:
            self._tail = None
            with self._lock:
                self._last_error = str(e)
                self._accessibility_ok = _typer.check_accessibility()
            self._notify()

    def _do_revise(self, sid, text_raw: str, plain: bool) -> None:
        if not self._tail or sid != self._tail.get("id"):
            return
        new = _typer.form(text_raw, plain)
        if new == self._tail["text"]:
            return
        cur_title = _typer.front_title()
        cur_hwnd = _typer.front_window_id()
        if not self._window_allowed(cur_title):
            self._tail = None
            return
        if cur_hwnd != self._tail.get("hwnd_id") or cur_title != self._tail.get("win_title"):
            self._tail = None
            return
        if sys.platform == "win32":
            cur_tick = _typer.last_input_tick()
            tail_tick = self._tail.get("input_tick", 0)
            if ((cur_tick - tail_tick) & 0xFFFFFFFF) > 50:
                self._tail = None
                return
        if not self._wait_modifiers_clear():
            self._tail = None
            return
        old = self._tail["text"] + " "
        keep = 0
        while keep < min(len(old), len(new)) and old[keep] == new[keep]:
            keep += 1
        try:
            _typer.backspace(len(old) - keep, self.type_delay)
            _typer.type_text(new[keep:] + (" " if new else ""), self.type_delay)
            self._tail["text"] = new
            time.sleep(0.04)
            self._tail["input_tick"] = _typer.last_input_tick()
            with self._lock:
                had_err = bool(self._last_error)
                self._last_error = ""
            if had_err:
                self._notify()
        except Exception as e:
            self._tail = None
            with self._lock:
                self._last_error = str(e)
                self._accessibility_ok = _typer.check_accessibility()
            self._notify()
