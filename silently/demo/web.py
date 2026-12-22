#!/usr/bin/env python3
"""Local web server for Silently: Live, Typing test, and Listen tabs plus phone stage view."""

import argparse
import asyncio
import inspect
import json
import os
import re
import sys
import time
import webbrowser
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit

from silently import board as board_mod
from silently import config
from silently.audio_out import AudioPlayer, TTS
from silently.board import Board
from silently.demo import typing_text
from silently.demo.client import METER, auth_token, cloud_credentials, silent_url, warm
from silently.demo.session import SilentSession, print_event
from silently.keys import key
from silently.paths import ASSETS_DIR, SESSIONS_DIR, STATIC_DIR

SILENT_PAGE = os.path.join(STATIC_DIR, "silent.html")
TYPING_PAGE = os.path.join(STATIC_DIR, "typing.html")

LISTEN_VOICE = "Logan"
LISTEN_WAIT = 12
VALID_ENGINES = ("personal", "fast")
VALID_STYLES = ("whisper", "dysphonic", "silent", "custom")
_DEFAULT_STYLE_GAIN = {"whisper": 40, "dysphonic": 52, "silent": 60, "custom": 40}


def _recommended_gain(style: str) -> int:
    fn = getattr(config, "speech_style_defaults", None)
    if callable(fn):
        try:
            d = fn(style)
            if isinstance(d, dict) and "hw_gain" in d:
                return int(d["hw_gain"])
        except Exception:
            pass
    return _DEFAULT_STYLE_GAIN.get(style, 40)


def _band_telemetry(board: Board, gain_fallback: int) -> dict:
    """Return normalized telemetry dict from Board.telemetry() or parse_status/status regex fallback."""
    if hasattr(board, "telemetry"):
        try:
            tel = dict(board.telemetry() or {})
            if "gain" not in tel or tel["gain"] is None:
                tel["gain"] = gain_fallback
            return tel
        except Exception:
            pass
    status = getattr(board, "status", "") or ""
    parse_fn = getattr(board_mod, "parse_status", None)
    batt_fn = getattr(board_mod, "battery_percent", battery_percent)
    tel: dict = {}
    if callable(parse_fn):
        try:
            tel = dict(parse_fn(status) or {})
        except Exception:
            tel = {}
    else:
        for tok in status.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                tel[k] = v
        if "batt_mv" in tel:
            try:
                tel["batt_mv"] = int(tel["batt_mv"])
            except ValueError:
                pass
    if isinstance(tel.get("batt_mv"), int) and tel.get("battery") is None:
        tel["battery"] = batt_fn(tel["batt_mv"])
    if tel.get("gain") is None:
        tel["gain"] = gain_fallback
    if not tel.get("link"):
        tel["link"] = "ble" if getattr(board, "wireless", False) else "usb"
    return tel


def _has_fast_stt() -> bool:
    fn = getattr(config, "has_fast_stt", None)
    if callable(fn):
        try:
            res = fn()
            return bool(res[0]) if isinstance(res, tuple) else bool(res)
        except Exception:
            pass
    u, tok = cloud_credentials()
    if u and tok:
        return True
    return bool(key("SONIOX_API_KEY", required=False))


async def serve(args):
    from websockets.asyncio.server import serve as ws_serve
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    cfg = config.load()
    ble_addr = getattr(args, "ble_address", "") or cfg.get("ble_address", "")
    board_kw = dict(port=args.port, fake=args.fake, link=args.link, name=args.ble_name)
    if ble_addr and "address" in inspect.signature(Board.__init__).parameters:
        board_kw["address"] = ble_addr
    board = Board(**board_kw)
    board.wait_for_audio()
    for _ in range(30):
        if board.status:
            break
        await asyncio.sleep(0.1)
    print(f"Band: {board.status or '(no status line yet)'}", flush=True)
    init_gain = max(0, min(80, int(args.gain)))
    board.send(f"g{init_gain}")

    init_engine = getattr(args, "engine", "") or cfg.get("recognition_engine", "personal")
    if init_engine not in VALID_ENGINES:
        init_engine = "personal"
    init_style = getattr(args, "speech_style", "") or cfg.get("speech_style", "whisper")
    if init_style not in VALID_STYLES:
        init_style = "whisper"

    clients = set()
    state = {"session": None, "task": None, "player": None, "paused": False,
             "settings": {"handsfree": True, "engine": init_engine, "speech_style": init_style, "gain": init_gain}}
    history = {"lines": [], "ids": {}, "next": 0, "clips": {}}
    done = asyncio.Event()
    listen = {"screens": set(), "which": "settled", "waiting": {}, "tts": None, "n": 0}

    async def speak(text: str):
        player = state["player"]
        if not player or not text:
            return
        try:
            if listen["tts"] is None:
                listen["tts"] = TTS()
        except (Exception, SystemExit) as e:
            emit({"type": "error", "text": f"couldn't start TTS: {e or type(e).__name__}"})
            return
        listen["n"] += 1
        sid, loop = f"listen{listen['n']}", asyncio.get_running_loop()
        player.open(sid)
        emit({"type": "speaking", "on": True, "text": text})
        try:
            async for pcm in listen["tts"].stream(text, LISTEN_VOICE, "en"):
                player.add(sid, pcm)
        except (Exception, SystemExit) as e:
            emit({"type": "error", "text": f"couldn't speak it: {e or type(e).__name__}"})
        finally:
            player.mark(sid, lambda: loop.call_soon_threadsafe(emit, {"type": "speaking", "on": False}))
            player.close(sid)

    def to_listeners(event: dict):
        kind = event["type"]
        if not listen["screens"]:
            listen["waiting"].clear()
            return
        if kind in ("heard", "say_again") and event.get("text"):
            if listen["which"] == "first" or event.get("id") is None:
                asyncio.ensure_future(speak(event["text"]))
                return
            listen["waiting"][event["id"]] = event["text"]

            async def fallback(cid=event["id"]):
                await asyncio.sleep(LISTEN_WAIT)
                if cid in listen["waiting"]:
                    await speak(listen["waiting"].pop(cid))
            asyncio.ensure_future(fallback())
        elif kind == "settled" and event["id"] in listen["waiting"]:
            listen["waiting"].pop(event["id"])
            if event["text"]:
                asyncio.ensure_future(speak(event["text"]))

    def remember(event: dict) -> dict:
        kind = event["type"]
        if kind in ("heard", "say_again") and event.get("id") is not None:
            key = history["ids"][event["id"]] = history["next"]
            history["next"] += 1
            if state["session"] is not None:
                history["clips"][key] = (state["session"], event["id"])
                for old in [k for k in history["clips"] if k < key - 199]:
                    del history["clips"][old]
            if event.get("text"):
                history["lines"] = history["lines"][-199:] + [
                    {"id": key, "text": event["text"], "unsure": kind == "say_again"}]
            return {**event, "id": key}
        if kind == "settled" and event["id"] in history["ids"]:
            return {**event, "id": history["ids"][event["id"]]}
        if kind == "revised" and event["id"] in history["ids"]:
            key = history["ids"][event["id"]]
            for line in history["lines"]:
                if line["id"] == key:
                    line.update(text=event["text"], unsure=event["unsure"])
            history["lines"] = [line for line in history["lines"] if line["text"]]
            return {**event, "id": key}
        return event

    def emit(event: dict):
        to_listeners(event)
        event = remember(event)
        if event["type"] not in ("level", "cost", "settled"):
            print_event(event)
        msg = json.dumps(event, ensure_ascii=False)
        for c in list(clients):
            asyncio.ensure_future(_send(c, msg))

    async def _send(c, msg: str):
        try:
            await c.send(msg)
        except Exception:
            clients.discard(c)

    async def start(settings: dict):
        await stop()
        state["settings"].update(settings)
        s = state["settings"]
        if state["player"]:
            state["player"].shutdown()
        AudioPlayer.rescan()
        try:
            player = state["player"] = AudioPlayer(args.device)
        except Exception:
            player = state["player"] = None
        rec_url, rec_tok = config.active_endpoint(url_override=args.url, token_override=getattr(args, "token", ""))
        try:
            session = SilentSession(
                board, player, emit,
                handsfree=s["handsfree"],
                record=None if args.no_record else SESSIONS_DIR,
                silent=rec_url,
                token=rec_tok,
                memory=args.memory,
                engine=s["engine"],
                speech_style=s["speech_style"],
                hw_gain=s["gain"],
            )
        except (Exception, SystemExit) as e:
            emit({"type": "error", "text": str(e)})
            emit({"type": "ended"})
            return
        state["session"] = session
        history["ids"] = {}
        listen["waiting"].clear()
        state["paused"] = not s["handsfree"]
        emit({"type": "handsfree", "on": s["handsfree"]})
        emit({"type": "settings", "settings": dict(s)})

        async def run():
            try:
                await session.run()
            except Exception as e:
                emit({"type": "error", "text": f"session stopped: {e}"})
                emit({"type": "ended"})
            finally:
                if state["session"] is session:
                    state["session"] = None

        state["task"] = asyncio.create_task(run())

    async def stop():
        session, task = state["session"], state["task"]
        if session:
            session.stop()
            try:
                await asyncio.wait_for(task, 5)
            except Exception:
                pass
        state["session"] = state["task"] = None

    async def handler(ws):
        clients.add(ws)
        tel = _band_telemetry(board, state["settings"]["gain"])
        await ws.send(json.dumps({
            "type": "hello",
            "settings": state["settings"],
            "engine": state["settings"]["engine"],
            "speech_style": state["settings"]["speech_style"],
            "gain": state["settings"]["gain"],
            "running": state["session"] is not None,
            "paused": state["paused"],
            "handsfree": state["settings"]["handsfree"],
            "note": args.note,
            "listen": listen["which"],
        }, ensure_ascii=False))
        await ws.send(json.dumps({"type": "band", **tel}, ensure_ascii=False))
        if tel.get("pdm") == "err":
            await ws.send(json.dumps({
                "type": "error",
                "text": "Band microphone error (PDM). Try rebooting the band or toggling power.",
            }, ensure_ascii=False))
        await ws.send(json.dumps({"type": "history", "lines": history["lines"]}, ensure_ascii=False))
        try:
            async for raw in ws:
                msg = json.loads(raw)
                kind, session = msg.get("type"), state["session"]
                if kind == "clear":
                    history["lines"] = []
                    emit({"type": "cleared"})
                elif kind == "start":
                    updates = {k: msg[k] for k in ("handsfree", "engine", "speech_style") if k in msg}
                    if "engine" in updates and updates["engine"] not in VALID_ENGINES:
                        updates.pop("engine")
                    if "speech_style" in updates and updates["speech_style"] not in VALID_STYLES:
                        updates.pop("speech_style")
                    await start(updates)
                elif kind == "quit":
                    emit({"type": "quitting"})
                    done.set()
                elif kind == "warm" and not METER.waiting:
                    if state["settings"]["engine"] != "fast":
                        u, tok = config.active_endpoint(url_override=args.url, token_override=getattr(args, "token", ""))
                        if u:
                            warm(silent_url(u), token=auth_token(tok))
                elif kind == "stop":
                    state["paused"] = True
                    await stop()
                elif kind == "listen":
                    (listen["screens"].add if msg.get("on") else listen["screens"].discard)(ws)
                    if msg.get("which") in ("settled", "first"):
                        listen["which"] = msg["which"]
                        emit({"type": "listen", "which": listen["which"]})
                elif kind == "hold" and session:
                    if msg.get("cancel") and not msg.get("down"):
                        session.cancel_hold()
                    else:
                        await session.hold(bool(msg.get("down")))
                elif kind == "handsfree":
                    state["settings"]["handsfree"] = bool(msg.get("on"))
                    state["paused"] = not state["settings"]["handsfree"]
                    if session:
                        session.handsfree = state["settings"]["handsfree"]
                    emit({"type": "handsfree", "on": state["settings"]["handsfree"]})
                elif kind == "set_engine":
                    eng = str(msg.get("engine", "")).strip().lower()
                    if eng not in VALID_ENGINES:
                        continue
                    if eng == "personal":
                        rec_url, _ = config.active_endpoint(url_override=args.url, token_override=getattr(args, "token", ""))
                        if not rec_url:
                            emit({"type": "error", "text": "Train your personal voice model first to use Personal Mode."})
                            emit({"type": "settings", "settings": dict(state["settings"])})
                            continue
                    elif eng == "fast" and not _has_fast_stt():
                        emit({"type": "error", "text": "Fast Mode needs a Silently Cloud access code (in Setup) or SONIOX_API_KEY."})
                        emit({"type": "settings", "settings": dict(state["settings"])})
                        continue
                    state["settings"]["engine"] = eng
                    config.save({"recognition_engine": eng})
                    emit({"type": "settings", "settings": dict(state["settings"])})
                    if state["session"] is not None:
                        await start({"engine": eng})
                elif kind == "set_speech_style":
                    style = str(msg.get("speech_style") or msg.get("style") or "").strip().lower()
                    if style not in VALID_STYLES:
                        continue
                    state["settings"]["speech_style"] = style
                    cfg_updates = {"speech_style": style}
                    if msg.get("apply_gain"):
                        g = max(0, min(80, _recommended_gain(style)))
                        board.send(f"g{g}")
                        state["settings"]["gain"] = g
                        cfg_updates["hw_gain"] = g
                    config.save(cfg_updates)
                    emit({"type": "settings", "settings": dict(state["settings"])})
                    if msg.get("apply_gain"):
                        g = state["settings"]["gain"]
                        emit({"type": "band", **_band_telemetry(board, g), "gain": g})
                    if state["session"] is not None:
                        await start({"speech_style": style})
                elif kind == "set_gain":
                    try:
                        g = max(0, min(80, int(msg.get("gain", state["settings"]["gain"]))))
                    except (TypeError, ValueError):
                        continue
                    board.send(f"g{g}")
                    state["settings"]["gain"] = g
                    config.save({"hw_gain": g})
                    emit({"type": "settings", "settings": dict(state["settings"])})
                    emit({"type": "band", **_band_telemetry(board, g), "gain": g})
                elif kind == "reboot_band":
                    if hasattr(board, "reboot"):
                        board.reboot()
                    else:
                        board.send("REBOOT!")
                    emit({"type": "status", "text": "Rebooting band..."})
        except Exception:
            pass
        finally:
            clients.discard(ws)
            listen["screens"].discard(ws)

    async def process_request(connection, request):
        path = request.path.split("?")[0]
        host = (request.headers.get("Host") or "").strip().lower()
        if host not in allowed_hosts:
            return Response(403, "Forbidden", Headers([("Content-Type", "text/plain")]), b"Forbidden host\n")
        origin = (request.headers.get("Origin") or "").strip().lower()
        if origin and origin not in valid_http_origins:
            return Response(403, "Forbidden", Headers([("Content-Type", "text/plain")]), b"Forbidden origin\n")
        sec_site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_site:
            sec_mode = (request.headers.get("Sec-Fetch-Mode") or "").strip().lower()
            is_html_nav = path in ("/", "/index.html", "/typing", "/listen") and sec_mode == "navigate"
            allowed_sites = ("none", "same-origin", "same-site") if is_html_nav else ("none", "same-origin")
            if sec_site not in allowed_sites:
                return Response(403, "Forbidden", Headers([("Content-Type", "text/plain")]), b"Cross-site request blocked\n")
        if path == "/__shutdown":
            if request.headers.get("X-Silently-Shutdown") != "1":
                return Response(403, "Forbidden", Headers([("Content-Type", "text/plain")]), b"Forbidden\n")
            emit({"type": "quitting"})
            done.set()
            return Response(200, "OK", Headers([("Content-Type", "application/json"), ("Content-Length", "11")]), b'{"ok":true}')
        if path == "/ui":
            return None
        if path == "/typing/passage":
            topic = parse_qs(urlsplit(request.path).query).get("topic", ["mixed"])[0]
            try:
                body, code = json.dumps({"sentences": await asyncio.to_thread(typing_text.passage, topic)}), 200
            except (Exception, SystemExit) as e:
                body, code = json.dumps({"error": f"{type(e).__name__}: {e}"}), 502
            body = body.encode()
            return Response(code, "OK" if code == 200 else "Bad Gateway",
                            Headers([("Content-Type", "application/json"), ("Content-Length", str(len(body))),
                                     ("Cache-Control", "no-store")]), body)
        m = re.fullmatch(r"/clip/(\d+)\.wav", path)
        if m:
            session, cid = history["clips"].get(int(m.group(1)), (None, None))
            pcm = session.clips.get(cid) if session else None
            if pcm is None:
                return connection.respond(HTTPStatus.NOT_FOUND, "no audio for that line\n")
            body = clip_wav(pcm)
            return Response(200, "OK", Headers([("Content-Type", "audio/wav"), ("Content-Length", str(len(body))),
                                                ("Cache-Control", "no-store")]), body)
        if path == "/favicon.ico":
            ico_path = os.path.join(ASSETS_DIR, "silently.ico")
            if os.path.isfile(ico_path):
                body = open(ico_path, "rb").read()
                return Response(200, "OK", Headers([("Content-Type", "image/x-icon"),
                                                    ("Content-Length", str(len(body))),
                                                    ("Cache-Control", "public, max-age=86400")]), body)
            return Response(204, "No Content", Headers([("Content-Length", "0")]), b"")
        if path in ("/", "/index.html", "/typing"):
            body = open(TYPING_PAGE if path == "/typing" else SILENT_PAGE, "rb").read()
            return Response(200, "OK", Headers([("Content-Type", "text/html; charset=utf-8"),
                                                ("Content-Length", str(len(body))),
                                                ("Cache-Control", "no-store")]), body)
        return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")

    url = f"http://127.0.0.1:{args.web_port}" + ("/?view=verbose" if args.verbose else "")
    phone = tailnet_url(args.web_port)
    allowed_hosts = {f"127.0.0.1:{args.web_port}", f"localhost:{args.web_port}"}
    valid_http_origins = {f"http://127.0.0.1:{args.web_port}", f"http://localhost:{args.web_port}"}
    allowed_origins = [
        f"http://127.0.0.1:{args.web_port}",
        f"http://localhost:{args.web_port}",
        None,  # CLI clients (e.g. `silently typer`) send no Origin header
    ]
    if phone:
        phone_origin = phone.rstrip("/").lower()
        allowed_origins.append(phone.rstrip("/"))
        valid_http_origins.add(phone_origin)
        phone_host = urlsplit(phone_origin).netloc
        if phone_host:
            allowed_hosts.add(phone_host)
    try:
        server = await ws_serve(
            handler,
            "127.0.0.1",
            args.web_port,
            origins=allowed_origins,
            process_request=process_request,
        )
    except OSError:
        board.close()
        sys.exit(f"Port {args.web_port} is taken: silently-web is probably already running. Open {url} or close it first.")

    async with server:
        print(f"Silently page: {url}  (Ctrl+C to quit)", flush=True)
        if phone:
            print(f"Phone stage view (Tailscale): {phone}/?view=stage", flush=True)
        if not args.no_browser:
            webbrowser.open(url)

        async def cost():
            n = 0
            band_stalled = False
            last_pdm = None
            last_power = None
            while True:
                emit({
                    **METER.status(),
                    "engine": state["settings"]["engine"],
                    "speech_style": state["settings"]["speech_style"],
                    "gain": state["settings"]["gain"],
                })
                tel = _band_telemetry(board, state["settings"]["gain"])
                pdm_now = tel.get("pdm")
                power_now = tel.get("power_state")
                state_changed = (pdm_now != last_pdm) or (power_now != last_power)
                if n % 5 == 0 or state_changed:
                    emit({"type": "band", **tel})
                    if pdm_now == "err" and pdm_now != last_pdm:
                        emit({"type": "error", "text": "Band microphone error (PDM). Try rebooting the band or toggling power."})
                    last_pdm = pdm_now
                    last_power = power_now
                if not args.fake and getattr(board, "wireless", False):
                    stale_s = time.monotonic() - board.last_audio
                    if stale_s > 5.0 and not band_stalled:
                        band_stalled = True
                        msg = "Band signal lost. Check that your Silently band is turned on and nearby."
                        emit({"type": "error", "text": msg, "message": msg})
                    elif stale_s <= 2.0 and band_stalled:
                        band_stalled = False
                        emit({"type": "status", "band_ok": True, "clear_error": True, "text": "Band reconnected"})
                n += 1
                await asyncio.sleep(1)

        cost_task = asyncio.ensure_future(cost())
        try:
            await done.wait()
            await asyncio.sleep(0.3)
        finally:
            cost_task.cancel()
            await stop()
            if listen["tts"]:
                await listen["tts"].close()
            if state["player"]:
                state["player"].shutdown()
            board.close()


def clip_wav(pcm) -> bytes:
    """High-passed, level-normalized WAV for the line's play button (saved sessions keep raw audio)."""
    import io
    import wave

    import numpy as np
    from scipy.signal import butter, sosfilt

    x = sosfilt(butter(2, 80, "highpass", fs=16000, output="sos"), pcm.astype(np.float32))
    peak = np.percentile(np.abs(x), 99.9) if len(x) else 0
    x = np.clip(x * (0.5 * 32767 / peak if peak > 0 else 1), -32767, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    return buf.getvalue()


def battery_percent(mv: int) -> int:
    points = [(3300, 0), (3600, 10), (3700, 30), (3800, 55), (3900, 70), (4000, 82), (4100, 92), (4200, 100)]
    if mv <= points[0][0]:
        return 0
    for (v0, p0), (v1, p1) in zip(points, points[1:]):
        if mv <= v1:
            return round(p0 + (p1 - p0) * (mv - v0) / (v1 - v0))
    return 100


def tailnet_url(port: int):
    import shutil
    import subprocess

    exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
    try:
        conf = json.loads(subprocess.run([exe, "serve", "status", "--json"], capture_output=True, text=True,
                                         timeout=5).stdout or "{}")
    except Exception:
        return None
    for host, web in (conf.get("Web") or {}).items():
        if (web.get("Handlers") or {}).get("/", {}).get("Proxy", "").rstrip("/") == f"http://127.0.0.1:{port}":
            return "https://" + host.removesuffix(":443")
    return None


def main():
    cfg = config.load()
    default_engine = cfg.get("recognition_engine", "personal")
    if default_engine not in VALID_ENGINES:
        default_engine = "personal"
    default_style = cfg.get("speech_style", "whisper")
    if default_style not in VALID_STYLES:
        default_style = "whisper"
    default_gain = int(cfg.get("hw_gain", 40))

    ap = argparse.ArgumentParser(description="Silently local web UI server.")
    ap.add_argument("--web-port", type=int, default=8790)
    ap.add_argument("--url", default="", help="recognizer URL (or SILENTLY_URL / saved config)")
    ap.add_argument("--token", default=os.environ.get("SILENTLY_TOKEN", ""), help="Silently Cloud Bearer token (or SILENTLY_TOKEN / saved config)")
    ap.add_argument("--port", help="board serial port (auto-detected)")
    ap.add_argument("--fake", action="store_true", help="simulated board")
    ap.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    ap.add_argument("--ble-address", default="", help="Bluetooth device address override")
    ap.add_argument("--link", choices=("ble", "usb", "auto"), default="ble")
    ap.add_argument("--gain", type=int, default=default_gain)
    ap.add_argument("--engine", choices=VALID_ENGINES, default=default_engine,
                    help="recognition engine: personal (trained model) or fast (Soniox/Cloud STT)")
    ap.add_argument("--speech-style", choices=VALID_STYLES, default=default_style,
                    help="speech style preset: whisper, dysphonic, silent, or custom")
    ap.add_argument("--device", help="sound output device for the Listen tab (default: system default)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    ap.add_argument("--no-record", action="store_true", help="don't save sessions to data/sessions/")
    ap.add_argument("--memory", action="store_true", help="enable experimental speaker memory notes")
    ap.add_argument("--note", default="", help="subtitle line shown under the header")
    ap.add_argument("--verbose", action="store_true", help="show timings, confidence marks, drops, and cost")
    args = ap.parse_args()
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
