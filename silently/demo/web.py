#!/usr/bin/env python3
"""Local web server for Silently: Live, Typing test, and Listen tabs plus phone stage view."""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import webbrowser
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit

from silently import config
from silently.audio_out import AudioPlayer, TTS
from silently.board import Board
from silently.demo import typing_text
from silently.demo.client import METER, auth_token, silent_url, warm
from silently.demo.session import SilentSession, print_event
from silently.paths import SESSIONS_DIR, STATIC_DIR

SILENT_PAGE = os.path.join(STATIC_DIR, "silent.html")
TYPING_PAGE = os.path.join(STATIC_DIR, "typing.html")

LISTEN_VOICE = "Logan"
LISTEN_WAIT = 12


async def serve(args):
    from websockets.asyncio.server import serve as ws_serve
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    board = Board(port=args.port, fake=args.fake, link=args.link, name=args.ble_name)
    board.wait_for_audio()
    for _ in range(30):
        if board.status:
            break
        await asyncio.sleep(0.1)
    print(f"Band: {board.status or '(no status line yet)'}", flush=True)
    board.send(f"g{args.gain}")

    clients = set()
    state = {"session": None, "task": None, "player": None, "paused": False,
             "settings": {"handsfree": True}}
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
        session = SilentSession(
            board, player, emit,
            handsfree=s["handsfree"],
            record=None if args.no_record else SESSIONS_DIR,
            silent=rec_url,
            token=rec_tok,
            memory=args.memory,
        )
        state["session"] = session
        history["ids"] = {}
        listen["waiting"].clear()
        state["paused"] = not s["handsfree"]
        emit({"type": "handsfree", "on": s["handsfree"]})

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
        await ws.send(json.dumps({
            "type": "hello",
            "settings": state["settings"],
            "running": state["session"] is not None,
            "paused": state["paused"],
            "handsfree": state["settings"]["handsfree"],
            "note": args.note,
            "listen": listen["which"],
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
                    await start({k: msg[k] for k in ("handsfree",) if k in msg})
                elif kind == "quit":
                    emit({"type": "quitting"})
                    done.set()
                elif kind == "warm" and not METER.waiting:
                    u, tok = config.active_endpoint(url_override=args.url, token_override=getattr(args, "token", ""))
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
            while True:
                emit(METER.status())
                if n % 5 == 0:
                    mv = re.search(r"batt_mv=(\d+)", board.status or "")
                    if mv:
                        emit({"type": "band", "batt_mv": int(mv.group(1)),
                              "battery": battery_percent(int(mv.group(1)))})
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
    ap = argparse.ArgumentParser(description="Silently local web UI server.")
    ap.add_argument("--web-port", type=int, default=8790)
    ap.add_argument("--url", default="", help="recognizer URL (or SILENTLY_URL / saved config)")
    ap.add_argument("--token", default=os.environ.get("SILENTLY_TOKEN", ""), help="Silently Cloud Bearer token (or SILENTLY_TOKEN / saved config)")
    ap.add_argument("--port", help="board serial port (auto-detected)")
    ap.add_argument("--fake", action="store_true", help="simulated board")
    ap.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    ap.add_argument("--link", choices=("ble", "usb", "auto"), default="ble")
    ap.add_argument("--gain", type=int, default=40)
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
