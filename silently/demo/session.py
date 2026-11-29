#!/usr/bin/env python3
"""Live silent-speech recognition session (hands-free or hold-to-talk) and session logger."""

import argparse
import asyncio
import itertools
import json
import os
import re
import time
import wave

import numpy as np

from silently.audio_out import AudioPlayer
from silently.board import RATE, Board
from silently.demo.client import PARTIALS, SPECULATE_AFTER, SilentASR, auth_token, noise, silent_url, warm
from silently.detector import HOP, START_DB, TalkDetector
from silently.paths import SESSIONS_DIR

SILENT_PAUSE = 1.0  # seconds of quiet that end a silent-speech sentence
PLAY_TAIL = 1.0     # seconds after playback during which the earbud may still be audible
MIC_BOOST = 8.0     # 18 dB soft-limited boost before recognition


class SessionLog:
    """Saves one live session to data/sessions/<timestamp>_<slug>/ (mic.wav, imu.wav, events.jsonl, info.json)."""

    def __init__(self, root: str, label: str, start_index: int):
        slug = re.sub(r"[^a-z0-9]+", "-", (label or "").lower()).strip("-")[:40] or "session"
        self.folder = base = os.path.join(root, f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}")
        n = 1
        while True:
            try:
                os.makedirs(self.folder)
                break
            except FileExistsError:
                n += 1
                self.folder = f"{base}-{n}"
        self.start = start_index
        self.mic = wave.open(os.path.join(self.folder, "mic.wav"), "wb")
        self.mic.setnchannels(1)
        self.mic.setsampwidth(2)
        self.mic.setframerate(RATE)
        self.imu = None
        self.info = {"label": label, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.events = open(os.path.join(self.folder, "events.jsonl"), "w", encoding="utf-8")
        self.now_index = start_index

    def audio(self, samples: np.ndarray, until: int):
        self.mic.writeframes(np.ascontiguousarray(samples, "<i2").tobytes())
        self.now_index = until

    def motion(self, rows: np.ndarray, first: int, rate: float):
        if self.imu is None:
            self.imu = wave.open(os.path.join(self.folder, "imu.wav"), "wb")
            self.imu.setnchannels(3)
            self.imu.setsampwidth(2)
            self.imu.setframerate(int(round(rate)))
            self.info.update(imu_offset_s=(first - self.start) / RATE, imu_rate=rate)
            self._write_info()
        self.imu.writeframes(np.ascontiguousarray(rows, "<i2").tobytes())

    def event(self, ev: dict, at: int | None = None):
        t = ((at if at is not None else self.now_index) - self.start) / RATE
        self.events.write(json.dumps({"t": round(t, 3), **ev}, ensure_ascii=False) + "\n")
        self.events.flush()

    def _write_info(self):
        with open(os.path.join(self.folder, "info.json"), "w", encoding="utf-8") as f:
            json.dump(self.info, f, ensure_ascii=False, indent=1)

    def close(self):
        self.mic.close()
        if self.imu:
            self.imu.close()
        self.events.close()
        self._write_info()


class SilentSession:
    """Streams audio and IMU from the Silently band, segments silent sentences, and sends them to the recognizer."""

    def __init__(self, board: Board, player: AudioPlayer | None, emit, *, handsfree: bool = True,
                 boost: float = MIC_BOOST, record: str | None = None, label: str = "",
                 silent: str = "", token: str = "", memory: bool = False):
        self.board = board
        self.player = player
        self._emit_out = emit
        self.silent_url = silent_url(silent)
        self.token = auth_token(token)
        if not self.silent_url:
            raise SystemExit("Need --url (or configure Silently Cloud / SILENTLY_URL via `silently setup`).")
        warm(self.silent_url, token=self.token)

        self.memory = None
        if memory:
            from silently.demo.memory import Memory
            self.memory = Memory()

        self.record = record
        self.label = label
        self.log = None
        self.line_ids = itertools.count(1)
        self.clips = {}
        self.handsfree = handsfree
        self.boost = boost
        self.talking = False
        self.sentence = None
        self.detector = TalkDetector(end_pause=SILENT_PAUSE, silent=True)
        self.done = asyncio.Event()

    def emit(self, ev: dict):
        if self.log and ev["type"] != "level":
            self.log.event(ev)
        self._emit_out(ev)

    async def run(self):
        try:
            self.sent = self.board.now()
            if self.record:
                self.log = SessionLog(self.record, self.label, self.sent)
            self.emit({"type": "started", "label": self.label})
            stream = asyncio.create_task(self._stream())
            stop = asyncio.create_task(self.done.wait())
            await asyncio.wait([stream, stop], return_when=asyncio.FIRST_COMPLETED)
            for t in (stream, stop):
                t.cancel()
            if stream.done() and not stream.cancelled() and stream.exception():
                self.emit({"type": "error", "text": f"stream stopped: {stream.exception()}"})
        finally:
            if self.sentence:
                self.sentence["asr"].cancel()
            if self.memory:
                await asyncio.to_thread(self.memory.flush)
            if self.player:
                self.player.clear()
            self.emit({"type": "ended"})
            if self.log:
                self.log.close()
                print(f"  (session saved in {self.log.folder})", flush=True)
                self.log = None

    def stop(self):
        self.done.set()

    async def hold(self, down: bool):
        """Manual push-to-talk (web page hold / Space / Enter)."""
        if down and not (self.sentence and self.sentence["manual"]):
            if self.sentence:
                self.sentence["asr"].cancel()
            self._open(self.board.now(), manual=True)
            self.sentence["down"] = self.talking = True
            self.emit({"type": "listening"})
        elif not down and self.sentence and self.sentence["manual"]:
            self._close(self.board.now(), "button")

    def cancel_hold(self):
        """Short tap let go too soon to be a sentence: drop without sending."""
        if self.sentence and self.sentence["manual"]:
            self._drop("let go too soon")

    def _mic(self, audio: np.ndarray) -> np.ndarray:
        x = audio.astype(np.float32) * self.boost
        return np.clip(24000 * np.tanh(x / 24000), -32768, 32767).astype(np.int16)

    def _open(self, start: int, manual: bool = False):
        asr = SilentASR(self.silent_url, memory=self.memory, token=self.token)
        asr.held = manual
        self.sentence = {"start": start, "fed": start, "asr": asr, "down": False, "manual": manual}

    def _feed(self, until: int):
        s = self.sentence
        if s and until > s["fed"]:
            audio, _ = self.board.audio_between(s["fed"], until)
            s["asr"].feed(self._mic(audio).tobytes())
            s["fed"] = until

    def _close(self, end: int, how: str, mark: int | None = None):
        s, self.sentence = self.sentence, None
        self.talking = False
        now = time.monotonic()
        if s["down"]:
            self.emit({"type": "sent", "how": how})
        s["asr"].feed(self._mic(self.board.audio_between(s["fed"], max(s["fed"], end))[0]).tobytes())
        clip = self.board.audio_between(s["start"], max(s["start"], end))[0]

        def keep(sid):
            self.clips[sid] = clip
            for old in [k for k in self.clips if k <= sid - 200]:
                del self.clips[old]

        if SPECULATE_AFTER:
            s["asr"].finish(mark)
        else:
            s["asr"].finish()

        async def deliver():
            text = await s["asr"].text()
            if self.log and getattr(s["asr"], "answer", None):
                self.log.event({"type": "silent_answer", **{k: v for k, v in s["asr"].answer.items() if k != "wav"}})
            if getattr(s["asr"], "skipped", False):
                self.emit({"type": "dropped", "why": "a newer sentence came first"})
                return
            settle = getattr(s["asr"], "final", None)
            if getattr(s["asr"], "say_again", False):
                sid = next(self.line_ids)
                keep(sid)
                self.emit({"type": "say_again", "text": text, "risk": s["asr"].answer.get("risk"), "id": sid})
                if settle:
                    asyncio.ensure_future(self._settle(settle, sid, text, True))
                return
            if not text:
                if self.log:
                    self.log.event({"type": "no_words", "how": how})
                self.emit({"type": "nothing_heard" if s["manual"] else "no_words"})
                if settle:
                    asyncio.ensure_future(self._settle(settle, None, "", False))
                return
            print(f"  [live] sentence end -> text {time.monotonic() - now:.2f} s", flush=True)
            sid = next(self.line_ids)
            keep(sid)
            self.emit({"type": "heard", "text": text, "id": sid})
            if settle:
                asyncio.ensure_future(self._settle(settle, sid, text, False))

        asyncio.ensure_future(deliver())

    async def _settle(self, final, sid, shown: str, unsure: bool):
        ans = await final
        if not ans:
            return
        if self.log:
            self.log.event({"type": "silent_answer", **ans})
        if sid is None:
            return
        text = "" if noise(ans.get("text", "")) else ans.get("text", "")
        now_unsure = bool(ans.get("say_again")) and bool(text)
        self.emit({"type": "settled", "id": sid, "text": text})
        if text != shown or now_unsure != unsure:
            self.emit({"type": "revised", "id": sid, "text": text, "unsure": now_unsure, "was": shown})

    def _drop(self, why: str):
        s, self.sentence = self.sentence, None
        s["asr"].cancel()
        if s["down"]:
            self.emit({"type": "dropped", "why": why})
        self.talking = False

    async def _stream(self):
        board, det = self.board, self.detector
        base = heard = imu_seen = self.sent
        last_level = 0.0
        was_busy = False
        while True:
            await asyncio.sleep(0.05)
            live = board.now()
            rows, first, rate = board.imu_between(imu_seen, live)
            if len(rows):
                det.feed_imu(rows, int(first) - base, rate)
                imu_seen = int(first + (len(rows) - 1) * RATE / rate) + 1
                if self.log:
                    self.log.motion(rows, int(first), rate)
            audio, _ = board.audio_between(heard, live)
            heard = live
            if self.log:
                self.log.audio(audio, live)
            busy = self.player.busy(PLAY_TAIL) if self.player else False
            if self.log and busy != was_busy:
                self.log.event({"type": "playing" if busy else "quiet"})
            was_busy = busy
            det.learn = not busy
            events = det.feed(audio)
            if time.monotonic() - last_level > 0.1:
                last_level = time.monotonic()
                self.emit({"type": "level", "above": round(det.last_above, 1), "voiced": det.last_voiced,
                           "start_db": START_DB, "talking": self.talking, "playing": busy})
            manual = self.sentence is not None and self.sentence["manual"]
            if manual or not self.handsfree:
                if det.talking:
                    det.reset()
                events = []
            for ev in events:
                at = base + ev[1]
                if self.log:
                    self.log.event({"type": "detector", "kind": ev[0], "how": ev[2] if len(ev) > 2 else None}, at=at)
                if ev[0] == "start":
                    if busy:
                        det.reset()
                    else:
                        self._open(at)
                elif self.sentence is None:
                    pass
                elif ev[0] == "cancel":
                    self._drop({"loud": "too loud for silent speech (moving the band, or talking aloud)",
                                "long": "too long for one sentence (noise running on)",
                                "short": "too short for a sentence (a bump or a breath)"}
                               .get(ev[2] if len(ev) > 2 else None, "sounded like a voice"))
                elif ev[0] == "end":
                    self._close(min(live, at + RATE // 10), "tick-tick" if ev[2] == "click" else "pause",
                                mark=ev[1] // HOP - 1 if ev[2] == "pause" else None)
            s = self.sentence
            if s and s["down"] and s["asr"].partial != s.get("shown"):
                s["shown"] = s["asr"].partial
                self.emit({"type": "partial", "text": s["shown"]})
            if s and not s["manual"] and not s["down"] and s["asr"].heard_words:
                s["down"] = self.talking = True
                self.emit({"type": "listening"})
            self._feed(live)
            if s and det.talking and not s["manual"] and s is self.sentence:
                if PARTIALS and s["down"]:
                    s["asr"].update_partial(det.last_loud)
                if (SPECULATE_AFTER and s["down"]
                        and (det.frame - det.last_loud) * HOP / RATE >= SPECULATE_AFTER
                        and det.would_send()):
                    keep = base + (det.last_loud + 1) * HOP + int(SPECULATE_AFTER * RATE) - s["start"]
                    if keep <= s["fed"] - s["start"]:
                        s["asr"].speculate(det.last_loud, keep)


def print_event(ev: dict):
    kind = ev["type"]
    lines = {
        "started": "Ready. Speak silently and pause, or hold to talk.\n",
        "listening": "  * listening...",
        "sent": f"  - sent ({ev.get('how')})",
        "dropped": f"  o dropped ({ev.get('why')})",
        "heard": f"  heard:   {ev.get('text')}",
        "revised": f"  settled: {ev.get('text')}",
        "nothing_heard": "  (heard nothing; try again)",
        "say_again": f"  SAY AGAIN?  (not sure; best guess: {ev.get('text')})",
        "error": f"  error: {ev.get('text')}",
    }
    if kind in lines:
        print(lines[kind], flush=True)


async def run_cli(args):
    board = Board(port=args.port, fake=args.fake, link=args.link, name=args.ble_name)
    board.wait_for_audio()
    board.send(f"g{args.gain}")
    session = SilentSession(
        board, None, print_event,
        handsfree=not args.enter,
        silent=args.url,
        memory=args.memory,
        record=None if args.no_record else SESSIONS_DIR,
    )
    task = asyncio.create_task(session.run())
    loop = asyncio.get_running_loop()
    try:
        while args.enter and not task.done():
            await loop.run_in_executor(None, input, "[Enter] talk ")
            await session.hold(True)
            await loop.run_in_executor(None, input, "  * listening... speak silently, then [Enter] ")
            await session.hold(False)
        await task
    except (KeyboardInterrupt, EOFError, asyncio.CancelledError):
        session.stop()
    finally:
        board.close()


def main():
    ap = argparse.ArgumentParser(description="Terminal silent-speech session.")
    ap.add_argument("--url", default="", help="recognizer URL (or SILENTLY_URL)")
    ap.add_argument("--port", help="board serial port (auto-detected)")
    ap.add_argument("--fake", action="store_true", help="simulated board")
    ap.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    ap.add_argument("--link", choices=("auto", "usb", "ble"), default="auto")
    ap.add_argument("--gain", type=int, default=40)
    ap.add_argument("--enter", action="store_true", help="use Enter for push-to-talk instead of hands-free")
    ap.add_argument("--no-record", action="store_true", help="don't save session files to data/sessions/")
    ap.add_argument("--memory", action="store_true", help="enable experimental speaker memory notes")
    args = ap.parse_args()
    try:
        asyncio.run(run_cli(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
