"""Minimal audio playback queue and Soniox streaming TTS for the Listen tab."""

import asyncio
import base64
import collections
import contextlib
import json
import threading
import time
import uuid

import numpy as np
import websockets

from silently.keys import key

TTS_URL = "wss://tts-rt.soniox.com/tts-websocket"
TTS_MODEL = "tts-rt-v2"
PCM_RATE = 24000
BLOCK = 480  # 20 ms per audio callback


class TTS:
    """Soniox streaming text-to-speech over one persistent WebSocket (~150 ms to first audio)."""

    KEEPALIVE = 15

    def __init__(self):
        self.ws = None
        self.queues = {}
        self.lock = asyncio.Lock()
        self.slots = asyncio.Semaphore(3)
        self.last_sent = time.monotonic()
        self.tasks = []

    async def connect(self):
        async with self.lock:
            if self.ws is None:
                ws = await websockets.connect(
                    TTS_URL,
                    additional_headers={"Authorization": f"Bearer {key('SONIOX_API_KEY')}"},
                    max_size=None,
                    open_timeout=5,
                )
                self.ws, self.last_sent = ws, time.monotonic()
                self.tasks = [asyncio.create_task(self._read(ws)), asyncio.create_task(self._keepalive(ws))]
            return self.ws

    async def close(self):
        for t in self.tasks:
            t.cancel()
        if self.ws is not None:
            await self.ws.close()
            self.ws = None

    async def _keepalive(self, ws):
        while self.ws is ws:
            await asyncio.sleep(3)
            if time.monotonic() - self.last_sent > self.KEEPALIVE:
                try:
                    await ws.send('{"keep_alive": true}')
                    self.last_sent = time.monotonic()
                except Exception:
                    return

    async def _read(self, ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                q = self.queues.get(msg.get("stream_id"))
                if q is not None:
                    q.put_nowait(msg)
        except Exception as e:
            print(f"  [tts] connection closed: {e or type(e).__name__}", flush=True)
        finally:
            if self.ws is ws:
                self.ws = None
            for q in self.queues.values():
                q.put_nowait({"error_code": 0, "error_message": "connection closed", "terminated": True})

    async def stream(self, text: str, voice: str = "Logan", lang: str = "en", speed: float = 1.0):
        """Yield 24 kHz int16 mono PCM chunks as they arrive. Uses bundled Cloud TTS in Cloud mode."""
        from silently.demo.client import cloud_credentials, cloud_tts

        u, tok = cloud_credentials()
        if u and tok:
            pcm = await asyncio.to_thread(cloud_tts, text, voice, lang, speed)
            if pcm:
                yield pcm
            return

        for attempt in range(2):
            got = False
            try:
                async with contextlib.aclosing(self._stream(text, voice, lang, speed)) as pcms:
                    async for pcm in pcms:
                        got = True
                        yield pcm
                return
            except Exception:
                if got or attempt:
                    raise

    async def _stream(self, text: str, voice: str, lang: str, speed: float):
        async with self.slots:
            ws = await self.connect()
            sid = uuid.uuid4().hex
            q = self.queues[sid] = asyncio.Queue()
            done, carry = False, b""
            try:
                await ws.send(json.dumps({
                    "stream_id": sid,
                    "model": TTS_MODEL,
                    "language": lang,
                    "voice": voice,
                    "audio_format": "pcm_s16le",
                    "sample_rate": PCM_RATE,
                    "speed": max(0.7, min(1.3, speed)),
                }))
                await ws.send(json.dumps({"stream_id": sid, "text": text, "text_end": True}))
                self.last_sent = time.monotonic()
                while True:
                    msg = await asyncio.wait_for(q.get(), timeout=8)
                    if msg.get("error_code") is not None:
                        done = done or bool(msg.get("terminated"))
                        raise RuntimeError(f"tts error {msg.get('error_code')}: {msg.get('error_message')}")
                    if msg.get("audio"):
                        pcm = carry + base64.b64decode(msg["audio"])
                        cut = len(pcm) - len(pcm) % 2
                        pcm, carry = pcm[:cut], pcm[cut:]
                        if pcm:
                            yield pcm
                    if msg.get("terminated"):
                        done = True
                        return
            finally:
                self.queues.pop(sid, None)
                if not done and self.ws is ws:
                    try:
                        await ws.send(json.dumps({"stream_id": sid, "cancel": True}))
                    except Exception:
                        pass


class _Clip:
    def __init__(self, sid):
        self.id = sid
        self.parts = collections.deque()
        self.buffered = 0
        self.played = 0
        self.ended = False
        self.markers = []

    def add(self, pcm: bytes):
        x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
        self.parts.append(x)
        self.buffered += len(x)

    def mark(self, fn):
        self.markers.append((self.buffered, fn))

    def close(self):
        self.ended = True

    def read(self, n: int):
        out, got = [], 0
        while got < n and self.parts:
            part = self.parts[0]
            k = min(n - got, len(part))
            out.append(part[:k])
            if k < len(part):
                self.parts[0] = part[k:]
            else:
                self.parts.popleft()
            got += k
        self.played += got
        fire = [fn for pos, fn in self.markers if pos <= self.played]
        if fire:
            self.markers = [(pos, fn) for pos, fn in self.markers if pos > self.played]
        return (np.concatenate(out) if out else np.zeros(0, np.float32)), fire

    def done(self) -> bool:
        return self.ended and self.played >= self.buffered


class AudioPlayer:
    """Sequential 24 kHz mono output stream for speaking recognized sentences aloud."""

    def __init__(self, device=None):
        import sounddevice as sd

        self.lock = threading.Lock()
        self.clips = {}
        self.queue = []
        self.now = None
        self.last_sound = 0.0
        self.stream = sd.OutputStream(
            samplerate=PCM_RATE,
            channels=1,
            dtype="float32",
            device=device,
            blocksize=BLOCK,
            callback=self._callback,
        )
        self.stream.start()

    @staticmethod
    def rescan():
        """Re-enumerate audio devices so a newly connected earbud is picked up."""
        import sounddevice as sd

        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass

    def open(self, sid):
        with self.lock:
            self.clips[sid] = _Clip(sid)
            self.queue.append(sid)

    def add(self, sid, pcm: bytes):
        with self.lock:
            c = self.clips.get(sid)
            if c is not None:
                c.add(pcm)

    def mark(self, sid, fn):
        with self.lock:
            c = self.clips.get(sid)
            if c is not None:
                c.mark(fn)

    def close(self, sid):
        with self.lock:
            c = self.clips.get(sid)
            if c is not None:
                c.close()

    def clear(self):
        with self.lock:
            self.clips.clear()
            self.queue.clear()
            self.now = None

    def busy(self, tail: float = 0.0) -> bool:
        with self.lock:
            active = self.now is not None or bool(self.queue)
        return active or (time.monotonic() - self.last_sound < tail)

    def _callback(self, outdata, frames, _t, _status):
        out = np.zeros(frames, np.float32)
        fire = []
        with self.lock:
            pos = 0
            while pos < frames:
                if self.now is None:
                    while self.queue and self.queue[0] not in self.clips:
                        self.queue.pop(0)
                    if not self.queue:
                        break
                    self.now = self.clips[self.queue.pop(0)]
                chunk, f = self.now.read(frames - pos)
                fire.extend(f)
                if len(chunk):
                    out[pos:pos + len(chunk)] = chunk
                    pos += len(chunk)
                    self.last_sound = time.monotonic()
                if self.now.done():
                    self.clips.pop(self.now.id, None)
                    self.now = None
                elif len(chunk) == 0:
                    break
        outdata[:, 0] = np.clip(out, -1.0, 1.0)
        for fn in fire:
            try:
                fn()
            except Exception:
                pass

    def shutdown(self):
        self.clear()
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
