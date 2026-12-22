"""
silent_asr.py: the silent-speech recognizer for the live demo, as a drop-in for live/speech.py's WhisperASR.

The recognizer itself runs on a GPU (lab/serve.py on the cluster, or tools/silent_service.py on Modal): this side
collects the sentence's audio while you talk and, when the sentence ends, sends it as one wav and waits for the text.
By default there are no words while you talk, and nothing is prepared during pauses. Two options change that, both off
by default and both needing the service deployed with the same setting (lab/ideas/stream_speed.md has the numbers):

    SILENTLY_SPECULATE=1  decode in the background once the speaker has been quiet for SPECULATE_AFTER s; if the pause then
                        ends the sentence the answer is already on its way (speech going on: that decode is forgotten)
    SILENTLY_PARTIALS=1   every PARTIAL_EVERY s, the words so far that two fast decodes agree on, greyed until the first answer

The service answers {"text", "risk", "say_again", ...}: say_again is true when the confidence model (night 2) puts
the sentence among the least sure ones. Then the sentence is not translated; the page asks you to say it again.
When the service asks Claude about an unsure sentence, its answer comes in two lines: the acoustic pick as soon as
the GPU is done (shown at once) and the settled answer a moment later (SilentASR.final; the page updates the line).

    SILENTLY_URL=https://<you>--silently-recognizer-recognize.modal.run   (or http://localhost:8791)
"""

import asyncio
import base64
import concurrent.futures
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import wave

import numpy as np

RATE = 16000
MIN_SECONDS = 1.0     # shorter clips are hands-free fragments, not sentences (every recorded take is > 2 s)
MIN_CONTRAST = 5.0    # dB between the loud and quiet parts of a clip; 99% of the recorded takes have > 6.3
MAX_SECONDS = 12.0    # longer "sentences" are noise run together (every recorded take is < 9.1 s): not sent
FAST_MIN_SECONDS = 0.25
FAST_MAX_SECONDS = 28.0
FAST_MIN_CONTRAST = 3.0
# A sentence the speaker held the screen for (hold to talk) is theirs by intent: no contrast test (in a noisy room the
# quiet parts aren't quiet) and a longer limit (Whisper reads up to 30 s)
HELD_MIN_SECONDS, HELD_MAX_SECONDS = 0.5, 28.0
_spec_pool = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="silent-spec")  # (threads start on first use)
_order = {"sent": 0, "lock": None, "loop": None}  # one sentence at a time, in order; a newer one replaces any still waiting
_STT_HPF_SOS = None
SPECULATE_AFTER = float(os.environ.get("SILENTLY_SPECULATE_AFTER", "0.5")) if os.environ.get("SILENTLY_SPECULATE") == "1" else 0.0
PARTIALS = os.environ.get("SILENTLY_PARTIALS") == "1"
PARTIAL_EVERY = float(os.environ.get("SILENTLY_PARTIAL_EVERY", "1.0"))  # s between partials, at most
PARTIAL_FROM = 2.0    # s of audio before the first partial (shorter ones are mostly the recognizer's filler)


# What the recognizer (Whisper underneath) says for a clip with no clear words: a swallow, a shift of the band. None of
# the 1,000 training sentences is one of these (the shortest has 4 words), so on their own they are noise, not shown.
NOISE_TEXTS = {"thank you", "thank you very much", "thanks", "thanks for watching", "thank you for watching",
               "okay", "ok", "um", "uh", "hmm", "mm", "oh", "ah", "haha", "tsk", "you", "bye", "we'll be right back",
               "subtitles by the amara org community"}


def noise(text):
    """True for the recognizer's filler on a noise: a NOISE_TEXTS phrase alone, or one phrase said over and over
    ("Okay. Okay. Okay. ...", "I don't know. I don't know. ...": a beam stuck in a loop)."""
    text = re.sub(r"(\w)\.(\w)", r"\1 \2", text)  # "Amara.org": a dot inside a word doesn't end a phrase
    parts = [p for p in (re.sub(r"[^a-z' ]", " ", x.lower()).split() for x in re.split(r"[.!?,]+", text)) if p]
    if not parts:
        return True
    phrases = {" ".join(p) for p in parts}
    return phrases <= NOISE_TEXTS or (len(parts) >= 3 and len(phrases) == 1)


GPU_PER_SECOND = {"A100-40GB": 0.000583, "A10G": 0.000306}  # Modal's prices, $/s (2026-10)
HOST_PER_SECOND = 0.00003  # about: the container's CPU and memory (~10 GB with the models loaded)


class Meter:
    """What the silent recognizer has cost since the page started: GPU time (from when each GPU started until
    it shuts down, IDLE s after the last sentence) and Claude calls. Every answer says how long its GPU has
    been up, so the meter knows when that GPU started even while waiting for its cold start."""

    def __init__(self):
        self.lock = __import__("threading").Lock()
        self.gpus = []        # [started, last answer, idle timeout, $/s] per GPU (one at a time)
        self.claude = 0.0
        self.waiting = 0      # requests sent and not yet answered
        self.sentences = 0

    def answer(self, ans):
        now = time.time()
        with self.lock:
            self.claude += ans.get("claude_usd", 0.0)
            if "up_seconds" not in ans:
                return
            start = now - ans["up_seconds"]
            rate = GPU_PER_SECOND.get(ans.get("gpu"), GPU_PER_SECOND["A100-40GB"]) + HOST_PER_SECOND
            if self.gpus and abs(self.gpus[-1][0] - start) < 30:  # the same GPU as last time
                self.gpus[-1][1] = now
            else:
                self.gpus.append([start, now, ans.get("idle_timeout", 1200), rate])

    def status(self):
        now = time.time()
        with self.lock:
            gpu = sum((min(now, last + idle) - start) * rate for start, last, idle, rate in self.gpus)
            warm = self.gpus[-1][1] + self.gpus[-1][2] - now if self.gpus else 0
            return {"type": "cost", "total": round(gpu + self.claude, 3), "gpu": round(gpu, 3),
                    "claude": round(self.claude, 3), "warm_seconds": max(0, round(warm)),
                    "starting": self.waiting > 0 and warm <= 0, "sentences": self.sentences}


METER = Meter()


def silent_url(url=""):
    if url:
        return url
    from silently import config
    u, _ = config.active_endpoint()
    return u or os.environ.get("SILENTLY_URL", "")


def auth_token(token=""):
    if token:
        return token
    from silently import config
    _, tok = config.active_endpoint()
    return tok or os.environ.get("SILENTLY_TOKEN", "")


def _stt_hpf_sos():
    global _STT_HPF_SOS
    if _STT_HPF_SOS is None:
        from scipy.signal import butter
        _STT_HPF_SOS = butter(2, 90, "highpass", fs=RATE, output="sos")
    return _STT_HPF_SOS


def preprocess_for_stt(pcm_i16: np.ndarray) -> np.ndarray:
    """Condition 16 kHz int16 throat-mic audio for real-time STT:
    DC removal, 2nd-order 90 Hz Butterworth HPF, robust p99 normalization (gain clamped to [0.5, 60.0]),
    and gentle tanh soft-limiter."""
    from scipy.signal import sosfilt

    arr = np.asarray(pcm_i16)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int16)
    x = arr.astype(np.float64)
    x -= x.mean()
    x = sosfilt(_stt_hpf_sos(), x)
    p99 = float(np.percentile(np.abs(x), 99.0))
    if p99 > 1e-6:
        gain = float(np.clip((0.55 * 32768.0) / p99, 0.5, 60.0))
        y = x * gain
    else:
        y = x
    lim = 0.92 * 32768.0
    y = lim * np.tanh(y / lim)
    return np.clip(y, -32768, 32767).astype(np.int16)


def _hpf_contrast(pcm: np.ndarray) -> float:
    """Post-90 Hz HPF contrast (95th minus 10th percentile 50 ms RMS dB)."""
    from scipy.signal import sosfilt

    arr = np.asarray(pcm)
    if arr.size < 2 * (RATE // 20):
        return 0.0
    x = arr.astype(np.float64)
    x -= x.mean()
    x = sosfilt(_stt_hpf_sos(), x)
    return contrast(x)


def _friendly_stt_error(exc: Exception) -> str:
    """Translate HTTP/network/auth/balance errors into a clear user-facing message."""
    code = getattr(exc, "http_status", None) or getattr(exc, "code", None)
    raw = str(exc or "").strip()
    low = raw.lower()
    if code == 402 or "402" in low or any(k in low for k in ("insufficient credit", "insufficient balance", "out of credit", "payment required")):
        return "Insufficient Silently Cloud credit. Top up your balance in Setup or switch to a local Soniox API key."
    if code in (401, 403) or "401" in low or any(k in low for k in ("invalid access code", "invalid code", "invalid api key", "unauthorized", "forbidden", "expired")):
        return "Invalid or expired access code / API key. Check your credentials in Setup."
    if code in (502, 503, 504) or "503" in low or any(k in low for k in ("unavailable", "bad gateway", "service busy", "timed out", "timeout")):
        return "Speech service is temporarily unavailable. Check your connection or try again shortly."
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, OSError)) or any(
        k in low for k in ("getaddrinfo", "connection refused", "connection reset", "name or service", "network")
    ):
        return "Could not reach the speech service. Check your internet connection."
    return raw or type(exc).__name__


def soniox_direct_stt(pcm_i16: np.ndarray, api_key: str, timeout: float = 20.0) -> str:
    """Stream conditioned 16 kHz int16 PCM directly to Soniox real-time WebSocket (stt-rt-v5) with zero sleep."""
    import websockets

    if not api_key:
        raise RuntimeError("Missing SONIOX_API_KEY.")
    conditioned = preprocess_for_stt(pcm_i16)
    pcm_bytes = conditioned.astype("<i2").tobytes()

    async def _run() -> str:
        async with websockets.connect(
            "wss://stt-rt.soniox.com/transcribe-websocket",
            additional_headers={"Authorization": f"Bearer {api_key}"},
            max_size=None,
            open_timeout=timeout,
        ) as ws:
            await ws.send(json.dumps({
                "model": "stt-rt-v5",
                "audio_format": "pcm_s16le",
                "sample_rate": RATE,
                "num_channels": 1,
                "language_hints": ["en"],
            }))
            chunk_bytes = 16000  # 0.5 s of 16 kHz int16 PCM, zero artificial sleep
            for i in range(0, len(pcm_bytes), chunk_bytes):
                await ws.send(pcm_bytes[i:i + chunk_bytes])
            await ws.send("")
            words = []
            async for message in ws:
                msg = json.loads(message)
                if msg.get("error_code"):
                    err = RuntimeError(f"Soniox {msg['error_code']}: {msg.get('error_message')}")
                    err.http_status = msg.get("error_code")
                    raise err
                for t in msg.get("tokens", []):
                    txt = t.get("text", "")
                    if t.get("is_final") and txt and not (txt.startswith("<") and txt.endswith(">")):
                        words.append(txt)
                if msg.get("finished"):
                    break
            return "".join(words).strip()

    return asyncio.run(asyncio.wait_for(_run(), timeout=timeout))


def contrast(pcm):
    """dB between a clip's loud (95th percentile) and quiet (10th) 50 ms frames: low means no speech in it."""
    x = pcm.astype(np.float32) - pcm.mean()
    n = RATE // 20
    if len(x) < 2 * n:
        return 0.0
    db = 20 * np.log10(np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)) + 1e-3)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def warm(url, token=""):
    """Start the service's GPU in the background (its cold start takes a minute or more), so the first sentence
    doesn't wait for it."""
    import threading

    def go():
        try:
            recognize(url, np.zeros(RATE, np.int16), timeout=240, token=token)
            print("  [silent] recognizer is warm", flush=True)
        except Exception as e:
            print(f"  (silent recognizer warm-up failed: {e})", flush=True)
    threading.Thread(target=go, daemon=True).start()


def recognize(url, pcm, timeout=180, on_line=None, memory=None, extra=None, token=""):
    """POST one sentence (int16 mono 16 kHz) as a wav; the service's JSON answer (the settled one). With on_line,
    the answer streams: on_line gets each line as it comes (the acoustic pick first, when Claude is asked).
    memory: notes about the speaker (silently.demo.memory Memory.for_request()) for Claude's check. extra: more request
    fields (the service's "speculate" and "partial" requests)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.astype(np.int16).tobytes())
    item = {"wav": base64.b64encode(buf.getvalue()).decode(), "stream": on_line is not None, **(extra or {})}
    if memory:
        item["memory"] = memory
    return post(url, item, timeout, on_line, token=token)


def _http_error_message(e: urllib.error.HTTPError) -> str:
    """Extract a human-readable JSON error message from a Silently Cloud HTTP error."""
    try:
        raw = e.read().decode("utf-8", errors="replace").strip()
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict):
                msg = data.get("error") or data.get("detail")
                if msg:
                    return str(msg)
    except Exception:
        pass
    return f"HTTP {e.code}: {e.reason}"


def post(url, item, timeout=180, on_line=None, token=""):
    """POST one request; its JSON answer, or with on_line its JSON lines as they come (the last one is returned)."""
    body = json.dumps(item).encode()
    headers = {"Content-Type": "application/json"}
    tok = auth_token(token)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, body, headers)
    METER.waiting += 1
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if on_line is None:
                ans = json.load(r)
                METER.answer(ans)
                return ans
            ans = None
            for line in r:
                if line.strip():
                    ans = json.loads(line)
                    METER.answer(ans)
                    on_line(ans)
            return ans
    except urllib.error.HTTPError as e:
        err = RuntimeError(_http_error_message(e))
        err.http_status = e.code
        raise err from None
    finally:
        METER.waiting -= 1


def cloud_credentials() -> tuple[str, str]:
    """Return (cloud_url, cloud_token) if Silently Cloud mode is active and configured."""
    from silently import config
    cfg = config.load()
    if cfg.get("mode") == "cloud" and cfg.get("cloud_url") and cfg.get("cloud_token"):
        return cfg["cloud_url"].rstrip("/"), cfg["cloud_token"].strip()
    return "", ""


def cloud_post(path: str, payload: dict, timeout: float = 30.0, cloud_url: str = "", token: str = "") -> dict:
    """POST JSON to a Silently Cloud /v1/... endpoint using Bearer auth."""
    u, tok = (cloud_url.rstrip("/"), token.strip()) if cloud_url and token else cloud_credentials()
    if not u or not tok:
        raise RuntimeError("Silently Cloud is not configured.")
    url = u + (path if path.startswith("/v1/") else "/v1" + (path if path.startswith("/") else "/" + path))
    req = urllib.request.Request(
        url,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        err = RuntimeError(_http_error_message(e))
        err.http_status = e.code
        raise err from None


def cloud_stt(pcm_i16: np.ndarray, timeout: float = 30.0) -> str:
    """Transcribe a short 16 kHz int16 mono clip via bundled Silently Cloud STT."""
    b64 = base64.b64encode(np.asarray(pcm_i16, dtype="<i2").tobytes()).decode("ascii")
    return cloud_post("/v1/stt", {"pcm_b64": b64}, timeout=timeout).get("text", "")


def cloud_tts(text: str, voice: str = "Logan", lang: str = "en", speed: float = 1.0, timeout: float = 20.0) -> bytes:
    """Synthesize 24 kHz int16 mono PCM speech via bundled Silently Cloud TTS."""
    res = cloud_post("/v1/tts", {"text": text, "voice": voice, "lang": lang, "speed": speed}, timeout=timeout)
    return base64.b64decode(res.get("pcm_b64", ""))


def cloud_memory(have: str, sentences: list[str], timeout: float = 35.0) -> str:
    """Run bundled Silently Cloud conversation memory extraction."""
    return cloud_post("/v1/memory", {"have": have, "sentences": sentences}, timeout=timeout).get("reply", "{}")


def cloud_typing_passage(topic: str = "mixed", timeout: float = 40.0) -> list[str]:
    """Generate a fresh typing-test passage via bundled Silently Cloud Claude."""
    return cloud_post("/v1/typing-passage", {"topic": topic}, timeout=timeout).get("sentences", [])


def cloud_status(cloud_url: str, token: str, timeout: float = 15.0) -> dict:
    """Query Silently Cloud GET /v1/status for code validity, credits, and model training status."""
    url = cloud_url.rstrip("/") + "/v1/status"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        err = RuntimeError(_http_error_message(e))
        err.http_status = e.code
        raise err from None


def cloud_upload_enrollment(cloud_url: str, token: str, speaker: str, npz_path: str,
                            consent: bool, recipe: str = "default", timeout: float = 300.0) -> dict:
    """Upload a speaker's packed enrollment data-<speaker>.npz to Silently Cloud and trigger training."""
    with open(npz_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    payload = {
        "speaker": speaker,
        "consent": bool(consent),
        "recipe": recipe,
        "data_npz_b64": b64,
    }
    url = cloud_url.rstrip("/") + "/v1/enroll/upload"
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, body, {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        err = RuntimeError(_http_error_message(e))
        err.http_status = e.code
        raise err from None


class FastSttASR:
    """Low-latency STT recognizer implementing the SilentASR interface via cloud_stt or direct Soniox WS."""

    _order = {"sent": 0, "lock": None, "loop": None}

    def __init__(self, *, use_cloud: bool = True, api_key: str = "", min_seconds: float = FAST_MIN_SECONDS,
                 timeout: float = 25.0, speech_style: str = "whisper"):
        self.use_cloud = bool(use_cloud)
        self.api_key = api_key or ""
        self.min_seconds = float(min_seconds)
        self.timeout = float(timeout)
        self.speech_style = speech_style or "whisper"
        self.chunks = []
        self.held = False
        self.heard_words = False
        self.heard_japanese = False
        self.words_since_fin = 0
        self.partial = ""
        self.say_again = False
        self.skipped = False
        self.answer = {}
        self.error = ""
        self.result = asyncio.get_running_loop().create_future()
        self.final = None
        self.task = None
        self.samples = 0
        self.show_partials = False
        self.ended = False

    def feed(self, pcm: bytes):
        self.chunks.append(pcm)
        self.samples += len(pcm) // 2
        if self.samples >= self.min_seconds * RATE:
            self.heard_words = True

    def finalize(self):
        f = asyncio.get_running_loop().create_future()
        f.set_result("")
        return f

    def speculate(self, mark, keep):
        return

    def update_partial(self, mark):
        return

    def finish(self, mark=None):
        self.ended = True
        pcm = np.frombuffer(b"".join(self.chunks), np.int16)
        c = _hpf_contrast(pcm)
        if self.held:
            bad = not (self.min_seconds * RATE <= len(pcm) <= FAST_MAX_SECONDS * RATE)
        else:
            bad = len(pcm) < self.min_seconds * RATE or len(pcm) > FAST_MAX_SECONDS * RATE or c < FAST_MIN_CONTRAST
        if bad:
            print(f"  [fast] not sent: {len(pcm) / RATE:.2f} s, contrast {c:.1f} dB", flush=True)
            if not self.result.done():
                self.result.set_result("")
            return
        type(self)._order["sent"] += 1
        self.task = asyncio.ensure_future(self._ask(pcm, type(self)._order["sent"]))

    async def _ask(self, pcm: np.ndarray, n: int):
        order = type(self)._order
        loop = asyncio.get_running_loop()
        if order["lock"] is None or order["loop"] is not loop:
            order["lock"] = asyncio.Lock()
            order["loop"] = loop
        async with order["lock"]:
            if n < order["sent"]:
                self.skipped = True
                print("  [fast] skipped: a newer utterance came while this one waited", flush=True)
                if not self.result.done():
                    self.result.set_result("")
                return
            t0 = time.monotonic()
            try:
                if self.use_cloud:
                    conditioned = preprocess_for_stt(pcm)
                    text = await asyncio.to_thread(cloud_stt, conditioned, self.timeout)
                elif self.api_key:
                    text = await asyncio.to_thread(soniox_direct_stt, pcm, self.api_key, self.timeout)
                else:
                    raise RuntimeError("Fast Mode needs a Silently Cloud access code or SONIOX_API_KEY.")
            except Exception as e:
                self.error = _friendly_stt_error(e)
                print(f"  (fast recognizer failed: {self.error})", flush=True)
                if not self.result.done():
                    self.result.set_result("")
                return
            elapsed = time.monotonic() - t0
            text = (text or "").strip()
            self.answer = {"text": text, "engine": "fast", "seconds": round(elapsed, 2), "final": True}
            METER.sentences += 1
            print(f"  [fast] {elapsed:.2f} s: {text!r}", flush=True)
            if not self.result.done():
                self.result.set_result(text)

    def cancel(self):
        self.ended = True
        if self.task:
            self.task.cancel()
        if not self.result.done():
            self.result.set_result("")

    async def text(self, timeout=60.0):
        try:
            return await asyncio.wait_for(asyncio.shield(self.result), timeout)
        except Exception as e:
            if not self.error:
                self.error = _friendly_stt_error(e)
            print(f"  (fast recognition failed: {self.error})", flush=True)
            return ""


class SilentASR:
    """Same interface as WhisperASR (feed / finalize / finish / cancel / text and the flags the conversation reads)."""

    def __init__(self, url, min_seconds=MIN_SECONDS, memory=None, token="", speech_style="silent", max_seconds=None):
        self.url = url
        self.token = token
        self.memory = memory          # tools/memory.py Memory, or None: notes go with the sentence, settled text to it
        self.speech_style = speech_style or "silent"
        self.min_seconds = min_seconds
        self.max_seconds = float(max_seconds) if max_seconds is not None else (
            26.0 if self.speech_style == "dysphonic" else (20.0 if self.speech_style != "silent" else MAX_SECONDS)
        )
        self.chunks = []
        self.held = False
        self.heard_words = False      # set once there is enough audio to be a sentence (no live words here)
        self.heard_japanese = False
        self.words_since_fin = 0      # nothing is prepared ahead: there are no words until the sentence ends
        self.partial = ""
        self.say_again = False        # the service's confidence says: ask again instead of translating
        self.skipped = False          # a newer sentence was sent while this one waited: not asked at all
        self.answer = {}
        self.error = ""
        self.result = asyncio.get_running_loop().create_future()
        self.final = None             # the settled answer (a future), when the first one came before Claude's check
        self.task = None
        self.samples = 0
        self.spec = None              # SILENTLY_SPECULATE: {"mark", "task"}: the decode started at the latest pause
        self.spec_skip = None         # (a pause not worth decoding: its clip wouldn't be sent)
        self.show_partials = PARTIALS  # (demo.py shows self.partial as it changes)
        self.partial_at = 0.0
        self.partial_mark = None      # the last sound the last update heard: nothing new, no update
        self.partial_busy = False     # one at a time; a timer tick during one just passes
        self.ended = False

    def _is_noise(self, text: str) -> bool:
        return noise(text) if self.speech_style == "silent" else False

    def feed(self, pcm):
        self.chunks.append(pcm)
        self.samples += len(pcm) // 2
        if self.samples >= self.min_seconds * RATE:
            self.heard_words = True

    def finalize(self):
        f = asyncio.get_running_loop().create_future()
        f.set_result("")
        return f

    def speculate(self, mark, keep):
        """The speaker has been quiet for SPECULATE_AFTER s since the last sound (mark: its detector frame); keep: samples
        of this sentence up to SPECULATE_AFTER s past that sound. Decode that clip in the background unless it's being
        done already; finish() uses the answer if the sentence ends on the same pause. One at a time: an out-of-date
        decode still running holds this back until it's done (demo.py calls this on every tick of the pause)."""
        if (not SPECULATE_AFTER or self.ended or mark == self.spec_skip or (self.spec and self.spec["mark"] == mark)
                or (self.spec and not self.spec["task"].done())):
            return
        pcm = np.frombuffer(b"".join(self.chunks), np.int16)[:keep]
        if len(pcm) < self.min_seconds * RATE or len(pcm) > self.max_seconds * RATE or contrast(pcm) < MIN_CONTRAST:
            self.spec_skip = mark
            return
        self.spec = {"mark": mark, "task": _spec_pool.submit(recognize, self.url, pcm, 60, None, None, {"speculate": True}, self.token)}

    def update_partial(self, mark):
        """A timer tick while the sentence is open (mark: the detector frame of its last sound): ask for the words so
        far if it's time, there is new sound and none is on its way. An answer that comes after the sentence ended is
        dropped; the service answers "busy" rather than wait for the GPU."""
        now = time.monotonic()
        if (not self.show_partials or self.ended or self.partial_busy or mark == self.partial_mark
                or now - self.partial_at < PARTIAL_EVERY or self.samples < PARTIAL_FROM * RATE):
            return
        self.partial_busy, self.partial_at, self.partial_mark = True, now, mark
        pcm = np.frombuffer(b"".join(self.chunks), np.int16)

        async def ask():
            try:
                ans = await asyncio.to_thread(recognize, self.url, pcm, 5, None, None, {"partial": True}, self.token)
                if "partial" not in ans and not ans.get("busy"):  # a service without partials: it ran a whole decode
                    self.show_partials = False
                    print("  (silent: the service doesn't do partials; off)", flush=True)
                elif not ans.get("busy") and not self.ended:
                    self.partial = ("" if self._is_noise(ans["text"]) else ans["text"]) or self.partial  # (nothing agreed: keep)
            except Exception as e:
                print(f"  (silent partial failed: {e or type(e).__name__})", flush=True)
            finally:
                self.partial_busy = False
        asyncio.ensure_future(ask())

    def finish(self, mark=None):
        """The sentence is over. mark: the detector frame of its last sound, when it ended on a pause."""
        self.ended = True
        pcm = np.frombuffer(b"".join(self.chunks), np.int16)
        c = contrast(pcm)
        if getattr(self, "held", False):
            bad = not HELD_MIN_SECONDS * RATE <= len(pcm) <= HELD_MAX_SECONDS * RATE
        else:
            bad = len(pcm) < self.min_seconds * RATE or len(pcm) > self.max_seconds * RATE or c < MIN_CONTRAST
        if bad:
            print(f"  [silent] not sent: {len(pcm) / RATE:.1f} s, contrast {c:.1f} dB (not a sentence)", flush=True)
            self.result.set_result("")
            return
        _order["sent"] += 1
        spec = self.spec if self.spec and mark is not None and self.spec["mark"] == mark else None
        self.task = asyncio.ensure_future(self._ask(pcm, _order["sent"], spec))

    def _call(self, pcm, line, notes, spec):
        """In a thread: the sentence's answer lines. With a speculation that matches (spec: its decode's Future, maybe
        still running), that decode's answer, then Claude's; if that fails, the whole clip, as usual."""
        if spec is not None:
            try:
                ans = spec.result(timeout=60)
                if ans.get("final"):  # (Claude won't be asked)
                    line(ans)
                    return ans
                line(ans)
                last = post(self.url, {"commit": ans["spec_id"], "stream": True, **({"memory": notes} if notes else {})},
                            180, line, token=self.token)
                if not last.get("gone"):
                    return last
                raise RuntimeError("no longer held")
            except Exception as e:
                print(f"  (silent speculation failed: {e or type(e).__name__}; sending the sentence)", flush=True)
        return recognize(self.url, pcm, 180, line, notes, token=self.token)

    async def _ask(self, pcm, n, spec=None):
        loop = asyncio.get_running_loop()
        if _order["lock"] is None or _order.get("loop") is not loop:
            _order["lock"] = asyncio.Lock()
            _order["loop"] = loop
        first, final = loop.create_future(), loop.create_future()

        def line(ans):  # (in the request's thread)
            def got():
                if not first.done():
                    first.set_result(ans)
                if ans.get("final") and not final.done():
                    final.set_result(ans)
            loop.call_soon_threadsafe(got)

        async with _order["lock"]:
            if n < _order["sent"]:
                self.skipped = True
                print("  [silent] skipped: a newer sentence came while this one waited", flush=True)
                if not self.result.done():
                    self.result.set_result("")
                return
            t0 = time.monotonic()
            notes = self.memory.for_request() if self.memory else None
            if spec is None:
                call = asyncio.ensure_future(asyncio.to_thread(recognize, self.url, pcm, 180, line, notes, None, self.token))
            else:  # (SILENTLY_SPECULATE: its decode is already on the GPU, started during the pause)
                call = asyncio.ensure_future(asyncio.to_thread(self._call, pcm, line, notes, spec["task"]))
            # the next sentence may go once the GPU has answered (Claude settles this one meanwhile)
            await asyncio.wait([first, call], return_when=asyncio.FIRST_COMPLETED)
        if not first.done():
            try:
                await call
                raise RuntimeError("no answer")
            except Exception as e:
                self.error = _friendly_stt_error(e)
                print(f"  (silent recognizer failed: {self.error})", flush=True)
                if not self.result.done():
                    self.result.set_result("")
                return
        ans = first.result()

        def remember(a):  # the settled sentence, unless it's "say again?" or filler (the note-taker keeps it in RAM)
            if self.memory and a:
                self.memory.used(a.get("memory") or [])
                if not a.get("say_again") and not self._is_noise(a.get("text", "")):
                    self.memory.heard(a.get("text", ""))
        if ans.get("final"):
            remember(ans)
        else:
            final.add_done_callback(lambda f: remember(None if f.cancelled() else f.result()))
            self.final = final
            def ended(c):  # the request is over: if no settled answer came (it failed), there won't be one
                if not c.cancelled() and c.exception():
                    print(f"  (silent recognizer: no settled answer: {c.exception()})", flush=True)
                if not final.done():
                    final.set_result(None)
            call.add_done_callback(ended)
            final.add_done_callback(lambda f: f.result() and print(
                f"  [silent] settled {time.monotonic() - t0:.1f} s: {f.result().get('text')!r}  risk {f.result().get('risk')}"
                f"  judge {f.result().get('judge')}", flush=True))
        self.answer = ans
        METER.sentences += 1
        text = ans.get("text", "")
        filler = self._is_noise(text)
        self.say_again = bool(ans.get("say_again")) and not filler
        print(f"  [silent] {time.monotonic() - t0:.1f} s (service {ans.get('seconds')} s): {text!r}"
              f"  risk {ans.get('risk')}{'  -> say again' if self.say_again else ''}"
              f"{'' if ans.get('final', True) else '  (Claude checking)'}"
              f"{'  -> noise, not shown' if filler else ''}  steps {ans.get('steps')}", flush=True)
        if not self.result.done():
            self.result.set_result("" if filler else text)

    def cancel(self):
        if self.task:
            self.task.cancel()
        if not self.result.done():
            self.result.set_result("")

    async def text(self, timeout=240.0):
        try:
            return await asyncio.wait_for(asyncio.shield(self.result), timeout)
        except Exception as e:
            print(f"  (silent recognition failed: {e or type(e).__name__})", flush=True)
            return ""


if __name__ == "__main__":  # check a service with a recorded take: python tools/silent_asr.py URL take.wav ...
    import sys
    for f in sys.argv[2:]:
        with wave.open(f) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        t0 = time.monotonic()
        a = recognize(sys.argv[1], pcm)
        print(f"{f}: {a['text']!r}  risk {a.get('risk')}  say_again {a.get('say_again')}  "
              f"({time.monotonic() - t0:.1f} s round trip)")
