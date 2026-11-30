#!/usr/bin/env python3
"""enroll.py: a new speaker's whole session on one page that runs start to finish (no restarts between steps).

    .venv\\Scripts\\python tools\\enroll.py blake            # the band over Bluetooth (default)
    .venv\\Scripts\\python tools\\enroll.py blake --fake     # try the page without the band

Restart the same command any time: it resumes at the step it was on, and the 1,000 skip what's already saved.

0. Band check: sit still for 3 seconds. Audio must arrive with nothing dropped, at a sane level, and the test file is
   written and read back, before anything else (an earlier session's audio was lost: never again).
1. Voice: 2 sentences out loud through the band, transcribed by Soniox (stt-rt-v5, the loud-room mic chain from
   tools/loudmic.py). Shows the band fits and hears him.
2. Whisper: 2 sentences in a normal whisper (lips open), same Soniox.
3. Shape: a mini practice game on silent speech. Each take's Shape (signal_core 'vary', the measure the game and
   lab/REPORT-signal.md use) and the average of the last 5 clean takes, against the target line (3.9). No other
   people's scores. Passed at an average of 3.9 over 5 clean takes; he can move on after 10 takes either way.
   Sentences: tools/game_sentences.txt (never recorded for training).
4. The 1,000: takes/prompts-open.txt, the same 1,000 sentences in the same order Asa recorded (label throat-open), so
   his first 100/250/500/1000 compare one to one with Asa's. A break screen every 100. Each take still gets a quiet
   check (out loud, a whisper, nothing heard) and a running Shape over the last 20.
5. Extra (optional, after the 1,000): takes/prompts-wild.txt then prompts-code.txt, 644 more, none in the 1,000 (Asa
   recorded these too: throat-wild 100, throat-code 250). Not prompts-self.txt: those are Asa talking about himself.

Every take is saved like murmur.py read: takes/<time>_<name>-<step>/NNNN.wav + NNNN_imu.wav, one row each in
takes/manifest.tsv (labels <name>-check, -voice, -whisper, -practice, -open, -extra). Progress: runs/enroll/<name>.json.
And underneath, the whole session as one continuous recording: takes/continuous/<time>_<name>.wav, written every second.
The practice hints are suggestions: nobody knows yet that Shape or breathiness control readability.
"""
import argparse
import asyncio
import csv
import json
import os
import random
import re
import sys
import threading
import time
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from silently import board as murmur
from silently.enroll import signal_core as C
from silently.enroll import signal_game as G
from silently.keys import key
from silently.paths import PROMPTS_DIR, RUNS_DIR, STATIC_DIR, TAKES_DIR

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

RATE = murmur.RATE
TAKES = TAKES_DIR
MAX_S, POST_S = 12.0, 0.25  # murmur.py read's defaults: longest take kept, seconds kept after Next
STEPS = ["check", "voice", "whisper", "shape", "record", "extra", "done"]
VOICE = ["Could you write that down for me?", "What time does the museum close?"]
WHISPER = ["Is there a pharmacy near here?", "Can I leave my luggage here until three?"]
SHAPE_PASS_N, SHAPE_MIN_TAKES = 5, 10
BREAK_EVERY = 100
RECENT_N = 20  # the 1,000: running Shape over this many clean takes
LOW_BATT_MV = 3500
# What the page says after a take: suggestions, not rules. Nobody knows yet that these traits control readability
# (Shape barely predicts it take by take, lab/REPORT-signal.md), so the wording only offers things to try.
GUARD_HINT = {
    "aloud": "That one sounded voiced (the band picked up your voice). If it feels OK, try it with the voice off.",
    "breathy": "That one sounded close to a whisper. Maybe try a little less breath, and let your tongue do more.",
    "nothing": "The band only just picked that one up. It might be worth checking it's snug, or trying a touch firmer.",
}
TIP = {
    "band": "The band is picking you up only faintly. Maybe check it's snug in the same spot.",
    "low": "Something you could try: let a little air move as you mouth, and make each sound a bit more distinct "
           "from the last. We're still learning what helps, so go with what feels natural.",
    "near": "Getting close to the line. If you like, try making sounds a little more distinct: more open on vowels, "
            "a bit firmer on consonants.",
    "good": "Your last few are around the line. If this way feels comfortable, it seems like a good one to keep.",
}


def hint(r, avg):
    """The note after a practice take: a gentle word about this take if something stood out, else about the average."""
    if r["guard"]:
        return GUARD_HINT[r["guard"]]
    if not r["band_ok"]:
        return TIP["band"]
    a = avg["shape"] if avg else r["shape"]
    return TIP["low" if a < G.SHAPE_LOW else "near" if a < G.SHAPE_TARGET else "good"]

INTRO = {
    "check": ["Put the band on, snug against your throat, a little to one side of your Adam's apple.",
              "It should sit in the same spot the whole session: if you take it off, put it back right there.",
              "Then press Start check and sit still, mouth closed, for 3 seconds."],
    "voice": ["First, just talk: read each sentence out loud, in your normal voice.",
              "Press Next (or Space) when you finish a sentence.",
              "You'll see what speech recognition heard through the band."],
    "whisper": ["Now whisper each sentence normally, lips moving as usual, no voice.",
                "Press Next (or Space) when you finish."],
    "shape": ["Now silent speech: lips closed, voice off, words shaped with your tongue at your normal pace.",
              "After each sentence you'll see a Shape score: how much the sound changes from one sound to the next.",
              "Shape is a rough measure we're still testing. Higher went with better recognition in the few people "
              "we've tried, but we don't know that it's what matters. Treat it as a hint, not a grade.",
              "Try a few ways of saying it and see what moves it. Press Next (or Space) after each sentence."],
    "record": ["The main session: 1,000 sentences, silent speech, exactly the way you just practiced.",
               "Read the sentence, say it silently, press Space. Stumbled? R says it again; B goes back one.",
               "Keep the band in the same spot. There's a break screen every 100: take it.",
               "You can stop any time and pick up where you left off."],
    "extra": ["Bonus round: more sentences, same as before. Every extra one makes your model better.",
              "Stop whenever you like."],
}


def norm_words(s):
    return re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'")).split()


def word_acc(ref, hyp):
    """Share of the sentence's words recognized: 1 - WER, floored at 0."""
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return max(0.0, 1 - d[len(h)] / max(1, len(r)))


def soniox(audio_i16):
    """What Soniox's real-time model hears in one voiced/whispered sanity-check take.

    Uses bundled Silently Cloud STT automatically in Cloud mode (no local API key required),
    falling back to local SONIOX_API_KEY in Self-Hosted mode.
    """
    from silently.demo.client import cloud_credentials, cloud_stt

    u, tok = cloud_credentials()
    if u and tok:
        return cloud_stt(audio_i16)

    api_key = key("SONIOX_API_KEY", required=False)
    if not api_key:
        raise RuntimeError("Enter your access code in `silently` Setup (or set SONIOX_API_KEY) for live STT check.")

    import websockets
    from scipy.signal import butter, sosfilt

    x = audio_i16.astype(np.float32) / 32768.0
    x = sosfilt(butter(2, 80, "highpass", fs=RATE, output="sos"), x - x.mean())
    peak = np.abs(x).max()
    y = (x / peak * 0.7 if peak > 0 else x).astype(np.float32)
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()

    async def _run():
        async with websockets.connect(
            "wss://stt-rt.soniox.com/transcribe-websocket",
            additional_headers={"Authorization": f"Bearer {api_key}"},
            max_size=None,
        ) as ws:
            await ws.send(json.dumps({
                "model": "stt-rt-v5",
                "audio_format": "pcm_s16le",
                "sample_rate": RATE,
                "num_channels": 1,
                "language_hints": ["en"],
            }))
            chunk = RATE // 10 * 2
            for i in range(0, len(pcm), chunk):
                await ws.send(pcm[i:i + chunk])
                await asyncio.sleep(0.02)
            await ws.send("")
            words = []
            async for message in ws:
                msg = json.loads(message)
                if msg.get("error_code"):
                    raise RuntimeError(f"Soniox {msg['error_code']}: {msg.get('error_message')}")
                words += [t["text"] for t in msg.get("tokens", [])
                          if t.get("is_final") and not t["text"].startswith("<")]
                if msg.get("finished"):
                    break
            return "".join(words).strip()

    return asyncio.run(_run())


class Continuous:
    """Everything the band hears, start to finish, appended to one wav every second (the header is rewritten each
    time, so the file is valid even if the program dies). A backstop under the per-sentence takes: nothing said
    while this runs can be lost. Gaps the board dropped are written as silence, so time stays true."""

    def __init__(self, board, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.board, self.path, self.n = board, path, 0
        self.f = open(path, "wb")
        self.f.write(self._header(0))
        self.pos = board.now()
        with open(path[:-4] + ".json", "w", encoding="utf-8") as jf:
            json.dump({"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "start_sample": self.pos, "rate": RATE,
                       "note": "takes' recorded_at times line up with started_at + sample / rate"}, jf, indent=1)
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def _header(nbytes):
        import struct
        return (b"RIFF" + struct.pack("<I", 36 + nbytes) + b"WAVEfmt "
                + struct.pack("<IHHIIHH", 16, 1, 1, RATE, RATE * 2, 2, 16) + b"data" + struct.pack("<I", nbytes))

    def flush(self):
        try:
            b = self.board.now()
        except BaseException:  # band lost: keep what we have, try again next second
            return
        if b < self.pos:  # the board restarted (its count began again): carry on from here
            self.pos = b
        if b > self.pos:
            x, _ = self.board.audio_between(self.pos, b)
            self.f.write(x.astype("<i2").tobytes())
            self.n += len(x)
            self.pos = b
            self.f.seek(0)
            self.f.write(self._header(2 * self.n))
            self.f.seek(0, 2)
            self.f.flush()
            os.fsync(self.f.fileno())

    def _run(self):
        while self.running:
            time.sleep(1.0)
            self.flush()

    def close(self):
        self.running = False
        self.thread.join(timeout=3)
        self.flush()
        self.f.close()


class Session:
    def __init__(self, a):
        self.a, self.name = a, a.name
        self.lock = threading.RLock()
        self.board = murmur.connect(argparse.Namespace(port=None, fake=a.fake, link=a.link, ble_name=a.ble_name, gain=a.gain))
        self.manifest = murmur.Manifest(TAKES)
        self.tape = Continuous(self.board, os.path.join(TAKES, "continuous", f"{time.strftime('%Y%m%d-%H%M%S')}_{self.name}.wav"))
        print(f"Recording everything to {self.tape.path}", flush=True)
        self.state_path = (os.path.join(RUNS_DIR, "enroll", f"{self.name}.json") if TAKES == TAKES_DIR
                           else os.path.join(TAKES, f"enroll_{self.name}.json"))
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        st = json.load(open(self.state_path, encoding="utf-8")) if os.path.exists(self.state_path) else {}
        self.step = st.get("step", "check")
        self.check = st.get("check")
        self.asr = {"voice": st.get("voice", []), "whisper": st.get("whisper", [])}
        self.shape_hist = st.get("shape", [])
        self.breaks_done = set(st.get("breaks_done", []))
        self.recent = st.get("recent", [])  # the 1,000: (shape, guard) per take, for the running Shape
        self.lists = {"record": self._lines(os.path.join(PROMPTS_DIR, "open.txt")),
                      "extra": list(dict.fromkeys(self._lines(os.path.join(PROMPTS_DIR, "wild.txt"))
                                                  + self._lines(os.path.join(PROMPTS_DIR, "code.txt"))))}
        self.practice = self._lines(os.path.join(PROMPTS_DIR, "game.txt"))
        random.Random(self.name).shuffle(self.practice)
        self.folders, self.saved, self.note, self.kind, self.error = {}, [], "", "", ""
        self.i = 0  # index into the current step's sentences (voice, whisper, shape)
        self._enter(self.step, keep=True)

    @staticmethod
    def _lines(path):
        return [s.strip() for s in open(path, encoding="utf-8") if s.strip()]

    def label(self, step=None):
        return f"{self.name}-{ {'record': 'open', 'extra': 'extra', 'shape': 'practice'}.get(step or self.step, step or self.step)}"

    def done_prompts(self, step):
        try:
            st = os.stat(self.manifest.path)
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return set()
        if getattr(self, "_manifest_sig", None) != sig:
            by_label: dict[str, set[str]] = {}
            with open(self.manifest.path, encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    by_label.setdefault(r["label"], set()).add(r["prompt"])
            self._manifest_sig = sig
            self._done_by_label = by_label
        return set(self._done_by_label.get(self.label(step), ()))

    def save_state(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"step": self.step, "check": self.check, "voice": self.asr["voice"], "whisper": self.asr["whisper"],
                       "shape": self.shape_hist, "breaks_done": sorted(self.breaks_done), "recent": self.recent[-200:]},
                      f, indent=1)
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------ steps
    def _enter(self, step, keep=False):
        self.step, self.note, self.kind, self.saved = step, "", "", []
        if step in ("voice", "whisper") and not keep:
            self.asr[step] = []
        self.i = len(self.asr[step]) if step in ("voice", "whisper") else 0
        if step in ("record", "extra"):
            done = self.done_prompts(step)
            self.todo = [p for p in self.lists[step] if p not in done]
        self.a = self.board.now()
        self.save_state()

    def sentence(self):
        if self.step == "voice" or self.step == "whisper":
            lst = VOICE if self.step == "voice" else WHISPER
            return lst[self.i] if self.i < len(lst) else None
        if self.step == "shape":
            return self.practice[len(self.shape_hist) % len(self.practice)]
        if self.step in ("record", "extra"):
            return self.todo[0] if self.todo else None
        return None

    def n_done(self, step):
        return len(self.lists[step]) - len(self.todo) if self.step == step else len(self.done_prompts(step))

    def folder(self):
        lab = self.label()
        if lab not in self.folders:
            self.folders[lab] = os.path.join(TAKES, f"{time.strftime('%Y%m%d-%H%M%S')}_{lab}")
        return self.folders[lab]

    def _take(self, prompt):
        """Save from the last Next (or Say again) to now as this step's next take; returns (audio, row)."""
        time.sleep(POST_S)
        b = self.board.now()
        a = max(self.a, b - int(MAX_S * RATE))
        fold = self.folder()
        n = len([f for f in os.listdir(fold) if f.endswith(".wav") and not f.endswith("_imu.wav")]) if os.path.isdir(fold) else 0
        audio, row = murmur.save_recording(self.board, a, b, fold, f"{n + 1:04d}")
        row = {**row, "kind": "take", "label": self.label(), "prompt": prompt}
        self.manifest.add(row)
        self.a = b - int(POST_S * RATE)
        notes = []
        if int(row["missing_samples"]) > RATE // 10:
            notes.append(f"{int(row['missing_samples']) / RATE:.1f} s of audio dropped: is the band close to the laptop?")
        if float(row["peak_dbfs"]) > -1:
            notes.append("The band clipped (too loud).")
        return audio, row, notes

    def next(self):
        with self.lock:
            s = self.sentence()
            if s is None:
                return
            audio, row, notes = self._take(s)
            self.note, self.kind = " ".join(notes), ""
            if self.step in ("voice", "whisper"):
                item = {"prompt": s, "heard": None, "acc": None, "file": row["file"]}
                self.asr[self.step].append(item)
                self.i += 1
                threading.Thread(target=self._recognize, args=(item, audio), daemon=True).start()
            elif self.step == "shape":
                r = G.verdict(audio, s)
                self.shape_hist.append({"prompt": s, "shape": r["shape"], "guard": r["guard"], "band_ok": r["band_ok"], "pace": r["pace"],
                                        "file": row["file"]})
                avg = G.running(self.shape_hist, SHAPE_PASS_N)
                self.note, self.kind = (self.note + " " + hint(r, avg)).strip(), r["guard"] or ("good" if r["shape_ok"] else "")
            else:
                self.todo.pop(0)
                self.saved.append(row)
                r = G.verdict(audio, s)
                self.recent.append([r["shape"], r["guard"]])
                if r["guard"]:
                    self.note, self.kind = (self.note + " " + GUARD_HINT[r["guard"]]).strip(), r["guard"]
                elif not r["band_ok"]:
                    self.note = (self.note + " " + TIP["band"]).strip()
            self.save_state()

    def _recognize(self, item, audio):
        try:
            item["heard"] = soniox(audio)
            item["acc"] = round(word_acc(item["prompt"], item["heard"]), 2)
        except BaseException as e:  # (a missing key exits)
            item["heard"], item["acc"] = f"[Soniox failed: {e}]", None
        with self.lock:
            self.save_state()

    def redo(self):
        with self.lock:
            self.a, self.note, self.kind = self.board.now(), "Recording again from now: say it.", ""

    def undo(self):
        with self.lock:
            if self.step not in ("record", "extra") or not self.saved:
                return
            row = self.saved.pop()
            self.manifest.remove(row["file"])
            for k in ("file", "imu_file"):
                if row.get(k):
                    try:
                        os.remove(os.path.join(TAKES, row[k]))
                    except OSError:
                        pass
            self.todo.insert(0, row["prompt"])
            if self.recent:
                self.recent.pop()
            self.a, self.note, self.kind = self.board.now(), "Back one: that recording is deleted, say it again.", ""
            self.save_state()

    def run_check(self):
        """The last 3 s (he sat still): audio arriving, nothing dropped, a sane level, the file written and read back."""
        with self.lock:
            while self.board.now() - self.oldest() < 3 * RATE:  # (just connected: wait for 3 s of audio)
                time.sleep(0.1)
            b = self.board.now()
            a = b - 3 * RATE
            fold = os.path.join(TAKES, "clips")
            stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{self.label('check')}"
            audio, row = murmur.save_recording(self.board, a, b, fold, stem)
            row = {**row, "kind": "clip", "label": self.label("check"), "prompt": ""}
            self.manifest.add(row)
            problems = []
            with wave.open(os.path.join(TAKES, row["file"]), "rb") as w:
                back = w.getnframes()
            if back != len(audio):
                problems.append("the test file didn't save properly")
            if int(row["missing_samples"]) > RATE // 20:
                problems.append(f"{int(row['missing_samples']) / RATE:.1f} s of the 3 s didn't arrive (Bluetooth)")
            rms, peak = float(row["rms_dbfs"]), float(row["peak_dbfs"])
            if rms < -90 or np.ptp(audio) == 0:
                problems.append("the band is sending silence (dead mic?)")
            if peak > -1:
                problems.append("it clipped: that was loud, sit still and quiet")
            if not row.get("imu_file"):
                problems.append("no accelerometer data")
            self.check = {"ok": not problems, "problems": problems, "rms": rms, "peak": peak,
                          "file": row["file"], "batt_mv": self.batt()}
            self.save_state()

    def oldest(self):
        with self.board.lock:
            return self.board.audio[0][0] if self.board.audio else self.board.now()

    def batt(self):
        m = re.search(r"batt_mv=(\d+)", self.board.status or "")
        return int(m.group(1)) if m else None

    def level(self):
        """Live meter: the last 0.3 s over the quiet floor of the last 5 s, dB (300-3000 Hz)."""
        b = self.board.now()
        x, _ = self.board.audio_between(max(b - 5 * RATE, self.oldest()), b)
        core, _, _ = C.frame_levels(x)
        if len(core) < 20:
            return 0.0
        return round(float(core[-15:].mean() - np.percentile(core, 10)), 1)

    def status(self):
        with self.lock:
            st = {"name": self.name, "step": self.step, "sentence": self.sentence(), "note": self.note,
                  "kind": self.kind, "error": self.error, "batt_mv": self.batt(), "low_batt": LOW_BATT_MV,
                  "dropped": self.board.missing, "intro": INTRO.get(self.step, []), "check": self.check}
            try:
                st["level"] = self.level()
            except BaseException as e:
                st["level"], st["error"] = 0.0, f"Lost the band: {e}"
            if self.step in ("voice", "whisper"):
                st["asr"] = self.asr[self.step]
                st["total"] = len(VOICE if self.step == "voice" else WHISPER)
            if self.step == "shape":
                h = self.shape_hist
                avg = G.running(h, SHAPE_PASS_N)
                st["shape"] = {"last": h[-1] if h else None, "avg": avg, "target": G.SHAPE_TARGET, "low": G.SHAPE_LOW,
                               "range": G.SHAPE_RANGE, "takes": len(h), "min_takes": SHAPE_MIN_TAKES,
                               "passed": bool(avg and avg["n"] >= SHAPE_PASS_N and avg["shape"] >= G.SHAPE_TARGET),
                               "recent": [x["shape"] for x in h if not x["guard"]][-15:]}
            if self.step in ("record", "extra"):
                n, total = self.n_done(self.step), len(self.lists[self.step])
                clean = [s for s, g in self.recent if not g][-RECENT_N:]
                due = n > 0 and n % BREAK_EVERY == 0 and n < total and f"{self.step}:{n}" not in self.breaks_done
                st.update(n=n, total=total, can_undo=bool(self.saved), break_due=due,
                          recent_shape=round(float(np.mean(clean)), 2) if len(clean) >= 5 else None,
                          target=G.SHAPE_TARGET, low=G.SHAPE_LOW)
            if self.step == "done" or self.step == "extra":
                st["open_n"] = len(self.done_prompts("record"))
            return st

    def goto(self, step):
        with self.lock:
            if step in STEPS:
                self._enter(step)  # (voice and whisper start over: "Again")

    def take_break(self):
        with self.lock:
            n = self.n_done(self.step)
            self.breaks_done.add(f"{self.step}:{n}")
            self.a = self.board.now()
            self.save_state()


PAGE_PATH = os.path.join(STATIC_DIR, "enroll.html")


def load_page() -> str:
    with open(PAGE_PATH, encoding="utf-8") as f:
        return f.read()


def serve(sess, port, browser):
    allowed_hosts: set[str] = set()
    allowed_origins: set[str] = set()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json", code=200):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _drain_small_body(self):
            if self.command == "POST":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if 0 < n <= 65536:
                    try:
                        self.rfile.read(n)
                    except Exception:
                        pass

        def _check_local(self, require_json: bool = False) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                self._drain_small_body()
                self.reply(json.dumps({"error": "Forbidden host"}), code=403)
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in allowed_origins:
                self._drain_small_body()
                self.reply(json.dumps({"error": "Forbidden origin"}), code=403)
                return False
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site:
                sec_mode = (self.headers.get("Sec-Fetch-Mode") or "").strip().lower()
                path = self.path.split("?")[0]
                is_page_nav = self.command == "GET" and path == "/" and sec_mode == "navigate"
                allowed_sites = ("none", "same-origin", "same-site") if is_page_nav else ("none", "same-origin")
                if sec_site not in allowed_sites:
                    self._drain_small_body()
                    self.reply(json.dumps({"error": "Cross-site request blocked"}), code=403)
                    return False
            if require_json:
                ct = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if not ct.startswith("application/json"):
                    self._drain_small_body()
                    self.reply(json.dumps({"error": "Content-Type must be application/json"}), code=415)
                    return False
            return True

        def do_GET(self):
            if not self._check_local(require_json=False):
                return
            if self.path.split("?")[0] == "/":
                self.reply(load_page(), "text/html")
            else:
                self.reply(json.dumps(sess.status()))

        def do_POST(self):
            if not self._check_local(require_json=True):
                return
            path, _, q = self.path.partition("?")
            if path == "/shutdown":
                threading.Thread(target=srv.shutdown, daemon=True).start()
                self.reply(json.dumps({"ok": True}))
                return
            try:
                sess.error = ""
                if path == "/next":
                    sess.next()
                elif path == "/redo":
                    sess.redo()
                elif path == "/begin":  # a step's instructions closed: its first take starts now
                    with sess.lock:
                        sess.a, sess.note, sess.kind = sess.board.now(), "", ""
                elif path == "/undo":
                    sess.undo()
                elif path == "/check":
                    sess.run_check()
                elif path == "/goto":
                    sess.goto(q.partition("=")[2])
                elif path == "/break":
                    sess.take_break()
            except BaseException as e:  # Board.now() exits when the band is lost
                sess.error = f"Problem: {e}"
                print("  error:", e, flush=True)
            self.reply(json.dumps(sess.status()))

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    actual_port = srv.server_port
    allowed_hosts.update({f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"})
    allowed_origins.update({f"http://127.0.0.1:{actual_port}", f"http://localhost:{actual_port}"})
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"{sess.name}'s session: {url}  (Ctrl+C to stop; run the same command to resume)", flush=True)
    if browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main():
    global TAKES
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", help="the speaker, e.g. blake (labels: <name>-open etc.)")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--link", default="ble", choices=("ble", "usb", "auto"),
                    help="ble (default: a cable can come loose mid-session)")
    ap.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    ap.add_argument("--gain", type=int, default=40)
    ap.add_argument("--fake", action="store_true", help="a simulated band, to try the page")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--takes", default=TAKES, help="where takes and manifest.tsv go (default takes/; a test folder for --fake)")
    a = ap.parse_args()
    TAKES = a.takes
    a.name = re.sub(r"[^a-z0-9]+", "", a.name.lower())
    sess = Session(a)
    print(f"Band: {sess.board.status}", flush=True)
    try:
        serve(sess, a.port, not a.no_browser)
    finally:
        with sess.lock:
            sess.save_state()
        sess.tape.close()
        sess.board.close()
        print(f"Saved. {sess.name}: {len(sess.done_prompts('record'))} of 1000 recorded.")


if __name__ == "__main__":
    main()
