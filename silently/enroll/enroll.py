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
import csv
import inspect
import io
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
from silently import config
from silently.enroll import signal_core as C
from silently.enroll import signal_game as G
from silently.keys import key
from silently.paths import ASSETS_DIR, PROMPTS_DIR, RUNS_DIR, STATIC_DIR, TAKES_DIR

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

RATE = murmur.RATE
TAKES = TAKES_DIR
MAX_S, POST_S = 18.0, 0.25  # longest take kept, seconds kept after Next
STEPS = ["check", "voice", "whisper", "shape", "record", "extra", "done"]
VALID_STYLES = ("whisper", "dysphonic", "silent", "custom")
VALID_PACKS = ("open", "wild", "code", "custom")
VALID_TARGETS = (100, 250, 500, 1000)
DEFAULT_TARGET = 250
VOICE = ["Could you write that down for me?", "What time does the museum close?"]
WHISPER = ["Is there a pharmacy near here?", "Can I leave my luggage here until three?"]
SHAPE_PASS_N, SHAPE_MIN_TAKES = 5, 10
BREAK_EVERY = 100
RECENT_N = 20
LOW_BATT_MV = 3500

GUARD_HINT = {
    "aloud": "Band picked up voiced audio.",
    "breathy": "High airflow detected.",
    "nothing": "Low signal level — check band fit or raise gain.",
}
TIP = {
    "band": "Low signal level — check band fit or raise gain.",
    "low": "Try articulating vowels and consonants slightly more distinctly.",
    "near": "Close to the target modulation line.",
    "good": "Signal modulation is in range.",
}


def hint(r, avg):
    """Optional note for the user-initiated Shape practice view."""
    if r["guard"]:
        return GUARD_HINT[r["guard"]]
    if not r["band_ok"]:
        return TIP["band"]
    a = avg["shape"] if avg else r["shape"]
    return TIP["low" if a < G.SHAPE_LOW else "near" if a < G.SHAPE_TARGET else "good"]


INTRO = {
    "check": [
        "Place the band snugly against your throat, slightly to one side of your Adam's apple.",
        "Keep it in a consistent spot across your session.",
        "Press Start check, then hold still and stay quiet for 3 seconds.",
    ],
    "voice": [
        "Optional diagnostic: read each sentence aloud in your natural speaking voice.",
        "Press Next (or Space) after each sentence to verify audio pickup.",
    ],
    "whisper": [
        "Optional diagnostic: whisper each sentence at your comfortable level.",
        "Press Next (or Space) after each sentence.",
    ],
    "shape": [
        "Optional closed-mouth practice: view signal modulation (Shape) as you experiment with placement.",
        "Press Next (or Space) after each sentence.",
    ],
    "record": [],
    "extra": [],
}


def _battery_percent_fallback(mv: int) -> int:
    points = [(3300, 0), (3600, 10), (3700, 30), (3800, 55), (3900, 70), (4000, 82), (4100, 92), (4200, 100)]
    if mv <= points[0][0]:
        return 0
    for (v0, p0), (v1, p1) in zip(points, points[1:]):
        if mv <= v1:
            return round(p0 + (p1 - p0) * (mv - v0) / (v1 - v0))
    return 100


def _board_telemetry(board, gain_fallback: int = 40) -> dict:
    """Canonical board telemetry using Board.telemetry() / parse_status / battery_percent with safe fallback."""
    if hasattr(board, "telemetry"):
        try:
            tel = dict(board.telemetry() or {})
            if tel.get("gain") is None:
                tel["gain"] = gain_fallback
            return tel
        except Exception:
            pass
    status = getattr(board, "status", "") or ""
    parse_fn = getattr(murmur, "parse_status", None)
    batt_fn = getattr(murmur, "battery_percent", _battery_percent_fallback)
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
    tel.setdefault("vbus", None)
    tel.setdefault("chg", None)
    tel.setdefault("power_state", None)
    tel.setdefault("pdm", None)
    tel.setdefault("id", None)
    if not tel.get("link"):
        tel["link"] = "ble" if getattr(board, "wireless", False) else "usb"
    if tel.get("gain") is None:
        tel["gain"] = gain_fallback
    return tel


def _playback_wav(pcm: np.ndarray) -> bytes:
    """16 kHz mono WAV with 2nd-order 80 Hz HPF and normalized loudness for spot-check playback."""
    from scipy.signal import butter, sosfilt

    x = np.asarray(pcm, dtype=np.float32)
    if len(x):
        x = x - x.mean()
        x = sosfilt(butter(2, 80, "highpass", fs=RATE, output="sos"), x)
        peak = float(np.percentile(np.abs(x), 99.9))
        if peak > 1e-6:
            x = x * (0.55 * 32767.0 / peak)
    out = np.clip(x, -32767, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(out.tobytes())
    return buf.getvalue()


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
    """What Soniox's real-time model hears in an optional diagnostic take.

    Uses bundled Silently Cloud STT automatically in Cloud mode (no local API key required),
    falling back to local SONIOX_API_KEY in Self-Hosted mode.
    """
    from silently.demo.client import cloud_credentials, cloud_stt, preprocess_for_stt, soniox_direct_stt

    u, tok = cloud_credentials()
    if u and tok:
        return cloud_stt(preprocess_for_stt(audio_i16))

    api_key = key("SONIOX_API_KEY", required=False)
    if not api_key:
        raise RuntimeError("Enter your access code in Setup (or add a Soniox key in Advanced settings) for live transcription check.")

    return soniox_direct_stt(audio_i16, api_key)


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
        self.args_ns, self.name = a, a.name
        self.lock = threading.RLock()
        cfg = config.load()
        ble_address = getattr(a, "ble_address", "") or cfg.get("ble_address", "")
        self.gain = max(0, min(80, int(getattr(a, "gain", cfg.get("hw_gain", 40)))))
        board_kw = dict(port=None, fake=a.fake, link=a.link, name=getattr(a, "ble_name", ""))
        if ble_address and "address" in inspect.signature(murmur.Board.__init__).parameters:
            board_kw["address"] = ble_address
        self.board = murmur.Board(**board_kw)
        self.board.wait_for_audio()
        self.board.send(f"g{self.gain}")
        time.sleep(0.2)

        self.manifest = murmur.Manifest(TAKES)
        self.tape = Continuous(self.board, os.path.join(TAKES, "continuous", f"{time.strftime('%Y%m%d-%H%M%S')}_{self.name}.wav"))
        print(f"Recording everything to {self.tape.path}", flush=True)
        self.state_path = (os.path.join(RUNS_DIR, "enroll", f"{self.name}.json") if TAKES == TAKES_DIR
                           else os.path.join(TAKES, f"enroll_{self.name}.json"))
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        st = json.load(open(self.state_path, encoding="utf-8")) if os.path.exists(self.state_path) else {}

        # Default step for new sessions is straight into "record" (no mandatory band check / voice / shape gates).
        self.step = st.get("step", "record")
        if self.step not in STEPS:
            self.step = "record"
        arg_style = getattr(a, "speech_style", "") or ""
        style = arg_style or st.get("speech_style") or cfg.get("speech_style", "whisper")
        self.speech_style = style if style in VALID_STYLES else "whisper"
        self.pack = st.get("pack", "open")
        if self.pack not in VALID_PACKS:
            self.pack = "open"
        self.target = int(st.get("target", DEFAULT_TARGET))
        if self.target < 1:
            self.target = DEFAULT_TARGET
        self.custom_prompts = [p for p in st.get("custom_prompts", []) if isinstance(p, str) and p.strip()]
        self.closed_mouth_hints = bool(st.get("closed_mouth_hints", False))
        self.paused = False

        self.check = st.get("check")
        self.asr = {"voice": st.get("voice", []), "whisper": st.get("whisper", [])}
        self.shape_hist = st.get("shape", [])
        self.breaks_done = set(st.get("breaks_done", []))
        self.recent = st.get("recent", [])
        self.last_take_path = st.get("last_take_path") or None
        self.last_quality = None

        self.packs = {
            "open": self._lines(os.path.join(PROMPTS_DIR, "open.txt")),
            "wild": self._lines(os.path.join(PROMPTS_DIR, "wild.txt")),
            "code": self._lines(os.path.join(PROMPTS_DIR, "code.txt")),
            "custom": list(self.custom_prompts),
        }
        self.lists = {
            "record": self._active_pack_lines(),
            "extra": list(dict.fromkeys(self.packs["wild"] + self.packs["code"])),
        }
        self.practice = self._lines(os.path.join(PROMPTS_DIR, "game.txt"))
        random.Random(self.name).shuffle(self.practice)
        self.folders, self.saved, self.note, self.kind, self.error = {}, [], "", "", ""
        self.i = 0
        self._enter(self.step, keep=True)

    @staticmethod
    def _lines(path):
        return [s.strip() for s in open(path, encoding="utf-8") if s.strip()]

    def _active_pack_lines(self) -> list[str]:
        if self.pack == "custom":
            return list(self.custom_prompts)
        return list(self.packs.get(self.pack, self.packs["open"]))

    def label(self, step=None, pack=None):
        st = step or self.step
        if st == "record":
            pk = pack or self.pack
            return f"{self.name}-{pk if pk in VALID_PACKS else 'open'}"
        suffix = {"extra": "extra", "shape": "practice"}.get(st, st)
        return f"{self.name}-{suffix}"

    def _load_manifest_by_label(self) -> dict[str, set[str]]:
        try:
            st = os.stat(self.manifest.path)
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return {}
        if getattr(self, "_manifest_sig", None) != sig:
            by_label: dict[str, set[str]] = {}
            with open(self.manifest.path, encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    by_label.setdefault(r["label"], set()).add(r["prompt"])
            self._manifest_sig = sig
            self._done_by_label = by_label
        return self._done_by_label

    def done_prompts(self, step, pack=None):
        by_label = self._load_manifest_by_label()
        return set(by_label.get(self.label(step, pack=pack), ()))

    def total_recorded(self) -> int:
        """Total unique training prompts recorded across all training packs (open, extra, wild, code, custom)."""
        by_label = self._load_manifest_by_label()
        suffixes = ("open", "extra", "wild", "code", "custom")
        return sum(len(by_label.get(f"{self.name}-{s}", ())) for s in suffixes)

    def save_state(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({
                "step": self.step,
                "speech_style": self.speech_style,
                "pack": self.pack,
                "target": self.target,
                "custom_prompts": self.custom_prompts,
                "closed_mouth_hints": self.closed_mouth_hints,
                "check": self.check,
                "voice": self.asr["voice"],
                "whisper": self.asr["whisper"],
                "shape": self.shape_hist,
                "breaks_done": sorted(self.breaks_done),
                "recent": self.recent[-200:],
                "last_take_path": self.last_take_path,
            }, f, indent=1)
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------ steps & controls
    def _rebuild_todo(self, step=None):
        st = step or self.step
        self.lists["record"] = self._active_pack_lines()
        if st in ("record", "extra"):
            done = self.done_prompts(st)
            self.todo = [p for p in self.lists[st] if p not in done]

    def _enter(self, step, keep=False):
        self.step, self.note, self.kind, self.saved = step, "", "", []
        self.paused = False
        if step in ("voice", "whisper") and not keep:
            self.asr[step] = []
        self.i = len(self.asr[step]) if step in ("voice", "whisper") else 0
        if step in ("record", "extra"):
            self._rebuild_todo(step)
        self.a = self.board.now()
        self.save_state()

    def configure(self, payload: dict):
        """Update speech_style, pack, target, custom_prompts, or closed_mouth_hints without losing saved takes."""
        with self.lock:
            changed_pack = False
            if "speech_style" in payload:
                style = str(payload["speech_style"] or "").strip().lower()
                if style in VALID_STYLES:
                    prev_style = self.speech_style
                    self.speech_style = style
                    cfg_updates = {"speech_style": style}
                    apply_gain = payload.get("apply_gain")
                    explicit_gain = "gain" in payload and payload["gain"] is not None
                    if style in ("whisper", "dysphonic", "silent") and not explicit_gain and (
                        apply_gain is True or (apply_gain is None and style != prev_style)
                    ):
                        rec_gain = int(config.speech_style_defaults(style).get("hw_gain", self.gain))
                        g = max(0, min(80, rec_gain))
                        self.gain = g
                        self.board.send(f"g{g}")
                        cfg_updates["hw_gain"] = g
                    config.save(cfg_updates)
            if "gain" in payload and payload["gain"] is not None:
                try:
                    g = max(0, min(80, int(payload["gain"])))
                    self.gain = g
                    self.board.send(f"g{g}")
                    config.save({"hw_gain": g})
                except (TypeError, ValueError):
                    pass
            if "custom_prompts" in payload:
                raw = payload["custom_prompts"]
                if isinstance(raw, str):
                    lines = [line.strip() for line in raw.splitlines() if line.strip()]
                elif isinstance(raw, list):
                    lines = [str(line).strip() for line in raw if str(line).strip()]
                else:
                    lines = []
                self.custom_prompts = list(dict.fromkeys(lines))
                self.packs["custom"] = list(self.custom_prompts)
                changed_pack = True
            if "pack" in payload:
                pk = str(payload["pack"] or "").strip().lower()
                if pk in VALID_PACKS:
                    self.pack = pk
                    changed_pack = True
            if "target" in payload:
                try:
                    t = int(payload["target"])
                    if t >= 1:
                        self.target = t
                except (TypeError, ValueError):
                    pass
            if "closed_mouth_hints" in payload:
                self.closed_mouth_hints = bool(payload["closed_mouth_hints"])
            if changed_pack and self.step == "record":
                self._rebuild_todo("record")
                self.a = self.board.now()
            self.save_state()

    def set_gain(self, gain_val: int):
        with self.lock:
            g = max(0, min(80, int(gain_val)))
            self.gain = g
            self.board.send(f"g{g}")
            config.save({"hw_gain": g})

    def skip(self):
        """Skip the current prompt without saving a take."""
        with self.lock:
            if self.step in ("record", "extra") and getattr(self, "todo", None):
                self.todo.pop(0)
                self.a = self.board.now()
                self.note, self.kind = "Skipped.", ""

    def pause(self):
        with self.lock:
            self.paused = True
            self.note, self.kind = "Paused.", ""

    def resume(self):
        with self.lock:
            self.paused = False
            self.a = self.board.now()
            self.note, self.kind = "", ""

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
        if step in ("record", "extra"):
            return len(self.done_prompts(step))
        return 0

    def folder(self):
        lab = self.label()
        if lab not in self.folders:
            self.folders[lab] = os.path.join(TAKES, f"{time.strftime('%Y%m%d-%H%M%S')}_{lab}")
        return self.folders[lab]

    def _take(self, prompt):
        """Save from the last Next (or Redo/Resume) to now as this step's next take; returns (audio, row, notes, quality)."""
        time.sleep(POST_S)
        b = self.board.now()
        a = max(self.a, b - int(MAX_S * RATE))
        fold = self.folder()
        n = len([f for f in os.listdir(fold) if f.endswith(".wav") and not f.endswith("_imu.wav")]) if os.path.isdir(fold) else 0
        audio, row = murmur.save_recording(self.board, a, b, fold, f"{n + 1:04d}")
        row = {**row, "kind": "take", "label": self.label(), "prompt": prompt}
        self.manifest.add(row)
        self.last_take_path = os.path.join(TAKES, row["file"])
        self.a = b - int(POST_S * RATE)

        tel = _board_telemetry(self.board, self.gain)
        rms = float(row["rms_dbfs"])
        peak = float(row["peak_dbfs"])
        missing = int(row["missing_samples"])
        pdm_err = tel.get("pdm") == "err"
        clipped = peak > -1.0
        dropped = missing > 1600
        silent = rms < -85.0 or peak < -75.0

        notes = []
        if pdm_err:
            notes.append("Band microphone sensor error — try restarting your band.")
        if clipped:
            notes.append("Input clipped — try lowering gain.")
        if dropped:
            notes.append(f"{missing / RATE:.1f} s of audio dropped — check Bluetooth connection.")
        if silent:
            notes.append("Very low signal — check band fit or raise gain.")
        quality = {
            "rms_dbfs": rms,
            "peak_dbfs": peak,
            "missing_samples": missing,
            "seconds": float(row["seconds"]),
            "clipped": clipped,
            "dropped": dropped,
            "silent": silent,
            "pdm_err": pdm_err,
        }
        return audio, row, notes, quality

    def next(self):
        with self.lock:
            if self.paused:
                self.paused = False
            s = self.sentence()
            if s is None:
                return
            audio, row, notes, quality = self._take(s)
            self.last_quality = quality
            self.note = " ".join(notes)
            if quality["pdm_err"]:
                self.kind = "bad"
            elif quality["clipped"] or quality["dropped"] or quality["silent"]:
                self.kind = "warn"
            else:
                self.kind = ""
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
                # Objective feedback only during recording — never run G.verdict() / GUARD_HINT scolding!
                if self.speech_style == "silent" and self.closed_mouth_hints and not notes:
                    from silently.demo.client import contrast
                    c_db = contrast(audio)
                    self.note = f"Signal contrast: {c_db:.1f} dB"
            self.save_state()

    def _recognize(self, item, audio):
        try:
            item["heard"] = soniox(audio)
            item["acc"] = round(word_acc(item["prompt"], item["heard"]), 2)
        except BaseException as e:
            item["heard"], item["acc"] = f"[Soniox failed: {e}]", None
        with self.lock:
            self.save_state()

    def redo(self):
        with self.lock:
            self.paused = False
            self.a, self.note, self.kind = self.board.now(), "Recording again from now.", ""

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
            self.last_take_path = os.path.join(TAKES, self.saved[-1]["file"]) if self.saved else None
            self.a, self.note, self.kind = self.board.now(), "Previous take deleted — ready to record again.", ""
            self.save_state()

    def run_check(self):
        """Optional 3 s diagnostic check: audio arriving, nothing dropped, sane level, file saved and read back."""
        with self.lock:
            while self.board.now() - self.oldest() < 3 * RATE:
                time.sleep(0.1)
            b = self.board.now()
            a = b - 3 * RATE
            fold = os.path.join(TAKES, "clips")
            stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{self.label('check')}"
            audio, row = murmur.save_recording(self.board, a, b, fold, stem)
            row = {**row, "kind": "clip", "label": self.label("check"), "prompt": ""}
            self.manifest.add(row)
            tel = _board_telemetry(self.board, self.gain)
            problems = []
            with wave.open(os.path.join(TAKES, row["file"]), "rb") as w:
                back = w.getnframes()
            if back != len(audio):
                problems.append("test file could not be read back cleanly")
            if tel.get("pdm") == "err":
                problems.append("Band microphone sensor error — try restarting your band.")
            if int(row["missing_samples"]) > RATE // 20:
                problems.append(f"{int(row['missing_samples']) / RATE:.1f} s of audio dropped over Bluetooth")
            rms, peak = float(row["rms_dbfs"]), float(row["peak_dbfs"])
            if rms < -90 or np.ptp(audio) == 0:
                problems.append("band is sending silence (check microphone)")
            if peak > -1:
                problems.append("input clipped — lower gain or stay still during the check")
            self.check = {
                "ok": not problems,
                "problems": problems,
                "rms": rms,
                "peak": peak,
                "file": row["file"],
                "batt_mv": tel.get("batt_mv"),
                "battery": tel.get("battery"),
                "vbus": tel.get("vbus"),
                "chg": tel.get("chg"),
                "power_state": tel.get("power_state"),
                "pdm": tel.get("pdm"),
            }
            self.save_state()

    def oldest(self):
        with self.board.lock:
            return self.board.audio[0][0] if self.board.audio else self.board.now()

    def batt(self):
        return _board_telemetry(self.board, self.gain).get("batt_mv")

    def level(self):
        """Live meter: the last 0.3 s over the quiet floor of the last 5 s, dB (300-3000 Hz)."""
        b = self.board.now()
        x, _ = self.board.audio_between(max(b - 5 * RATE, self.oldest()), b)
        core, _, _ = C.frame_levels(x)
        if len(core) < 20:
            return 0.0
        return round(float(core[-15:].mean() - np.percentile(core, 10)), 1)

    def meter(self) -> dict:
        """Live 100 ms level + band telemetry for GET /meter."""
        b = self.board.now()
        win = RATE // 10  # 100 ms
        x, _ = self.board.audio_between(max(b - win, self.oldest()), b)
        rms, peak = murmur.levels(x)
        tel = _board_telemetry(self.board, self.gain)
        try:
            lvl = self.level()
        except Exception:
            lvl = 0.0
        return {
            "rms_dbfs": round(float(rms), 1),
            "peak_dbfs": round(float(peak), 1),
            "clipped": bool(peak > -1.0),
            "level": lvl,
            "gain": self.gain,
            "band": {
                "battery": tel.get("battery"),
                "batt_mv": tel.get("batt_mv"),
                "vbus": tel.get("vbus"),
                "chg": tel.get("chg"),
                "power_state": tel.get("power_state"),
                "pdm": tel.get("pdm"),
                "id": tel.get("id"),
                "link": tel.get("link"),
            },
        }

    def last_wav_bytes(self) -> bytes | None:
        with self.lock:
            p = self.last_take_path
        if not p or not os.path.exists(p):
            return None
        with wave.open(p, "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        return _playback_wav(pcm)

    def status(self):
        with self.lock:
            tel = _board_telemetry(self.board, self.gain)
            st = {
                "name": self.name,
                "step": self.step,
                "sentence": self.sentence(),
                "note": self.note,
                "kind": self.kind,
                "error": self.error,
                "batt_mv": tel.get("batt_mv"),
                "battery": tel.get("battery"),
                "low_batt": LOW_BATT_MV,
                "band": tel,
                "gain": self.gain,
                "speech_style": self.speech_style,
                "pack": self.pack,
                "target": self.target,
                "packs": {k: len(v) for k, v in self.packs.items()},
                "custom_prompts": list(self.custom_prompts),
                "custom_prompts_count": len(self.custom_prompts),
                "closed_mouth_hints": self.closed_mouth_hints,
                "paused": self.paused,
                "has_last_wav": bool(self.last_take_path and os.path.exists(self.last_take_path)),
                "last_quality": self.last_quality,
                "dropped": self.board.missing,
                "intro": INTRO.get(self.step, []),
                "check": self.check,
                "total_recorded": self.total_recorded(),
            }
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
                n = self.n_done(self.step)
                pack_total = len(self.lists[self.step])
                goal = pack_total if (self.step == "extra" or self.pack == "custom") else min(self.target, pack_total) if pack_total else self.target
                milestone = None
                if n > 0 and goal > 0 and n == goal:
                    milestone = {"count": n, "message": f"Target reached: {n} sentences recorded!", "target_reached": True}
                elif n > 0 and n % BREAK_EVERY == 0:
                    milestone = {"count": n, "message": f"{n} sentences recorded"}
                st.update(
                    n=n,
                    total=goal,
                    pack_total=pack_total,
                    target_reached=bool(goal > 0 and n >= goal),
                    can_undo=bool(self.saved),
                    break_due=False,  # never ambush with forced full-screen break overlay
                    milestone=milestone,
                )
            if self.step == "done" or self.step == "extra":
                st["open_n"] = self.total_recorded()
            return st

    def goto(self, step):
        with self.lock:
            if step in STEPS:
                self._enter(step)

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
            data = body if isinstance(body, (bytes, bytearray)) else body.encode()
            self.send_response(code)
            ct = kind if isinstance(body, (bytes, bytearray)) else kind + "; charset=utf-8"
            self.send_header("Content-Type", ct)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = 0
            if n <= 0 or n > 1024 * 1024:
                return {}
            try:
                raw = self.rfile.read(n).decode("utf-8", errors="replace").strip()
                data = json.loads(raw) if raw else {}
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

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
            path = self.path.split("?")[0]
            if path == "/":
                self.reply(load_page(), "text/html")
            elif path == "/favicon.ico":
                ico_path = os.path.join(ASSETS_DIR, "silently.ico")
                if os.path.isfile(ico_path):
                    with open(ico_path, "rb") as f:
                        body = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/x-icon")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(204)
                    self.end_headers()
            elif path == "/meter":
                try:
                    self.reply(json.dumps(sess.meter()))
                except BaseException as e:
                    self.reply(json.dumps({"error": f"Lost the band: {e}"}), code=503)
            elif path == "/last.wav":
                wav_bytes = sess.last_wav_bytes()
                if wav_bytes is None:
                    self.reply(json.dumps({"error": "No recording saved yet."}), code=404)
                else:
                    self.reply(wav_bytes, "audio/wav")
            else:
                self.reply(json.dumps(sess.status()))

        def do_POST(self):
            if not self._check_local(require_json=True):
                return
            path, _, q = self.path.partition("?")
            payload = self._read_json_body()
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
                elif path == "/skip":
                    sess.skip()
                elif path == "/pause":
                    sess.pause()
                elif path == "/resume":
                    sess.resume()
                elif path == "/config":
                    sess.configure(payload)
                elif path == "/gain":
                    if "gain" in payload:
                        sess.set_gain(payload["gain"])
                elif path == "/begin":
                    with sess.lock:
                        sess.paused = False
                        sess.a, sess.note, sess.kind = sess.board.now(), "", ""
                elif path == "/undo":
                    sess.undo()
                elif path == "/check":
                    sess.run_check()
                elif path == "/goto":
                    target_step = payload.get("step") or q.partition("=")[2]
                    sess.goto(target_step)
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
    cfg = config.load()
    default_gain = int(cfg.get("hw_gain", 40))
    default_style = cfg.get("speech_style", "whisper")
    if default_style not in VALID_STYLES:
        default_style = "whisper"

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", help="the speaker, e.g. blake (labels: <name>-open etc.)")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--link", default="ble", choices=("ble", "usb", "auto"),
                    help="ble (default: a cable can come loose mid-session)")
    ap.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    ap.add_argument("--ble-address", default="", help="Bluetooth device address override")
    ap.add_argument("--speech-style", default=default_style, choices=VALID_STYLES,
                    help="speech style preset: whisper, dysphonic, silent, or custom")
    ap.add_argument("--gain", type=int, default=default_gain)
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
        print(f"Saved. {sess.name}: {sess.total_recorded()} recorded.")


if __name__ == "__main__":
    main()
