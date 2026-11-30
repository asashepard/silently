#!/usr/bin/env python3
"""signal_game.py: a practice game for silent throat speech. A local page with a live trace of what the band hears.

    .venv\\Scripts\\python tools\\signal_game.py --name mike              # with the band, D12 reading every sentence
    .venv\\Scripts\\python tools\\signal_game.py --name mike --no-reader  # no GPU: local scores only
    .venv\\Scripts\\python tools\\signal_game.py --name sam --test 10   # a fresh player: check, practice, check
    .venv\\Scripts\\python tools\\signal_game.py --silent-url https://...modal.run   # step 3 with the full recognizer
    python tools/signal_game.py --replay "takes/20261030-214147_throat-wild/*[0-9].wav" --demo   # no band: plays takes

Space does everything: start a take, and it stops by itself when you go quiet (or press Space again). R redoes the last
sentence, 1/2/3 jump to a step, M mutes the sounds.

Step 1, Find your voice: the band's fit (still, then normal breathing), the two edges on purpose (whisper "hello
    there", then mouth it holding your breath), then the middle: lips closed, a little breath out through the nose,
    words shaped with the tongue. A live dot on a map shows hiss (left-right) and body (up-down), and pulses when the
    sound changes. Passed after MOVE_PASS tries in the zone with Shape at STEP1_SHAPE. The zone is set from Asa's
    recorded takes (see the constants), provisional until he records five modes on purpose.
Step 2, Sentences: mouth a sentence. The headline is Shape (does the sound change from one sound to the next?),
    averaged over your last five clean sentences. Shape is the one trait D12 can't read without (lab/REPORT-sg-d12.md),
    it orders Asa, Mike and Colin as recognition does, and it moves with technique (Asa mouthing with no air drops to
    Mike's level). Take by take it barely predicts readability, so tips coach the average, a habit, not one take.
    Band check (the loudness swing): pass or fail. Pace (against Asa's): a gentle hint only, since it's likely
    specific to the model that learned Asa. The recognizer's view: D12 itself (tools/reader_service.py) scores how
    well the audio supports the sentence, Asa's typical take = 100 (Mike 28, Colin 22); shown second, since it's
    Asa's model.
Step 3, Test: mouth TEST3_N sentences; the full recognizer (the live demo's, tools/silent_service.py; deploy it with
    SILENTLY_SET=n4d12 for the D12 models, then pass its URL as --silent-url or SILENTLY_URL) shows what it heard,
    and D12's readability is the headline. Without a URL, or with --no-reader, it records and scores locally only.

Before/after test (--test 10): for a fresh player. Step 1, then a cold check of 10 sentences with no feedback, then
practice (step 2 rounds), then 10 different sentences again with no feedback, and a before vs after summary of
Shape (the primary measure) and the recognizer's view. The check sentences never appear in practice.

Practice sentences: tools/game_sentences.txt, written for the game, never recorded for training (checked against
takes/manifest.tsv and lab/ text). Saves the scores to runs/game/<name>_<time>.json and every take's audio beside it, in runs/game/<name>_<time>/
"""
import argparse
import glob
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

from silently.enroll import signal_core as C
from silently.paths import PROMPTS_DIR, RUNS_DIR, STATIC_DIR, TAKES_DIR

RATE = C.RATE
# Shape target: Asa's early stretches (lab/REPORT-signal.md). Marks: median per speaker. Below SHAPE_LOW is Mike's and
# Colin's range (and Asa's when mouthing with no air, 3.2).
SHAPE_TARGET, SHAPE_LOW, SHAPE_RANGE = 3.9, 3.5, (2.0, 6.0)
SHAPE_MARKS = {"Asa": 4.4, "Mike": 3.2, "Colin": 3.0}
AVG_N = 5  # the running average: last five clean sentences
# Pace, syllables per second of speech: Asa's wild takes p10 3.5, median 4.35, p90 5.3; Mike 2.9, Colin 3.5.
PACE_OK, PACE_RANGE, PACE_ASA = (3.5, 5.3), (1.5, 7.0), 4.35
PACE_MARKS = {"Asa": 4.35, "Mike": 2.9, "Colin": 3.5}
BAND_MIN = 11.0  # swing_mid dB; Asa 19.9, Mike 13.6, Colin 17.0; mouthed with no air 9.6
# Reader, nats per word the audio adds to the true sentence: Asa's wild median 4.37 (p10 3.37), Mike 1.23, Colin 0.97.
READER_FULL = 4.4
READER_MARKS = {"Asa": 100, "Mike": 28, "Colin": 22}
GUARDS = {"aloud": "That was out loud: the band heard your voice. Keep the voice off.",
          "breathy": "Too much air: that's a whisper. Less breath, more tongue.",
          "nothing": "The band barely heard that. Check it sits snug against your throat, then try a little firmer."}
TIPS = {"band": "The band only just hears you. Check it's snug in the same spot, then press each sound a touch firmer.",
        "low": "Over your last few sentences the sound barely changes from one sound to the next. Let a little air "
               "move as you mouth, a quiet breath behind every word, and make each sound distinct from the last.",
        "near": "Close. Keep that air moving and make each sound a bit more different from the one before: open "
                "for the vowels, firm for the consonants.",
        "good": "Your last few sentences are on target. Keep doing exactly that."}
PACE_HINT = {"slow": "Small thing: a bit slower than Asa's pace. Try your normal talking speed.",
             "fast": "Small thing: a bit faster than Asa's pace. Try your normal talking speed."}
CAL_S = 3.0
SENTENCES_PER_ROUND = 10
TEST3_N = 5  # step 3: sentences per test
PRACTICE_ROUNDS = 2  # test mode: practice rounds before Space offers the after check
SPEECH_DB = 8.0  # above the quiet floor counts as signal
# auto-stop: after some signal, this much quiet ends the take; max length; give up if nothing is heard
END_QUIET = {"sent": 1.0, "voice": 0.8}
MAX_S = {"sent": 15.0, "voice": 7.0}
NOTHING_S = {"sent": 6.0, "voice": 5.0}

# ---- step 1, the zone ----
# PROVISIONAL: set from Asa's recorded takes by kind, take by take, with signal_core.features (scratch zone_eval.py,
# 2026-11-05). Re-set once Asa records five modes on purpose: his way, as Mike, whisper, no air, out loud.
#   hiss = features "air": 2-6 kHz minus 300-1000 Hz during speech, each over its floor (dB; higher is breathier)
#   body = loudest moments (p95, 300-3000 Hz) over the quiet floor (dB)
#               hiss median [p10, p90]    body median [p10, p90]   in the zone
#   Asa wild     -7.9 [-9.9, -6.3]         16.0 [13.2, 19.4]        98%
#   Asa whisper  +2.0 [+0.4, +4.5]         20.2 [18.8, 23.2]         0% (97% "whisper")
#   Asa no air   -0.3 [-3.5, +4.0]          9.4 [ 7.1, 13.4]         2% (67% "too little", 29% "breathy")
#   Asa voiced  -12.2                      46.1 [43.2, 48.8]         0% (100% "out loud")
#   Mike (1-60)  -4.1 [-6.5, -2.4]         12.4 [ 9.5, 14.4]        15%
#   Colin (1-60) -3.1 [-4.1, -2.0]         13.6 [10.8, 15.6]         5%
# Asa's single NATO words (11-02) read hissier (-2.9) and land in the zone only ~30%: short or that session, unknown.
# So step 1 uses phrases of two seconds or more, and a stuck player can move on (Space after SKIP_AFTER tries).
HISS_MAX = -5.0      # hissier than this is "breathy" (Mike and Colin's side)
WHISPER_HISS = -1.0  # this hissy with body >= WHISPER_BODY: a whisper (the step 2 guard, unchanged)
WHISPER_BODY = 15.0
BODY_MIN = 11.0      # less body: "too little" (no air)
BODY_LOUD = 30.0     # more: out loud
ZONE_MARKS = {"Asa": (-7.9, 16.0), "Mike": (-4.1, 12.4), "Colin": (-3.1, 13.6), "whisper": (2.0, 20.2), "no air": (-0.3, 9.4)}
MAP_RANGE = dict(hiss=(-14.0, 6.0), body=(0.0, 36.0))
# Shape on short phrases: below sentences (Asa's single words 2.8 vs sentences 4.5), so the bar is SHAPE_LOW, above
# Mike (3.1), Colin (3.0) and Asa with no air (3.2) on sentences. Provisional like the zone.
STEP1_SHAPE = SHAPE_LOW
MIDDLE_N, MOVE_PASS, SKIP_AFTER = 2, 5, 10
BREATH_DB = 3.0  # fit check: normal breathing should lift the loudest moments this far over the still floor
FIT_S = 5.0
LIVE_S = 0.8  # the live dot: the last this many seconds
EDGES = {"whisper": 'Whisper "hello there"', "none": 'Hold your breath, mouth "hello there"'}
MIDDLE_PROMPTS = ["hello there", "good morning", "I am ready now", "nice to meet you"]
MOVE_PROMPTS = ["ah, ee, oo, ah, ee, oo", "one, two, three, four, five"]
# How to describe it, rotated across sessions (the run file keeps which one was shown). From Asa's own account: lips
# closed, the target in the throat and upper mouth, felt with the tongue; some air happens to go out of the nose.
CUES = ["Lips closed. Let a little breath flow out through your nose the whole time, without pushing. Shape the words "
        "with your tongue inside your mouth, aimed at the roof of your mouth and the back of your throat. Someone next to "
        "you shouldn't hear a hiss.",
        "Keep your lips together and breathe out gently through your nose, like a slow, relaxed sigh. While the air "
        "flows, move your tongue as if you were talking. Feel the words at the roof of your mouth, not at your lips. "
        "No hiss.",
        "Mouth closed, voice off. Let a quiet stream of air leave through your nose, and say the words with your tongue "
        "against the roof of your mouth and the back of your throat. It should feel like talking inside your mouth, not "
        "whispering out of it."]
NOSE_CHECK = "Check: a finger under your nose should feel a faint, steady breath."
ZONE_SAY = {"zone": "In the zone.",
            "hissy": "A bit breathy: the band hears hiss. Less air, more tongue.",
            "whisper": "That's a whisper. Lips closed, and much less breath.",
            "little": "Too little: the band barely hears it. Let a little air flow through your nose.",
            "voice": "Voice on: that was out loud. Keep the voice off."}
ZONE_WORD = {"zone": "in the zone", "hissy": "breathy", "whisper": "whisper", "little": "too little", "voice": "out loud"}


def syllables(text):
    n = 0
    for w in re.findall(r"[a-z']+", text.lower()):
        k = len(re.findall(r"[aeiouy]+", w))
        k -= w.endswith("e") and not w.endswith(("le", "ee")) and k > 1
        n += max(1, k)
    return n


def speech_span(x):
    """Seconds from the first to the last run of signal (3+ frames above the take's 10th percentile + 8 dB)."""
    P = C.power(x)
    if len(P) < 3:
        return len(x) / RATE
    core = C.db(P, C._mask["core"])
    run = np.convolve(core > np.percentile(core, 10) + 8, np.ones(3), "same") >= 3
    w = np.flatnonzero(run)
    return (w[-1] - w[0] + 1) * C.HOP / RATE if len(w) >= 3 else len(x) / RATE


def verdict(x, text=""):
    """Local scores for one sentence take: shape, pace, band check, a guard ('', aloud, breathy, nothing). The tip
    comes from coach(), over the running average."""
    f = C.features(x)
    contrast = f["peak_dbfs"] - f["floor_dbfs"]
    guard = "aloud" if contrast > 30 else "nothing" if contrast < 6 else "breathy" if contrast >= 15 and f["air"] > -1 else ""
    shape, swing = round(float(f["vary"]), 2), round(float(f["swing_mid"]), 1)
    pace = round(syllables(text) / max(0.5, speech_span(x)), 2) if text else None
    band_ok = guard != "nothing" and swing >= BAND_MIN
    shape_ok = shape >= SHAPE_TARGET
    pace_ok = pace is None or PACE_OK[0] <= pace <= PACE_OK[1]
    return {"shape": shape, "swing": swing, "pace": pace, "guard": guard, "band_ok": bool(band_ok),
            "shape_ok": bool(shape_ok), "pace_ok": bool(pace_ok), "seconds": round(len(x) / RATE, 1)}


def running(history, n=AVG_N):
    """The habit, not the take: mean Shape and median pace over the last n clean takes. None before any."""
    ok = [h for h in history if not h["guard"]][-n:]
    if not ok:
        return None
    pace = [h["pace"] for h in ok if h["pace"] is not None]
    return {"shape": round(float(np.mean([h["shape"] for h in ok])), 2), "n": len(ok),
            "pace": round(float(np.median(pace)), 2) if pace else None}


def coach(r, avg):
    """The tip after a take, and a gentle pace hint. A warning about this take comes first (voice, whisper, nothing
    heard, band); otherwise it coaches the running average, so one odd sentence doesn't swing the advice."""
    if r["guard"]:
        return GUARDS[r["guard"]], ""
    if not r["band_ok"]:
        return TIPS["band"], ""
    a = avg["shape"] if avg else r["shape"]
    tip = TIPS["low" if a < SHAPE_LOW else "near" if a < SHAPE_TARGET else "good"]
    p = avg["pace"] if avg else r["pace"]
    hint = "" if p is None or PACE_OK[0] <= p <= PACE_OK[1] else PACE_HINT["slow" if p < PACE_OK[0] else "fast"]
    return tip, hint


def stars(r, avg):
    """The band heard a clean take; this take's Shape on target; the running average on target. The recognizer's
    view is shown beside them but gives no stars: it's Asa's model, and one sentence barely predicts another."""
    if r["guard"]:
        return 0
    return int(r["band_ok"]) + int(r["shape_ok"]) + int(bool(avg) and avg["shape"] >= SHAPE_TARGET)


def compare(before, after, seed=0):
    """Before vs after summary of the check blocks: Shape (primary) and the recognizer's view, on clean takes. The
    difference in means (after minus before) with a 95% bootstrap interval; with ten sentences a side it's wide."""
    rng = np.random.default_rng(seed)

    def side(h):
        ok = [x for x in h if not x["guard"]]
        rd = [x["reader"] for x in ok if isinstance(x.get("reader"), (int, float))]
        pc = [x["pace"] for x in ok if x["pace"] is not None]
        return dict(n=len(h), clean=len(ok), shape=round(float(np.mean([x["shape"] for x in ok])), 2) if ok else None,
                    shape_median=round(float(np.median([x["shape"] for x in ok])), 2) if ok else None,
                    reader=round(float(np.mean(rd)), 1) if rd else None, reader_n=len(rd),
                    reader_pending=sum(x.get("reader") == "pending" for x in ok),
                    pace=round(float(np.median(pc)), 2) if pc else None,
                    # words the full recognizer got, over every take it heard (a guarded take still counts if sent)
                    matched=sum(x["matched"] for x in h if "matched" in x),
                    words=sum(x["words"] for x in h if "matched" in x),
                    heard_n=sum("matched" in x for x in h),
                    heard_pending=sum(x.get("heard") == "pending" for x in h))

    def diff(a, b):
        if len(a) < 2 or len(b) < 2:
            return None
        a, b = np.asarray(a, float), np.asarray(b, float)
        boot = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(2000)]
        return dict(change=round(float(b.mean() - a.mean()), 2),
                    ci=[round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)])

    def num(h, k):
        return [x[k] for x in h if not x["guard"] and isinstance(x.get(k), (int, float))]
    return dict(before=side(before), after=side(after), shape=diff(num(before, "shape"), num(after, "shape")),
                reader=diff(num(before, "reader"), num(after, "reader")))


def zone(body, hiss):
    """Where a take (or the live window) sits: zone, hissy (breathy), whisper, little (too little), voice."""
    if body is None or body < BODY_MIN or hiss is None:
        return "little"
    if body > BODY_LOUD:
        return "voice"
    if hiss > WHISPER_HISS and body >= WHISPER_BODY:
        return "whisper"
    return "hissy" if hiss > HISS_MAX else "zone"


def voice_take(x):
    """Step 1 scores for one try, the same measures the zone was set from: body, hiss, shape and the zone."""
    f = C.features(x)
    body = round(float(f["peak_dbfs"] - f["floor_dbfs"]), 1)
    hiss = round(float(f["air"]), 1) if f["active"] > 0 else None
    return dict(body=body, hiss=hiss, shape=round(float(f["vary"]), 2), zone=zone(body, hiss))


_LOW = (C._fr >= 300) & (C._fr < 1000)  # the low side of the hiss measure, as in signal_core.features


def band_floors(x):
    """The still floor of the three bands the live dot uses (core, air, low side), medians over a quiet stretch."""
    P = C.power(x)
    if not len(P):
        return None
    return (float(np.median(C.db(P, C._mask["core"]))), float(np.median(C.db(P, C._mask["air"]))),
            float(np.median(10 * np.log10(P[:, _LOW].mean(1) + 1e-9))))


def live_dot(x, floors):
    """The live dot over the last LIVE_S: body (p95 over the still floor), hiss (as features' air, against the still
    floors) and change (how fast the band shape moves, 0-1, for the pulse). speech: enough signal to place it."""
    P = C.power(x)
    if len(P) < 5 or floors is None:
        return dict(speech=False, body=0.0, hiss=None, change=0.0, zone="little")
    fc, fa, fl = floors
    core = C.db(P, C._mask["core"])
    sp = core > fc + SPEECH_DB
    body = round(float(np.percentile(core, 95) - fc), 1)
    if sp.sum() < 4:
        return dict(speech=False, body=body, hiss=None, change=0.0, zone="little")
    air = C.db(P, C._mask["air"]) - fa
    low = 10 * np.log10(P[:, _LOW].mean(1) + 1e-9) - fl
    hiss = round(float((air - low)[sp].mean()), 1)
    S = np.stack([C.db(P, m) for m in C._shape], 1)
    S = S - S.mean(1, keepdims=True)
    i = np.flatnonzero(sp)
    i = i[1:][np.diff(i) == 1]
    flux = float(np.abs(S[i] - S[i - 1]).mean()) if len(i) else 0.0
    return dict(speech=True, body=body, hiss=hiss, change=round(min(1.0, max(0.0, (flux - 1.0) / 3.0)), 2),
                zone=zone(body, hiss))


def words_matched(said, heard):
    """How many of the sentence's words the recognizer got, in order (longest common subsequence of words)."""
    a = re.findall(r"[a-z0-9']+", said.lower())
    b = re.findall(r"[a-z0-9']+", (heard or "").lower())
    L = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            L[i + 1][j + 1] = L[i][j] + 1 if a[i] == b[j] else max(L[i][j + 1], L[i + 1][j])
    return L[-1][-1], len(a)


class ReplayBoard:
    """Stands in for the band: plays wav files in order, in real time, with a gap between them (no band needed). tick(): advance by hand, for tests."""

    def __init__(self, files, gap=1.0, manual=False):
        parts, self.spans = [], []
        pos = 0
        rng = np.random.default_rng(0)
        for f in files:
            with wave.open(f) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            q = (rng.normal(0, max(1.0, np.percentile(np.abs(x - x.mean()), 20)), int(gap * RATE)) + x.mean()).astype(np.int16)
            parts += [q, x]
            pos += len(q)
            self.spans.append((pos, pos + len(x)))
            pos += len(x)
        parts.append(np.resize(q, int(4 * RATE)))  # a quiet tail, so the last take can end
        self.x = np.concatenate(parts)
        self.t0, self.manual, self.pos = time.time(), manual, 0

    def now(self):
        if self.manual:
            return self.pos
        return int(min(len(self.x), (time.time() - self.t0) * RATE))

    def tick(self, s):
        self.pos = min(len(self.x), self.pos + int(s * RATE))

    def audio_between(self, a, b):
        return self.x[max(0, a):max(0, b)], 0

    def close(self):
        pass


class Reader:
    """D12 on Modal (tools/reader_service.py), called in the background so local scores show at once."""

    def __init__(self):
        self.status, self.detail, self.remote = "warming", "", None
        threading.Thread(target=self._warm, daemon=True).start()

    def _warm(self):
        try:
            import modal
            self.remote = modal.Cls.from_name(os.environ.get("SILENTLY_READER_APP", "silently-reader"), "Reader")()
            self.remote.warm.remote()
            self.status = "ready"
        except Exception as e:  # not deployed, not logged in, no network
            self.status, self.detail = "off", f"{type(e).__name__}: {e}"[:160]
            print("Reader unavailable:", self.detail, flush=True)

    def read(self, raw, text, done):
        def run():
            for _ in range(60):  # wait out the warm-up
                if self.status != "warming":
                    break
                time.sleep(1)
            if self.status != "ready":
                return done(None)
            try:
                v = self.remote.read.remote(raw.astype(np.int16).tobytes(), text)["read_w"]
                done(max(0, round(100 * v / READER_FULL)))  # below 0: the audio argues against the sentence; shown as 0
            except Exception as e:
                print("Reader call failed:", e, flush=True)
                done(None)
        threading.Thread(target=run, daemon=True).start()


class Recognizer:
    """The full recognizer, the live demo's (tools/silent_service.py on Modal: with SILENTLY_SET=n4d12, the D12 models,
    and Claude settles each answer), through its web URL (tools/silent_asr.py). Called in the background."""

    def __init__(self, url):
        self.url, self.status, self.detail = url, ("warming" if url else "off"), ""
        if url:
            threading.Thread(target=self._warm, daemon=True).start()

    def _warm(self):
        try:
            from silently.demo import client as silent_asr
            self.asr = silent_asr
            silent_asr.recognize(self.url, np.zeros(RATE, np.int16), timeout=240)  # wakes the GPU
            self.status = "ready"
        except Exception as e:
            self.status, self.detail = "off", f"{type(e).__name__}: {e}"[:160]
            print("Recognizer unavailable:", self.detail, flush=True)

    def read(self, raw, done):
        def run():
            for _ in range(240):
                if self.status != "warming":
                    break
                time.sleep(1)
            if self.status != "ready":
                return done(None)
            try:
                text = self.asr.recognize(self.url, raw.astype(np.int16), 180).get("text", "")
                done("" if self.asr.noise(text) else text)
            except Exception as e:
                print("Recognizer call failed:", e, flush=True)
                done(None)
        threading.Thread(target=run, daemon=True).start()


class Game:
    def __init__(self, board, sentences, name="player", reader=None, seed=None, test_n=0, recognizer=None, cue=None):
        self.b, self.name, self.reader, self.recognizer = board, name, reader, recognizer
        self.rng = random.Random(seed)
        self.sentences = list(sentences)
        self.rng.shuffle(self.sentences)
        # before/after test: two check blocks of different sentences, neither used in practice
        self.test_n, self.block, self.tests = test_n, "", {"before": [], "after": []}
        if test_n:
            assert len(self.sentences) >= 2 * test_n + SENTENCES_PER_ROUND, "not enough sentences for --test"
            self.test_sents = {"before": self.sentences[:test_n], "after": self.sentences[test_n:2 * test_n]}
            self.sentences = self.sentences[2 * test_n:]
        self.practice_rounds = 0
        self.lock = threading.RLock()
        self.level, self.phase, self.t, self.floor, self.floors = 0, "intro", board.now(), None, None
        self.after_cal, self.resume = 1, False
        self.points = 0
        self.flash, self.message = "", ""
        self.done_levels = set()
        self.lost, self.save_path = "", None
        self.pre_floor = None  # the trace's zero before the quiet is measured, moving slowly so it doesn't jump
        # step 1
        self.cue_i = self.rng.randrange(len(CUES)) if cue is None else cue % len(CUES)
        self.sub, self.fit, self.tries, self.v_last = "", None, [], None
        # step 2
        self.sent_i, self.history, self.round_start, self.rounds2 = 0, [], 0, []
        # step 3
        self.t3, self.rounds3 = [], []

    # --- bookkeeping ---------------------------------------------------------------------------------------------
    def summary(self):
        with self.lock:
            keep = ("text", "wav", "shape", "swing", "pace", "guard", "band_ok", "reader", "heard", "matched", "words", "stars", "avg")
            v_ok = [t for t in self.tries if t["sub"] in ("middle", "move")]
            out = dict(name=self.name, time=time.strftime("%Y-%m-%dT%H:%M:%S"), points=self.points,
                       step1=dict(cue=self.cue_i, cue_text=CUES[self.cue_i], fit=self.fit, tries=self.tries,
                                  in_zone=sum(t["zone"] == "zone" for t in v_ok), of=len(v_ok),
                                  good=sum(t["good"] for t in v_ok), passed=1 in self.done_levels),
                       sentences=[{k: h.get(k) for k in keep} for h in self.history], rounds=self.rounds2,
                       step3=dict(rounds=self.rounds3, current=[self._t3_row(r) for r in self.t3]))
            if self.test_n:
                out["test"] = dict(n=self.test_n, practice_rounds=self.practice_rounds, compare=self.compare(),
                                   **{b: [{k: h.get(k) for k in keep} for h in self.tests[b]] for b in ("before", "after")})
            return out

    def compare(self):
        return compare(self.tests["before"], self.tests["after"]) if self.tests["before"] else None

    def save(self):
        """Scores so far to save_path, after every take, so a lost band or a closed window keeps them."""
        if self.save_path:
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            with open(self.save_path, "w") as f:
                json.dump(self.summary(), f, indent=1)

    def lose(self, why):
        """The band dropped: say so on the page and stop reading it until reattach()."""
        with self.lock:
            self.lost = why.strip() or "Lost the band."
            if self.phase.endswith("_rec"):
                self.phase = self.phase[:-4] + "_ready"
            self.save()

    def reattach(self, board):
        """A fresh connection: measure the quiet again, then back to where the player was."""
        with self.lock:
            self.b, self.lost = board, ""
            back = self.block if self.phase in ("test_ready", "test_rec") else (self.level or 1)
            self._calibrate(back, "Band back. Hold still while it measures the quiet.", resume=True)

    def _now(self):
        return self.b.now()

    def _secs(self):
        return (self._now() - self.t) / RATE

    def _audio(self, a, b):
        return np.asarray(self.b.audio_between(a, b)[0])

    def _above(self, a, b):
        core, _, _ = C.frame_levels(self._audio(a, b))
        return core - (self.floor if self.floor is not None else 0)

    # --- moving between steps ------------------------------------------------------------------------------------
    def _calibrate(self, level, msg="Hold still while it measures the quiet.", resume=False):
        self.after_cal, self.resume, self.phase, self.t = level, resume, "cal", self._now()
        self.flash, self.message = "", msg

    def _enter(self, level, resume=False):
        if self.floor is None:
            return self._calibrate(level)
        self.flash, self.message = "", ""
        if level in ("before", "after"):  # a check block: no feedback, sentences of its own
            self.block, self.phase = level, "test_ready"
            return
        self.level = level
        if level == 1:
            if resume and self.sub and self.sub != "fit":
                self.phase = "v_ready"
            else:  # from the start (earlier tries stay in the run file)
                self.sub, self.fit, self.v_last, self.phase, self.t = "fit", None, None, "fit", self._now()
                self.tries_from = len(self.tries)
        elif level == 2:
            if not resume:
                self.round_start = len(self.history)
            self.phase = "sent_ready"
        else:
            if not resume:
                self.t3 = []
            self.phase = "t3_ready"

    def _sentence(self):
        if self.phase in ("test_ready", "test_rec"):
            return self.test_sents[self.block][min(len(self.tests[self.block]), self.test_n - 1)]
        return self.sentences[self.sent_i % len(self.sentences)]

    def _mine(self, sub=None):
        """This attempt at step 1's tries (a restart with key 1 begins a new attempt), of one stage if sub."""
        return [t for t in self.tries[getattr(self, "tries_from", 0):] if sub is None or t["sub"] == sub]

    def _prompt(self):
        """Step 1: what to mouth now."""
        if self.sub in EDGES:
            return EDGES[self.sub]
        prompts = MIDDLE_PROMPTS if self.sub == "middle" else MOVE_PROMPTS
        return prompts[len(self._mine(self.sub)) % len(prompts)]

    def _next_test(self):
        """Where Space goes from a done screen in test mode: the check before practice, then practice, then after."""
        if not self.test_n:
            return None
        if len(self.tests["before"]) < self.test_n:
            return "before"
        if self.practice_rounds and len(self.tests["after"]) < self.test_n:
            return "after"
        return None

    def _skip_ok(self):
        """A stuck player can move on: after SKIP_AFTER tries at the middle and moving, without passing."""
        return self.sub in ("middle", "move") and len(self._mine("middle") + self._mine("move")) >= SKIP_AFTER

    # --- the clock ---------------------------------------------------------------------------------------------------
    def step(self):
        with self.lock:
            if self.lost:
                return
            if self.phase == "cal" and self._secs() >= CAL_S:
                x = self._audio(self.t, self._now())
                core, _, _ = C.frame_levels(x)
                self.floor = float(np.percentile(core, 50)) if len(core) else 0.0
                self.floors = band_floors(x)
                self._enter(self.after_cal, self.resume)
            elif self.phase == "fit" and self._secs() >= FIT_S:
                a = self._above(self.t, self._now())
                lift = float(np.percentile(a, 95)) if len(a) else 0.0
                self.fit = dict(breath_db=round(lift, 1), heard=bool(lift >= BREATH_DB))
                self.sub, self.phase = "whisper", "v_ready"
                self.message = ("The band hears your breathing: good fit." if self.fit["heard"] else
                                "The band didn't hear your breathing. That's OK if it sits snug. If the dot barely moves "
                                "later, shift the band a little and press 1 to start over.")
                self.save()
            elif self.phase in ("sent_rec", "test_rec", "t3_rec", "v_rec"):
                kind = "voice" if self.phase == "v_rec" else "sent"
                a = self._above(self.t, self._now())
                sp = np.flatnonzero(a > SPEECH_DB)
                secs = self._secs()
                quiet_after = (len(a) - 1 - sp[-1]) * C.HOP / RATE if len(sp) else secs
                if (len(sp) >= 5 and quiet_after >= END_QUIET[kind]) or secs >= MAX_S[kind] or (len(sp) < 5 and secs >= NOTHING_S[kind]):
                    self._finish()

    # --- keys ----------------------------------------------------------------------------------------------------------
    def key(self, k):
        """space: start / stop / continue. redo: the last sentence again. level1-3: jump (not during a check block).
        again: another round. after: the after check (test mode, from a round's end). skip: on from step 1 when stuck."""
        with self.lock:
            if self.lost:
                return
            p = self.phase
            if k in ("level1", "level2", "level3"):
                if p in ("test_ready", "test_rec") or (self.test_n and k != "level1" and self._next_test() == "before"):
                    return  # a check block runs to the end, and nothing comes before the cold check but step 1
                return self._enter(int(k[-1]))
            if k == "skip" and p == "v_ready" and self._skip_ok():
                return self._enter(self._next_test() or 2)
            if k == "sentences" and self.level == 1 and p in ("fit", "v_ready", "l1_done"):  # step 1 on request
                return self._enter(self._next_test() or 2)
            if k == "redo" and p == "sent_ready" and len(self.history) > self.round_start:
                h = self.history.pop()
                self.points -= h["points"]
                h["undone"] = True
                self.sent_i -= 1
                self.message = "Again: same sentence."
                return
            if k == "redo" and p == "test_ready" and self.tests[self.block]:  # a false start
                self.tests[self.block].pop()["undone"] = True
                self.message = "Again: same sentence."
                return
            if k == "redo" and p == "t3_ready" and self.t3:
                self.t3.pop()["undone"] = True
                self.sent_i -= 1
                self.message = "Again: same sentence."
                return
            if k == "again" and p in ("l1_done", "l2_done", "l3_done", "test_done"):
                return self._enter({"l1_done": 1, "l3_done": 3}.get(p, 2))
            if k == "after" and p == "l2_done" and self._next_test() == "after":
                return self._enter("after")
            if k != "space":
                return
            if p == "intro":
                self._calibrate(1)
            elif p == "l1_done":
                self._enter(self._next_test() or 2)
            elif p == "before_done":
                self._enter(2)
            elif p == "l2_done":
                # in test mode Space is another round until PRACTICE_ROUNDS are done, then the after check
                nxt = self._next_test()
                self._enter("after" if nxt == "after" and self.practice_rounds >= PRACTICE_ROUNDS else 2 if nxt else 3)
            elif p == "test_done":
                self._enter(2)
            elif p == "l3_done":
                self._enter(3)
            elif p in ("sent_ready", "test_ready", "t3_ready", "v_ready"):
                self.phase, self.t, self.flash, self.message = p[:-6] + "_rec", self._now(), "", ""
            elif p in ("sent_rec", "test_rec", "t3_rec", "v_rec"):
                self._finish()

    def _keep_wav(self, x, kind):
        """Every take's audio, as the band sent it, next to the run file: <run>/<n>_<kind>.wav. Returns the path
        relative to runs/game, or None if there's no run file (replay) or the write failed."""
        if not self.save_path:
            return None
        d = self.save_path[:-5]  # the run file without .json
        self.n_wav = getattr(self, "n_wav", 0) + 1
        path = os.path.join(d, f"{self.n_wav:03d}_{kind}.wav")
        try:
            os.makedirs(d, exist_ok=True)
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(np.asarray(x, np.int16).tobytes())
        except OSError as e:
            print("Couldn't save the take's audio:", e, flush=True)
            return None
        return os.path.relpath(path, os.path.dirname(self.save_path)).replace("\\", "/")

    def _finish(self):
        x = self._audio(self.t, self._now())
        kind = {"v_rec": f"voice-{self.sub}", "test_rec": f"check-{self.block}", "sent_rec": "practice", "t3_rec": "test"}
        wav = self._keep_wav(x, kind.get(self.phase, "take"))
        if self.phase == "v_rec":
            return self._finish_voice(x, wav)
        text = self._sentence()
        r = verdict(x, text)
        r["text"], r["wav"] = text, wav
        r["reader"] = "pending" if self.reader and not r["guard"] else None
        if r["reader"] == "pending":
            self.reader.read(C.trim_speech(x), text, lambda v, r=r: self._read_done(r, v))
        # every sentence goes to the full recognizer too, so the page can show what it heard
        on = self.recognizer is not None and self.recognizer.status != "off"
        r["heard"] = "pending" if on and r["guard"] != "nothing" else None
        if r["heard"] == "pending":
            self.recognizer.read(C.trim_speech(x), lambda t, r=r: self._heard(r, t))
        if self.phase == "test_rec":  # scored and kept, nothing shown
            self.tests[self.block].append(r)
            self.message = ""
            self.save()
            if len(self.tests[self.block]) < self.test_n:
                self.phase = "test_ready"
            else:
                self.phase = "before_done" if self.block == "before" else "test_done"
        elif self.phase == "t3_rec":
            self.t3.append(r)
            self.sent_i += 1
            self.save()
            if len(self.t3) >= TEST3_N:
                self.done_levels.add(3)
                self.phase = "l3_done"
                self.rounds3.append(self._round3())
                self.save()
            else:
                self.phase = "t3_ready"
        elif self.phase == "sent_rec":
            avg = running(self.history + [r])
            r["avg"] = avg
            r["tip"], r["hint"] = coach(r, avg)
            r["stars"] = stars(r, avg)
            r["points"] = 10 * r["stars"] + 2 * (not r["guard"])
            self.points += r["points"]
            self.history.append(r)
            self.sent_i += 1
            self.flash = "hit" if r["stars"] == 3 else ""
            self.save()
            self.phase = "l2_done" if len(self.history) - self.round_start >= SENTENCES_PER_ROUND else "sent_ready"
            if self.phase == "l2_done":
                self.done_levels.add(2)
                self.practice_rounds += 1
                self.rounds2.append(self._round2())
                self.save()

    def _finish_voice(self, x, wav=None):
        """Step 1: place the try on the map, say what it was, and move on when the stage is done."""
        v = voice_take(x)
        z, sub = v["zone"], self.sub
        v.update(sub=sub, prompt=self._prompt(), wav=wav, good=bool(z == "zone" and v["shape"] >= STEP1_SHAPE))
        self.tries.append(v)
        self.v_last = v
        meant = {"whisper": "whisper", "none": "little"}.get(sub)
        self.flash = ("hit" if z == meant else "") if meant else "hit" if (v["good"] or (sub == "middle" and z == "zone")) else "miss"
        if sub == "whisper":
            self.message = ("That's a whisper: the dot went right, into the hiss. That's the thing to avoid." if z == "whisper"
                            else f"The band didn't read that as a whisper (it landed at \"{ZONE_WORD[z]}\"). Fine: you've seen where it goes.")
            self.sub = "none"
        elif sub == "none":
            self.message = ("Too little: with no air the band barely hears it. That's the other thing to avoid." if z == "little"
                            else f"Holding your breath, it landed at \"{ZONE_WORD[z]}\". Fine: now the middle.")
            self.sub = "middle"
        elif sub == "middle":
            self.points += 5 * (z == "zone")
            self.message = ZONE_SAY[z]
            if sum(t["zone"] == "zone" for t in self._mine("middle")) >= MIDDLE_N:
                self.sub = "move"
                self.message = "Found it. Now make the sound move: same feel, really different sounds."
        else:
            self.points += 10 * v["good"] + 3 * (z == "zone")
            self.message = ("In the zone, and the sound moves." if v["good"] else
                            "In the zone, but the sound barely changes. Make each vowel really different with your tongue."
                            if z == "zone" else ZONE_SAY[z])
            if sum(t["good"] for t in self._mine("move")) >= MOVE_PASS:
                self.done_levels.add(1)
                self.phase = "l1_done"
                self.save()
                return
        self.phase = "v_ready"
        self.save()

    def _read_done(self, r, v):
        with self.lock:
            if r.get("undone"):
                return
            r["reader"] = v if v is not None else "error"
            if self.phase == "l2_done" and self.rounds2:
                self.rounds2[-1] = self._round2()
            if self.phase == "l3_done" and self.rounds3:
                self.rounds3[-1] = self._round3()
            self.save()

    def _heard(self, r, text):
        with self.lock:
            if r.get("undone"):
                return
            r["heard"] = text if text is not None else "error"
            if text is not None:
                r["matched"], r["words"] = words_matched(r["text"], text)
            if self.phase == "l2_done" and self.rounds2:
                self.rounds2[-1] = self._round2()
            if self.phase == "l3_done" and self.rounds3:
                self.rounds3[-1] = self._round3()
            self.save()

    def _round2(self):
        h = self.history[self.round_start:]
        rd = [x["reader"] for x in h if isinstance(x.get("reader"), (int, float))]
        ok = [x for x in h if not x["guard"]]
        return dict(n=len(h), stars=sum(x["stars"] for x in h), clean=len(ok),
                    shape=round(float(np.mean([x["shape"] for x in ok])), 2) if ok else None,
                    shape_start=h[0]["avg"]["shape"] if h and h[0].get("avg") else None,
                    pace=round(float(np.median([x["pace"] for x in ok])), 2) if ok else None,
                    reader=round(float(np.median(rd))) if rd else None, best_reader=max(rd) if rd else None)

    @staticmethod
    def _t3_row(r):
        return {k: r.get(k) for k in ("text", "heard", "matched", "words", "reader", "shape", "guard")}

    def _round3(self):
        rd = [x["reader"] for x in self.t3 if isinstance(x.get("reader"), (int, float))]
        got = [x for x in self.t3 if "matched" in x]
        return dict(n=len(self.t3), reader=round(float(np.median(rd))) if rd else None,
                    matched=sum(x["matched"] for x in got), words=sum(x["words"] for x in got), heard_n=len(got),
                    pending=sum(x.get("heard") == "pending" or x.get("reader") == "pending" for x in self.t3))

    # --- what the page shows -------------------------------------------------------------------------------------------
    def state(self):
        with self.lock:
            core, end, x = np.zeros(0), 0, np.zeros(0)
            if not self.lost:
                end = self._now() // C.HOP * C.HOP  # on the 20 ms grid, so a frame reads the same on every poll
                x = self._audio(end - 6 * RATE, end)
                core = C.frame_levels(x)[0]
            if self.floor is not None:
                fl = self.floor
            else:
                q = float(np.percentile(core, 20)) if len(core) else 0.0
                self.pre_floor = q if self.pre_floor is None else 0.97 * self.pre_floor + 0.03 * q
                fl = self.pre_floor
            p = self.phase
            timed = {"cal": CAL_S, "fit": FIT_S}
            s = dict(name=self.name, level=self.level, phase=p, points=self.points,
                     message=self.message, flash=self.flash, lost=self.lost, done=sorted(self.done_levels),
                     trace=[round(float(v - fl), 1) for v in core[-300:]], trace_end=end // C.HOP, speech_db=SPEECH_DB,
                     progress=min(1.0, self._secs() / timed[p]) if p in timed and not self.lost else None,
                     elapsed=round(self._secs(), 1) if p.endswith("_rec") and not self.lost else None,
                     reader=(self.reader.status if self.reader else "off"),
                     recognizer=(self.recognizer.status if self.recognizer else "off"))
            if self.level == 1 or p in ("fit", "v_ready", "v_rec", "l1_done"):
                mine = self._mine()
                v_ok = [t for t in mine if t["sub"] in ("middle", "move")]
                s.update(sub=self.sub, prompt=self._prompt() if self.sub and self.sub != "fit" else "",
                         cue=CUES[self.cue_i], nose=NOSE_CHECK, fit=self.fit, last_try=self.v_last,
                         dot=live_dot(x[-int(LIVE_S * RATE):], self.floors) if self.floors and len(x) else None,
                         tries=[{k: t[k] for k in ("body", "hiss", "zone", "good", "sub")} for t in mine[-14:]],
                         middle=[sum(t["zone"] == "zone" for t in self._mine("middle")), MIDDLE_N],
                         move=[sum(t["good"] for t in self._mine("move")), MOVE_PASS],
                         in_zone=[sum(t["zone"] == "zone" for t in v_ok), len(v_ok)], skip=self._skip_ok(),
                         zone=dict(hiss_max=HISS_MAX, whisper_hiss=WHISPER_HISS, whisper_body=WHISPER_BODY,
                                   body_min=BODY_MIN, body_loud=BODY_LOUD, step1_shape=STEP1_SHAPE,
                                   range=MAP_RANGE, marks=ZONE_MARKS))
            if p.startswith("sent") or p == "l2_done":
                n = len(self.history) - self.round_start
                clean = [h for h in self.history if not h["guard"]][-30:]
                s.update(sentence=self._sentence(), n_done=min(n, SENTENCES_PER_ROUND), n_total=SENTENCES_PER_ROUND,
                         last=self.history[-1] if self.history and n > 0 else None, avg=running(self.history),
                         trend=[[h["shape"], h["avg"]["shape"]] for h in clean if h.get("avg")],
                         round=self.rounds2[-1] if p == "l2_done" and self.rounds2 else None,
                         past=[{k: h.get(k) for k in ("stars", "reader", "guard")} for h in self.history[self.round_start:]],
                         heard_list=[self._t3_row(h) for h in self.history[self.round_start:]])
            if p.startswith("t3") or p == "l3_done":
                s.update(sentence=self._sentence(), n_done=len(self.t3), n_total=TEST3_N,
                         results=[self._t3_row(r) for r in self.t3],
                         round=self.rounds3[-1] if p == "l3_done" and self.rounds3 else None)
            if self.test_n:
                s.update(test=dict(n=self.test_n, block=self.block, next=self._next_test(),
                                   practice_rounds=self.practice_rounds, practice_needed=PRACTICE_ROUNDS,
                                   before=len(self.tests["before"]), after=len(self.tests["after"])))
                if p in ("test_ready", "test_rec"):
                    s.update(sentence=self._sentence(), n_done=len(self.tests[self.block]), n_total=self.test_n)
                if p in ("before_done", "test_done"):
                    s["compare"] = self.compare()
                    s["test_rows"] = {b: [self._t3_row(r) for r in self.tests[b]] for b in ("before", "after")}
            s["marks"] = dict(shape=SHAPE_MARKS, pace=PACE_MARKS, reader=READER_MARKS)
            s["targets"] = dict(shape=SHAPE_TARGET, shape_low=SHAPE_LOW, shape_range=SHAPE_RANGE, avg_n=AVG_N,
                                pace_ok=PACE_OK, pace_range=PACE_RANGE)
            return s


def serve(game, port, open_browser=True):
    page = os.path.join(STATIC_DIR, "signal_game.html")  # read on every load, so edits show on refresh
    allowed_hosts: set[str] = set()
    allowed_origins: set[str] = set()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive: the page asks for the state ten times a second

        def log_message(self, *a):
            pass

        def _r(self, body, kind, code=200):
            d = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(d)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(d)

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

        def _check_local(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                self._drain_small_body()
                self._r(json.dumps({"error": "Forbidden host"}), "application/json", code=403)
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in allowed_origins:
                self._drain_small_body()
                self._r(json.dumps({"error": "Forbidden origin"}), "application/json", code=403)
                return False
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site:
                sec_mode = (self.headers.get("Sec-Fetch-Mode") or "").strip().lower()
                path = self.path.split("?")[0]
                is_page_nav = self.command == "GET" and path == "/" and sec_mode == "navigate"
                allowed_sites = ("none", "same-origin", "same-site") if is_page_nav else ("none", "same-origin")
                if sec_site not in allowed_sites:
                    self._drain_small_body()
                    self._r(json.dumps({"error": "Cross-site request blocked"}), "application/json", code=403)
                    return False
            return True

        def do_GET(self):
            if not self._check_local():
                return
            if self.path == "/state":
                try:
                    st = game.state()
                except SystemExit as e:  # the board raises SystemExit when it's lost
                    game.lose(str(e))
                    st = game.state()
                self._r(json.dumps(st), "application/json")
            else:
                self._r(open(page, encoding="utf-8").read(), "text/html")

        def do_POST(self):
            if not self._check_local():
                return
            k = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode().strip()
            try:
                game.key(k)
            except SystemExit as e:
                game.lose(str(e))
            self._r("{}", "application/json")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    actual_port = srv.server_port
    allowed_hosts.update({f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"})
    allowed_origins.update({f"http://127.0.0.1:{actual_port}", f"http://localhost:{actual_port}"})
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if open_browser:
        webbrowser.open(f"http://127.0.0.1:{actual_port}/")
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="player")
    ap.add_argument("--port", type=int, default=8797)
    ap.add_argument("--serial-port", help="serial port, e.g. COM5 (found automatically)")
    ap.add_argument("--ble-name", default="", help="Bluetooth device name override (default: silently)")
    ap.add_argument("--link", default="ble", help="ble (default: a cable can come loose mid-game), usb or auto")
    ap.add_argument("--gain", type=int, default=40)
    ap.add_argument("--no-reader", action="store_true", help="no GPU at all: no D12 readability, no step 3 transcripts")
    ap.add_argument("--silent-url", default=os.environ.get("SILENTLY_URL", ""),
                    help="the deployed recognizer's URL, for step 3's transcripts (default SILENTLY_URL)")
    ap.add_argument("--replay", help="glob of wav files to play instead of the band")
    ap.add_argument("--demo", action="store_true", help="with --replay: start each take as its audio starts")
    ap.add_argument("--test", type=int, default=0, metavar="N",
                    help="before/after test: N check sentences with no feedback before practice and N different after")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sentences = [s.strip() for s in open(os.path.join(PROMPTS_DIR, "game.txt"), encoding="utf-8") if s.strip()]
    if a.replay:
        files = sorted(f for f in glob.glob(a.replay) if not f.endswith("_imu.wav"))
        board = ReplayBoard(files)
        if a.demo:  # each take's own sentence, in order, so pace and the reader score the right words
            import csv
            said = {os.path.normcase(os.path.join(TAKES_DIR, r["file"])): r["prompt"] for r in
                    csv.DictReader(open(os.path.join(TAKES_DIR, "manifest.tsv"), encoding="utf-8"), delimiter="\t")}
            own = [said.get(os.path.normcase(os.path.abspath(f))) for f in files]
            if all(own):
                sentences = own
    else:
        from silently import board as murmur

        def connect():
            return murmur.connect(argparse.Namespace(port=a.serial_port, fake=False, link=a.link, ble_name=a.ble_name, gain=a.gain))
        board = connect()
    runs = os.path.join(RUNS_DIR, "game")
    cue = len(glob.glob(os.path.join(runs, "*.json")))  # the cue's wording rotates from one session to the next
    game = Game(board, sentences, a.name, reader=None if a.no_reader else Reader(), test_n=a.test, cue=cue,
                recognizer=None if a.no_reader else Recognizer(a.silent_url))
    if a.demo and a.replay:
        game.sentences = sentences  # unshuffled
    game.save_path = os.path.join(runs, f"{a.name}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    if a.demo and a.replay:  # skip the intro and the quiet measurement: the takes start right away
        game.floor = float(np.percentile(C.frame_levels(board.x[:RATE])[0], 50))
        game.floors = band_floors(board.x[:RATE])
        game._enter(2)
    serve(game, a.port, not a.no_browser)
    print(f"Practice game at http://127.0.0.1:{a.port}/  Ctrl+C to stop.", flush=True)
    i = 0
    try:
        while True:
            try:
                game.step()
            except SystemExit as e:
                game.lose(str(e))
            if game.lost and not a.replay:
                print(f"Band lost ({game.lost.strip()}). Reconnecting...", flush=True)
                try:
                    game.b.close()
                except Exception:
                    pass
                while True:
                    try:
                        board = connect()
                        break
                    except SystemExit:
                        time.sleep(2)
                game.reattach(board)
                print("Band back.", flush=True)
            if a.demo and a.replay and i < len(board.spans) and game.phase.endswith("_ready") and board.now() >= board.spans[i][0]:
                game.key("space")
                i += 1
            elif a.demo and a.replay and i < len(board.spans) and board.now() > board.spans[i][1]:
                i += 1  # missed this take's start; wait for the next
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        game.save()
        print("Scores saved:", game.save_path)
        game.b.close()


if __name__ == "__main__":
    main()
