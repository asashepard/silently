#!/usr/bin/env python3
"""
talk.py: hands-free talk button. Decides from the skin mic (and the board's motion sensor)
when you start whispering and when you're done.

    det = TalkDetector()
    det.feed_imu(rows, first_index, rate)   # accelerometer, as Board.imu_between returns it
    for event in det.feed(samples):         # 16 kHz int16, any chunk size
        ...  # ("start", index) / ("end", index, "click" | "pause") / ("cancel", index)

Start: every 10 ms, two bands of the last 100 ms:
  hi = 1-7 kHz, where whisper lives
  lo = 80-400 Hz, where a voice's pitch (talking aloud, repeating the Japanese) and chewing live
A frame is whisper when hi is START_DB above the quiet level, lo isn't more than VOICED_DB
above hi, and the motion sensor doesn't feel a voice (see VOICE_MG) (on the recorded clips, whisper lo - hi is about -12..+5 dB; talking aloud +17..+37;
chewing +15..+27). WHISPER_FRAMES of them within START_WINDOW start a sentence. The start
index is the first of them minus PREROLL, so the client holds audio back a little (demo.py
sends it LAG behind) to press the button before the first word reaches the recognizer.

End: a double teeth click, or END_PAUSE of quiet. A click is a 5 ms frame whose 2-7 kHz level
jumps CLICK_DB above the 200 ms before it, while the motion sensor jolts more than CLICK_MG.
Two of them CLICK_GAP apart make a double click. On the 2026-10-24 gesture recording this
found 10 of 15 double clicks, with no false ones during whispers or silence; missed clicks
fall back to the pause.

Indexes count samples fed since the detector was made.
"""

import collections

import numpy as np

RATE = 16000
HOP = 160          # 10 ms
WIN = 320          # 20 ms
START_DB = 5.0     # whisper must be this far above the quiet level...
KEEP_DB = 3.0      # ...and the sentence goes on while sound stays this far above it
VOICED_DB = 24.0   # lo - hi above this = clearly a voice. A backstop: the motion sensor (VOICE_MG) does the
                   # real work. At 12 dB this rule dropped 22 of 40 whispers recorded with another seal.
WHISPER_FRAMES = 8
START_WINDOW = 12  # frames (120 ms)
PREROLL = 0.15     # seconds of audio kept before the first whisper frame
FLOOR_PCT = 20     # the quiet level is this percentile of the last 5 s outside sentences
END_PAUSE = 0.6    # seconds of quiet that end a sentence without a click. 0.4-1.0 split none of the 40 hook
                   # sentences; 0.6 keeps a margin for pauses mid-sentence
MIN_TALK = 0.6     # shorter "sentences" are dropped (a bump, a breath)
MIN_ACTIVE = 0.5   # silent mode: a sentence needs this much time START_DB above quiet. Over the 1,000 throat takes
                   # 99.8% have more (median 1.95 s); the bumps between sentences live (2026-10-27), which came back
                   # as "Thank you." or "Okay.", mostly have 0.1-0.4 s
VOICED_CANCEL = 4  # this many voiced frames in a row (40 ms) = talking aloud: cancel the sentence
LOUD_DB = 22.0     # silent mode: 1-7 kHz or 80-400 Hz this far above quiet is louder than silent speech gets...
LOUD_SECONDS = 0.5  # ...for this long in a sentence: handling the band, moving, talking aloud. Cancels it. Over
                    # the 1,000 throat takes it cancels 1 sentence (20 dB / 0.3 s: 21); on the 2026-10-27 live
                    # session (putting the band on, talking: 20-30 dB for seconds) it cancels 65 stretches.
LOUD_HOLD = 1.0    # ...and nothing starts until this long after the last loud frame
HANDLING_MG = 40.0  # silent mode: ...but a loud frame only counts as handling when the motion sensor moves too: its
                    # median over the last 0.5 s above this. Live silent speech is often louder than the recordings
                    # (2026-10-28: 3 of the 10 "too loud" stretches held a sentence the speaker then said again, and
                    # LOUD_HOLD kept a 4th from starting); moving the band is not quiet for the motion sensor (0.5 s
                    # medians: handling 80-460 mg, live sentences 6-28 mg, read takes p99 114 mg, at the key press
                    # that ends them). None: every loud frame counts (the rule before 2026-10-28; lab/detector3.py)
LOUD_DENSE = 1.2   # silent mode: loud frames without handling cancel only when this many seconds of them fall within
LOUD_WINDOW = 2.0  # the last LOUD_WINDOW s: talking aloud and sustained noise. Live sentences have <= 1.0 s in any 2 s
                   # (but an exclamation 1.4, one starting on a loud bump 1.6); talking aloud and the noise that came
                   # back as filler 1.3-2.0; read takes <= 0.66
LOUD_MEDIAN_DB = 20.0  # silent mode: a sentence whose active frames have a median 1-7 kHz level this far above quiet
                       # is not silent speech (cancelled as "too loud" when it ends). The frame rules above let loud
                       # stretches through when the band doesn't move; live (2026-10-28 10:20) 14 such clips were sent
                       # while the speaker wasn't mouthing anything, at 20-29 dB, and came back as filler or as
                       # sentences never said. Read takes: median 9.2, max 15.5; live sentences on 10-27/28 up to 17.8
                       # (one 21.6, said while settling the band, is lost). lab/REPORT-demo.md has the replay
BASE_SECONDS = 60.0  # ...measured from the lowest quiet level of the last minute, not the current one: that climbs
                     # during loud stretches between sentences (live: from ~55 to 64-74 dB), and loud noise then
                     # looked quiet. (Not learning from loud frames instead keeps it low but ends sentences late.)
MAX_TALK = 12.0   # silent mode: a "sentence" still going after this long is noise run together (every recorded
                   # take is under 9.1 s; silent_asr.py doesn't send longer ones): cancelled at once
LONG_TALK = 8.0    # silent mode: past this, a shorter pause (LONG_PAUSE) ends the sentence. Free speech runs on: 5 live
LONG_PAUSE = 0.5   # stretches the recognizer hears as speech (2026-10-27/28) were cancelled at MAX_TALK; this sends 3
                   # (a 0.5-1.0 s pause after 8 s). No read take is cut (all < 9.1 s)

PITCH_WIN = 800    # 50 ms: a voice is periodic (vocal-cord buzz at 70-400 Hz); a whisper, chewing and rubbing aren't
PITCH_R = 0.7      # normalized autocorrelation at the best pitch lag above this = a pitched frame. On the hook mount
                   # (2026-10-25, battery) 44% of talking-aloud frames, 5% of whisper, 6% of chewing, 10% of moving.
PITCH_LO_DB = 6.0  # ...and only when 80-400 Hz is this far above its quiet level (a voice is loud there through bone)
PITCH_RUN = 10     # pitched frames in a row before it counts as a voice (a vowel lasts 100-300 ms; a whisper
                   # has a few pitched frames by chance)
PITCH_HOLD_RUN = 1  # ...but this many already hold off new starts for 0.5 s (mid-speech). 1: talking aloud starts
                    # nothing on either recording; costs 1 whisper of 10 on the old USB-powered one (its hum is periodic; the unit now runs on battery)
OWN_VOICE_DB = 20.0  # your own voice comes through bone: 80-400 Hz this far above quiet (yours: median 25.5 dB on the
                    # hook; a podcast through the air at a talking distance: median 13, never 20 for a whole second)
PITCH_SHARE = 0.25 # a sentence with more of its active frames pitched is a voice. Whispers: 0-0.21 (20 sentences);
                   # heavily voiced speech is above. (Consonant-heavy speech can be lower: a backstop only.)

VOICE_MG = 10.0    # motion sensor: a voice carries through bone, a whisper doesn't. Over 100 ms windows
                   # (RMS change between readings) talking aloud is above this half the time
                   # (median 11.9 mg), whispering ~2% (p90 5.1 mg).
VOICE_SHARE = 0.25  # a sentence with more of its windows above VOICE_MG is a voice, not a whisper

CLICK_HOP = 80     # 5 ms
CLICK_DB = 5.0
CLICK_MG = 12.0    # largest change between accelerometer readings, within 10 ms of the click
CLICK_DB_NO_IMU = 10.0  # audio alone needs a louder click (no motion data, e.g. a simulated board)
CLICK_GAP = (0.10, 0.30)
CLICK_CONTEXT = 40  # 5 ms frames before a click it's compared against (200 ms)

HANDLING_MG_VOICE = 80.0  # fast/voice mode: relaxed motion threshold so voiced throat vibrations don't cancel speech
FAST_MIN_TALK = 0.28      # fast mode: snappier minimum utterance length
FAST_MIN_ACTIVE = 0.18    # fast mode: snappier minimum active speech duration

_freqs = np.fft.rfftfreq(WIN, 1 / RATE)
_HI = (_freqs >= 1000) & (_freqs < 7000)
_LO = (_freqs >= 80) & (_freqs < 400)
_LO_BROAD = (_freqs >= 80) & (_freqs < 1000)
_window = np.hanning(WIN)
_pfreqs = np.fft.rfftfreq(2 * PITCH_WIN, 1 / RATE)
_PITCH_BAND = ((_pfreqs >= 70) & (_pfreqs < 1000)).astype(np.float32)
_pwindow = np.hanning(PITCH_WIN)
_pw_ac = np.fft.irfft(np.abs(np.fft.rfft(_pwindow, 2 * PITCH_WIN)) ** 2)[:PITCH_WIN]
_PITCH_LAGS = slice(RATE // 400, RATE // 70)
_pw_ac = (_pw_ac / _pw_ac[0])[_PITCH_LAGS]  # the window's own taper, divided out
_cfreqs = np.fft.rfftfreq(2 * CLICK_HOP, 1 / RATE)


def pitch_power(x):
    """The 70-1000 Hz power spectrum that periodicity() works on."""
    return np.abs(np.fft.rfft((x - x.mean()) * _pwindow, 2 * PITCH_WIN) * _PITCH_BAND) ** 2


def periodicity(power):
    """0-1: how periodic a frame is at a voice pitch (70-400 Hz), from its band-limited autocorrelation.
    (Taking the quiet room's spectrum away first, for mains hum, backfired: what's left is a few
    isolated peaks, which look periodic. Hook whispers went from 13% pitched frames to 57%.)"""
    ac = np.fft.irfft(power)[:PITCH_WIN]
    return float((ac[_PITCH_LAGS] / (ac[0] + 1e-9) / _pw_ac).max())


_CLICK_BAND = (_cfreqs >= 2000) & (_cfreqs < 7000)
_cwindow = np.hanning(2 * CLICK_HOP)


class ClickFinder:
    """Double teeth clicks: sudden 2-7 kHz transients that the motion sensor also feels."""

    def __init__(self):
        self.buf = np.zeros(0, np.float32)
        self.pos = 0
        self.levels = collections.deque(maxlen=CLICK_CONTEXT)
        self.jolts = collections.deque()   # (audio index, mg) of accelerometer changes
        self.imu_until = -1                # audio index the motion data reaches
        self.pending = []                  # (audio index, dB above context) awaiting motion data
        self.clicks = collections.deque(maxlen=2)
        self.last_click = -10 ** 9

    def feed_imu(self, rows, first, rate):
        if len(rows) < 2:
            return
        jolt = np.linalg.norm(np.diff(rows.astype(np.float32), axis=0), axis=1) * 0.061
        idx = first + (np.arange(1, len(rows)) * RATE / rate).astype(int)
        self.jolts.extend(zip(idx.tolist(), jolt.tolist()))
        self.imu_until = max(self.imu_until, int(idx[-1]))
        while self.jolts and self.jolts[0][0] < self.imu_until - RATE:
            self.jolts.popleft()

    def feed(self, samples):
        """Audio indexes where a double click finished."""
        doubles = []
        self.buf = np.concatenate([self.buf, samples.astype(np.float32)])
        while len(self.buf) >= 2 * CLICK_HOP:
            spec = np.abs(np.fft.rfft(self.buf[:2 * CLICK_HOP] * _cwindow)) ** 2
            level = 10 * np.log10(spec[_CLICK_BAND].sum() + 1)
            if len(self.levels) == CLICK_CONTEXT:
                jump = level - float(np.median(self.levels))
                if jump > CLICK_DB:
                    self.pending.append((self.pos, jump))
            self.levels.append(level)
            self.buf = self.buf[CLICK_HOP:]
            self.pos += CLICK_HOP
        doubles += self._resolve()
        return doubles

    def _resolve(self):
        doubles, keep = [], []
        no_imu = self.imu_until < 0
        for idx, jump in self.pending:
            if not no_imu and self.imu_until < idx + RATE // 50:
                if self.pos - idx < RATE // 4:  # wait up to 250 ms for the motion data
                    keep.append((idx, jump))
                continue
            if no_imu:
                hit = jump > CLICK_DB_NO_IMU
            else:
                near = [mg for i, mg in self.jolts if abs(i - idx) <= RATE // 100]
                hit = bool(near) and max(near) > CLICK_MG
            if hit and idx - self.last_click > RATE // 20:  # one click per 50 ms
                self.last_click = idx
                self.clicks.append(idx)
                if len(self.clicks) == 2:
                    gap = (self.clicks[1] - self.clicks[0]) / RATE
                    if CLICK_GAP[0] <= gap <= CLICK_GAP[1]:
                        doubles.append(self.clicks[0])
                        self.clicks.clear()
        self.pending = keep
        return doubles


class TalkDetector:
    def __init__(self, end_pause=END_PAUSE, clicks=True, silent=None, mode: str = "silent", max_talk: float = MAX_TALK):
        # mode:
        #   "silent": throat silent speech (mouth closed) — voiced/pitch rules off, loudness kill switches on.
        #             (Backwards compat: explicit silent=False with mode="silent" keeps legacy whisper + voice-cancel.)
        #   "fast":   broadband whisper/voice speech (80-7000 Hz) — loudness & voice kill switches off, snappier onset.
        #   "voice":  broadband whisper/dysphonic/custom speech (80-7000 Hz) — loudness & voice kill switches off,
        #             respects caller's end_pause and max_talk (e.g. up to 24 s).
        self.mode = mode if mode in ("silent", "fast", "voice") else "silent"
        if self.mode in ("fast", "voice"):
            self.silent = False
            self._no_voice_cancel = True
            self._broadband = True
            self._use_loud_kills = False
            self.handling_mg = HANDLING_MG_VOICE
            self.min_talk = FAST_MIN_TALK if self.mode == "fast" else MIN_TALK
            self.min_active = FAST_MIN_ACTIVE if self.mode == "fast" else MIN_ACTIVE
            self._check_min_active = True
            self.clicks = None
        else:
            # mode == "silent": default silent=True if omitted; explicit silent=False keeps legacy whisper mode
            self.silent = True if silent is None else bool(silent)
            self._no_voice_cancel = self.silent
            self._broadband = False
            self._use_loud_kills = self.silent
            self.handling_mg = HANDLING_MG
            self.min_talk = MIN_TALK
            self.min_active = MIN_ACTIVE
            self._check_min_active = self.silent
            self.clicks = ClickFinder() if clicks and not self.silent else None
        self.end_pause = end_pause
        self.max_talk = float(max_talk)
        self.buf = np.zeros(0, np.float32)
        self.frame = 0                # 10 ms frames processed
        self.smooth = collections.deque(maxlen=10)     # last 100 ms of (hi, lo) energy
        self.idle = collections.deque(maxlen=500)      # smoothed (hi, lo) dB while not talking, last 5 s
        self.floor = self.lo_floor = None
        self.floors = collections.deque()  # (frame, floor) as it was learned, last BASE_SECONDS
        self.recent = collections.deque(maxlen=START_WINDOW)
        self.talking = False
        self.started = 0
        self.last_loud = 0            # last frame above KEEP_DB
        self.last_activity = 0        # last frame with any sound (whisper, voice, chewing)
        self.voiced_run = 0           # consecutive voiced frames in this sentence
        self.hold_off = 0             # no start before this frame
        self.learn = True             # False while the earbud plays: don't learn its leak as "quiet"
        self.imu_rows, self.imu_first, self.imu_next = None, 0, 0   # motion readings not yet in a window
        self.vibration = collections.deque(maxlen=600)  # (audio index, mg) per ~100 ms of motion data, last minute
        self.pitch_buf = np.zeros(PITCH_WIN, np.float32)  # the last 50 ms of audio, for the pitch test
        self.pitch_run = 0            # consecutive pitched frames
        self.voice_frames = 0         # frames so far with your own voice (talking aloud, not whispering)
        self.pitch_log = collections.deque(maxlen=3000)  # (frame, pitched) of active frames, last 30 s or more
        self.loud_frames = 0          # frames in this sentence flagged as physical handling
        self.active_frames = 0        # frames in this sentence START_DB above quiet
        self.active_levels = []       # silent mode: their 1-7 kHz levels, dB
        self.loud_recent = collections.deque(maxlen=int(LOUD_WINDOW * RATE / HOP))  # silent mode: loud, not handling
        self.last_above = 0.0         # latest speech-band level above quiet, dB (for a meter)
        self.last_voiced = False

    def seconds_since_activity(self):
        return (self.frame - self.last_activity) * HOP / RATE

    def feed_imu(self, rows, first, rate):
        if self.clicks:
            self.clicks.feed_imu(rows, first, rate)
        if not len(rows):
            return
        # vibration per ~100 ms of readings, stamped with the audio index it covers. Readings come
        # in small batches, so keep the leftovers for the next window.
        if self.imu_rows is None or first - self.imu_next > RATE // 10:  # first batch, or a gap
            self.imu_rows, self.imu_first = rows.astype(np.float32), first
        else:
            self.imu_rows = np.concatenate([self.imu_rows, rows.astype(np.float32)])
        self.imu_next = first + int(len(rows) * RATE / rate)
        step = max(3, int(rate / 10))
        while len(self.imu_rows) > step:
            d = np.diff(self.imu_rows[:step + 1], axis=0) * 0.061
            at = self.imu_first + int(step / 2 * RATE / rate)
            self.vibration.append((at, float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))))
            self.imu_rows = self.imu_rows[step:]
            self.imu_first += int(step * RATE / rate)

    def voice_share(self, start, end):
        """Share of the motion windows in [start, end) (audio indexes) that feel like a voice, and how many there were."""
        v = [mg for at, mg in self.vibration if start <= at < end]
        return (sum(mg > VOICE_MG for mg in v) / len(v) if v else 0.0), len(v)

    def handling(self, index):
        """The band is being moved (handled, adjusted) around audio index: the median motion of the
        windows in the last 0.5 s (or the latest one within 1 s, when the readings lag) is above self.handling_mg."""
        if self.handling_mg is None:
            return True
        recent, last = [], None
        for at, mg in reversed(self.vibration):
            if at > index:
                continue
            if at < index - RATE:
                break
            last = mg if last is None else last
            if at >= index - RATE // 2:
                recent.append(mg)
        v = float(np.median(recent)) if recent else last
        return v is not None and v > self.handling_mg

    def _imu_voiced(self, index):
        """A clear voice right now: two motion windows in a row well above VOICE_MG (a tap is a single jolt)."""
        recent = []
        for at, mg in reversed(self.vibration):
            if at <= index:
                recent.append((at, mg))
                if len(recent) == 2:
                    break
        return (len(recent) == 2 and index - recent[0][0] < RATE // 10
                and all(mg > VOICE_MG * 2 for _, mg in recent))

    def feed(self, samples):
        events = []
        self.buf = np.concatenate([self.buf, samples.astype(np.float32)])
        while len(self.buf) >= WIN:
            events += self._frame(self.buf[:WIN])
            self.buf = self.buf[HOP:]
        if self.clicks:
            for at in self.clicks.feed(samples):
                if self.talking and at > self.started:
                    events += self._end(at // HOP, "click")
        return events

    def _frame(self, x):
        if not x[-HOP:].any():
            # Digital silence: audio that never arrived (a dropped link fills the gap with zeros). The mic is
            # never exactly 0, so this is nothing heard: learning it as "quiet" put the quiet level at 0 dB,
            # and then everything after looked loud (a podcast through the air passed for your own voice).
            self.frame += 1
            self.smooth.clear()
            return []
        spec = np.abs(np.fft.rfft(x * _window)) ** 2
        lo_mask = _LO_BROAD if self._broadband else _LO
        self.smooth.append((spec[_HI].sum(), spec[lo_mask].sum()))
        # Decisions use the last 100 ms: single frames wobble ~2 dB even in silence.
        hi = 10 * np.log10(np.mean([h for h, _ in self.smooth]) + 1)
        lo = 10 * np.log10(np.mean([l for _, l in self.smooth]) + 1)
        f = self.frame
        self.frame += 1
        if self.floor is None:
            self.floor, self.lo_floor = hi, lo
        hi_above = hi - self.floor
        lo_above = lo - self.lo_floor
        above = max(hi_above, lo_above) if self._broadband else hi_above
        self.pitch_buf = np.concatenate([self.pitch_buf[HOP:], x[WIN - HOP:]])
        pitched = False if self._no_voice_cancel else (lo > self.lo_floor + PITCH_LO_DB
                                                       and periodicity(pitch_power(self.pitch_buf)) > PITCH_R)
        self.pitch_run = self.pitch_run + 1 if pitched else 0
        voiced = not self._no_voice_cancel and (self.pitch_run >= PITCH_RUN
                                                or (lo - hi > VOICED_DB and lo > self.lo_floor + 6)
                                                or self._imu_voiced(f * HOP))
        if self._use_loud_kills:
            loud = (hi_above > LOUD_DB or lo_above > LOUD_DB)
            handled = loud and self.handling(f * HOP)  # moving the band, not just loud speech
        else:
            loud = False
            handled = self._broadband and above > START_DB and self.handling(f * HOP)
        if handled:
            self.hold_off = max(self.hold_off, f + int(LOUD_HOLD * RATE / HOP))
        whisper = above > START_DB and not voiced and not pitched and not handled
        self.last_above, self.last_voiced = float(above), bool(voiced)
        if (voiced or pitched) and lo > self.lo_floor + OWN_VOICE_DB:  # your voice, not someone near you
            self.voice_frames += 1
        if above > KEEP_DB or voiced:
            self.last_activity = f
        if above > KEEP_DB or lo > self.lo_floor + PITCH_LO_DB:
            self.pitch_log.append((f, pitched))
        if not self.talking and self.learn and not voiced and not pitched:
            self.idle.append((hi, lo))
            if f % 50 == 0 and len(self.idle) > 20:
                # the quieter moments, not the typical ones: through 30 s of talking aloud the typical
                # level is the voice, and the floor climbed until the voice no longer stood out
                self.floor = float(np.percentile([h for h, _ in self.idle], FLOOR_PCT))
                self.floors.append((f, self.floor))
                while self.floors[0][0] < f - BASE_SECONDS * RATE / HOP:
                    self.floors.popleft()
                self.lo_floor = float(np.percentile([l for _, l in self.idle], FLOOR_PCT))

        if self.talking:
            # Talking aloud has whisper-like consonants, but its vowels are voiced; a whisper never is.
            self.voiced_run = self.voiced_run + 1 if voiced else 0
            if self.voiced_run >= VOICED_CANCEL:
                self.talking = False
                self.hold_off = f + int(0.5 * RATE / HOP)
                return [("cancel", f * HOP)]
            if (self._use_loud_kills or self._broadband) and (f * HOP - self.started) / RATE > self.max_talk:
                if self._broadband:
                    return self._end(f, "pause")
                self.talking = False
                self.hold_off = f + int(LOUD_HOLD * RATE / HOP)
                return [("cancel", f * HOP, "long")]
            self.loud_frames += handled
            self.active_frames += above > START_DB and not loud and not handled
            if above > START_DB:
                self.active_levels.append(float(hi))
            self.loud_recent.append(loud and not handled)
            if self.loud_frames * HOP / RATE >= LOUD_SECONDS or (self._use_loud_kills and sum(self.loud_recent) * HOP / RATE >= LOUD_DENSE):
                self.talking = False
                self.hold_off = max(self.hold_off, f + int(LOUD_HOLD * RATE / HOP))  # (the quiet level can learn)
                return [("cancel", f * HOP, "loud")]
            if above > KEEP_DB and not voiced:
                self.last_loud = f
            pause = self.end_pause
            if self._use_loud_kills and (f * HOP - self.started) / RATE > LONG_TALK:
                pause = min(pause, LONG_PAUSE)
            if (f - self.last_loud) * HOP / RATE >= pause:
                return self._end(self.last_loud + 1, "pause")
            return []
        self.recent.append(whisper)
        if voiced or self.pitch_run >= PITCH_HOLD_RUN:
            self.hold_off = f + int(0.5 * RATE / HOP)  # no start right after a voice (mid-speech)
        if len(self.idle) < 100 or f < self.hold_off or sum(self.recent) < WHISPER_FRAMES:
            return []  # (the first second learns the quiet level)
        first = f - len(self.recent) + 1 + list(self.recent).index(True)
        self.talking = True
        self.started = max(0, first * HOP - int(PREROLL * RATE))
        self.last_loud = f
        self.loud_frames = self.active_frames = 0
        self.active_levels = []
        self.loud_recent.clear()
        self.recent.clear()
        return [("start", self.started)]

    def reset(self, hold=0.3, reset_index=False):
        """Forget the sentence in progress without throwing away the learned quiet floor.
        Set reset_index=True on band reboot or stream re-anchor so sample indexes restart from 0."""
        self.talking = False
        self.started = 0
        self.voiced_run = 0
        self.pitch_run = 0
        self.loud_frames = 0
        self.active_frames = 0
        self.active_levels = []
        self.loud_recent.clear()
        self.recent.clear()
        if reset_index:
            self.frame = 0
            self.last_loud = 0
            self.last_activity = 0
            self.buf = np.zeros(0, np.float32)
            self.smooth.clear()
            self.imu_rows, self.imu_first, self.imu_next = None, 0, 0
            self.vibration.clear()
            self.pitch_log.clear()
            if self.floors:
                self.floors = collections.deque((0, fl) for _, fl in self.floors)
        else:
            self.last_loud = self.frame
        self.hold_off = self.frame + int(hold * RATE / HOP)

    def pitch_share(self, start, end):
        """Share of the active frames in [start, end) (audio indexes) that were pitched."""
        p = [pitched for f, pitched in self.pitch_log if start <= f * HOP < end]
        return sum(p) / len(p) if p else 0.0

    def is_voice(self, start, end):
        """Talking aloud, not whispering, through much of [start, end): the motion sensor felt a voice, or
        many of its sounds had a pitch."""
        if self._no_voice_cancel:
            return False
        share, n = self.voice_share(start, end)
        return (n >= 3 and share > VOICE_SHARE) or self.pitch_share(start, end) > PITCH_SHARE

    def would_send(self):
        """Would the sentence so far be sent if it ended now?"""
        end = (self.last_loud + 1) * HOP
        if (end - self.started) / RATE < self.min_talk or (self._check_min_active and self.active_frames * HOP / RATE < self.min_active):
            return False
        if not self._use_loud_kills:
            return True
        base = min([fl for _, fl in self.floors] or [self.floor])
        return not (self.active_levels and np.median(self.active_levels) - base > LOUD_MEDIAN_DB)

    def _end(self, end_frame, reason):
        self.talking = False
        end = end_frame * HOP
        # (the last 100 ms is left out: a double tap jolts the sensor too)
        if (end - self.started) / RATE < self.min_talk or (self._check_min_active and self.active_frames * HOP / RATE < self.min_active):
            return [("cancel", end, "short")]
        base = min([fl for _, fl in self.floors] or [self.floor])
        if self._use_loud_kills and self.active_levels and np.median(self.active_levels) - base > LOUD_MEDIAN_DB:
            self.hold_off = max(self.hold_off, self.frame + int(LOUD_HOLD * RATE / HOP))
            return [("cancel", end, "loud")]
        if self.is_voice(self.started, end - RATE // 10):
            return [("cancel", end)]
        return [("end", end, reason)]
