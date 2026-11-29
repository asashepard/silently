"""signal_core.py: the throat signal measures shared by lab/sg_analyze.py and tools/signal_game.py, so the game rewards exactly what the analysis validated. 20 ms frames, 16 kHz int16 audio; no model.

    features(x) -> dict for one take or a sliding window; frames(x) -> per-frame band levels for live display.
"""
import numpy as np

RATE = 16000
HOP = 320
BANDS = {"low": (300, 800), "mid": (800, 1200), "upper": (1200, 2000), "air": (2000, 6000), "core": (300, 3000), "voice": (100, 300)}
SHAPE = [(300, 500), (500, 800), (800, 1200), (1200, 1600), (1600, 2000), (2000, 3000)]
_win = np.hanning(HOP)
_fr = np.fft.rfftfreq(HOP, 1 / RATE)
_mask = {k: (_fr >= a) & (_fr < b) for k, (a, b) in BANDS.items()}
_shape = [(_fr >= a) & (_fr < b) for a, b in SHAPE]


def power(x):
    x = np.asarray(x, np.float64)
    n = len(x) // HOP
    if n == 0:
        return np.zeros((0, len(_fr)))
    x = x[:n * HOP] - x[:n * HOP].mean()
    return np.abs(np.fft.rfft(x.reshape(n, HOP) * _win, axis=1)) ** 2


def db(P, mask):
    return 10 * np.log10(P[:, mask].mean(1) + 1e-9)


def trim_speech(x, margin_s=0.3):
    """x cut to its speech with a margin, so pauses and a late key press don't change the scores: first to last run of 3+ frames above the 10th percentile + 8 dB, 300-3000 Hz."""
    P = power(x)
    if len(P) < 15:
        return x
    core = db(P, _mask["core"])
    sp = core > np.percentile(core, 10) + 8
    run = np.convolve(sp, np.ones(3), "same") >= 3
    w = np.flatnonzero(run)
    if len(w) < 3:
        return x
    m = int(margin_s * RATE / HOP)
    return x[max(0, w[0] - m) * HOP:min(len(P), w[-1] + 1 + m) * HOP]


def features(x):
    """Per-take measures, after trim_speech; NaN-free. swing_*: p90 minus p10 dB of a band over the take: how much the sound moves. air: above-floor 2-6 kHz minus 300-1000 Hz during speech. flux: how fast the 300-3000 Hz spectral shape changes during speech, dB per frame. vary: spread of that shape during speech, dB. onsets: rises of 6 dB within 100 ms, per second of the speech span. active: share of frames with speech. floor_dbfs, peak_dbfs: levels."""
    seconds = len(x) / RATE
    x = trim_speech(x)
    P = power(x)
    out = dict(swing_low=0.0, swing_mid=0.0, swing_upper=0.0, air=0.0, flux=0.0, vary=0.0, onsets=0.0, active=0.0, seconds=seconds, floor_dbfs=-120.0, peak_dbfs=-120.0, voice_swing=0.0)
    if len(P) < 15:
        return out
    b = {k: db(P, m) for k, m in _mask.items()}
    for k in ("low", "mid", "upper"):
        out[f"swing_{k}"] = float(np.percentile(b[k], 90) - np.percentile(b[k], 10))
    out["voice_swing"] = float(np.percentile(b["voice"], 90) - np.percentile(b["voice"], 10))
    core = b["core"]
    floor = np.percentile(core, 10)
    sp = core > floor + 8
    out["active"] = float(sp.mean())
    norm = 96.3  # dB of int16 full scale power in these units, approximately
    out["floor_dbfs"] = float(floor - norm)
    out["peak_dbfs"] = float(np.percentile(core, 95) - norm)
    d = core
    k = 5
    rise = d[k:] - d[:-k]
    on = (rise > 6) & np.concatenate([[True], rise[:-1] <= 6])
    w = np.flatnonzero(sp)  # per second of the speech span, so pauses before and after don't count (a late key press)
    span = (w[-1] - w[0] + 1) * HOP / RATE if len(w) else len(d) * HOP / RATE
    lo, hi_ = (w[0], w[-1]) if len(w) else (0, len(d))
    out["onsets"] = float(on[max(0, lo - k):hi_ + 1].sum() / max(0.5, span))
    if sp.sum() >= 5:
        hi = b["air"] - np.percentile(b["air"], 10)
        lo_ = 10 * np.log10(P[:, (_fr >= 300) & (_fr < 1000)].mean(1) + 1e-9)
        lo_ = lo_ - np.percentile(lo_, 10)
        out["air"] = float(hi[sp].mean() - lo_[sp].mean())
        S = np.stack([db(P, m) for m in _shape], 1)
        S = S - np.percentile(S, 10, axis=0)
        S = S - S.mean(1, keepdims=True)
        idx = np.flatnonzero(sp)
        cons = idx[1:][np.diff(idx) == 1]
        if len(cons):
            out["flux"] = float(np.abs(S[cons] - S[cons - 1]).mean())
        out["vary"] = float(S[sp].std(0).mean())
    return out


def frame_levels(x):
    """Live display: (core dB, air dB, voice dB) of each 20 ms frame of int16 audio."""
    P = power(x)
    return db(P, _mask["core"]), db(P, _mask["air"]), db(P, _mask["voice"])


def word_shape(x):
    """A short utterance as a sequence of normalized band shapes, for telling words apart with DTW."""
    P = power(x)
    if len(P) == 0:
        return np.zeros((0, len(SHAPE)))
    S = np.stack([db(P, m) for m in _shape], 1)
    return (S - S.mean(0)) / (S.std(0) + 1e-3)


def dtw(a, b):
    """Length-normalized DTW distance between two shape sequences."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 1e9
    D = np.abs(a[:, None] - b[None]).mean(2)
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            C[i, j] = D[i - 1, j - 1] + min(C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
    return float(C[n, m] / (n + m))
