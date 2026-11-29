"""frontend.py: signal-side helpers for the silent-speech recognizer (lab/ideas/signal.md).

    from frontend import clean_take, imu_features, quiet_noise_bank, tilt_augment_features

All numpy/scipy; nothing here needs a GPU. Audio: 16 kHz int16/float mono. Accelerometer: (n, 3) int16
at ~871 Hz, first reading `imu_offset_s` after the audio's first sample (manifest imu_offset_ms / 1000).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

RATE = 16000
_HB = butter(4, [3000, 7000], "bandpass", fs=RATE, output="sos")
IMU_LAG_S = 0.0146   # measured: audio arrives 14.6 ms (IQR 13.8-15.8) after the accelerometer as stored -> shift IMU later


def click_groups(x, thr_db=15.0, hop=40):
    """Mouse clicks: 2.5 ms frames of 3-7 kHz energy > take median + 15 dB, grouped when < 20 ms apart.
    Returns [(t_start, t_end), ...] in seconds."""
    y = sosfiltfilt(_HB, np.asarray(x, float))
    f = y[: len(y) // hop * hop].reshape(-1, hop)
    e = 10 * np.log10((f ** 2).mean(1) + 1e-3)
    ev = np.flatnonzero(e > np.median(e) + thr_db)
    groups = []
    for k in ev:
        if groups and k - groups[-1][1] <= 8:
            groups[-1][1] = k
        else:
            groups.append([k, k])
    return [(a * hop / RATE, (b + 1) * hop / RATE) for a, b in groups]


def clean_take(audio, pad_s=0.15, return_bounds=False):
    """Cut the record/Next mouse clicks off a throat-open take.

    Every take has one click ~40-60 ms after the start (start-click end: median 52 ms, p99 0.19 s) and two
    at the end (press + release, the first one 0.25-0.56 s before the end, median 0.30 s). Speech onset is
    >= 55 ms after the start click in 99% of takes, and speech never continues past the first end click.
    So: keep [start-click end + 20 ms, first end-click start - 10 ms], then pad both sides with pad_s of
    the take's own quiet noise (so Whisper still sees a lead-in/lead-out like the original), RMS-normalize
    on the kept part. Fallbacks: no start click -> keep from 0; no end click -> cut the last 0.32 s.
    """
    x = np.asarray(audio, float); x = x - x.mean(); dur = len(x) / RATE
    g = click_groups(x)
    starts = [b for a, b in g if a < 0.25]
    ends = [a for a, b in g if a > dur - 0.6]
    t0 = (max(starts) + 0.02) if starts else 0.0
    t1 = (min(ends) - 0.01) if ends else dur - 0.32
    if t1 - t0 < 0.5:                       # something odd: be conservative
        t0, t1 = 0.10, dur - 0.32
    core = x[int(t0 * RATE): int(t1 * RATE)]
    # quiet noise from the kept part (lowest-energy 20 ms frames) for padding
    hop = 320; fr = core[: len(core) // hop * hop].reshape(-1, hop)
    e = (fr ** 2).mean(1); q = fr[np.argsort(e)[: max(3, len(e) // 5)]].ravel()
    n = int(pad_s * RATE)
    rng = np.random.default_rng(len(core))
    def pad():
        if n == 0: return np.zeros(0)
        reps = np.resize(rng.permutation(q.reshape(-1, hop)).ravel(), n)
        w = np.ones(n); r = min(80, n // 2); w[:r] = np.linspace(0, 1, r); w[-r:] = np.linspace(1, 0, r)
        return reps * w
    y = np.concatenate([pad(), core, pad()])
    y = (y / (np.sqrt((core ** 2).mean()) + 1e-6) * 0.05).astype(np.float32)   # same -26 dBFS target as silent_train
    return (y, (t0, t1)) if return_bounds else y


def quiet_noise_bank(audios, per_take=1.0):
    """Real noise for augmentation: the quietest 20 ms frames between the clicks of each take, as a list of
    float arrays (stationary body/mic floor, same spectrum and level relation as the real thing)."""
    bank = []
    for a in audios:
        y, (t0, t1) = clean_take(a, pad_s=0, return_bounds=True)
        hop = 320; fr = y[: len(y) // hop * hop].reshape(-1, hop); e = (fr ** 2).mean(1)
        k = np.argsort(e)[: max(3, int(per_take * len(e) / 5))]
        bank.append(fr[np.sort(k)].ravel())
    return bank


def add_real_noise(x, bank, rng, snr_boost_db=(-6, 3)):
    """Augment: add a random noise-bank segment, scaled so the take's own floor rises by 0..+X dB
    (snr_boost_db range in dB of added noise relative to the take's current floor)."""
    hop = 320; fr = x[: len(x) // hop * hop].reshape(-1, hop); floor = np.sqrt(np.sort((fr ** 2).mean(1))[: max(3, len(fr) // 5)].mean())
    nz = bank[rng.integers(len(bank))]
    nz = np.resize(nz, len(x)) if len(nz) else np.zeros(len(x))
    nz = nz / (np.sqrt((nz ** 2).mean()) + 1e-9) * floor * 10 ** (rng.uniform(*snr_boost_db) / 20)
    return (x + nz).astype(np.float32)


def tilt_augment_features(F, rng, max_db=3.0, n_knots=6):
    """Random smooth spectral EQ in Whisper log-mel feature space (F: (128, T), the processor's output).
    1 dB = 0.025 feature units (log10 power / 4). Mimics the ±3 dB per-band drift seen over the session."""
    knots = rng.uniform(-max_db, max_db, n_knots)
    curve = np.interp(np.linspace(0, n_knots - 1, F.shape[0]), np.arange(n_knots), knots) * 0.025
    return F + curve[:, None].astype(F.dtype)


def imu_features(imu, imu_rate, imu_offset_s, n_frames, t0=0.0, hop_s=0.01, win=64, hp_hz=35.0, nbins=24):
    """Accelerometer -> (n_frames, 3 + nbins) features on Whisper's 10 ms frame grid (frame k centre =
    t0 + k*hop_s in the ORIGINAL take's time, t0 = where the fed audio starts, e.g. clean_take's t0 - pad).
    Per frame: log power of the 3 axes' 35-435 Hz band, and a 24-bin log spectrum (sum of axes, 64-sample
    Hann window = 73 ms) from 35-435 Hz. Includes the measured 14.6 ms lag correction.
    Standardize per dimension over the training set before use."""
    g = np.asarray(imu, float) * 0.061
    if len(g) < win:
        return np.zeros((n_frames, 3 + nbins), np.float32)
    g = sosfiltfilt(butter(4, hp_hz, "highpass", fs=imu_rate, output="sos"), g - g.mean(0), axis=0)
    t = np.arange(len(g)) / imu_rate + imu_offset_s + IMU_LAG_S
    fr = np.fft.rfftfreq(win, 1 / imu_rate); keep = fr >= hp_hz
    edges = np.linspace(hp_hz, imu_rate / 2, nbins + 1)
    M = np.stack([(fr >= edges[b]) & (fr < edges[b + 1]) for b in range(nbins)]).astype(float)
    M /= np.maximum(M.sum(1, keepdims=True), 1)
    hann = np.hanning(win)[:, None]
    out = np.zeros((n_frames, 3 + nbins), np.float32)
    centres = t0 + (np.arange(n_frames) + 0.5) * hop_s
    starts = np.searchsorted(t, centres) - win // 2
    for k, s in enumerate(starts):
        if s < 0 or s + win > len(g):
            out[k] = np.log(1e-4); continue
        seg = g[s:s + win] * hann
        P = np.abs(np.fft.rfft(seg, axis=0)) ** 2                      # (33, 3)
        out[k, :3] = np.log(P[keep].sum(0) + 1e-4)
        out[k, 3:] = np.log(M @ P.sum(1) + 1e-4)
    return out


def utterance_cmvn(F, n_real, mu_g, sd_g, sd_floor=0.5, pad_value=None):
    """Per-utterance, per-mel-bin mean/variance normalization in Whisper feature space, mapped back onto the
    training set's global per-bin statistics so the encoder still sees Whisper-like values.
      F: (128, 3000) processor output; n_real: number of real frames (len(audio) // 160);
      mu_g, sd_g: (128,) per-bin mean/std over the real frames of all training takes (compute once).
    sd_floor keeps bins with almost no modulation (e.g. 6.5-8 kHz, codec noise) from being blown up.
    Padding frames are left at their own (constant) value, shifted like the real frames' floor."""
    R = F[:, :n_real]
    mu = R.mean(1, keepdims=True); sd = np.maximum(R.std(1, keepdims=True), sd_floor * sd_g[:, None])
    out = F.copy()
    out[:, :n_real] = mu_g[:, None] + sd_g[:, None] * (R - mu) / sd
    if n_real < F.shape[1]:
        # pad: a fixed value well below speech. Best: pad_value = the mean pad value of the ORIGINAL training
        # features (about -0.6 for these takes); default mu_g - 3 sd_g.
        out[:, n_real:] = pad_value if pad_value is not None else (mu_g - 3 * sd_g)[:, None]
    return out


# ------------------------------------------------------------------ lab glue (train.py / ascore.py)

def torch_cmvn(F, n_real, mu_g, sd_g, sd_floor=0.5):
    """utterance_cmvn on a batch in torch: F (B, 128, 3000) features, n_real (B,) real frames, mu_g/sd_g (128,)."""
    import torch
    out = F.clone()
    for b in range(F.shape[0]):
        n = int(n_real[b])
        R = F[b, :, :n]
        mu = R.mean(1, keepdim=True)
        sd = torch.maximum(R.std(1, keepdim=True), sd_floor * sd_g[:, None])
        out[b, :, :n] = mu_g[:, None] + sd_g[:, None] * (R - mu) / sd
        out[b, :, n:] = (mu_g - 3 * sd_g)[:, None]
    return out


def global_stats(proc, audios, device="cuda"):
    """Per-mel-bin mean and std over the real frames of these takes (Whisper features)."""
    import torch
    s, s2, n = 0, 0, 0
    for i in range(0, len(audios), 32):
        xs = audios[i:i + 32]
        F = proc.feature_extractor(xs, sampling_rate=RATE, return_tensors="pt", device=device).input_features.to(device)
        for b, x in enumerate(xs):
            R = F[b, :, :min(3000, len(x) // 160)].double()
            s, s2, n = s + R.sum(1), s2 + (R ** 2).sum(1), n + R.shape[1]
    mu = s / n
    return mu.float(), (s2 / n - mu ** 2).clamp_min(1e-6).sqrt().float()
