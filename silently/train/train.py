"""train.py: the lab version of silent_train.py's training, with every knob the overnight sweep needs.

    python lab/train.py --tag base --model openai/whisper-large-v3 --freeze decoder --epochs 30

Reads runs/lab/data.npz (lab/prep.py). Trains on split "train" (+ --extra labels), picks the best epoch on
"dev", then writes runs/lab/<tag>/: result.json (dev WER greedy + beam, settings), dev_nbest.json, and the
trained weights (only the parameters that learned, bf16: trained.pt). The test split is never touched
unless --final is given (the final runs train on train+dev for a fixed number of epochs and score test).
"""
import argparse
import json
import math
import os
import random
import re
import time

import numpy as np
import torch

from silently.paths import DATA_DIR as M
RATE = 16000


def args_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--freeze", default="decoder", choices=("decoder", "none", "decoder-but-cross", "lora-dec"))
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--dec-lr", type=float, default=1e-5, help="lr for decoder params that learn (lora / cross)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--layer-decay", type=float, default=1.0, help="encoder lr x decay^(layers above)")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trim", default="silent", choices=("silent", "none", "clicks", "clean"))
    ap.add_argument("--speed", type=float, default=0.1, help="speed perturbation +-")
    ap.add_argument("--gain-db", type=float, default=6)
    ap.add_argument("--noise", type=float, default=0.005)
    ap.add_argument("--tilt-db", type=float, default=0, help="random smooth EQ, +- dB at random control points")
    ap.add_argument("--spec-time", type=float, default=0.05)
    ap.add_argument("--spec-feat", type=float, default=0.05)
    ap.add_argument("--pack", type=float, default=0, help="probability a training window holds 2-4 sentences")
    ap.add_argument("--enc-train", default="", help="train only these encoder layers, e.g. 0-15 (the rest stay as pretrained or --init)")
    ap.add_argument("--enc-dropout", type=float, default=0, help="dropout in the encoder's layers while training (Whisper's own: 0)")
    ap.add_argument("--splice", type=float, default=0,
                    help="probability a window is a new sentence: 1-4 word phrases cut from random takes at the word "
                         "boundaries of runs/lab/align/<--align>.json (lab/align.py), so no sentence can be memorized")
    ap.add_argument("--align", default="ndR", help="the word boundaries --splice uses")
    ap.add_argument("--stitch", type=float, default=0,
                    help="probability a window is its take + 1-2 random partners, 0.1-0.4 s of the takes' own quiet apart "
                         "(run-on speech; unlike --pack, every take still starts one window per epoch)")
    ap.add_argument("--extra", default="", help="extra labels to train on (e.g. throat-whisper)")
    ap.add_argument("--ema", type=float, default=0, help="EMA decay of trained weights (0 = off)")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--beams", type=int, default=8)
    ap.add_argument("--prompt", default="A traveler talking with people in Japan.")
    ap.add_argument("--spec-mask", action="store_true",
                    help="pass the speech-length mask so SpecAugment's time masks land on speech, not the 30 s padding")
    ap.add_argument("--train-prompt", type=float, default=0,
                    help="with --fix-prefix: probability a training sentence has the topic prompt in front")
    ap.add_argument("--ctc", type=float, default=0, help="weight of an auxiliary character CTC loss on the encoder")
    ap.add_argument("--ctc-layer", type=int, default=-1, help="encoder layer the CTC head reads (-1: the last)")
    ap.add_argument("--cmvn", action="store_true", help="per-take mel-bin normalization (lab/frontend.py utterance_cmvn)")
    ap.add_argument("--real-noise", type=float, default=0, help="probability of adding the takes' own quiet noise")
    ap.add_argument("--folds", type=int, default=0, help="k-fold over train+dev sentences: train on the other folds")
    ap.add_argument("--fold", type=int, default=0, help="which fold is held out (its takes play the role of dev)")
    ap.add_argument("--final", action="store_true", help="train on train+dev for --epochs, score the test set")
    ap.add_argument("--all-data", action="store_true",
                    help="with --final: train on every split, the test set too (demo models, never evaluated)")
    ap.add_argument("--imu", action="store_true",
                    help="probe: add the accelerometer (lab/frontend.py imu_features, 10 ms frames) to Whisper's input through a "
                         "zero-initialized linear map; needs --trim none; scored by this script's own greedy decode only")
    ap.add_argument("--last-epoch", action="store_true", help="keep the last epoch (don't pick on the held-out set)")
    ap.add_argument("--split-file", default="", help="roles from runs/lab/splits/<name>.json (lab/splits.py)")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="keep this fraction of the training sentences (by hash; learning curve)")
    ap.add_argument("--init", default="", help="start from another run's trained.pt")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--adapter", action="store_true", help="a learned per-speaker map on the log-mel input (1x1 conv over time, identity start); encoder and decoder frozen unless --enc-train opens layers")
    ap.add_argument("--flood", type=float, default=0, help="flooding: keep the training loss from going below this (anti-memorization)")
    ap.add_argument("--label-smooth", type=float, default=0, help="label smoothing on the decoder loss")
    ap.add_argument("--upweight", default="", help="LABEL:K[,LABEL:K]: each training take with this label appears K times per pass (lab/fr_data.py, joint runs)")
    ap.add_argument("--synth", default="", help="index json of synthetic silent takes ({key: {file, text}}, lab/vo_unit.py gen); train windows may be one")
    ap.add_argument("--synth-frac", type=float, default=0, help="probability a training window is a synthetic take instead of the real one")
    ap.add_argument("--synth-lang", default="", help="decoder language token for --synth windows, e.g. fr (lab/vib_fetch.py corpus); default: same as the real takes")
    ap.add_argument("--teach", default="", help="teacher targets (lab/vo_teach.py): pull the encoder of these silent takes, through a "
                                                "small projection, toward Whisper's features of the same sentence said aloud")
    ap.add_argument("--teach-w", type=float, default=1.0, help="weight of the --teach loss (1 - cosine, over aligned frames)")
    ap.add_argument("--fix-prefix", action="store_true",
                    help="drop the tokenizer's leading <|startoftranscript|> from labels (HF shifts in its own), so training "
                         "sees the same decoder prefix as generate; silent_train.py trains with it doubled")
    return ap.parse_args()


def norm_words(s):
    return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()


def wer(refs, hyps):
    import jiwer
    return jiwer.wer([" ".join(norm_words(r)) or "x" for r in refs], [" ".join(norm_words(h)) or "x" for h in hyps])


_LOUD_TRIM_SOS = None


def loud_trim(x, keep_clicks=True):
    """silent_train.trimmed: high-pass at 80 Hz to remove breath puffs and throat thumps, cut to the loud frames
    (+-0.2 s), and level to -26 dBFS RMS. With keep_clicks=False, clicks (short broadband ticks) are cut from the
    ends first."""
    global _LOUD_TRIM_SOS
    from scipy.signal import butter, sosfilt

    x = x.astype(np.float32) - x.mean()
    if len(x) > 0:
        if _LOUD_TRIM_SOS is None:
            _LOUD_TRIM_SOS = butter(2, 80, "highpass", fs=RATE, output="sos")
        x = sosfilt(_LOUD_TRIM_SOS, x).astype(np.float32)
    hop = 320
    y = x
    if not keep_clicks:
        x = declick_ends(x)
        y = x
    frames = y[:len(y) // hop * hop].reshape(-1, hop)
    if len(frames) > 0:
        db = 10 * np.log10((frames ** 2).mean(axis=1) + 1)
        loud = np.flatnonzero(db > np.percentile(db, 10) + 6)
        if len(loud) >= 3:
            x = x[max(0, (loud[0] - 10) * hop):(loud[-1] + 11) * hop]
    rms = np.sqrt((x ** 2).mean()) + 1e-6
    return (x / rms * 0.05).astype(np.float32)


def declick_ends(x):
    """Zero out the record/Next clicks: in the first 0.15 s and last 0.6 s, any 5 ms frame whose 3-8 kHz energy jumps
    far above the take's median (sharp broadband tick) is muted with 10 ms around it."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, 3000, "highpass", fs=RATE, output="sos")
    h = sosfilt(sos, x)
    hop = 80
    n = len(h) // hop
    e = (h[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-9
    med = np.median(e)
    x = x.copy()
    zone = np.zeros(n, bool)
    zone[:int(0.15 * RATE / hop)] = True
    zone[max(0, n - int(0.6 * RATE / hop)):] = True
    for i in np.flatnonzero(zone & (e > 30 * med)):
        a, b = max(0, (i - 2) * hop), min(len(x), (i + 3) * hop)
        x[a:b] = 0
    return x


def random_eq(x, db):
    """A smooth random EQ: gains at 6 log-spaced control points between 100 Hz and 8 kHz, +-db, interpolated."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    pts = np.geomspace(100, 8000, 6)
    g = np.random.uniform(-db, db, len(pts))
    gain = np.interp(np.log(np.maximum(f, 50)), np.log(pts), g)
    return np.fft.irfft(X * 10 ** (gain / 20), len(x)).astype(np.float32)


def prepare(x, trim):
    """A take as the model hears it (shared with ascore.py)."""
    if trim == "clean":
        from silently.train.frontend import clean_take
        return clean_take(x)
    if trim == "none":
        y = x.astype(np.float32) - x.mean()
        return (y / (np.sqrt((y ** 2).mean()) + 1e-6) * 0.05).astype(np.float32)
    return loud_trim(x, trim != "clicks")


def make_feats(proc, xs, cmvn=None, with_mask=False):
    """Whisper features on the GPU, optionally per-take normalized (cmvn = (mu_g, sd_g))."""
    f = proc.feature_extractor(xs, sampling_rate=RATE, return_tensors="pt", device="cuda", return_attention_mask=True)
    F = f.input_features.cuda()
    if cmvn is not None:
        from silently.train.frontend import torch_cmvn
        F = torch_cmvn(F, [min(3000, len(x) // 160) for x in xs], *cmvn)
    return (F, f.attention_mask.cuda()) if with_mask else F


def main():
    a = args_()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out_dir = f"{M}/runs/lab/{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    from silently.train.speaker_data import load_dataset
    data_path = os.environ.get("SILENTLY_DATA", f"{M}/runs/lab/data.npz")
    d = load_dataset(data_path, allow_legacy_pickle=not os.environ.get("SILENTLY_NO_PICKLE"))
    texts, splits, labels = list(d["text"]), list(d["split"]), list(d["label"])
    audios = [prepare(x, a.trim) for x in d["audio"]]
    extra = set(a.extra.split(",")) - {""}
    train_splits = ({"train", "dev", "test"} if a.all_data else {"train", "dev"}) if a.final else {"train"}
    if a.split_file:  # night 2: roles from runs/lab/splits/<name>.json (no test sentence is ever in one)
        roles = json.load(open(f"{M}/runs/lab/splits/{a.split_file}.json"))
        splits = [roles.get(str(p), "skip") for p in d["path"]]
    if a.folds:  # held-out fold by a second hash of the sentence; sentences recorded several times always train
        import hashlib
        reps = {t for t in texts if texts.count(t) > 1}
        fold_of = lambda t: int(hashlib.sha1(("fold:" + t.lower()).encode()).hexdigest(), 16) % a.folds
        splits = [("dev" if fold_of(texts[i]) == a.fold and texts[i] not in reps else "train") if s in ("train", "dev")
                  else s for i, s in enumerate(splits)]
    # extra labels (e.g. throat-whisper) only for sentences already in training: some of those prompts were also
    # said silently once (throat-sub-c) and so sit in dev or test
    train_texts = {texts[i] for i, s in enumerate(splits) if s in train_splits}
    idx = {"train": [i for i, s in enumerate(splits) if s in train_splits or
                     (s == "other" and labels[i] in extra and texts[i] in train_texts)],
           "dev": [i for i, s in enumerate(splits) if s == "dev" and not a.final],
           "test": []}  # sealed: final runs only save the model; lab/ascore.py scores test at the very end
    if a.train_frac < 1:  # nested subsets: a sentence kept at 25% is also kept at 50%
        import hashlib
        keep = lambda t: int(hashlib.sha1(("frac:" + t.lower()).encode()).hexdigest(), 16) % 1000 < a.train_frac * 1000
        idx["train"] = [i for i in idx["train"] if keep(texts[i])]
    if a.upweight:
        for spec in a.upweight.split(","):
            lab, k = spec.split(":")
            idx["train"] += [i for i in idx["train"] if labels[i] == lab] * (int(k) - 1)
    print({k: len(v) for k, v in idx.items()}, flush=True)

    proc = WhisperProcessor.from_pretrained(a.model, language="en", task="transcribe")
    if a.fix_prefix:  # train with exactly the prefix generate() uses: <sot> <en> <transcribe> <notimestamps>
        proc.tokenizer.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
    prompt_ids = proc.get_prompt_ids(a.prompt).tolist() if a.prompt else []
    model = WhisperForConditionalGeneration.from_pretrained(a.model).cuda()
    model.config.apply_spec_augment = a.spec_time > 0 or a.spec_feat > 0
    model.config.mask_time_prob, model.config.mask_time_length = a.spec_time, 10
    model.config.mask_feature_prob, model.config.mask_feature_length = a.spec_feat, 10
    model.generation_config.language, model.generation_config.task = "en", "transcribe"
    model.generation_config.forced_decoder_ids = None
    dec = list(model.model.decoder.named_parameters()) + [("proj_out." + n, p) for n, p in model.proj_out.named_parameters()]
    if a.freeze in ("decoder", "decoder-but-cross", "lora-dec"):
        for n, p in dec:
            p.requires_grad = a.freeze == "decoder-but-cross" and "encoder_attn" in n
    if a.freeze == "lora-dec":
        from peft import LoraConfig, inject_adapter_in_model
        cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.1,
                         target_modules=r".*decoder\.layers\.\d+\.(self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|out_proj)")
        model = inject_adapter_in_model(cfg, model)
        for n, p in model.named_parameters():  # inject_adapter_in_model freezes everything else, the encoder too
            if "lora_" in n or n.startswith("model.encoder.") and "embed_positions" not in n:
                p.requires_grad = True
    model.config.use_cache = False
    if a.enc_train:
        lo, hi = map(int, a.enc_train.split("-"))
        for n, p in model.named_parameters():
            m = re.match(r"model\.encoder\.layers\.(\d+)\.", n)
            if n.startswith("model.encoder.") and not (m and lo <= int(m.group(1)) <= hi):
                p.requires_grad = False
    if a.enc_dropout:
        model.model.encoder.dropout = a.enc_dropout
        for layer in model.model.encoder.layers:
            layer.dropout = a.enc_dropout
            layer.activation_dropout = a.enc_dropout
            layer.self_attn.dropout = a.enc_dropout
    model.gradient_checkpointing_enable({"use_reentrant": False})
    if a.init:
        sd = torch.load(a.init, map_location="cuda")
        missing = model.load_state_dict(sd, strict=False)
        print(f"init from {a.init}: {len(sd)} tensors", flush=True)

    if a.adapter:  # after --init: the speaker's map trains, the rest as --enc-train says (nothing by default)
        n_mels = model.config.num_mel_bins
        model.adapter = torch.nn.Conv1d(n_mels, n_mels, 1).cuda()
        torch.nn.init.eye_(model.adapter.weight.data[:, :, 0])
        torch.nn.init.zeros_(model.adapter.bias.data)
        if not a.enc_train:
            for n, p in model.named_parameters():
                if n.startswith("model.encoder."):
                    p.requires_grad = False
        def adapt(m, args, kw):  # generate() passes the features by keyword, training by position
            x = args[0] if args else kw["input_features"]
            y = model.adapter(x.to(model.adapter.weight.dtype)).to(x.dtype)
            return ((y, *args[1:]), kw) if args else (args, {**kw, "input_features": y})
        model.model.encoder.register_forward_pre_hook(adapt, with_kwargs=True)
    CHARS = " abcdefghijklmnopqrstuvwxyz'"
    if a.ctc:  # a character CTC head on one encoder layer: a direct, per-frame training signal for the ear
        d_model = model.config.d_model
        model.ctc_head = torch.nn.Sequential(torch.nn.LayerNorm(d_model), torch.nn.Linear(d_model, len(CHARS) + 1)).cuda()
        layer = model.model.encoder.layers[a.ctc_layer] if a.ctc_layer >= 0 else model.model.encoder.layer_norm
        grabbed = {}
        layer.register_forward_hook(lambda m, i, o: grabbed.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        if a.init:  # (the head didn't exist yet when --init loaded the weights: until 2026-10-30 updates restarted it from random)
            head = {k[len("ctc_head."):]: v.float() for k, v in torch.load(a.init, map_location="cuda").items() if k.startswith("ctc_head.")}
            if head:
                model.ctc_head.load_state_dict(head)
                print("init: CTC head restored", flush=True)

    teach = None
    if a.teach:  # {take index: (t0, frame map)} for the silent takes of the training pairs; targets per voiced take
        assert not a.imu
        tt = torch.load(f"{M}/{a.teach}", map_location="cpu")
        pos = {str(p): j for j, p in enumerate(d["path"])}
        teach = {pos[f]: (m["t0"], m["map"], tt["targets"][m["voiced"]]) for f, m in tt["maps"].items() if pos.get(f) in set(idx["train"])}
        print(f"teach: targets for {len(teach)} of {len(idx['train'])} training takes", flush=True)
        model.teach_proj = torch.nn.Sequential(torch.nn.LayerNorm(model.config.d_model),
                                               torch.nn.Linear(model.config.d_model, tt["dim"])).cuda()

    imu_feats = None
    if a.imu:
        assert a.trim == "none" and not a.pack, "--imu needs --trim none and no packing"
        from silently.train.frontend import imu_features
        raw = [imu_features(m, r, 0.0, len(x) // 160) if r else np.zeros((len(x) // 160, 27), np.float32)
               for m, r, x in zip(d["imu"], d["imu_rate"], audios)]
        cat = np.concatenate([raw[j] for j in idx["train"]])
        mu, sd = cat.mean(0), cat.std(0) + 1e-3
        imu_feats = [((r - mu) / sd).astype(np.float32) for r in raw]
        model.imu_proj = torch.nn.Linear(27, model.config.num_mel_bins).cuda()
        torch.nn.init.zeros_(model.imu_proj.weight)
        torch.nn.init.zeros_(model.imu_proj.bias)

    # parameter groups: encoder layers with layer-wise lr decay, everything else in the decoder at dec-lr
    n_layers = model.config.encoder_layers
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("adapter."):
            lr = 1e-3
        elif n.startswith(("ctc_head.", "imu_proj.", "teach_proj.")):
            lr = a.lr * 10
        elif n.startswith("model.encoder."):
            m = re.match(r"model\.encoder\.layers\.(\d+)\.", n)
            depth = int(m.group(1)) + 1 if m else (n_layers + 1 if "layer_norm" in n.split(".")[2] else 0)
            lr = a.lr * a.layer_decay ** (n_layers + 1 - depth)
        else:
            lr = a.dec_lr
        groups.setdefault(lr, []).append(p)
    params = [p for g in groups.values() for p in g]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.0f}M params in {len(groups)} lr groups", flush=True)
    opt = torch.optim.AdamW([{"params": g, "lr": lr} for lr, g in groups.items()], weight_decay=a.wd)
    steps_per_epoch = max(1, len(idx["train"]) // a.batch)
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=total,
                                                pct_start=a.warmup)
    named_trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
    ema = {n: p.detach().clone() for n, p in named_trained.items()} if a.ema else None

    def augment(x, with_speed=False):
        s = 1.0
        if a.speed:
            s = random.uniform(1 - a.speed, 1 + a.speed)
            x = np.interp(np.arange(0, len(x) - 1, s), np.arange(len(x)), x).astype(np.float32)
        if a.tilt_db:
            x = random_eq(x, a.tilt_db)
        x = x * 10 ** (random.uniform(-a.gain_db, a.gain_db) / 20)
        if noise_bank is not None and random.random() < a.real_noise:
            from silently.train.frontend import add_real_noise
            x = add_real_noise(x, noise_bank, rng)
        elif a.noise:
            x = x + np.random.normal(0, random.uniform(0, a.noise), len(x)).astype(np.float32)
        return (x.astype(np.float32), s) if with_speed else x.astype(np.float32)

    def add_imu(F, imus):
        for b, m in enumerate(imus):
            T = min(len(m), F.shape[2])
            F[b, :, :T] = F[b, :, :T] + model.imu_proj(torch.from_numpy(m[:T]).cuda()).T.to(F.dtype)
        return F

    cmvn = None
    if a.cmvn:
        from silently.train.frontend import global_stats
        cmvn = global_stats(proc, [audios[j] for j in idx["train"]])
        torch.save([t.cpu() for t in cmvn], f"{out_dir}/cmvn.pt")
    noise_bank = None
    spans = []
    if a.splice:
        al = json.load(open(f"{M}/runs/lab/align/{a.align}.json"))
        spans = [(j, al[str(d["path"][j])]) for j in idx["train"] if str(d["path"][j]) in al]
        print(f"splice: word boundaries for {len(spans)} of {len(idx['train'])} training takes", flush=True)
    if a.real_noise or a.stitch or a.splice:
        from silently.train.frontend import quiet_noise_bank
        noise_bank = quiet_noise_bank([d["audio"][j] for j in idx["train"][:400]])
    rng = np.random.default_rng(a.seed)

    def feats(xs, with_mask=False):
        return make_feats(proc, xs, cmvn, with_mask)

    def stitch_gap(n):
        """n samples of a take's own quiet (level as the prepared takes have it)."""
        q = noise_bank[random.randrange(len(noise_bank))]
        q = np.resize(q, n) if len(q) < n else q[(o := random.randrange(len(q) - n + 1)):o + n]
        return q.astype(np.float32)

    def spliced():
        """A new sentence (5-12 words): phrases of 1-4 words from random takes, 0-80 ms of quiet apart."""
        want, xs, toks = random.randint(5, 12), [], []
        while len(toks) < want:
            j, words = random.choice(spans)
            n = min(random.randint(1, 4), len(words), want - len(toks))
            s0 = random.randint(0, len(words) - n)
            xs.append(audios[j][max(0, words[s0][1] - 320):words[s0 + n - 1][2] + 320])
            gap = int(RATE * random.uniform(0, 0.08))
            if gap:
                xs.append(stitch_gap(gap))
            for k, w in enumerate(words[s0:s0 + n]):
                t = w[0].strip('.,?!;:"')
                if s0 + k == 0 and not (t == "I" or t.startswith("I'")):  # the take's first word lost its reason to be capital
                    t = t[:1].lower() + t[1:]
                toks.append(t)
        toks[0] = toks[0][:1].upper() + toks[0][1:]
        return augment(np.concatenate(xs)), " ".join(toks) + "."

    synth_pool = []
    if a.synth:
        from silently.train.prep import read as read_wav_
        synth_pool = [(prepare(read_wav_(v["file"])[0], a.trim), v["text"]) for v in json.load(open(f"{M}/{a.synth}")).values()]
        print(f"synth: {len(synth_pool)} takes, used for {a.synth_frac:.0%} of windows", flush=True)
    synth_lang_id, synth_texts = None, set()
    if a.synth_lang:
        synth_lang_id = proc.tokenizer.convert_tokens_to_ids(f"<|{a.synth_lang}|>")
        synth_task_ids = proc.tokenizer.convert_tokens_to_ids(["<|transcribe|>", "<|notimestamps|>"])
        synth_texts = {t for _, t in synth_pool}
        print(f"synth language token <|{a.synth_lang}|> = {synth_lang_id}; texts also among the real takes: {len(synth_texts & set(texts))}", flush=True)

    def batches(order):
        """Training windows: one sentence each, or (with --pack) 2-4 sentences joined by short gaps."""
        i = 0
        out = []
        while i < len(order):
            if synth_pool and random.random() < a.synth_frac:
                x, t = random.choice(synth_pool)
                out.append((augment(x), t))
                i += 1
                continue
            if a.splice and random.random() < a.splice:
                out.append(spliced())
                i += 1
                continue
            if a.stitch and random.random() < a.stitch:  # the take, then random partners: new combinations every epoch
                others = random.sample(list(order), random.choice((1, 2)))
                x = augment(audios[order[i]])
                xs = [x]
                for j in others:
                    n = int(RATE * random.uniform(0.1, 0.4))
                    xs += [stitch_gap(n), augment(audios[j])]
                group = [order[i], *others]
                i += 1
                out.append((np.concatenate(xs)[:RATE * 30], " ".join(texts[j] for j in group)))
                continue
            k = random.choice((2, 3, 4)) if a.pack and random.random() < a.pack else 1
            group = order[i:i + k]
            i += k
            gap = np.zeros(int(RATE * random.uniform(0.2, 0.6)), np.float32)
            xs = []
            if teach is not None and k == 1 and group[0] in teach:  # remember the speed: the teacher's frames follow it
                x, sp = augment(audios[group[0]], with_speed=True)
                out.append((x, texts[group[0]], (group[0], sp)))
                continue
            if imu_feats is not None:  # one sentence; the accelerometer frames follow the same speed change
                x, sp = augment(audios[group[0]], with_speed=True)
                m = imu_feats[group[0]]
                m = np.stack([np.interp(np.arange(0, len(m) - 1, sp), np.arange(len(m)), m[:, c]) for c in range(m.shape[1])], 1)
                out.append((x, texts[group[0]], m.astype(np.float32)))
                continue
            for j in group:
                xs += [augment(audios[j]), gap]
            x = np.concatenate(xs[:-1])[:RATE * 30]
            out.append((x, " ".join(texts[j] for j in group)))
        for b in range(0, len(out) - a.batch + 1, a.batch):
            yield out[b:b + a.batch]

    def swap_ema():
        if ema is None:
            return
        for n, p in named_trained.items():
            tmp = p.data.clone()
            p.data.copy_(ema[n])
            ema[n].copy_(tmp)

    @torch.no_grad()
    def transcribe(ids, beams=1, n_return=1, prompt=""):
        model.eval()
        model.config.use_cache = True
        extra_kw = {"prompt_ids": proc.get_prompt_ids(prompt, return_tensors="pt").cuda()} if prompt else {}
        out = []
        step = 16 if beams == 1 else 2
        for i in range(0, len(ids), step):
            chunk = ids[i:i + step]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fx = feats([audios[j] for j in chunk])
                if imu_feats is not None:
                    fx = add_imu(fx, [imu_feats[j] for j in chunk])
                gen = model.generate(fx, max_new_tokens=48, num_beams=beams,
                                     num_return_sequences=n_return, **extra_kw)
            hyps = [h.strip() for h in proc.batch_decode(gen, skip_special_tokens=True)]
            if prompt:
                hyps = [h[len(prompt):].strip() if h.startswith(prompt) else h for h in hyps]
            out += [hyps[k:k + n_return] for k in range(0, len(hyps), n_return)] if n_return > 1 else hyps
        model.config.use_cache = False
        model.train()
        return out

    t0 = time.time()
    best, best_epoch, history = 9.9, -1, []
    teach_hist = []
    model.train()
    for epoch in range(a.epochs):
        order = idx["train"][:]
        random.shuffle(order)
        losses = []
        for batch in batches(order):
            lab = proc.tokenizer([b[1] for b in batch], return_tensors="pt", padding=True)
            y = lab.input_ids.masked_fill(lab.attention_mask == 0, -100)
            if a.fix_prefix and (y[:, 0] == model.config.decoder_start_token_id).all():
                y = y[:, 1:]
                dec_in = torch.cat([y[:, :1] * 0 + model.config.decoder_start_token_id, y[:, :-1]], 1)
                dec_in = dec_in.masked_fill(dec_in == -100, proc.tokenizer.pad_token_id)
                y[:, :3] = -100  # <en> <transcribe> <notimestamps> are given, not learned
                if a.train_prompt and random.random() < a.train_prompt:  # the topic prompt in front, as at decode time
                    pr = torch.tensor(prompt_ids)[None].expand(len(y), -1)
                    dec_in = torch.cat([pr, dec_in], 1)
                    y = torch.cat([torch.full_like(pr, -100), y], 1)
            else:
                dec_in = None
            if synth_lang_id is not None:  # corpus windows get the real prefix <sot> <lang> <transcribe> <notimestamps> (given, not
                assert not a.fix_prefix    # learned); real takes stay exactly as without --synth-lang: labels <sot> <notimestamps> text
                ds_, ys_ = [], []          # shifted right by HF, so the decoder sees <sot> <sot> <notimestamps> text (see --fix-prefix)
                for b_, row in zip(batch, lab.input_ids.tolist()):
                    ids = [t for t, m_ in zip(row, lab.attention_mask[len(ds_)].tolist()) if m_]
                    if b_[1] in synth_texts:
                        ds_.append([model.config.decoder_start_token_id, synth_lang_id, synth_task_ids[0], synth_task_ids[1]] + ids[2:-1])
                        ys_.append([-100] * 3 + ids[2:])
                    else:
                        ds_.append([model.config.decoder_start_token_id] + ids[:-1])
                        ys_.append(ids)
                n_ = max(map(len, ds_))
                dec_in = torch.tensor([r + [proc.tokenizer.pad_token_id] * (n_ - len(r)) for r in ds_])
                y = torch.tensor([r + [-100] * (n_ - len(r)) for r in ys_])
            y = y.cuda()
            f, mask = feats([b[0] for b in batch], with_mask=True)
            if imu_feats is not None:
                f = add_imu(f, [b[2] for b in batch])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_ = model(input_features=f, attention_mask=mask if a.spec_mask else None, labels=y,
                             decoder_input_ids=dec_in.cuda() if dec_in is not None else None)
                loss = out_.loss
                if a.label_smooth:
                    lg = out_.logits.float().log_softmax(-1)
                    lb = y
                    m_ = lb != -100
                    nll = -lg.gather(-1, lb.clamp(min=0)[..., None])[..., 0][m_].mean()
                    loss = (1 - a.label_smooth) * nll + a.label_smooth * (-lg.mean(-1)[m_].mean())
            if teach is not None:
                hs, ts_ = [], []
                for b_i, b in enumerate(batch):
                    if len(b) < 3:
                        continue
                    f0, fmap, tgt = teach[b[2][0]]
                    sp = b[2][1]
                    tn = np.arange(int(np.ceil(f0 / sp)), min(1500, int((f0 + len(fmap) - 1) / sp) + 1))  # frames after the speed change
                    if len(tn) == 0:
                        continue
                    hs.append(out_.encoder_last_hidden_state[b_i, torch.from_numpy(tn).cuda()].float())
                    v = fmap[torch.from_numpy((tn * sp - f0).round().astype(np.int64)).clamp(0, len(fmap) - 1)].long().clamp(0, len(tgt) - 1)
                    ts_.append(tgt[v].float().cuda())
                if hs:
                    tl = 1 - torch.nn.functional.cosine_similarity(model.teach_proj(torch.cat(hs)), torch.cat(ts_), dim=-1).mean()
                    loss = loss + a.teach_w * tl
                    teach_hist.append(tl.item())
            if a.ctc:
                h = grabbed["h"].float()
                lp = torch.log_softmax(model.ctc_head(h), -1).transpose(0, 1)  # (T, B, C)
                tgt = [torch.tensor([CHARS.index(c) + 1 for c in " ".join(norm_words(b[1])) if c in CHARS]) for b in batch]
                in_len = torch.tensor([min(1500, len(b[0]) // 320 + 1) for b in batch])
                ctc = torch.nn.functional.ctc_loss(lp, torch.cat(tgt).cuda(), in_len, torch.tensor([len(t) for t in tgt]),
                                                   blank=0, zero_infinity=True)
                loss = loss + a.ctc * ctc
            if a.flood:
                loss = (loss - a.flood).abs() + a.flood
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if sched.last_epoch < total - 1:
                sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
            if ema is not None:
                with torch.no_grad():
                    for n, p in named_trained.items():
                        ema[n].mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
        last = epoch == a.epochs - 1
        if (epoch + 1) % a.eval_every == 0 or last:
            swap_ema()
            v = wer([texts[j] for j in idx["dev"]], transcribe(idx["dev"])) if idx["dev"] else 0
            history.append((epoch + 1, float(np.mean(losses)), v))
            print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}, dev WER {v:.1%} ({time.time() - t0:.0f} s)", flush=True)
            if teach is not None:
                print(f"teach loss, last 100 batches: {np.mean(teach_hist[-100:]):.3f}", flush=True)
            better = (v < best) if not (a.final or a.last_epoch) else last
            if better:
                best, best_epoch = v, epoch + 1
                torch.save({n: p.detach().to(torch.bfloat16) for n, p in named_trained.items() if not n.startswith("teach_proj.")},
                           f"{out_dir}/trained.pt")
            swap_ema()

    # reload the best and decode dev (and test, for --final) with beams and the topic prompt
    sd = torch.load(f"{out_dir}/trained.pt", map_location="cuda")
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    if a.no_save and not a.final:
        os.remove(f"{out_dir}/trained.pt")
    result = {"args": vars(a), "best_epoch": best_epoch, "dev_greedy": best, "history": history,
              "minutes": (time.time() - t0) / 60}
    for split in ("dev", "test"):
        ids = idx[split]
        if not ids:
            continue
        refs = [texts[j] for j in ids]
        g = transcribe(ids)
        nb = transcribe(ids, beams=a.beams, n_return=a.beams, prompt=a.prompt)
        result[f"{split}_greedy"] = wer(refs, g)
        result[f"{split}_beam_prompt"] = wer(refs, [h[0] for h in nb])
        result[f"{split}_oracle"] = float(np.mean([min(wer([r], [x]) for x in h) for r, h in zip(refs, nb)]))
        with open(f"{out_dir}/{split}_nbest.json", "w") as f:
            json.dump([{"path": str(d["path"][j]), "text": r, "greedy": gg, "nbest": list(dict.fromkeys(h))}
                       for j, r, gg, h in zip(ids, refs, g, nb)], f, indent=1)
        print(f"{split}: greedy {result[f'{split}_greedy']:.1%}, beam{a.beams}+prompt {result[f'{split}_beam_prompt']:.1%}, "
              f"n-best oracle (mean per-sentence) {result[f'{split}_oracle']:.1%}", flush=True)
    with open(f"{out_dir}/result.json", "w") as f:
        json.dump(result, f, indent=1)
    print(f"done in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
