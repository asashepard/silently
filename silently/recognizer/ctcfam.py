"""ctcfam.py (night 3): a non-Whisper CTC model family as an extra candidate scorer, trained per CV fold.

Families (all native in transformers 4.57.1, all already English CTC models, so the head starts trained):
  w2v   facebook/wav2vec2-large-960h-lv60-self        (characters, 20 ms frames, 315M)
  w2vr  facebook/wav2vec2-large-robust-ft-libri-960h  (characters; pretrained on noisy/telephone/read speech)
  hub   facebook/hubert-large-ls960-ft                (characters)
  pk06  nvidia/parakeet-ctc-0.6b                       (FastConformer, 1024 BPE, 80 ms frames)
  pk11  nvidia/parakeet-ctc-1.1b

Steps (any subset, in order):
  zeroshot  greedy WER of the untouched model on the held-out takes
  train     fine-tune on the fold's "train" takes (CTC, normalized text, numbers spelled out), with speed/gain/noise
            augmentation and SpecAugment-style masking; last epoch kept -> runs/lab/<tag>/model.pt
  eval      greedy WER on the fold's "dev" takes      -> runs/lab/n3/<split>/greedy_<tag>.json {path: text}  (NOT nb_*: dump.union_pool globs nb_*.json)
  score     log p_CTC(candidate | audio) for every text of dump.union_pool(split)
                                                      -> runs/lab/n3/<split>/sc_<tag>.json {path: {text: logp}}

    python lab/ctcfam.py --split cv5-0 --family w2v --tag w2v-f0 --steps train,eval,score
    python lab/ctcfam.py --all-data --family w2v --tag w2v-all --steps train      # serving model: all 1,030 takes
The test takes are never read for training or scoring (no --split test unless LAB_FINAL=1).
"""
import argparse
import json
import math
import os
import random
import sys
import time
import types

import numpy as np
import torch

from silently.recognizer import pipeline as P

M = P.M
RATE = 16000
FAMILIES = {
    "w2v": "facebook/wav2vec2-large-960h-lv60-self",
    "w2vr": "facebook/wav2vec2-large-robust-ft-libri-960h",
    "hub": "facebook/hubert-large-ls960-ft",
    "pk06": "nvidia/parakeet-ctc-0.6b",
    "pk11": "nvidia/parakeet-ctc-1.1b",
}


def canon(text):
    """The text a CTC model is trained on / scores: numbers spelled out, normalized, single spaces."""
    return " ".join(P.norm(P.spell_numbers(text)).split())


# ------------------------------------------------------------------ model families

class W2V:
    """wav2vec2 / HuBERT style char CTC (uppercase letters, ' and | as the word separator, blank = <pad> = 0)."""

    def __init__(self, name, args):
        from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoTokenizer
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = {}
        if args is not None:
            kw = dict(mask_time_prob=args.mask_time, mask_time_length=10, mask_feature_prob=args.mask_feat,
                      mask_feature_length=16, layerdrop=args.layerdrop, ctc_zero_infinity=True)
        self.model = AutoModelForCTC.from_pretrained(name, **kw)
        self.model.freeze_feature_encoder()
        self.vocab = self.tok.get_vocab()
        self.blank = self.model.config.pad_token_id
        base = getattr(self.model, self.model.base_model_prefix)
        if getattr(base, "masked_spec_embed", None) is not None:  # not in the checkpoint; 4.57.1 leaves it NaN
            torch.nn.init.uniform_(base.masked_spec_embed.data)

    def encode(self, text):
        return [self.vocab[c] for c in canon(text).upper().replace(" ", "|") if c in self.vocab]

    def logits(self, xs, specaug=False):
        f = self.fe(xs, sampling_rate=RATE, padding=True, return_tensors="pt", return_attention_mask=True)
        x, am = f.input_values.cuda(), f.attention_mask.cuda()
        out = self.model(input_values=x, attention_mask=am).logits
        lens = self.model._get_feat_extract_output_lengths(am.sum(-1)).long()
        return out, torch.clamp(lens, max=out.shape[1])

    def decode(self, ids):
        return canon(self.tok.decode(ids).replace("|", " "))


def _mel_shim():
    """ParakeetFeatureExtractor wants librosa only for the mel filters; transformers' own slaney filterbank is the
    same up to float32/64 rounding, so we avoid installing librosa (and numba) into the training venv."""
    import transformers.models.parakeet.feature_extraction_parakeet as fp
    from transformers.audio_utils import mel_filter_bank

    def mel(sr, n_fft, n_mels, fmin, fmax, norm):
        return mel_filter_bank(num_frequency_bins=n_fft // 2 + 1, num_mel_filters=n_mels, min_frequency=fmin,
                               max_frequency=fmax, sampling_rate=sr, norm=norm, mel_scale="slaney").T.astype(np.float32)
    fp.librosa = types.SimpleNamespace(filters=types.SimpleNamespace(mel=mel))
    return fp.ParakeetFeatureExtractor


class Parakeet:
    """NVIDIA FastConformer CTC (lowercase sentencepiece, blank = pad = 1024); SpecAugment applied to the log-mels."""

    def __init__(self, name, args):
        from transformers import AutoTokenizer, ParakeetForCTC
        self.fe = _mel_shim().from_pretrained(name)
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = {}
        if args is not None:
            kw = dict(ctc_zero_infinity=True)
        self.model = ParakeetForCTC.from_pretrained(name, **kw)
        if args is not None:
            self.model.config.encoder_config.layerdrop = args.layerdrop
            self.model.encoder.config.layerdrop = args.layerdrop
        self.blank = self.model.config.pad_token_id
        self.args = args

    def encode(self, text):
        return self.tok(canon(text), add_special_tokens=False).input_ids

    @torch.no_grad()
    def feats(self, xs):
        """ParakeetFeatureExtractor.__call__ on the GPU (its device="cuda" is broken in 4.57.1, and on the CPU it costs
        ~160 ms per take): preemphasis, log-mel, per-take per-bin normalization; matches the CPU path to ~1e-4."""
        fe = self.fe
        n = torch.tensor([len(x) for x in xs], device="cuda")
        W = torch.zeros(len(xs), int(n.max()), device="cuda")
        for i, x in enumerate(xs):
            W[i, :len(x)] = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).cuda()
        with torch.autocast("cuda", enabled=False):
            tm = torch.arange(W.shape[1], device="cuda")[None] < n[:, None]
            W = torch.cat([W[:, :1], W[:, 1:] - fe.preemphasis * W[:, :-1]], 1).masked_fill(~tm, 0.0)
            F = fe._torch_extract_fbank_features(W, "cuda")
            flen = torch.div(n + fe.n_fft // 2 * 2 - fe.n_fft, fe.hop_length, rounding_mode="floor")
            am = torch.arange(F.shape[1], device="cuda")[None] < flen[:, None]
            m = am.unsqueeze(-1)
            mean = ((F * m).sum(1) / flen[:, None]).unsqueeze(1)
            var = (((F * m - mean) ** 2) * m).sum(1) / (flen - 1)[:, None]
            F = (F - mean) / (torch.sqrt(var).unsqueeze(1) + 1e-5) * m
        return F, am.long()

    def logits(self, xs, specaug=False):
        x, am = self.feats(xs)
        if specaug:
            x = x.clone()
            n = am.sum(-1)
            for i in range(x.shape[0]):
                for _ in range(2):  # 2 frequency masks of up to 15 of 80 bins
                    w = random.randint(0, 15)
                    s = random.randint(0, 80 - w)
                    x[i, :, s:s + w] = 0
                L = int(n[i])
                for _ in range(max(1, int(L * self.args.mask_time / 10))):  # time masks of up to 10 frames (100 ms)
                    w = random.randint(0, min(10, L // 10))
                    s = random.randint(0, max(0, L - w))
                    x[i, s:s + w] = 0
        out = self.model(input_features=x, attention_mask=am).logits
        lens = self.model._get_subsampling_output_length(am.sum(-1)).long()
        return out, torch.clamp(lens, max=out.shape[1])

    def decode(self, ids):
        return canon(self.tok.decode(ids, skip_special_tokens=True))


def load_family(family, args=None, weights=None):
    name = FAMILIES[family]
    fam = Parakeet(name, args) if family.startswith("pk") else W2V(name, args)
    if weights:
        fam.model.load_state_dict(torch.load(weights, map_location="cpu"))
    fam.model.cuda()
    return fam


def greedy(fam, lp, n):
    ids = lp[:n].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != fam.blank:
            out.append(i)
        prev = i
    return fam.decode(out)


# ------------------------------------------------------------------ data

def load_data(split, all_data=False):
    """(train, held-out) lists of (path, audio float32, text). Test takes are never returned."""
    from silently.train.train import prepare
    d = np.load(f"{M}/runs/lab/data.npz", allow_pickle=True)
    test = {str(p) for p, s in zip(d["path"], d["split"]) if s == "test"}
    roles = json.load(open(f"{M}/runs/lab/splits/{split}.json"))
    assert not (set(roles) & test), "a split file names a test take"
    tr, ho = [], []
    for p, x, t in zip(d["path"], d["audio"], d["text"]):
        p = str(p)
        r = roles.get(p)
        if r is None or p in test:
            continue
        item = (p, prepare(x, "silent"), str(t))
        if r == "train" or all_data:
            tr.append(item)
        if r == "dev" and not all_data:
            ho.append(item)
    return tr, ho


def augment(x, a):
    if a.speed > 0:
        f = random.uniform(1 - a.speed, 1 + a.speed)  # speed (tempo+pitch) by resampling
        n = int(len(x) / f)
        x = np.interp(np.arange(n) * f, np.arange(len(x)), x).astype(np.float32)
    x = x * 10 ** (random.uniform(-6, 6) / 20)
    if random.random() < a.noise_p:
        snr = random.uniform(10, 35)
        rms = np.sqrt((x ** 2).mean()) + 1e-6
        x = x + np.random.randn(len(x)).astype(np.float32) * rms / 10 ** (snr / 20)
    return x.astype(np.float32)


# ------------------------------------------------------------------ steps

def ctc_loss_batch(fam, logits, lens, targets):
    lp = torch.log_softmax(logits.float(), -1).transpose(0, 1)  # (T, B, C)
    tl = torch.tensor([len(t) for t in targets])
    flat = torch.tensor([i for t in targets for i in t])
    loss = torch.nn.functional.ctc_loss(lp, flat, lens.cpu(), tl, blank=fam.blank, reduction="none",
                                        zero_infinity=True)
    return (loss / tl.clamp(min=1).to(loss.device)).mean()  # per-token mean, as HF "mean"


@torch.no_grad()
def run_eval(fam, items):
    fam.model.eval()
    hyps = {}
    for i in range(0, len(items), 16):
        b = items[i:i + 16]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, lens = fam.logits([x for _, x, _ in b])
        lp = torch.log_softmax(lg.float(), -1)
        for j, (p, _, _) in enumerate(b):
            hyps[p] = greedy(fam, lp[j], int(lens[j]))
    w = P.wer([canon(t) for _, _, t in items], [hyps[p] for p, _, _ in items])
    return w, hyps


def train(fam, tr, ho, a, out_dir):
    model = fam.model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps_per_epoch = math.ceil(len(tr) / a.batch)
    total = steps_per_epoch * a.epochs
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    targets = {p: fam.encode(t) for p, _, t in tr}
    log = []
    t0 = time.time()
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        order = sorted(tr, key=lambda it: len(it[1]) + random.uniform(-4000, 4000))  # loose length bucketing
        batches = [order[i:i + a.batch] for i in range(0, len(order), a.batch)]
        random.shuffle(batches)
        tot = 0.0
        for b in batches:
            xs = [augment(x, a) for _, x, _ in b]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, lens = fam.logits(xs, specaug=True)
            loss = ctc_loss_batch(fam, lg, lens, [targets[p] for p, _, _ in b])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += float(loss)
        rec = {"epoch": ep, "loss": tot / len(batches), "min": (time.time() - t0) / 60}
        if ho and (ep % a.eval_every == 0 or ep == a.epochs):
            rec["dev_wer"], _ = run_eval(fam, ho)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(log, open(f"{out_dir}/log.json", "w"), indent=1)
    sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save(sd, f"{out_dir}/model.pt.tmp")
    os.replace(f"{out_dir}/model.pt.tmp", f"{out_dir}/model.pt")
    return log


@torch.no_grad()
def score(fam, items, pool):
    """{path: {text: log p_CTC(canon(text) | audio)}} and per-take seconds (forward + all candidates)."""
    fam.model.eval()
    res, secs = {}, []
    for p, x, _ in items:
        cands = pool.get(p, [])
        if not cands:
            continue
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, lens = fam.logits([x])
        lp = torch.log_softmax(lg[0, :int(lens[0])].float(), -1)  # (T, C)
        T = lp.shape[0]
        tg = [fam.encode(c) for c in cands]
        ok = [i for i, t in enumerate(tg) if t]
        sc = [-1e9] * len(cands)
        if ok:
            tl = torch.tensor([len(tg[i]) for i in ok])
            flat = torch.tensor([j for i in ok for j in tg[i]])
            loss = torch.nn.functional.ctc_loss(lp[:, None].expand(T, len(ok), lp.shape[1]), flat,
                                                torch.full((len(ok),), T), tl, blank=fam.blank, reduction="none",
                                                zero_infinity=False)
            for i, v in zip(ok, (-loss).tolist()):
                sc[i] = v if math.isfinite(v) else -1e9  # infinite = text too long for the audio's frames
        torch.cuda.synchronize()
        secs.append((time.time() - t0, len(cands)))
        res[p] = dict(zip(cands, sc))
    return res, secs


def save_json(obj, f):
    tmp = f"{f}.{os.getpid()}.tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="cv5-0")
    ap.add_argument("--all-data", action="store_true", help="train on every take of the split file (train+dev)")
    ap.add_argument("--family", default="w2v", choices=sorted(FAMILIES))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", default="train,eval,score")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--speed", type=float, default=0.1)
    ap.add_argument("--noise-p", type=float, default=0.5)
    ap.add_argument("--mask-time", type=float, default=0.05)
    ap.add_argument("--mask-feat", type=float, default=0.01)
    ap.add_argument("--layerdrop", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.split == "test" and not os.environ.get("LAB_FINAL"):
        sys.exit("the test split is sealed")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    steps = a.steps.split(",")
    out_dir = f"{M}/runs/lab/{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a), open(f"{out_dir}/args.json", "w"), indent=1)
    tr, ho = load_data(a.split, a.all_data)
    print(f"{a.tag}: {len(tr)} train takes ({sum(len(x) for _, x, _ in tr) / RATE / 60:.1f} min), {len(ho)} held out",
          flush=True)
    weights = f"{out_dir}/model.pt"
    fam = load_family(a.family, a if "train" in steps else None,
                      weights if "train" not in steps and os.path.exists(weights) and "zeroshot" not in steps else None)
    summary = json.load(open(f"{out_dir}/summary.json")) if os.path.exists(f"{out_dir}/summary.json") else {}
    if "zeroshot" in steps:
        w, hyps = run_eval(fam, ho)
        summary["zeroshot_wer"] = w
        print(f"{a.tag}: zero-shot greedy WER {w:.1%}; e.g. {list(hyps.items())[:3]}", flush=True)
    if "train" in steps:
        t0 = time.time()
        log = train(fam, tr, ho, a, out_dir)
        summary["train_min"] = (time.time() - t0) / 60
        summary["log"] = log
        summary["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    d = f"{M}/runs/lab/n3/{a.split}"
    if "eval" in steps and ho:
        w, hyps = run_eval(fam, ho)
        summary["greedy_wer"] = w
        os.makedirs(d, exist_ok=True)
        save_json(hyps, f"{d}/greedy_{a.tag}.json")
        print(f"{a.tag}: greedy WER on {len(ho)} held-out takes {w:.1%}", flush=True)
    if "score" in steps and ho:
        from silently.recognizer import dump
        pool = dump.union_pool(a.split)
        missing = [p for p, _, _ in ho if p not in pool]
        f = f"{d}/sc_{a.tag}.json"
        old = json.load(open(f)) if os.path.exists(f) else {}  # only score what is new (pool may grow later)
        key = "score_topup" if old else "score"
        todo = {p: [c for c in cands if c not in old.get(p, {})] for p, cands in pool.items()}
        res, secs = score(fam, ho, todo)
        for p, sc in res.items():
            old.setdefault(p, {}).update(sc)
        save_json(old, f)
        if not secs:
            print(f"{a.tag}: nothing new to score in {f}", flush=True)
            secs = [(0.0, 0)]
        per_take = [s for s, _ in secs]
        summary[key] = {
                            "takes": len(old), "takes_missing_from_pool": len(missing),
                            "cands_per_take": float(np.mean([n for _, n in secs])),
                            "sec_per_take_median": float(np.median(per_take[5:] or per_take)),
                            "sec_per_take_p90": float(np.percentile(per_take[5:] or per_take, 90))}
        print(f"{a.tag}: scored {len(res)} takes -> {f}  {summary[key]}", flush=True)
    summary["peak_gb_total"] = torch.cuda.max_memory_allocated() / 2 ** 30
    json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
