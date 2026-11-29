"""dump.py (night 3): the served fast-mode recognizer's raw material for CV, cached per fold, so that every selection
experiment (which models, rerankers, judge prompts) runs offline without the GPU.

For one split (a CV fold "cv5-k", or "test" with LAB_FINAL=1) and a list of trained runs:
  nbest: each run's 16-best, plain beams only, as served (lab/fastbeam.py, no_repeat_ngram_size=4, the served
         max_new_tokens rule)                                     -> runs/lab/n3/<split>/nb_<tag>.json {path: [[hyp, seq score]]}
  score: every candidate in the union pool (all nb_* files of the split, numbers spelled out, one text per norm, plus
         any extra_*.json {path: [texts]}) scored by each run (punctuation forms, cross-attention cached, as served)
                                                                  -> runs/lab/n3/<split>/sc_<tag>.json {path: {text: am}}
         CTC runs also get their CTC head's log-likelihood       -> sc_<tag>:ctc.json
Both steps only do what is missing, so new runs and extra candidates can be added later.

    python lab/dump.py --split cv5-0 --tags cv-v3-f0,cv-v2-f0,cv-ctc-f0 [--steps nbest,score]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

from silently.recognizer import ascore, pipeline as P

M = P.M
CHARS = " abcdefghijklmnopqrstuvwxyz'"


def out_dir(split):
    d = f"{M}/runs/lab/n3/{split}"
    os.makedirs(d, exist_ok=True)
    return d


def load_json(f, default):
    return json.load(open(f)) if os.path.exists(f) else default


def save_json(obj, f):
    tmp = f"{f}.{os.getpid()}.tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, f)


def union_pool(split):
    """{path: [canonical texts]}: every run's hypotheses (spelled-out numbers), one text per norm, in a fixed order
    (runs sorted by name, then rank), then the extra candidates."""
    d = out_dir(split)
    # the written form chosen for each norm is frozen in canon.json once made (from 03:45 on): runs added later only
    # add new norms, so scores, LM values and cached judge prompts of existing candidates stay valid
    canon = load_json(f"{d}/canon.json", {})
    pool = {p: dict(v) for p, v in canon.items()}
    for f in sorted(glob.glob(f"{d}/nb_*.json")):
        for p, hyps in json.load(open(f)).items():
            seen = pool.setdefault(p, {})
            for h, _ in hyps:
                h = P.spell_numbers(h)
                if P.norm(h):
                    seen.setdefault(P.norm(h), h)
    if pool != canon:
        save_json(pool, f"{d}/canon.json")
    pool = {p: dict(v) for p, v in pool.items()}
    for f in sorted(glob.glob(f"{d}/extra_*.json")):
        for p, texts in json.load(open(f)).items():
            seen = pool.setdefault(p, {})
            for h in texts:
                if P.norm(h):
                    seen.setdefault(P.norm(h), h)
    return {p: list(v.values()) for p, v in pool.items()}


def ctc_head(tag, model):
    sd = torch.load(f"{M}/runs/lab/{tag}/trained.pt", map_location="cpu")
    if "ctc_head.0.weight" not in sd:
        return None
    D = model.config.d_model
    head = torch.nn.Sequential(torch.nn.LayerNorm(D), torch.nn.Linear(D, len(CHARS) + 1))
    head.load_state_dict({k[len("ctc_head."):]: v.float() for k, v in sd.items() if k.startswith("ctc_head.")})
    return head.to(model.device).eval()


@torch.no_grad()
def ctc_scores(head, enc, n_samples, cands):
    """log p_CTC(candidate's characters | audio), summed (the head reads the encoder's last layer, as in training)."""
    T = min(1500, n_samples // 320 + 1)
    lp = torch.log_softmax(head(enc[0, :T].float()), -1)  # (T, C)
    out = []
    for c in cands:
        tgt = [CHARS.index(ch) + 1 for ch in " ".join(P.norm(c).split()) if ch in CHARS]
        if not tgt:
            out.append(-1e9)
            continue
        loss = torch.nn.functional.ctc_loss(lp[:, None], torch.tensor([tgt], device=lp.device), torch.tensor([T]),
                                            torch.tensor([len(tgt)]), blank=0, reduction="sum", zero_infinity=True)
        out.append(-float(loss))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--steps", default="nbest,score")
    ap.add_argument("--beams", type=int, default=16)
    ap.add_argument("--loop-guard", type=int, default=4)
    a = ap.parse_args()
    if a.split == "test" and not os.environ.get("LAB_FINAL"):
        sys.exit("the test split is sealed (set LAB_FINAL=1 for the final scoring)")
    ascore.CROSS_KV = True
    from silently.recognizer import fastbeam
    d = out_dir(a.split)
    tags = a.tags.split(",")
    paths, texts, _ = ascore.take_audio(a.split)
    save_json(dict(zip(paths, texts)), f"{d}/refs.json")
    raw = {}
    data = np.load(os.environ.get("SILENTLY_DATA", f"{M}/runs/lab/data.npz"), allow_pickle=True)
    for p, x in zip(data["path"], data["audio"]):
        if str(p) in set(paths):
            raw[str(p)] = x
    from silently.train.train import prepare
    timing = load_json(f"{d}/timing.json", {})
    if "nbest" in a.steps:
        for tag in tags:
            f = f"{d}/nb_{tag}.json"
            if os.path.exists(f):
                continue
            run, _, speed = tag.partition("@")  # <run>@0.93: the same run on the audio at that speed (more candidates)
            model, proc, args = ascore.load_run(run)
            fastbeam.install(model, beams=a.beams)
            res, secs = {}, []
            for p in paths:
                x = prepare(raw[p], args.get("trim", "silent"))
                if speed:
                    x = np.interp(np.arange(0, len(x) - 1, float(speed)), np.arange(len(x)), x).astype(np.float32)
                max_new = min(48, int(8 + 5 * len(raw[p]) / 16000))  # serve.py's rule
                torch.cuda.synchronize()
                t0 = time.time()
                res[p] = ascore.nbest(model, proc, [x], a.beams, "", max_new=max_new,
                                      **({"no_repeat_ngram_size": a.loop_guard} if a.loop_guard else {}))[0]
                torch.cuda.synchronize()
                secs.append(time.time() - t0)
            save_json(res, f)
            timing[f"nbest:{tag}"] = float(np.median(secs))
            print(f"{tag}: n-best for {len(paths)} takes, median {np.median(secs):.2f} s", flush=True)
            del model
            torch.cuda.empty_cache()
    if "score" in a.steps:
        pool = union_pool(a.split)
        for tag in [t for t in tags if "@" not in t]:
            f = f"{d}/sc_{tag}.json"
            old = load_json(f, {})
            todo = {p: [c for c in pool.get(p, []) if c not in old.get(p, {})] for p in paths}
            if not any(todo.values()):
                continue
            model, proc, args = ascore.load_run(tag)
            head = ctc_head(tag, model)
            fc = f"{d}/sc_{tag}:ctc.json"
            oldc = load_json(fc, {})
            secs = []
            for p in paths:
                if not todo[p]:
                    continue
                x = prepare(raw[p], args.get("trim", "silent"))
                torch.cuda.synchronize()
                t0 = time.time()
                enc = model.model.encoder(ascore.feats(proc, [x]).to(model.device)).last_hidden_state
                sc = ascore.score_variants(model, proc, enc, todo[p])
                torch.cuda.synchronize()
                secs.append((time.time() - t0) / len(todo[p]))
                old.setdefault(p, {}).update(zip(todo[p], sc))
                if head is not None:
                    oldc.setdefault(p, {}).update(zip(todo[p], ctc_scores(head, enc, len(x), todo[p])))
            save_json(old, f)
            if head is not None:
                save_json(oldc, fc)
            timing[f"score_per_cand:{tag}"] = float(np.median(secs))
            print(f"{tag}: scored {sum(map(len, todo.values()))} new candidates", flush=True)
            del model
            torch.cuda.empty_cache()
    timing = {**load_json(f"{d}/timing.json", {}), **timing}
    save_json(timing, f"{d}/timing.json")


if __name__ == "__main__":
    main()
