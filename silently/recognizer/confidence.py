"""confidence.py: how sure is the pipeline about each sentence, and what does "say again?" buy.

    python lab/confidence.py --runs cv5-0:NAME,cv5-1:NAME,... [--key judge] [--test test:NAME]

Each run is <split>:<pipeline name> (runs/lab/pipe/<split>/result_<name>.json + details_<name>.json). The meaning of
every output is judged once by Opus (lab/meaning.py); "bad" = wrong detail (PARTLY) or wrong meaning (NO).
Features come only from the pipeline's own outputs. The model (logistic regression) is always fitted on the other
CV folds and scored on the held-out one; for the test runs it is fitted on all CV folds. The output: AUC, a
risk-coverage curve, and the working points at 90/80/70% of sentences sent (the rest get "say again?").
"""
import argparse
import json
import os
import re
import sys

import numpy as np

from silently.recognizer.pipeline import M, norm

NAMES = ["post2", "post1", "margin_win", "margin_am", "nwin", "agree", "spread", "am_pw", "lm_pw", "nwords", "unseen",
         "asked", "changed", "edit", "rejected", "lists_frac", "top_frac", "pool"]
DETAIL_NAMES = ["contested", "contested_frac", "contested_detail", "has_number"]
NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                   "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
                   "first second third fourth fifth sixth seventh eighth ninth tenth half quarter oh monday tuesday "
                   "wednesday thursday friday saturday sunday".split())


def vocab_for(split):
    """Words of the sentences the models of this split trained on (train role; for test: train + dev)."""
    d = np.load(f"{M}/runs/lab/data.npz", allow_pickle=True)
    if split == "test":
        texts = [str(t) for t, s in zip(d["text"], d["split"]) if s in ("train", "dev")]
    else:
        roles = json.load(open(f"{M}/runs/lab/splits/{split}.json"))
        texts = [str(t) for t, p in zip(d["text"], d["path"]) if roles.get(str(p)) == "train"]
    return {w for t in texts for w in norm(t).split()}


def features(det, final, vocab):
    cands = det["cands"]
    win = [c for c in cands if c["inwin"]] or cands[:1]
    s = np.array([c["am"] + 0.4 * c["lm"] for c in win])  # the window score (λ = 0.4)
    order = np.argsort(-s)
    p2 = np.exp((s - s.max()) / 2)
    p2 /= p2.sum()
    p1 = np.exp(s - s.max())
    p1 /= p1.sum()
    pick = win[order[0]]
    ams = sorted((c["am"] for c in cands), reverse=True)
    base_keys = [k for k in pick["per"] if "@" not in k]
    best_per = {k: max((c["per"].get(k) or -1e9) for c in cands) for k in base_keys}
    own_best = {k: max(cands, key=lambda c: c["per"].get(k) or -1e9)["text"] for k in base_keys}
    agree = np.mean([norm(own_best[k]) == norm(pick["text"]) for k in base_keys])
    spread = float(np.std([(pick["per"].get(k) or -1e9) - best_per[k] for k in base_keys]))
    words = norm(final).split()
    lm_pick = pick["lm"]
    if SMALL_LM is not None:  # fluency of the final sentence under a small local LM (carry setups have no 32B LLM)
        lm_pick = SMALL_LM.get(final, 0.0)
    fin = next((c for c in cands if norm(c["text"]) == norm(final)), None)
    src = fin["src"] if fin else []
    n_lists = len({tuple(x.split(":")[:2]) for c in cands for x in c["src"] if x.count(":") == 2}) or 1
    lists = {tuple(x.split(":")[:2]) for x in src if x.count(":") == 2}
    tops = {tuple(x.split(":")[:2]) for x in src if x.count(":") == 2 and x.endswith(":0")}
    j = det.get("judge") or {}
    return [p2.max(), p1.max(), float(s[order[0]] - s[order[1]]) if len(s) > 1 else 10.0,
            ams[0] - ams[1] if len(ams) > 1 else 10.0, np.log(len(win)), agree, min(spread, 20.0),
            pick["am"] / max(1, len(norm(pick["text"]).split())),
            lm_pick / max(1, len((norm(final) if SMALL_LM is not None else norm(pick["text"])).split())),
            len(words), sum(w not in vocab for w in words), float(bool(j.get("asked"))), float(bool(j.get("changed"))),
            float(bool(j.get("edit")) and bool(j.get("accepted"))), float(j.get("accepted") is False),
            len(lists) / n_lists, len(tops) / n_lists, np.log(det["pool"] / n_lists)] + \
        (detail_feats(final, [c["text"] for c in (win[j] for j in order[:4])], p2[order[:4]]) if DETAIL else [])


def detail_feats(final, close, post):
    """Words of the answer that close rivals (window share >= 5%) don't contain, and whether one is a number/name."""
    import re as _re
    fw = norm(final).split()
    rivals = [set(norm(t).split()) for t, q in zip(close, post) if q >= 0.05 and norm(t) != norm(final)]
    contested = [w for w in fw if any(w not in r for r in rivals)]
    caps = {w.lower() for w in _re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]+", final)}
    detail = any(w in NUMBER_WORDS or w in caps for w in contested)
    return [len(contested), len(contested) / max(1, len(fw)), float(detail), float(any(w in NUMBER_WORDS for w in fw))]


DETAIL = False
SMALL_LM = None


def load(run, key):
    split, name = run.split(":")
    r = json.load(open(f"{M}/runs/lab/pipe/{split}/result_{name}.json"))
    det = json.load(open(f"{M}/runs/lab/pipe/{split}/details_{name}.json"))
    vocab = vocab_for(split)
    paths = sorted(r["refs"])
    X = np.array([features(det[p], r["results"][key][p], vocab) for p in paths], float)
    cats = categories([(r["refs"][p], r["results"][key][p]) for p in paths])
    return paths, X, cats, [r["refs"][p] for p in paths], [r["results"][key][p] for p in paths]


def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(X, y)


def auc(score_bad, bad):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(bad, score_bad) if 0 < sum(bad) < len(bad) else float("nan")


def curve(risk_score, cats, points=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Send the most confident fraction c; among the sent: % wrong detail, % wrong meaning."""
    order = np.argsort(risk_score)
    out = []
    for c in points:
        n = int(round(c * len(order)))
        sent = [cats[i] for i in order[:n]]
        out.append((c, n, sum(x == "PARTLY" for x in sent) / max(1, n), sum(x == "NO" for x in sent) / max(1, n)))
    return out


def export(path, full, oof, folds):
    """The fitted model as plain JSON (no sklearn needed to use it): standardization, weights, the risk thresholds
    for sending 90/80/70% (from the CV scores), and the vocabulary the 'unseen words' feature counts against."""
    d = np.load(f"{M}/runs/lab/data.npz", allow_pickle=True)
    scaler, lr = full[0], full[-1]
    json.dump({"names": NAMES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
               "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
               "send": {f"{c:.0%}": float(np.quantile(oof, c)) for c in (0.9, 0.8, 0.7, 0.6)},
               "vocab": sorted({w for t in d["text"] for w in norm(str(t)).split()}),
               "fitted_on": folds}, open(path, "w"), indent=0)


def load_model(path):
    m = json.load(open(path))
    m["vocab_set"] = set(m.get("vocab", []))  # (night-3 models have no vocabulary feature)
    return m


def risk(m, det, final):
    """Probability that `final` is wrong in a detail or in meaning (the exported model)."""
    x = (np.array(features(det, final, m["vocab_set"]), float) - m["mean"]) / m["scale"]
    return float(1 / (1 + np.exp(-(x @ np.array(m["coef"]) + m["intercept"]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma list of <cv split>:<name>, one per fold")
    ap.add_argument("--key", default="judge")
    ap.add_argument("--test", default="", help="<split>:<name> to score with the model fitted on all folds")
    ap.add_argument("--out", default="")
    ap.add_argument("--export", default="", help="write the model fitted on all folds as JSON (for serve.py)")
    ap.add_argument("--lm-file", default="", help="small-LM log-probs of the outputs (lab/small_lm.py) for the fluency feature")
    ap.add_argument("--detail", action="store_true", help="add the contested-word features (night 2, CV only)")
    a = ap.parse_args()
    global DETAIL, SMALL_LM
    DETAIL = a.detail
    SMALL_LM = json.load(open(a.lm_file)) if a.lm_file else None
    folds = [load(r, a.key) for r in a.runs.split(",")]
    X = np.vstack([f[1] for f in folds])
    cats = sum((f[2] for f in folds), [])
    bad = np.array([c in ("PARTLY", "NO") for c in cats], int)
    fold_id = np.concatenate([[k] * len(f[0]) for k, f in enumerate(folds)])
    oof = np.zeros(len(bad))
    for k in range(len(folds)):
        m = fit(X[fold_id != k], bad[fold_id != k])
        oof[fold_id == k] = m.predict_proba(X[fold_id == k])[:, 1]
    base = -X[:, 0]  # the gate's own posterior, no fitting
    print(f"{len(bad)} held-out sentences: {bad.mean():.1%} bad (wrong detail {np.mean([c == 'PARTLY' for c in cats]):.1%}, "
          f"wrong meaning {np.mean([c == 'NO' for c in cats]):.1%})")
    print(f"AUC for 'bad': fitted confidence {auc(oof, bad):.3f}; window posterior alone {auc(base, bad):.3f}")
    full = fit(X, bad)
    if a.export:
        export(a.export, full, oof, a.runs)
    coef = full[-1].coef_[0]
    print("weights (standardized):", ", ".join(f"{n} {c:+.2f}" for n, c in sorted(zip(NAMES + (DETAIL_NAMES if DETAIL else []), coef), key=lambda t: -abs(t[1]))[:10]))
    res = {"n": int(len(bad)), "auc": auc(oof, bad), "auc_post": auc(base, bad), "curve": [], "curve_post": []}
    print(f"{'sent':>5s} {'n':>5s} {'wrong detail':>13s} {'wrong meaning':>14s} {'either':>7s}   | posterior only: either")
    for (c, n, pd, pn), (_, _, qd, qn) in zip(curve(oof, cats), curve(base, cats)):
        print(f"{c:5.0%} {n:5d} {pd:13.1%} {pn:14.1%} {pd + pn:7.1%}   | {qd + qn:6.1%}")
        res["curve"].append([c, n, pd, pn])
        res["curve_post"].append([c, n, qd, qn])
    # thresholds on the CV scores for the working points, to apply unchanged to the test run
    res["thresholds"] = {f"{c:.0%}": float(np.quantile(oof, c)) for c in (0.9, 0.8, 0.7)}
    if a.test:
        paths, Xt, ct, refs, hyps = load(a.test, a.key)
        st = full.predict_proba(Xt)[:, 1]
        bt = np.array([c in ("PARTLY", "NO") for c in ct], int)
        print(f"\nTEST ({len(bt)}): bad {bt.mean():.1%}, AUC {auc(st, bt):.3f}")
        res["test"] = {"auc": auc(st, bt), "points": {}}
        for name, thr in res["thresholds"].items():
            sent = st <= thr
            d = np.mean([c == "PARTLY" for c, s_ in zip(ct, sent) if s_]) if sent.any() else 0
            n_ = np.mean([c == "NO" for c, s_ in zip(ct, sent) if s_]) if sent.any() else 0
            print(f"  CV threshold for {name} sent: test sends {sent.mean():.0%}; wrong detail {d:.1%}, wrong meaning {n_:.1%}")
            res["test"]["points"][name] = [float(sent.mean()), float(d), float(n_)]
        # also rank-based on test itself (send the most confident c of the test sentences)
        res["test"]["rank_curve"] = []
        for c, n, pd, pn in curve(st, ct, points=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
            print(f"  most confident {c:.0%} of test: wrong detail {pd:.1%}, wrong meaning {pn:.1%}, either {pd + pn:.1%}")
            res["test"]["rank_curve"].append([c, n, pd, pn])
        res["test"]["scores"] = dict(zip(paths, map(float, st)))
        res["test"]["cats"] = dict(zip(paths, ct))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()


# --- night 3: features for the served night-3 recognizer (LM window + rich judge), with nothing that depends on the
# recorded sentences' vocabulary: the "unseen words" feature made free speech look risky live (20 of 31 sentences were
# "unsure" on 2026-10-28), because every free sentence has words the read sentences never had.
NAMES3 = ["post", "margin", "nwin", "am_pw", "lm_pw", "agree", "hits", "asked", "changed", "edit", "in_pool", "rank",
          "am_gap", "nwords", "pool"]


def features3(det, final, lam=0.4):
    cands = det["cands"]
    win = [c for c in cands if c["inwin"]] or cands[:1]
    s = np.array([c["am"] + lam * c["lm"] for c in win])
    p = np.exp((s - s.max()) / 2)
    p /= p.sum()
    srt = np.sort(s)[::-1]
    am_max = max(c["am"] for c in cands)
    fin = next((c for c in cands if norm(c["text"]) == norm(final)), None)
    ref = fin or win[int(np.argmax(s))]
    keys = list(ref["per"])
    own_best = {k: norm(max(cands, key=lambda c: c["per"].get(k, -1e9))["text"]) for k in keys}
    lists = {x.split(":")[0] for c in cands for x in c["src"]} or {""}
    hits = {x.split(":")[0] for x in (fin["src"] if fin else [])}
    order = [norm(c["text"]) for c in sorted(win, key=lambda c: -(c["am"] + lam * c["lm"]))]
    j = det.get("judge") or {}
    nw = max(1, len(norm(final).split()))
    return [p.max(), float(srt[0] - srt[1]) if len(srt) > 1 else 10.0, np.log(len(win)),
            ref["am"] / max(1, len(norm(ref["text"]).split())), ref["lm"] / max(1, len(norm(ref["text"]).split())),
            np.mean([own_best[k] == norm(final) for k in keys]) if keys else 0.0, len(hits) / len(lists),
            float(bool(j.get("asked"))), float(bool(j.get("changed"))), float(bool(j.get("edit"))), float(fin is not None),
            np.log1p(order.index(norm(final)) if norm(final) in order else 20), (fin["am"] - am_max) if fin else -10.0,
            nw, np.log(det["pool"])]


def features3s(det, final, lam=0.4):
    """features3 + Claude's own certainty (judge_prompts.RICH_SURE): medium, low (high or not asked: both 0)."""
    s = (det.get("judge") or {}).get("sure", "")
    return features3(det, final, lam) + [float(s == "medium"), float(s == "low")]


def risk3(m, det, final):
    f = features3s if len(m["names"]) > len(NAMES3) else features3
    x = (np.array(f(det, final, m.get("lam", 0.4)), float) - m["mean"]) / m["scale"]
    return float(1 / (1 + np.exp(-(x @ np.array(m["coef"]) + m["intercept"]))))
