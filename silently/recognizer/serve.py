"""serve.py: the silent-speech pipeline as a small HTTP service that keeps the models on the GPU (for the demo).

    python lab/serve.py --tags D-v3-base,D-v2-base,D-v3-ctc,D-v3-s1 [--port 8790] [--judge] [--beams 8]
    curl --data-binary @take.wav http://host:8790/   ->  {"text": ..., "sure": 0.93, "seconds": 2.1, "candidates": [...]}

Same steps as lab/transcribe.py (pool every model's n-best, score every candidate with every model over punctuation
forms, local-LLM window rule, Opus on uncertain takes with the audio check), minus the reloading. With --prompt-beams
0 only plain beams are pooled (faster; the topic-prompt lists added little on dev).
"""
import argparse
import io
import json
import os
import re
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import numpy as np
import torch

from silently.recognizer import ascore, pipeline as P
from silently.train.train import prepare

LAM, DELTA = 0.4, 3.5

# night 3's recommended setup (lab/REPORT-night3.md; CV runs N8s / N8fast: 15.6 / 15.8% WER vs 21.4% for the night-2
# fast mode; rich_fast = the night-3 prompt told to answer at once: same accuracy, Claude 2.4 vs 5.1 s per call), as
# Decoder arguments. tools/silent_service.py (SILENTLY_SET=n3) and `serve.py --preset n3` use it.
N3_TAGS = "D-v3-base,D-v2-base,D-v3-ctc,D-v3-s1,D-v2-s1,D-v3-ctc-s1,D-v3aug,D-v2-s2"
N3 = dict(beams=16, prompt_beams=0, speeds=(), loop_guard=4, fast_beams=True, fast_score=True, group_beams=True,
          tree_score=True, score_with=("D-v3-base", "D-v2-base", "D-v3-ctc"), ctc_scorer="pk11-all/model.pt", ctc_weight=0.05,
          lm="Qwen/Qwen3-1.7B-Base", lm_lam=0.4, lm_preamble="synth40", judge_style="rich_fast", edit_delta=float("inf"), ask_all=True,
          judge_effort="low", confidence="confidence_n3_fast.json")
# the confidence model fitted on CV for each judge prompt (lab/conf3.py)
N3_CONFIDENCE = {"rich_fast": "confidence_n3_fast.json", "rich": "confidence_n3.json", "short": "confidence_n3_fast.json",
                 "rich_fast_dom": "confidence_n3_fast.json", "rich_fast_run": "confidence_n3_fast.json",  # (not refitted either)
                 "rich_fast_nj": "confidence_n3_fast.json", "rich_fast_open": "confidence_n3_fast.json"}  # (rich_fast_nj: not refitted; rich_fast's)


# 2026-10-30 (lab/newdom.py, lab/NOTEBOOK.md): the same setup, models retrained with the coding and about-yourself takes
# (n4: never saw the sealed tests; n4all: trained on everything), Claude's prompt expects coding sentences, the LM's context
# is half coding. New dev takes 60.2 -> 13.8% WER. Only the prompt, the context, the models and the scorers differ from N3
N4_TAGS = "ndR-v3,ndR-v2,ndR-ctc,ndR-v3s1,ndR-v2s1,ndR-ctcs1,ndR-v3aug,ndR-v2s2"
N4ALL_TAGS = "D4-v3,D4-v2,D4-ctc,D4-v3s1,D4-v2s1,D4-ctcs1,D4-v3aug,D4-v2s2"


def with_context(system):
    """Claude's prompt with SILENTLY_CONTEXT (the setting, e.g. an event: who is speaking, where, words likely to come
    up; tools/demo_context.txt via tools/silent_demo.py) before its style line. Light on purpose: a topic prior pulls
    misheard sentences toward the topic (lab/NOTEBOOK.md 2026-10-30, n4's coding prompt). Unset: unchanged."""
    ctx = os.environ.get("SILENTLY_CONTEXT", "").strip()
    if not ctx or "Style: sentence case" not in system:
        return system
    return system.replace("Style: sentence case", f"Setting: {ctx} Use the setting to spell names and terms right and "
                          "to choose between candidates the recording supports; many sentences will have nothing to do "
                          "with it. Style: sentence case", 1)


def n4_args(tags, runs=None, models=None, judge_style="rich_fast_dom"):
    a = n3_args(runs, models, judge_style)
    return {**a, "lm_preamble": "mix40", "score_with": tuple(tags.split(",")[:3])}


def n3_args(runs=None, models=None, judge_style=None):
    """N3 with the paths filled in: runs = the folder holding the trained runs, models = lab/models."""
    runs = runs or f"{P.M}/runs/lab"
    models = models or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    style = judge_style or N3["judge_style"]
    return {**N3, "judge_style": style, "ctc_scorer": f"{runs}/{N3['ctc_scorer']}",
            "confidence": f"{models}/{N3_CONFIDENCE[style]}"}


class Decoder:
    """The recognizer, models resident. Defaults reproduce CV run C5low (night 2: 20.2% WER on 911 held-out sentences):
    each model's 16-beam n-best, plain and with the topic prompt; every candidate scored by every model over 5
    punctuation forms at speeds 1, 0.93 and 1.07; the acoustic best; Opus (low effort) settles uncertain sentences, an
    edit kept only if the audio supports it; then the confidence model decides "say again?"."""

    def __init__(self, tags, beams=16, prompt_beams=16, judge=True, use_llm=False, judge_model="claude-opus-5-5",
                 judge_effort="low", speeds=(0.93, 1.07), confidence="", send=0.7, judge_timeout=None, loop_guard=0,
                 fast_beams=False, fast_score=False, lm="", lm_lam=LAM, judge_style="served", edit_delta=DELTA,
                 scorers=(), ask_all=False, group_beams=False, ctc_scorer="", ctc_weight=0.05, score_with=(),
                 max_tokens=48, lm_preamble=None, tree_score=False, memory=False, speed=None):
        self.models = []
        self.run_args = {}  # tag -> its result.json args
        n = torch.cuda.device_count()
        for k, tag in enumerate(tags):  # spread over the visible GPUs (14 large models need 2 A6000s)
            model, proc, args = ascore.load_run(tag, f"cuda:{k % n}")
            lead = None
            if group_beams:  # a run with the same frozen decoder already loaded on this GPU: use its decoder (one
                from silently.recognizer import fastbeam  # copy of the 1.8 GB decoder per family) after checking the weights are equal
                for t0, m0, _, _ in self.models:
                    if (str(m0.device) == str(model.device) and fastbeam.same_decoder(self.run_args[t0], args)
                            and all(torch.equal(p, q) for p, q in zip(m0.model.decoder.parameters(),
                                                                       model.model.decoder.parameters()))):
                        lead = m0
                        break
                if lead is not None:
                    model.model.decoder, model.proj_out = lead.model.decoder, lead.proj_out
                    torch.cuda.empty_cache()
            if fast_beams and lead is None:  # the same beam search with the decoder step as a CUDA graph
                from silently.recognizer import fastbeam              # (lab/fastbeam.py): 3.5x faster
                fastbeam.install(model, beams=max(beams, prompt_beams))
            self.models.append((tag, model, proc, args.get("trim", "silent")))
            self.run_args[tag] = args
            print(f"loaded {tag} on cuda:{k % n}", flush=True)
        # night 3: generators that share a frozen decoder (same base model, freeze=decoder, same GPU) run their beam
        # searches as one batched search (lab/fastbeam.py nbest_group: G encoders x beams), not one after another
        self.group_beams = group_beams
        self.max_tokens = max_tokens  # the most a sentence may have (48: every recorded sentence; run-on speech needs more)
        # night 3: only these generators also score the pool (CV, 6 generators: scoring with 3 of them is within
        # 0.4 points of scoring with all 6 and halves the scoring time); empty: every generator scores
        self.score_with = set(score_with)
        self.beams, self.prompt_beams, self.judge = beams, prompt_beams, judge
        self.use_llm, self.judge_model, self.judge_effort = use_llm, judge_model, judge_effort
        self.judge_timeout = judge_timeout  # s; past it the acoustic best stands (live: the slow tail is 5-9 s)
        # beams may not repeat any loop_guard tokens in a row ("Okay. Okay. Okay. ..." until the token limit). 4 on
        # 19 live sentences (2026-10-27): 15% less beam search time, best guess changed only where it looped
        self.gen_kw = {"no_repeat_ngram_size": loop_guard} if loop_guard else {}
        self.speeds = [1.0] + [float(v) for v in speeds]
        if fast_score:  # cross-attention keys/values once per take when scoring (ascore.CROSS_KV): ~10x faster
            ascore.CROSS_KV = True
        # night 3: score the pool with ascore.score_variants_tree: one decoder pass over the candidates' token trie
        # per shared-decoder family (its members' encoder outputs as one batch), the same per-model scores up to bf16
        self.tree_score = tree_score
        # night 3: an in-process local LM (lab/lmscore.py) for the window pick (am + lm_lam * LM, within DELTA of the
        # acoustic best); the judge's prompt ("served": JUDGE, top 10 within 3.5 nats; "rich": JUDGE_RICH, top 20
        # within 8); edit_delta: how far below the acoustic best Claude's own sentence may score (inf: unchecked);
        # scorers: runs that only score the pool (no beam search: cheap members)
        self.lm, self.lm_lam, self.judge_style, self.edit_delta = None, lm_lam, judge_style, edit_delta
        self.ask_all = ask_all  # ask Claude whenever 2+ candidates are in the window (not only below 0.8)
        if lm:
            from silently.recognizer import lmscore
            pre = lm_preamble if lm_preamble is not None else os.environ.get("SILENTLY_LM_PREAMBLE", "")
            self.lm = lmscore.LM(lm, "cuda:0", preamble=lmscore.preamble(pre))
        # night 3: a non-Whisper scorer (lab/ctcfam.py, Parakeet-CTC-1.1B fine-tuned on the takes): ctc_weight x its
        # summed CTC log-likelihood is added to the acoustic score (CV: first answer 20.7 -> 19.8% with the 8B LM)
        self.ctc, self.ctc_weight = None, ctc_weight
        if ctc_scorer:
            from silently.recognizer import ctcfam
            self.ctc = ctcfam.load_family("pk11", None, ctc_scorer)
        self.scorers = []
        for tag in scorers:
            model, proc, args = ascore.load_run(tag, "cuda:0")
            self.scorers.append((tag, model, proc, args.get("trim", "silent")))
            print(f"loaded {tag} (scorer only)", flush=True)
        self.conf = None
        if confidence:
            from silently.recognizer import confidence as C
            self.C, self.conf = C, C.load_model(confidence)
            self.threshold = self.conf["send"][f"{send:.0%}"]
        # memory (experimental, off by default; tools/memory.py, lab/recall.py, lab/NOTEBOOK.md 2026-10-30): show Claude
        # the speaker's notes that match a sentence. Off, notes sent with a sentence are ignored and nothing changes
        self.memory = memory
        self.lock = Lock()
        # night 4: the same answers with less GPU time (lab/fastserve.py, lab/ideas/night4_speed.md). Off by default.
        # speed=True: everything; speed={"beam_graph": True, ...}: parts
        self.speed = {}
        if speed:
            from silently.recognizer import fastserve
            self.speed = fastserve.options(speed)
            fastserve.free_unused(self)

    def __call__(self, raw, memory=None):
        """One sentence, start to finish (the GPU part, Claude if unsure, the confidence model)."""
        st = self.hear(raw)
        return self.finish(st, self.ask(st, memory=memory))

    # In parts, for a live answer that doesn't wait for Claude (tools/silent_service.py): hear() is the GPU work and
    # first() its answer; ask() is Claude's call (network only: no GPU, no lock needed); finish() settles the
    # sentence (scores an edit Claude proposed, on the GPU) and runs the confidence model.

    @torch.no_grad()
    def hear(self, raw):
        t0 = time.time()
        M = self.models
        # no recorded sentence has more than 4.1 tokens per second of audio; on unclear audio the beams loop
        # ("Okay. Okay. Okay. ...") until the limit, which made a 1.5 s clip take 25 s
        max_new = min(self.max_tokens, int(8 + 5 * len(raw) / 16000))
        shared = None
        if self.speed:
            from silently.recognizer import fastserve
            shared = fastserve.Shared(raw, self.speed.get("shared_feats", False))

        @torch.no_grad()
        def listen(item):  # one model: encoder outputs (each speed) and its n-best (models on different GPUs run at once)
            tag, model, proc, trim = item
            torch.cuda.set_device(model.device)
            x = prepare(raw, trim)
            encs = {}
            for sp in self.speeds:
                xs = x if sp == 1 else np.interp(np.arange(0, len(x) - 1, sp), np.arange(len(x)), x).astype(np.float32)
                encs[sp] = model.model.encoder(ascore.feats(proc, [xs]).to(model.device)).last_hidden_state
            hyps = [(name, r, h) for prompt, beams, name in (("", self.beams, "plain"), (ascore.PROMPT, self.prompt_beams, "prompt"))
                    if beams for r, (h, _) in enumerate(ascore.nbest(model, proc, [x], beams, prompt, max_new=max_new,
                                                                       **self.gen_kw)[0])]
            return encs, hyps

        def score(item_encs, cands):
            (tag, model, proc, trim), encs = item_encs
            torch.cuda.set_device(model.device)
            with torch.no_grad():
                return {(tag if sp == 1 else f"{tag}@{sp:g}"): ascore.score_variants(model, proc, encs[sp], cands)
                        for sp in self.speeds}

        @torch.no_grad()
        def listen_group(idx):  # models M[i], i in idx, share one decoder on one GPU: their encoders, one beam search
            if len(idx) == 1:
                return [listen(M[idx[0]])]
            if self.speed and self.prompt_beams == 0 and self.speeds == [1.0]:
                return fastserve.listen_group(self, shared, idx, max_new)
            from silently.recognizer import fastbeam
            items = [M[i] for i in idx]
            _, m0, proc0, _ = items[0]
            torch.cuda.set_device(m0.device)
            encs = []
            for tag, model, proc, trim in items:
                x = prepare(raw, trim)
                e = {}
                for sp in self.speeds:
                    xs = x if sp == 1 else np.interp(np.arange(0, len(x) - 1, sp), np.arange(len(x)), x).astype(np.float32)
                    e[sp] = model.model.encoder(ascore.feats(proc, [xs]).to(model.device)).last_hidden_state
                encs.append(e)
            hyps = [[] for _ in items]
            for prompt, beams, name in (("", self.beams, "plain"), (ascore.PROMPT, self.prompt_beams, "prompt")):
                if beams:
                    nbs = fastbeam.nbest_group([m for _, m, _, _ in items], proc0, beams=beams, max_new=max_new,
                                               prompt=prompt, encs=[e[1.0] for e in encs], **self.gen_kw)
                    for k, nb in enumerate(nbs):
                        hyps[k] += [(name, r, h) for r, (h, _) in enumerate(nb)]
            return list(zip(encs, hyps))

        # Models on different GPUs run at once. On one GPU, threads only get in each other's way: one after another
        # was 2.83 s vs 3.55 s threaded (median, 3 models, 19 live sentences on an A100, 2026-10-27)
        groups = self.families() if self.group_beams else [[i] for i in range(len(M))]
        heard = [None] * len(M)
        if len({str(m.device) for _, m, _, _ in M}) > 1:
            with ThreadPoolExecutor(len(groups)) as ex:
                done = list(ex.map(listen_group, groups))
        else:
            done = [listen_group(g) for g in groups]
        for g, res in zip(groups, done):
            for i, r in zip(g, res):
                heard[i] = r
        t_listen = time.time()
        encs = [e for e, _ in heard]
        pool = {}  # norm -> {"text", "src"}
        for (tag, *_), (_, hyps) in zip(M, heard):
            for name, r, h in hyps:
                h = P.spell_numbers(h)
                if P.norm(h):
                    pool.setdefault(P.norm(h), {"text": h, "src": []})["src"].append(f"{tag}:{name}:{r}")
        cands = [c["text"] for c in pool.values()]
        per = {}  # (one GPU: one model after another, as in listen: threads were 1.97 vs 1.64 s, 2026-10-28)
        if self.tree_score:
            per.update(self.score_tree(encs, cands))
        elif len({str(m.device) for _, m, _, _ in M}) > 1:
            with ThreadPoolExecutor(len(M)) as ex:
                for d in ex.map(lambda ie: score(ie, cands), [ie for ie in zip(M, encs)
                                                              if not self.score_with or ie[0][0] in self.score_with]):
                    per.update(d)
        else:
            for ie in zip(M, encs):
                if not self.score_with or ie[0][0] in self.score_with:
                    per.update(score(ie, cands))
        for item in self.scorers:  # score-only members: their encoder, then the pool (no beam search)
            enc = item[1].model.encoder(ascore.feats(item[2], [prepare(raw, item[3])]).to(item[1].device)).last_hidden_state
            per.update(score((item, {1.0: enc}), cands) if self.speeds == [1.0] else
                       {item[0]: ascore.score_variants(item[1], item[2], enc, cands)})
        am = np.mean([per[k] for k in per], 0)
        if self.ctc is not None:
            from silently.recognizer import ctcfam
            ctc = ctcfam.score(self.ctc, [("x", shared.audio("silent") if shared else prepare(raw, "silent"), "")], {"x": cands})[0]["x"]
            am = am + self.ctc_weight * np.array([ctc[c] for c in cands])
        t_score = time.time()
        url = P.local_url() if self.use_llm and os.path.exists(f"{P.M}/runs/lab/llm_url.txt") else ""
        lm = np.array(P.local_lm(cands)) if url else np.zeros(len(cands))
        lam = LAM if url else 0.0
        if self.lm is not None:
            lm, lam = (fastserve.lm_window(self.lm, cands, am, DELTA) if self.speed.get("lm_window") else
                       np.array([v[0] for v in self.lm.fast(cands)])), self.lm_lam
        rows = [(c, s_, 0.0, l, 0, 1) for c, s_, l in zip(cands, am, lm)]
        i, s = P.window_pick(rows, lam, DELTA)
        inw = [j for j in np.argsort(-s) if np.isfinite(s[j])][:10]
        post = np.exp((s[inw] - s[inw].max()) / 2)
        post /= post.sum()
        return {"t0": t0, "t_listen": t_listen, "t_score": t_score, "max_new": max_new, "encs": encs, "pool": pool,
                "cands": cands, "per": per, "am": am, "lm": lm, "rows": rows, "i": i, "s": s, "inw": inw, "post": post}

    def score_tree(self, encs, cands):
        """Every score_with model's scores of cands (keys as in hear's per), one trie pass per shared-decoder family
        and GPU (ascore.score_variants_tree); families on different GPUs run at once."""
        M = self.models
        fams = self.families() if self.group_beams else [[i] for i in range(len(M))]
        fams = [[i for i in g if not self.score_with or M[i][0] in self.score_with] for g in fams]

        def run(g):
            tag0, m0, proc0, _ = M[g[0]]
            torch.cuda.set_device(m0.device)
            keys = [(tag if sp == 1 else f"{tag}@{sp:g}") for i in g for tag in [M[i][0]] for sp in self.speeds]
            if (self.speed.get("score_kv") or self.speed.get("score_prune")) and self.speeds == [1.0]:
                from silently.recognizer import fastserve
                return dict(zip(keys, fastserve.score_variants_tree(
                    m0, proc0, [encs[i][1.0] for i in g], cands, fastserve.beam_kv(self, g) if self.speed.get("score_kv") else None,
                    self.speed.get("score_prune", False))))
            return dict(zip(keys, ascore.score_variants_tree(m0, proc0, [encs[i][sp] for i in g for sp in self.speeds],
                                                             cands)))
        fams = [g for g in fams if g]
        if len({str(M[g[0]][1].device) for g in fams}) > 1:
            with ThreadPoolExecutor(len(fams)) as ex:
                done = list(ex.map(run, fams))
        else:
            done = [run(g) for g in fams]
        per = {}
        for i, (tag, *_) in enumerate(M):  # in model order, as the per-model loop fills it
            for d in done:
                per.update({k: v for k, v in d.items() if k == tag or k.startswith(tag + "@")})
        return per

    def families(self):
        """Indices of self.models grouped by shared decoder (fastbeam.same_decoder) and GPU, in first-seen order;
        the pool is still built in model order with each model's own source labels."""
        from silently.recognizer import fastbeam
        key = tuple(tag for tag, *_ in self.models)
        cache = self.__dict__.setdefault("_families", {})
        if key in cache:
            return cache[key]
        groups = []
        for i, (tag, model, _, _) in enumerate(self.models):
            for g in groups:
                t0, m0 = self.models[g[0]][:2]
                if (str(m0.device) == str(model.device) and fastbeam.same_decoder(self.run_args[t0], self.run_args[tag])
                        and all(torch.equal(p, q) for p, q in zip(m0.model.decoder.parameters(),
                                                                   model.model.decoder.parameters()))):
                    g.append(i)  # (checked once: the weights really are the same)
                    break
            else:
                groups.append([i])
        cache[key] = groups
        return groups

    # Streaming partials (off unless a client asks; tools/silent_asr.py SILENTLY_PARTIALS, lab/ideas/stream_speed.md): the
    # words so far, as far as two resident models from different families agree from the start of the sentence, each a
    # greedy-like search with its own small cache (lab/fastbeam.py partial). One model alone invents endings on a clip cut
    # mid-sentence; CV: just before the end the agreed words cover 33% of the sentence, 84% of them right (one model: all
    # of it, 64% right)

    @torch.no_grad()
    def partial(self, raw, tags=("D-v3-base", "D-v2-base"), beams=1):
        from silently.recognizer import fastbeam
        t0 = time.time()
        said = []
        for _, model, proc, trim in ([m for m in self.models if m[0] in tags] or self.models[:2]):
            torch.cuda.set_device(model.device)
            said.append(fastbeam.partial(model, proc, prepare(raw, trim), beams, max_new=min(48, int(8 + 5 * len(raw) / 16000)),
                                         **self.gen_kw).split())
        n = 0
        while all(n < len(w) for w in said) and len({P.norm(w[n]) for w in said}) == 1:
            n += 1
        return {"partial": True, "text": P.spell_numbers(" ".join(said[0][:n])), "seconds": round(time.time() - t0, 3)}

    def unsure(self, st):
        """Will Claude be asked about this sentence?"""
        return self.judge and len(st["inw"]) >= 2 and (self.ask_all or st["post"][0] < 0.8)

    def first(self, st):
        """The answer before Claude: the acoustic pick (no confidence yet: that needs Claude's reply)."""
        rows, inw, post = st["rows"], st["inw"], st["post"]
        return {"text": rows[st["i"]][0], "acoustic": rows[st["i"]][0], "sure": round(float(post[0]), 2),
                "candidates": [[rows[j][0], round(float(p), 3)] for j, p in zip(inw, post)],
                "steps": {"listen": round(st["t_listen"] - st["t0"], 2), "score": round(st["t_score"] - st["t_listen"], 2),
                          "candidates": len(st["cands"]), "max_new": st["max_new"]},
                "seconds": round(time.time() - st["t0"], 2)}

    def ask(self, st, usage=None, memory=None):
        """Claude's reply for an unsure sentence ("" if it failed), or None when it isn't asked. memory: the speaker's
        notes (tools/memory.py); with Decoder(memory=True) the ones that match the candidates (lab/recall.py) go before
        them in the message (experimental; otherwise ignored)."""
        if not self.unsure(st):
            return None
        rows, inw, post = st["rows"], st["inw"], st["post"]
        system = P.JUDGE
        if self.judge_style in ("rich", "rich_fast", "rich_fast_nj", "rich_fast_dom", "rich_fast_open", "rich_fast_run", "short"):  # night 3: top 20 within 8 nats; "rich":
            # lab/judge_prompts.py RICH (combining allowed; Opus thinks longer: 5.1 s median per call), "short": the
            # served JUDGE prompt on the same 20 (fold 0 of CV: 15.7% vs 14.5% WER, 2.8 s median per call),
            # "rich_fast_nj": rich_fast without the traveler/Japan prior, "rich_fast_open": without any topic
            from silently.recognizer import judge_prompts
            am = st["am"]
            inw = [j for j in np.argsort(-am) if am[j] >= am.max() - 8.0][:20]
            post = np.exp((am[inw] - am[inw].max()) / 2)
            post /= post.sum()
            system = {"rich": judge_prompts.RICH, "rich_fast": judge_prompts.RICH_FAST,
                      "rich_fast_nj": judge_prompts.RICH_FAST_NJ, "rich_fast_dom": judge_prompts.RICH_FAST_DOM,
                      "rich_fast_open": judge_prompts.RICH_FAST_OPEN, "rich_fast_run": judge_prompts.RICH_FAST_RUN}.get(self.judge_style, P.JUDGE)
            system = with_context(system)
        user = "Candidates:\n" + "\n".join(f"{n + 1}. {100 * pr:4.0f}%  {rows[j][0]}" for n, (j, pr) in enumerate(zip(inw, post)))
        if memory and self.memory:  # (experimental, off by default)
            from silently.recognizer import recall
            chosen = recall.pick(memory, [(rows[j][0], pr) for j, pr in zip(inw, post)])
            st["memory_ids"] = [n["id"] for n in chosen]
            user = recall.block(chosen) + user
        try:
            return P.opus(system, user, model=self.judge_model, tag="serve", effort=self.judge_effort or None,
                          timeout=self.judge_timeout, usage=usage)
        except Exception as e:  # no network / no key: the acoustic best stands
            print(f"  (judge unavailable: {e})", flush=True)
            return ""

    @torch.no_grad()
    def finish(self, st, reply):
        """Settle the sentence with Claude's reply (None: not asked): the final answer, with its confidence."""
        M = self.models
        encs, pool, cands, per, am, lm = (st[k] for k in ("encs", "pool", "cands", "per", "am", "lm"))
        rows, i, s, inw, post = st["rows"], st["i"], st["s"], st["inw"], st["post"]
        t0, t_listen, t_score, max_new = st["t0"], st["t_listen"], st["t_score"], st["max_new"]
        best = rows[i][0]
        jinfo = {"asked": False, "said": ""}
        if reply is not None:
            m = re.search(r'"sentence"\s*:\s*"((?:[^"\\]|\\.)*)"', reply)
            said = P.spell_numbers(m.group(1)) if m else ""
            jinfo = {"asked": True, "said": said}
            if said and P.norm(said) in pool:
                txt = pool[P.norm(said)]["text"]
                jinfo.update(accepted=True, edit=False, changed=P.norm(txt) != P.norm(best))
                best = txt
            elif said:
                sc = np.inf if not np.isfinite(self.edit_delta) else \
                    np.mean([sv for (tag, model, proc, _), e in zip(M, encs) for sp in self.speeds
                             if not self.score_with or tag in self.score_with
                             for sv in [ascore.score_variants(model, proc, e[sp], [said])[0]]])
                if sc >= am.max() - self.edit_delta:
                    jinfo.update(accepted=True, edit=True, changed=True)
                    best = said
                else:
                    jinfo.update(accepted=False, edit=True, changed=False)
        out = {"text": best, "sure": round(float(post[0]), 2), "judged": bool(jinfo.get("changed")),
               "acoustic": rows[i][0], "judge": jinfo,  # the pick before Claude, and what Claude said
               "candidates": [[rows[j][0], round(float(p), 3)] for j, p in zip(inw, post)]}
        if "memory_ids" in st:  # memory on: the notes Claude saw (tools/memory.py counts their use)
            out["memory"] = st["memory_ids"]
        if self.conf:  # the same per-take details the pipeline writes, then the exported confidence model
            order = [j for j in np.argsort(-np.where(np.isfinite(s), s, -1e9))][:15]
            if self.speed.get("lm_window"):
                from silently.recognizer import fastserve
                fastserve.lm_fill(self, st, order, best)
            det = {"cands": [{"text": rows[j][0], "am": float(am[j]), "lm": float(lm[j]), "inwin": bool(np.isfinite(s[j])),
                              "per": {k: float(v[j]) for k, v in per.items()}, "src": pool[P.norm(rows[j][0])]["src"]}
                             for j in order], "pool": len(rows), "judge": jinfo}
            r = (self.C.risk3 if self.conf.get("version") == 3 else self.C.risk)(self.conf, det, best)
            out.update(risk=round(r, 3), say_again=r > self.threshold)
        out["seconds"] = round(time.time() - t0, 2)
        out["steps"] = {"listen": round(t_listen - t0, 2), "score": round(t_score - t_listen, 2),
                        "judge": round(time.time() - t_score, 2), "candidates": len(cands), "max_new": max_new}
        return out


class Speculations:
    """Sentences decoded ahead of time (tools/silent_asr.py SILENTLY_SPECULATE, lab/ideas/stream_speed.md): hear() has run
    on a clip whose sentence may not be over; if the client commits it, Claude settles it as usual. Only the newest few
    are kept: a speculation the speaker talked over is simply never committed."""

    KEEP = 2

    def __init__(self):
        self.lock = Lock()
        self.n = 0
        self.held = {}

    def add(self, st):
        with self.lock:
            self.n += 1
            self.held[self.n] = st
            for k in sorted(self.held)[:-self.KEEP]:
                del self.held[k]
            return self.n

    def take(self, sid):
        with self.lock:
            return self.held.pop(sid, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="D-v3-base,D-v2-base,D-v3-ctc", help="trained runs in runs/lab/")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--beams", type=int, default=16)
    ap.add_argument("--prompt-beams", type=int, default=16)
    ap.add_argument("--speeds", default="0.93,1.07", help="extra speeds every candidate is scored at ('' for none)")
    ap.add_argument("--no-judge", action="store_true", help="never ask Claude (the acoustic best)")
    ap.add_argument("--judge-model", default="claude-opus-5-5")
    ap.add_argument("--judge-effort", default="low")
    ap.add_argument("--llm", action="store_true", help="also use the local LLM server (lab/llm_server.sh), if up")
    ap.add_argument("--confidence", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models",
                                                         "confidence_carry.json"))
    ap.add_argument("--send", type=float, default=0.7, help="send this share of sentences; the rest: say again (0.6-0.9)")
    ap.add_argument("--group-beams", action="store_true", help="one batched beam search per shared-decoder family")
    ap.add_argument("--test", nargs="*", help="decode these wav files and exit (timing check)")
    ap.add_argument("--preset", default="", help="n3: night 3's setup; n4: with the new-domain models (overrides the options above)")
    ap.add_argument("--memory", action="store_true", help="experimental: show Claude the notes a request carries")
    ap.add_argument("--speed", default="", help="n3/n4 presets: all or exact (lab/fastserve.py, lab/ideas/night4_speed.md)")
    a = ap.parse_args()
    if a.preset == "n4":
        dec = Decoder(N4_TAGS.split(","), judge=not a.no_judge, send=a.send, speed=a.speed or None, **n4_args(N4_TAGS))
    elif a.preset == "n3":
        dec = Decoder((a.tags if a.tags != ap.get_default("tags") else N3_TAGS).split(","), judge=not a.no_judge,
                      send=a.send, memory=a.memory, speed=a.speed or None, **n3_args())
    else:
        dec = Decoder(a.tags.split(","), a.beams, a.prompt_beams, not a.no_judge, a.llm, a.judge_model, a.judge_effort,
                      [v for v in a.speeds.split(",") if v], a.confidence, a.send, group_beams=a.group_beams,
                      memory=a.memory)

    def read(data):
        with wave.open(io.BytesIO(data)) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1, "16 kHz mono wav expected"
            return np.frombuffer(w.readframes(w.getnframes()), np.int16)

    if a.test is not None:
        for f in a.test:
            print(json.dumps({"file": f, **dec(read(open(f, "rb").read()))}), flush=True)
        peak = [torch.cuda.max_memory_allocated(i) / 2 ** 30 for i in range(torch.cuda.device_count())]
        print(json.dumps({"peak_gpu_gb": [round(x, 1) for x in peak]}), flush=True)
        return

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            memory = None
            if "json" in (self.headers.get("Content-Type") or ""):  # {"wav": base64, "memory": [...]} (tools/silent_asr.py)
                import base64
                item = json.loads(data)
                data, memory = base64.b64decode(item["wav"]), item.get("memory")
            with dec.lock:
                out = dec(read(data), memory=memory)
            body = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    print(f"listening on {a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
