"""lmscore.py (night 3): a local LM's log-probability of every candidate in lab/dump.py's pools (a servable fluency
feature: an 8B model fits on the demo's A100 next to the recognizer).

    python lab/lmscore.py --model Qwen/Qwen3-8B-Base --name q8 --splits cv5-0,cv5-1,...
-> runs/lab/n3/<split>/lm_<name>.json {path: {text: [log p(text + newline | preamble), tokens]}}
Only texts not yet scored are scored (extra candidates can be added later).
"""
import argparse
import json
import os
import sys

import torch

from silently.paths import MODELS_DIR
from silently.recognizer import dump, pipeline as P


class LM:
    def __init__(self, model, device="cuda", preamble=P.LM_PREAMBLE):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).to(device).eval()
        self.pre = self.tok(preamble, add_special_tokens=False).input_ids
        self.device = device

    @torch.no_grad()
    def __call__(self, texts, batch=int(os.environ.get("LM_BATCH", 32))):
        out = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            seqs = [self.tok(t.strip() + "\n", add_special_tokens=False).input_ids for t in chunk]
            L = len(self.pre) + max(map(len, seqs))
            ids = torch.full((len(chunk), L), self.tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros_like(ids)
            for j, s in enumerate(seqs):
                ids[j, :len(self.pre) + len(s)] = torch.tensor(self.pre + s)
                att[j, :len(self.pre) + len(s)] = 1
            ids, att = ids.to(self.device), att.to(self.device)
            lp = torch.log_softmax(self.m(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
            tl = lp.gather(-1, ids[:, 1:, None])[..., 0]
            for j, s in enumerate(seqs):
                out.append([float(tl[j, len(self.pre) - 1:len(self.pre) - 1 + len(s)].sum()), len(s)])
        return out

    @torch.no_grad()
    def fast(self, texts, chunk=24):
        """The same scores as __call__ (up to bf16 noise), with the preamble's keys/values computed once and shared
        by all candidates: short forward passes, chunk candidates at a time (for serving). Each candidate needs its
        own copy of the preamble's cache (~60 kB per token per candidate for Qwen3-1.7B), so the chunk bounds memory:
        all ~80 candidates at once with the 40-sentence preamble peaked ~5 GB higher."""
        out = []
        for i in range(0, len(texts), chunk):
            out += self._fast(texts[i:i + chunk])
        return out

    def _fast(self, texts):
        from transformers import DynamicCache
        if getattr(self, "_pre", None) is None:
            o = self.m(input_ids=torch.tensor([self.pre], device=self.device), use_cache=True)
            self._pre = ([(l.keys, l.values) for l in o.past_key_values.layers], o.logits[0, -1].float())
        kv, last = self._pre
        seqs = [self.tok(t.strip() + "\n", add_special_tokens=False).input_ids for t in texts]
        n, L, P0 = len(seqs), max(map(len, seqs)), len(self.pre)
        ids = torch.full((n, L), self.tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros((n, P0 + L), dtype=torch.long)
        att[:, :P0] = 1
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, P0:P0 + len(s)] = 1
        ids, att = ids.to(self.device), att.to(self.device)
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous(), i)
        pos = torch.arange(P0, P0 + L, device=self.device).expand(n, -1)
        logits = self.m(input_ids=ids, attention_mask=att, past_key_values=cache, position_ids=pos).logits.float()
        lp = torch.log_softmax(torch.cat([last.expand(n, 1, -1), logits[:, :-1]], 1), -1)
        tl = lp.gather(-1, ids[:, :, None])[..., 0]
        return [[float(tl[j, :len(s)].sum()), len(s)] for j, s in enumerate(seqs)]


def preamble(name):
    """The LM's context. Default: night 2's 5-line traveler preamble. synthN: N sentences written by Claude Haiku
    (none equal to any recorded sentence), so the context reads like everyday speech without any of the data."""
    if not name:
        return P.LM_PREAMBLE
    import random
    if name.startswith("mix"):  # mixN (2026-10-30): half everyday, half coding-assistant sentences, both LLM-written
        n, r = int(name[3:]), random.Random(0)
        a = json.load(open(os.path.join(MODELS_DIR, "synth_sentences.json")))
        b = json.load(open(os.path.join(MODELS_DIR, "synth_code.json")))
        r.shuffle(a)
        r.shuffle(b)
        c = a[:n // 2] + b[:n - n // 2]
        r.shuffle(c)
        return "Things people say out loud, one per line:\n" + "".join(x + "\n" for x in c)
    s = json.load(open(os.path.join(MODELS_DIR, "synth_sentences.json")))
    random.Random(0).shuffle(s)
    return "Things people say out loud, one per line:\n" + "".join(x + "\n" for x in s[:int(name[5:])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--preamble", default="", help="synthN: N LLM-written everyday sentences (lab/models/synth_sentences.json)")
    a = ap.parse_args()
    lm = LM(a.model, preamble=preamble(a.preamble))
    for split in a.splits.split(","):
        f = f"{dump.out_dir(split)}/lm_{a.name}.json"
        old = dump.load_json(f, {})
        pool = dump.union_pool(split)
        todo = [(p, c) for p, cs in pool.items() for c in cs if c not in old.get(p, {})]
        texts = sorted({c for _, c in todo}, key=len)
        sc = dict(zip(texts, lm(texts)))
        for p, c in todo:
            old.setdefault(p, {})[c] = sc[c]
        dump.save_json(old, f)
        print(f"{split}: {len(texts)} texts scored with {a.name}", flush=True)


if __name__ == "__main__":
    main()
