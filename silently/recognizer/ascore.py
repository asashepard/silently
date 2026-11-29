"""ascore.py: the acoustic side of the pipeline, for any set of trained runs (runs/lab/<tag>/trained.pt).

    nbest: each run's n-best for a split, with and without the topic prompt  -> runs/lab/pool/<split>/nbest_<tag>.json
    score: log p(sentence | audio) under each run for every candidate in a candidates file (teacher-forced, summed
           over the sentence's tokens + end of text), plus the same with the encoder fed silence (Whisper's own
           "internal language model", to subtract)                         -> the output json

    python lab/ascore.py nbest --tags w1-base,w1-ema --split dev
    python lab/ascore.py score --tags w1-base,w1-ema --split dev --cands runs/lab/pool/dev/cands.json --out ...json
Candidates file: {"<take path>": ["sentence", ...], ...}. Output: {"<path>": {"<sentence>": {"<tag>": am, "<tag>:ilm": ilm,
"<tag>:p": am with the topic prompt}}}.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from silently.paths import DATA_DIR as M
from silently.train.train import RATE, make_feats, prepare
PROMPT = "A traveler talking with people in Japan."


def load_run(tag, device="cuda"):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    res = json.load(open(f"{M}/runs/lab/{tag}/result.json"))
    a = res["args"]
    proc = WhisperProcessor.from_pretrained(a["model"])
    model = WhisperForConditionalGeneration.from_pretrained(a["model"], torch_dtype=torch.bfloat16)  # weights end bf16 anyway
    if a.get("freeze") == "lora-dec":
        from peft import LoraConfig, inject_adapter_in_model
        cfg = LoraConfig(r=a["lora_r"], lora_alpha=2 * a["lora_r"], lora_dropout=0.0,
                         target_modules=r".*decoder\.layers\.\d+\.(self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|out_proj)")
        model = inject_adapter_in_model(cfg, model)
    sd = torch.load(f"{M}/runs/lab/{tag}/trained.pt", map_location="cpu")
    bad = model.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items() if not k.startswith(("ctc_head.", "imu_proj."))},
                                strict=False).unexpected_keys
    assert not bad, bad[:5]
    model = model.to(device).eval().to(torch.bfloat16)
    cm = f"{M}/runs/lab/{tag}/cmvn.pt"
    CMVN["stats"] = [t.cuda() for t in torch.load(cm)] if os.path.exists(cm) else None
    model.generation_config.language, model.generation_config.task = "en", "transcribe"
    model.generation_config.forced_decoder_ids = None
    return model, proc, a


def take_audio(split, trim="silent"):
    d = np.load(os.environ.get("SILENTLY_DATA", f"{M}/runs/lab/data.npz"), allow_pickle=True)
    if split in ("train", "dev", "test", "other"):
        ids = [i for i, s in enumerate(d["split"]) if s == split]
    else:  # a split file: its "dev" takes are the ones to decode (lab/splits.py)
        roles = json.load(open(f"{M}/runs/lab/splits/{split}.json"))
        ids = [i for i, p in enumerate(d["path"]) if roles.get(str(p)) == "dev"]
    return [str(d["path"][i]) for i in ids], [str(d["text"][i]) for i in ids], [prepare(d["audio"][i], trim) for i in ids]


CMVN = {}


def feats(proc, xs):
    return make_feats(proc, xs, CMVN.get("stats")).to(torch.bfloat16)


class VocabBias:
    """A logits processor for shallow-fusion contextual biasing: tokens that start a vocabulary word get +first, tokens
    that continue a vocabulary word already begun get +cont (log-prob units). Only used to *propose* candidates; every
    candidate is scored without it afterwards."""

    def __init__(self, tok, words, first=1.0, cont=3.0):
        self.next = {}
        self.maxlen = 1
        for w in words:
            for form in (" " + w, " " + w[:1].upper() + w[1:]):
                ids = tok(form, add_special_tokens=False).input_ids
                self.maxlen = max(self.maxlen, len(ids))
                for k in range(len(ids)):
                    self.next.setdefault(tuple(ids[:k]), set()).add(ids[k])
        self.first_ids = torch.tensor(sorted(self.next.get((), set())))
        self.first, self.cont = first, cont

    def __call__(self, input_ids, scores):
        scores[:, self.first_ids.to(scores.device)] += self.first
        seqs = input_ids.tolist()
        for b, seq in enumerate(seqs):
            boost = set()
            for k in range(1, self.maxlen):
                boost |= self.next.get(tuple(seq[-k:]), set())
            if boost:
                scores[b, list(boost)] += self.cont
        return scores


@torch.no_grad()
def nbest(model, proc, audios, beams, prompt, bias=None, max_new=48, **gen_kw):
    """Real n-best lists. Whisper's own generate() in transformers 4.57 returns the same sentence num_beams times
    (so silent_train.py's "8 best guesses" were one guess); the generic beam search, given the decoder prefix, works."""
    from transformers.generation.utils import GenerationMixin
    from transformers import LogitsProcessorList
    tok = proc.tokenizer
    pre = (proc.get_prompt_ids(prompt).tolist() if prompt else []) + \
        tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    if getattr(model, "_fastbeam", None) is not None and not bias:  # lab/fastbeam.py: same search, fast loop
        gen_kw = {**gen_kw, "custom_generate": model._fastbeam.custom_generate}
    out = []
    for x in audios:
        gen = GenerationMixin.generate(model, input_features=feats(proc, [x]).to(model.device),
                                       decoder_input_ids=torch.tensor([pre]).to(model.device),
                                       num_beams=beams, num_return_sequences=beams, max_new_tokens=max_new,
                                       return_dict_in_generate=True, output_scores=True, **gen_kw,
                                       **({"logits_processor": LogitsProcessorList([bias])} if bias else {}))
        hyps = [h.strip() for h in proc.batch_decode(gen.sequences[:, len(pre):], skip_special_tokens=True)]
        seen = {}
        for h, sc in zip(hyps, gen.sequences_scores.float().cpu().tolist()):
            if h and h not in seen:
                seen[h] = sc
        out.append(list(seen.items()))
    return out


# Every candidate attends to the same encoder output: compute each decoder layer's cross-attention keys/values once
# per take and view (not copy) them for every candidate, instead of recomputing them per candidate, which was ~90% of
# the time. 1.97 s -> 0.19 s median with all candidates in one chunk, on 19 live sentences (A100, 2026-10-28); same
# top pick 19/19; per-candidate scores move by bf16 noise (< 0.71 nats, like changing the chunk size alone). Off by
# default, so the lab's CV numbers reproduce; serve.py's fast_score turns it on.
CROSS_KV = False


def _cross_cache(model, enc, n):
    from transformers.cache_utils import DynamicCache, DynamicLayer, EncoderDecoderCache
    cross = DynamicCache()
    for layer in model.model.decoder.layers:
        a = layer.encoder_attn
        k, v = [p(enc).view(1, -1, a.num_heads, a.head_dim).transpose(1, 2).contiguous() for p in (a.k_proj, a.v_proj)]
        lay = DynamicLayer()
        lay.lazy_initialization(k)
        lay.keys, lay.values = k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)
        cross.layers.append(lay)
    return EncoderDecoderCache(DynamicCache(), cross)


@torch.no_grad()
def score(model, proc, enc, cands, prompt=""):
    """Summed log-prob of each candidate (tokens + <|endoftext|>) given one take's encoder output enc (1, T, D)."""
    tok = proc.tokenizer
    prefix = (proc.get_prompt_ids(prompt).tolist() if prompt else []) + \
        tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    out = []
    step = int(os.environ.get("SCORE_CHUNK", 64))  # candidates per forward pass; 16 keeps a 2-model setup under 24 GB
    for i in range(0, len(cands), step):
        chunk = cands[i:i + step]
        seqs = [tok(" " + c.strip(), add_special_tokens=False).input_ids + [eot] for c in chunk]
        L = max(map(len, seqs))
        ids = torch.full((len(chunk), len(prefix) + L), eot, dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(prefix) + len(s)] = torch.tensor(prefix + s)
        ids = ids.to(enc.device)
        if CROSS_KV:
            logits = model(encoder_outputs=(enc.expand(len(chunk), -1, -1),), decoder_input_ids=ids[:, :-1],
                           past_key_values=_cross_cache(model, enc[:1], len(chunk)), use_cache=True).logits.float()
        else:
            logits = model(encoder_outputs=(enc.expand(len(chunk), -1, -1),), decoder_input_ids=ids[:, :-1]).logits.float()
        lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
        for j, s in enumerate(seqs):
            out.append(float(lp[j, len(prefix) - 1:len(prefix) - 1 + len(s)].sum()))
    return out


# --- one pass over the candidates' token trie (serve.py's tree_score; night 3) -----------------------------------
# The ~80 pool candidates x up to 5 punctuation forms share most of their tokens (the prompt, n-best lists that differ
# in a word, forms that differ in the last token). score() runs every token of every padded row; score_tree() runs
# each distinct prefix once: the token sequences become a trie, packed into one row in depth-first order, every node
# attending (self-attention) to itself and its ancestors at position = its depth, so each node sees exactly the
# context it has in score(). Log-probs are taken only at nodes with children (float32 logsumexp over the vocabulary
# of those rows only), and a sentence's score is the sum over its path. Several encoder outputs for the same decoder
# (models that share a frozen decoder, like fastbeam's GroupBeams; or speeds) run as a batch over the same trie,
# each batch row attending to its own audio. Same numbers as score() up to bf16 (the matmuls run at other sizes).

def _trie(seqs):
    """Token sequences -> a trie in depth-first order: tok[n], depth[n], end[n] (node n's subtree is n..end[n]-1)
    and each sequence's path of node ids."""
    tok, depth, end, stack, paths = [], [], [], [], [None] * len(seqs)
    for i in sorted(range(len(seqs)), key=lambda i: seqs[i]):  # sorted: a subtree, once left, is never re-entered
        s = seqs[i]
        k = 0
        while k < len(stack) and k < len(s) and tok[stack[k]] == s[k]:
            k += 1
        for n in stack[k:]:
            end[n] = len(tok)
        del stack[k:]
        for t in s[k:]:
            stack.append(len(tok))
            tok.append(t)
            depth.append(len(stack) - 1)
            end.append(0)
        paths[i] = list(stack)
    for n in stack:
        end[n] = len(tok)
    return tok, depth, end, paths


@torch.no_grad()
def score_tree(model, proc, encs, cands, prompt=""):
    """score() for each encoder output in encs (a list of (1, S, D), all for model's decoder, same S): a list with
    one list of summed log-probs per encoder output, from one decoder pass over the candidates' token trie."""
    tok = proc.tokenizer
    prefix = (proc.get_prompt_ids(prompt).tolist() if prompt else []) + \
        tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    seqs = [tuple(prefix + tok(" " + c.strip(), add_special_tokens=False).input_ids + [eot]) for c in cands]
    toks, depth, end, paths = _trie(seqs)
    dec = model.model.decoder
    enc = torch.cat([e.to(encs[0].device) for e in encs])                                 # (G, S, D)
    dev, (G, S, D), N = enc.device, enc.shape, len(toks)
    H = model.config.decoder_attention_heads
    hd = D // H
    idx = torch.arange(N, device=dev)
    endt = torch.tensor(end, device=dev)
    mask = ((idx[None, :] <= idx[:, None]) & (idx[:, None] < endt[None, :]))[None, None]  # [i, j]: j is i or above it
    x = dec.embed_tokens(torch.tensor(toks, device=dev))[None] + dec.embed_positions.weight[torch.tensor(depth, device=dev)][None]
    x = x.expand(G, N, D)
    for layer in dec.layers:
        a, c = layer.self_attn, layer.encoder_attn
        h = layer.self_attn_layer_norm(x)
        q, k, v = [(p(h) * s).view(G, N, H, hd).transpose(1, 2) for p, s in ((a.q_proj, a.scaling), (a.k_proj, 1), (a.v_proj, 1))]
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        x = x + a.out_proj(o.transpose(1, 2).reshape(G, N, D))
        q = (c.q_proj(layer.encoder_attn_layer_norm(x)) * c.scaling).view(G, N, H, hd).transpose(1, 2)
        k, v = [p(enc).view(G, S, H, hd).transpose(1, 2) for p in (c.k_proj, c.v_proj)]
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=1.0)
        x = x + c.out_proj(o.transpose(1, 2).reshape(G, N, D))
        x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
    # log p(node's token | its parent's context) for every node below the prompt, from its parent's row
    par = [0] * N
    for p in paths:
        for u, w in zip(p, p[1:]):
            par[w] = u
    scored = [n for n in range(N) if depth[n] >= len(prefix)]
    rows = sorted({par[n] for n in scored})
    row_of = {r: i for i, r in enumerate(rows)}
    logits = model.proj_out(dec.layer_norm(x[:, rows]))                                 # (G, K, V) bf16
    lse = torch.cat([torch.logsumexp(logits[:, i:i + 512].float(), -1) for i in range(0, len(rows), 512)], 1)
    r = torch.tensor([row_of[par[n]] for n in scored], device=dev)
    lp = torch.zeros(G, N, device=dev)
    lp[:, scored] = logits[:, r, torch.tensor([toks[n] for n in scored], device=dev)].float() - lse[:, r]
    L = max(len(p) for p in paths) - len(prefix)
    P = torch.tensor([p[len(prefix):] + [0] * (L - len(p) + len(prefix)) for p in paths], device=dev)  # node 0: lp 0
    return lp[:, P].sum(-1).cpu().tolist()


def score_variants_tree(model, proc, encs, cands, prompt=""):
    """score_variants for each encoder output in encs (see score_tree)."""
    allv = [surface_variants(c) for c in cands]
    flat = [x for v in allv for x in v]
    res = []
    for sc in score_tree(model, proc, encs, flat, prompt):
        out, k = [], 0
        for v in allv:
            out.append(float(np.logaddexp.reduce(sc[k:k + len(v)])))
            k += len(v)
        res.append(out)
    return res


def surface_variants(c):
    """The same words in a few written forms (punctuation moves Whisper's score by several nats)."""
    c = c.strip()
    bare = c.rstrip(".?!")
    nocomma = bare.replace(",", "")
    v = [c, bare + ".", bare + "?", nocomma + ".", nocomma + "?"]
    return list(dict.fromkeys(x[0].upper() + x[1:] if x else x for x in v))


def score_variants(model, proc, enc, cands, prompt=""):
    """logsumexp over each candidate's surface variants."""
    allv = [surface_variants(c) for c in cands]
    flat = [x for v in allv for x in v]
    sc = score(model, proc, enc, flat, prompt)
    out, k = [], 0
    for v in allv:
        out.append(float(np.logaddexp.reduce(sc[k:k + len(v)])))
        k += len(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("nbest", "score"))
    ap.add_argument("--tags", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--beams", type=int, default=16)
    ap.add_argument("--cands")
    ap.add_argument("--out")
    ap.add_argument("--prompt-too", action="store_true", help="score: also score with the topic prompt")
    ap.add_argument("--surface", action="store_true", help="score: logsumexp over punctuation variants")
    ap.add_argument("--no-ilm", action="store_true", help="score: skip the internal-LM scores")
    ap.add_argument("--bias", default="", help="nbest: also a list biased toward these words (one per line)")
    ap.add_argument("--bias-first", type=float, default=1.0)
    ap.add_argument("--bias-cont", type=float, default=3.0)
    ap.add_argument("--speeds", default="1", help="score: also score time-stretched audio (stored as <tag>@<speed>)")
    a = ap.parse_args()
    if a.split == "test" and not os.environ.get("LAB_FINAL"):
        sys.exit("the test split is sealed (set LAB_FINAL=1 for the final scoring)")
    paths, texts, _ = take_audio(a.split)
    if a.step == "nbest":
        os.makedirs(f"{M}/runs/lab/pool/{a.split}", exist_ok=True)
    else:
        cands = json.load(open(a.cands))
        result = {p: {c: {} for c in cands.get(p, [])} for p in paths}
    for tag in a.tags.split(","):
        model, proc, args = load_run(tag)
        _, _, audios = take_audio(a.split, args.get("trim", "silent"))
        if a.step == "nbest":
            res = {}
            out_file = f"{M}/runs/lab/pool/{a.split}/nbest_{tag}.json"
            if a.bias and os.path.exists(out_file):  # add the biased list to an existing n-best file
                old = json.load(open(out_file))
                res = old["nbest"]
            variants = [("", "plain"), (PROMPT, "prompt")] if not (a.bias and os.path.exists(out_file)) else []
            if a.bias:
                words = [w.strip() for w in open(a.bias) if w.strip()]
                variants.append(("", "vocab"))
                vb = VocabBias(proc.tokenizer, words, a.bias_first, a.bias_cont)
            for prompt, name in variants:
                for p, nb in zip(paths, nbest(model, proc, audios, a.beams, prompt, vb if name == "vocab" else None)):
                    res.setdefault(p, {})[name] = nb
            json.dump({"tag": tag, "texts": dict(zip(paths, texts)), "nbest": res},
                      open(f"{M}/runs/lab/pool/{a.split}/nbest_{tag}.json", "w"), indent=1)
            print(f"{tag}: n-best written", flush=True)
            continue
        with torch.no_grad():
            silence = model.model.encoder(feats(proc, [np.zeros(RATE * 3, np.float32)])).last_hidden_state
        for p, x in zip(paths, audios):
            cs = list(result[p])
            if not cs:
                continue
            for sp in [float(v) for v in a.speeds.split(",")]:
                xs = x if sp == 1 else np.interp(np.arange(0, len(x) - 1, sp), np.arange(len(x)), x).astype(np.float32)
                with torch.no_grad():
                    enc = model.model.encoder(feats(proc, [xs])).last_hidden_state
                for c, s in zip(cs, (score_variants if a.surface else score)(model, proc, enc, cs)):
                    result[p][c][tag if sp == 1 else f"{tag}@{sp:g}"] = s
            with torch.no_grad():
                enc = model.model.encoder(feats(proc, [x])).last_hidden_state
            if not a.no_ilm:  # Whisper's internal LM (encoder fed silence); unused by the window rule
                for c, s in zip(cs, (score_variants if a.surface else score)(model, proc, silence, cs)):
                    result[p][c][tag + ":ilm"] = s
            if a.prompt_too:
                for c, s in zip(cs, score(model, proc, enc, cs, PROMPT)):
                    result[p][c][tag + ":p"] = s
        print(f"{tag}: scored", flush=True)
        del model
        torch.cuda.empty_cache()
    if a.step == "score":
        json.dump(result, open(a.out, "w"))


if __name__ == "__main__":
    main()
