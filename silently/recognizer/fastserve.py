"""fastserve.py (night 4): the same answers as serve.Decoder.hear with less GPU time per sentence, by removing launch
overhead and repeated work (lab/ideas/night4_speed.md has the numbers). Everything is behind Decoder(speed=...); off by
default. Decoder(speed=True) turns on ALL below; speed="exact" only the first group; speed={"beam_graph": True, ...} picks parts.

Candidates and acoustic scores the same to the bit:
  shared_feats  prepare() and the mel features once per (trim, mel bins), not once per model.
  beam_graph    the whole grouped beam search as CUDA graphs: the decoder step and transformers' bookkeeping for it
                (log-softmax, token suppression, the repeat guard, top-k, finished beams) as tensors on the GPU, with one
                small read per step to see if it is over; generate() runs once per setup to learn its settings. The cache
                reorder goes from one buffer into another, not into a temporary and back. The caches are 64 tokens long, not 160.
  bucket8       with beam_graph: cache length buckets of 8, not 16 (attending to fewer unwritten positions).
Scores move by bf16 rounding, as when only a chunk size changes:
  score_prune   no scoring pass for the trie's leaves: nothing attends to them and their scores come from their parents.
                Also one tokenizer call per sentence and family, and one for all families if their tokenizers agree.
  lm_window     the LM scores only candidates in the acoustic window, the only ones the pick looks at. If Claude picks one
                outside it, finish() scores that one for the confidence model.
Not in ALL: enc_graph (each encoder as a CUDA graph: compute-bound, no gain), score_kv (scoring reuses the beam search's
cross-attention keys and values: 5 ms).
"""
import numpy as np
import torch
import torch.nn.functional as F
from transformers.generation.logits_process import (LogitsProcessorList, NoRepeatNGramLogitsProcessor,
                                                    SuppressTokensAtBeginLogitsProcessor, SuppressTokensLogitsProcessor)
from transformers.generation.stopping_criteria import EosTokenCriteria, MaxLengthCriteria
from transformers.generation.utils import GenerateBeamEncoderDecoderOutput, GenerationMixin
from transformers.modeling_outputs import BaseModelOutput

from silently.recognizer import ascore, fastbeam, pipeline as P
from silently.train.train import make_feats, prepare

ALL = dict(shared_feats=True, beam_graph=True, bucket8=True, score_prune=True, lm_window=True)
EXACT = dict(shared_feats=True, beam_graph=True, bucket8=True)  # speed="exact": the same bits up to the LM's and the scoring's own
OTHER = {"enc_graph", "score_kv"}  # measured, almost no gain: not in ALL (lab/ideas/night4_speed.md)


def options(speed):
    """Decoder(speed=...) -> the dict of parts turned on."""
    if not speed:
        return {}
    if speed is True or speed == "all":
        return dict(ALL)
    if speed == "exact":
        return dict(EXACT)
    assert set(speed) <= set(ALL) | OTHER, speed
    return dict(speed)


POOLS = {}


def pool():
    """One graph memory pool per GPU for every graph here: nothing stays in a pool between replays (each graph's results
    are copied to buffers outside it), and the graphs run one at a time."""
    d = torch.cuda.current_device()
    if d not in POOLS:
        POOLS[d] = torch.cuda.graph_pool_handle()
    return POOLS[d]


def capture(body, warm=2):
    """body() as a CUDA graph. body may leave any garbage in its buffers: callers capture before they set real state."""
    for _ in range(warm):
        body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool()):
        body()
    return g


# --- features --------------------------------------------------------------------------------------------------------

class Shared:
    """One sentence's audio, trimmed and as mel features once per distinct way of doing it."""

    def __init__(self, raw, on=True):
        self.raw, self.on, self.x, self.f = raw, on, {}, {}

    def audio(self, trim):
        if not self.on or trim not in self.x:
            self.x[trim] = prepare(self.raw, trim)
        return self.x[trim]

    def feats(self, proc, trim):
        key = (trim, proc.feature_extractor.feature_size, torch.cuda.current_device())
        if not self.on or key not in self.f:
            self.f[key] = ascore.feats(proc, [self.audio(trim)])
        return self.f[key]


# --- encoders --------------------------------------------------------------------------------------------------------

class EncGraph:
    """model.model.encoder(x) as one graph over fixed buffers. x: (1, bins, 3000), which is all Whisper ever gets."""

    def __init__(self, model, bins, frames=3000):
        dev = model.device
        self.x = torch.zeros(1, bins, frames, dtype=model.dtype, device=dev)
        self.out = torch.zeros(1, frames // 2, model.config.d_model, dtype=model.dtype, device=dev)
        enc = model.model.encoder

        def body():
            self.out.copy_(enc(self.x).last_hidden_state)
        self.g = capture(body)

    def __call__(self, x):
        self.x.copy_(x)
        self.g.replay()
        return self.out.clone()  # a held sentence (serve.Speculations) keeps its own


@torch.no_grad()
def encode(model, x):
    """The encoder's output for features x, through this model's graph if the input has the usual shape."""
    eg = model.__dict__.get("_enc_graph")
    if eg is None and x.shape[-1] == 3000:
        eg = model.__dict__["_enc_graph"] = EncGraph(model, x.shape[1])
    if eg is None or eg.x.shape != x.shape:
        return model.model.encoder(x).last_hidden_state
    return eg(x)


# --- the beam search, all of it as graphs ----------------------------------------------------------------------------

class BeamGraph(fastbeam.GroupBeams):
    """fastbeam.GroupBeams' search with transformers' per-step bookkeeping in CUDA graphs as well. Each step of
    fastbeam's _beam_search is about 40 small tensor operations launched from Python around one graph replay. Here they
    are the same operations, in the same order, on the same values, in a graph of their own:
       prefill graph: the search's initial state, cross-attention keys/values, the prompt
       book graph:    log-softmax, the logits processors, the top-k continuations, running beams, finished beams, the
                      early stop heuristic; writes the next step's tokens, cache order and "go on?"
       step graphs:   fastbeam's decoder step, one per cache length bucket
    Sequences are always max_len long with the unwritten rest masked, where transformers slices them per step (the top-k
    and the arithmetic run on the same numbers, at the same batch shape). The repeat guard is a tensor operation that
    bans the same tokens as NoRepeatNGramLogitsProcessor. Lab check: lab/fastserve_check.py (exact n-best)."""

    def __init__(self, model, groups, beams=16, max_len=64, bucket=16):
        super().__init__(model, groups, beams, max_len)
        self.k2, self.v2 = torch.zeros_like(self.k), torch.zeros_like(self.v)  # the step reorders from one cache into the other
        self.bucket = bucket
        self.ready = None  # settings learnt from generate(); False: this setup isn't supported, use fastbeam
        self.prefills = {}
        self.book_g = None
        self.use_graphs = model.device.type == "cuda"
        G, B, M, N, dev = groups, beams, max_len, self.N, model.device
        self.V = model.config.get_text_config().vocab_size
        self.M = M
        self.logits = torch.zeros(N, self.V, device=dev)
        self.rs = torch.zeros(G, B, M, dtype=torch.long, device=dev)             # running_sequences
        self.rscore = torch.zeros(G, B, device=dev)                              # running_beam_scores
        self.seq = torch.zeros(G, B, M, dtype=torch.long, device=dev)            # sequences
        self.bscore = torch.zeros(G, B, device=dev)                              # beam_scores
        self.fin = torch.zeros(G, B, dtype=torch.bool, device=dev)               # is_sent_finished
        self.heur = torch.ones(G, 1, dtype=torch.bool, device=dev)               # is_early_stop_heuristic_unsatisfied
        self.cur = torch.zeros(1, dtype=torch.long, device=dev)                  # cur_len
        self.first = torch.ones(1, dtype=torch.bool, device=dev)                 # (not 0-dim: a kernel may read those at capture)
        self.cont = torch.ones((), dtype=torch.bool, device=dev)
        self.prompt_n = torch.zeros(1, dtype=torch.long, device=dev)
        self.maxlen = torch.zeros(1, dtype=torch.long, device=dev)
        self.top_mask = torch.cat((torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.bool))).to(dev)
        self.offset = (torch.arange(G, device=dev) * B).view(-1, 1)
        self.enc_buf = None
        self.pre = {}

    # --- settings ---------------------------------------------------------------------------------------------------

    def learn(self, lp, sc, g, n):
        """Read generate()'s logits processors and stopping criteria; False if they include anything not done here."""
        kinds = {type(p) for p in lp}
        if (kinds - {NoRepeatNGramLogitsProcessor, SuppressTokensAtBeginLogitsProcessor, SuppressTokensLogitsProcessor}
                or {type(c) for c in sc} != {EosTokenCriteria, MaxLengthCriteria} or g.do_sample or g.early_stopping is not False
                or g.length_penalty != 1.0 or len(g._eos_token_tensor) != 1 or g.num_return_sequences != self.beams
                or len(lp) != len(kinds)):
            return False
        dev, V = self.rs.device, self.V
        none = torch.zeros(V, dtype=torch.bool, device=dev)
        self.suppress_mask, self.begin_mask, self.ngram = none, none, 0
        for p in lp:
            if isinstance(p, SuppressTokensLogitsProcessor):
                self.suppress_mask = torch.isin(torch.arange(V, device=dev), p.suppress_tokens.to(dev))
            elif isinstance(p, SuppressTokensAtBeginLogitsProcessor):
                if p.begin_index != n:
                    return False
                self.begin_mask = torch.isin(torch.arange(V, device=dev), p.begin_suppress_tokens.to(dev))
            else:
                self.ngram = p.ngram_size
        self.eos = g._eos_token_tensor.to(dev)
        pad = g._pad_token_tensor
        self.fill = int((pad if pad is not None and bool(pad) else g._eos_token_tensor[0]))
        if self.ngram:
            self.gram_steps = torch.arange(self.ngram - 1, device=dev)
            self.gram_win = torch.arange(self.M - self.ngram + 1, device=dev)[None]
        return True

    # --- the graphs' bodies ---------------------------------------------------------------------------------------------

    def _prefill_body(self, n):
        G, B, N, V = self.G, self.beams, self.N, self.V
        ids = self.pre[n]
        self.rs.fill_(self.fill)
        self.rs[:, :, :n] = ids[:, None]
        self.seq.copy_(self.rs)
        self.rscore.zero_()
        self.rscore[:, 1:] = -1e9
        self.bscore.fill_(-1e9)
        self.fin.zero_()
        self.heur.fill_(True)
        self.first.fill_(True)
        self.cur.fill_(n)
        self.prompt_n.fill_(n)
        out = fastbeam.GroupBeams.prefill(self, ids, self.enc_buf)                       # (G, V)
        self.logits.copy_(out[:, None].expand(G, B, V).reshape(N, V))

    def _step2(self, T, par):
        """fastbeam's _step with the cache reorder from one buffer into the other, instead of a reorder into a temporary and a
        copy back (two thirds of the memory traffic, 40% of the step at 80 rows). par: which one holds the cache now."""
        ka, va, kb, vb = (self.k, self.v, self.k2, self.v2) if par == 0 else (self.k2, self.v2, self.k, self.v)
        k, v = kb[:, :, :, :T], vb[:, :, :, :T]
        torch.index_select(ka[:, :, :, :T], 1, self.order, out=k)
        torch.index_select(va[:, :, :, :T], 1, self.order, out=v)
        dec, N = self.dec, self.N
        mask = torch.where(self.t[:T] <= self.pos, 0.0, float("-inf")).to(self.k.dtype).view(1, 1, 1, -1)
        x = dec.embed_tokens(self.ids) + dec.embed_positions.weight[self.pos].view(1, 1, -1)
        for l, layer in enumerate(dec.layers):
            a = layer.self_attn
            h = layer.self_attn_layer_norm(x)
            q = (a.q_proj(h) * a.scaling).view(N, 1, self.H, self.hd).transpose(1, 2)
            k[l].index_copy_(2, self.pos, self._heads(h, a.k_proj, 1))
            v[l].index_copy_(2, self.pos, self._heads(h, a.v_proj, 1))
            o = F.scaled_dot_product_attention(q, k[l], v[l], attn_mask=mask, scale=1.0)
            x = x + a.out_proj(o.transpose(1, 2).reshape(N, 1, self.D))
            x = x + self._cross(layer, l, layer.encoder_attn_layer_norm(x))
            x = x + self._ffn(layer, x)
        self.logits.copy_(self.m.proj_out(dec.layer_norm(x))[:, -1].float())

    def _book(self):
        G, B, N, V, M = self.G, self.beams, self.N, self.V, self.M
        m, cur = self.m, self.cur
        lp = F.log_softmax(self.logits, dim=-1)
        lp = torch.where(self.begin_mask & self.first, -float("inf"), lp)
        lp = torch.where(self.suppress_mask, -float("inf"), lp)
        if self.ngram:
            n = self.ngram
            flat = self.rs.view(N, M)
            last = flat.index_select(1, cur - (n - 1) + self.gram_steps)                 # (N, n-1)
            eq = (flat.unfold(1, n - 1, 1)[:, :M - n + 1] == last[:, None]).all(-1)      # earlier windows equal to it...
            eq = eq & (self.gram_win + n - 1 < cur)                                      # ...whose next token is written
            toks = torch.where(eq, flat[:, n - 1:], V)                                   # banned tokens, or V: the spare
            lp = torch.cat((lp, lp[:, :1]), 1).scatter_(1, toks, -float("inf"))[:, :V]
        lp = (lp.view(G, B, V) + self.rscore[:, :, None]).view(G, B * V)
        # _get_top_k_continuations
        topk_lp, topk_idx = torch.topk(lp, k=2 * B)
        cb = topk_idx // V
        ids = topk_idx % V
        topk_rs = m._gather_beams(self.rs, cb)
        topk_rs.index_copy_(2, cur, ids[:, :, None])
        order_k = cb + self.offset
        # stopping criteria on the new sequences
        new_len = cur + 1
        hits = (ids == self.eos) | (new_len >= self.maxlen)
        # _get_running_beams_for_next_iteration
        run_lp = topk_lp + hits.to(torch.float32) * -1.0e9
        nxt = torch.topk(run_lp, k=B)[1]
        new_rs = m._gather_beams(topk_rs, nxt)
        new_rscore = m._gather_beams(run_lp, nxt)
        new_order = m._gather_beams(order_k, nxt)
        # _update_finished_beams
        did = hits & self.top_mask[None, :]
        # (dividing by a Python number, as transformers does, is multiplying by its float32 reciprocal on the GPU: not
        # always the same last bit as a division, and these scores decide the order of near ties)
        inv = 1.0 / (new_len - self.prompt_n).to(torch.float32)
        t = topk_lp * inv
        t = t + (~self.heur).to(torch.float32) * -1.0e9
        t = t + (~did) * -1.0e9
        mscore = torch.cat((self.bscore, t), 1)
        k = torch.topk(mscore, k=B)[1]
        new_seq = m._gather_beams(torch.cat((self.seq, topk_rs), 1), k)
        new_bscore = m._gather_beams(mscore, k)
        new_fin = m._gather_beams(torch.cat((self.fin, did), 1), k)
        # _check_early_stop_heuristic, _beam_search_has_unfinished_sequences
        best = new_rscore[:, :1] * inv
        worst = torch.where(new_fin, torch.min(new_bscore, dim=1, keepdim=True)[0], -1.0e9)
        new_heur = self.heur & torch.any(best > worst, dim=-1, keepdim=True)
        self.cont.copy_(torch.any(new_heur) & ~torch.all(hits))
        # the next step's inputs
        self.rs.copy_(new_rs)
        self.rscore.copy_(new_rscore)
        self.seq.copy_(new_seq)
        self.bscore.copy_(new_bscore)
        self.fin.copy_(new_fin)
        self.heur.copy_(new_heur)
        self.order.copy_(new_order.view(N))
        self.ids.copy_(self.rs.view(N, M).index_select(1, cur))
        self.pos.copy_(cur)
        self.cur.copy_(new_len)
        self.first.fill_(False)

    def _ensure(self, n, S):
        """Every graph this search can need (once per prompt length), so no state needs saving during a capture."""
        if self.enc_buf is None:
            dev, dt = self.rs.device, self.k.dtype
            # every beams-th row of a (G*beams, S, D) buffer: the layout generate() hands fastbeam. The cross-attention keys
            # and values come out with other rounding from a contiguous input (the matmul's batch stride), and with them the
            # order of near ties in the n-best: this way it is the same to the bit
            self.enc_all = torch.zeros(self.N, S, self.D, dtype=dt, device=dev)
            self.enc_buf = self.enc_all[::self.beams]
            self.ck = torch.zeros(self.L, self.G, self.H, S, self.hd, dtype=dt, device=dev)
            self.cv = torch.zeros_like(self.ck)
        if not self.use_graphs:
            return
        if self.book_g is None:
            self.prefill_any = n
            self._prefill_body(n)  # (state for the warm-up below; garbage is fine, shapes are what matter)
            self.pos.fill_(n)
            self.order.copy_(torch.arange(self.N, device=self.order.device))
            self.book_g = capture(self._book)
            for T in range(self.bucket, self.M + 1, self.bucket):
                for par in (0, 1):
                    self.graphs[T, par] = capture(lambda: self._step2(T, par))
        if n not in self.prefills:
            self.prefills[n] = capture(lambda: self._prefill_body(n), warm=1)

    # --- the search -----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def search(self, enc, n, max_new):
        """enc (G, S, D), a prompt of n tokens in self.pre[n]. Returns sequences (G*B, cur_len) and scores (G*B)."""
        self._ensure(n, enc.shape[1])
        self.enc_buf.copy_(enc)
        self.maxlen.fill_(n + max_new)
        graphs = self.use_graphs
        if graphs:
            self.prefills[n].replay()
        else:
            self._prefill_body(n)
        cur, par = n, 0
        while True:
            self.book_g.replay() if graphs else self._book()
            cur += 1
            if not self.cont.item():
                break
            T = min(self.M, ((cur - 1) // self.bucket + 1) * self.bucket)
            self.graphs[T, par].replay() if graphs else self._step2(T, par)
            par ^= 1
        return self.seq.view(self.N, self.M)[:, :cur], self.bscore.view(self.N)


def beam_graph(model, groups, beams, max_len, bucket=16):
    reg = model.__dict__.setdefault("_beam_graphs", {})
    key = (groups, beams, max_len, bucket)
    if key not in reg:
        reg[key] = BeamGraph(model, groups, beams, max_len, bucket)
    return reg[key]


@torch.no_grad()
def nbest_group(models, proc, encs, beams=16, max_new=48, max_len=64, bucket=16, **gen_kw):
    """fastbeam.nbest_group (no prompt) through BeamGraph. Falls back to fastbeam if generate() asks for anything else."""
    m0 = models[0]
    tok = proc.tokenizer
    pre = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    enc = torch.cat([e.to(m0.device) for e in encs])                                   # (G, S, D)
    G, n = enc.shape[0], len(pre)
    fb = beam_graph(m0, G, beams, max_len, bucket)
    if n not in fb.pre:
        fb.pre[n] = torch.tensor([pre] * G, device=m0.device)
    if fb.ready is None:  # the settings generate() would use: ask it once
        def learn(self, input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus=False, **kw):
            fb.ready = fb.learn(logits_processor, stopping_criteria, generation_config, input_ids.shape[1])
            return GenerateBeamEncoderDecoderOutput(sequences=input_ids, sequences_scores=None)
        GenerationMixin.generate(m0, encoder_outputs=BaseModelOutput(last_hidden_state=enc),
                                 decoder_input_ids=fb.pre[n], num_beams=beams, num_return_sequences=beams,
                                 max_new_tokens=max_new, return_dict_in_generate=True, output_scores=True,
                                 custom_generate=learn, **gen_kw)
    if not fb.ready:
        return fastbeam.nbest_group(models, proc, beams=beams, max_new=max_new, encs=encs, **gen_kw)
    seq, sc = fb.search(enc, n, max_new)
    hyps = [h.strip() for h in proc.batch_decode(seq[:, n:], skip_special_tokens=True)]
    scores = sc.float().cpu().tolist()
    out = []
    for g in range(G):
        seen = {}
        for h, s in zip(hyps[g * beams:(g + 1) * beams], scores[g * beams:(g + 1) * beams]):
            if h and h not in seen:
                seen[h] = s
        out.append(list(seen.items()))
    return out


def beam_len(dec):
    """The cache and sequence length of dec's searches: 4 prompt tokens + max_tokens, rounded up to a cache bucket."""
    return max(64, (4 + dec.max_tokens + 15) // 16 * 16)


def listen_group(dec, shared, idx, max_new):
    """serve.Decoder.hear's listen_group, with the parts of dec.speed that are on: ([{1.0: enc}, ...] per model)."""
    items = [dec.models[i] for i in idx]
    _, m0, proc0, _ = items[0]
    torch.cuda.set_device(m0.device)
    sp = dec.speed
    encs = []
    for tag, model, proc, trim in items:
        x = shared.feats(proc, trim).to(model.device)
        encs.append({1.0: encode(model, x) if sp.get("enc_graph") else model.model.encoder(x).last_hidden_state})
    if sp.get("beam_graph"):
        nbs = nbest_group([m for _, m, _, _ in items], proc0, [e[1.0] for e in encs], beams=dec.beams, max_new=max_new,
                          max_len=beam_len(dec), bucket=8 if sp.get("bucket8") else 16, **dec.gen_kw)
    else:
        nbs = fastbeam.nbest_group([m for _, m, _, _ in items], proc0, beams=dec.beams, max_new=max_new,
                                   prompt="", encs=[e[1.0] for e in encs], **dec.gen_kw)
    return [(e, [("plain", r, h) for r, (h, _) in enumerate(nb)]) for e, nb in zip(encs, nbs)]


# --- scoring ---------------------------------------------------------------------------------------------------------

_TOK = {}  # the last sentence's tokenization (families share it if their tokenizers agree on the text, checked once)


def _tokenize(tok, flat):
    key = tuple(flat)
    if _TOK.get("key") == key:
        if id(tok) in _TOK["same"]:
            return _TOK["ids"]
        ids = tok([" " + c.strip() for c in flat], add_special_tokens=False).input_ids
        if ids == _TOK["ids"]:
            _TOK["same"].add(id(tok))
        return ids
    ids = tok([" " + c.strip() for c in flat], add_special_tokens=False).input_ids
    _TOK.update(key=key, ids=ids, same=_TOK.get("same", set()) | {id(tok)})
    return ids


@torch.no_grad()
def score_tree(model, proc, encs, cands, kv=None, prune=False):
    """ascore.score_tree, with one tokenizer call for all the sentences; if kv is given, each layer's cross-attention keys and
    values from kv(l) ((G, H, S, hd) twice, for these encs) instead of computing them from encs; if prune, the trie's leaves
    don't run: nothing attends to them and a leaf's score is read from its parent's logits (368 of 1990 nodes, one in the
    self-attention mask less per row and column)."""
    tok = proc.tokenizer
    prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    seqs = [tuple(prefix + s + [eot]) for s in _tokenize(tok, cands)]
    toks, depth, end, paths = ascore._trie(seqs)
    dec = model.model.decoder
    enc = torch.cat([e.to(encs[0].device) for e in encs])                                 # (G, S, D)
    dev, (G, S, D), N = enc.device, enc.shape, len(toks)
    H = model.config.decoder_attention_heads
    hd = D // H
    par = [0] * N
    for p in paths:
        for u, w in zip(p, p[1:]):
            par[w] = u
    scored = [n for n in range(N) if depth[n] >= len(prefix)]
    rows = sorted({par[n] for n in scored})
    run = [n for n in range(N) if end[n] > n + 1] if prune else list(range(N))            # the nodes that run, in order
    at = {n: i for i, n in enumerate(run)}
    nodes = torch.tensor(run, device=dev)
    n_run = len(run)
    endt = torch.tensor(end, device=dev)[nodes]
    mask = ((nodes[None, :] <= nodes[:, None]) & (nodes[:, None] < endt[None, :]))[None, None]  # [i, j]: j is i or above it
    x = dec.embed_tokens(torch.tensor(toks, device=dev)[nodes])[None] + dec.embed_positions.weight[torch.tensor(depth, device=dev)[nodes]][None]
    x = x.expand(G, n_run, D)
    for l, layer in enumerate(dec.layers):
        a, c = layer.self_attn, layer.encoder_attn
        h = layer.self_attn_layer_norm(x)
        q, k, v = [(p(h) * s).view(G, n_run, H, hd).transpose(1, 2) for p, s in ((a.q_proj, a.scaling), (a.k_proj, 1), (a.v_proj, 1))]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        x = x + a.out_proj(o.transpose(1, 2).reshape(G, n_run, D))
        q = (c.q_proj(layer.encoder_attn_layer_norm(x)) * c.scaling).view(G, n_run, H, hd).transpose(1, 2)
        if kv is not None:
            k, v = kv(l)
        else:
            k, v = [p(enc).view(G, S, H, hd).transpose(1, 2) for p in (c.k_proj, c.v_proj)]
        o = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        x = x + c.out_proj(o.transpose(1, 2).reshape(G, n_run, D))
        x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
    row_of = {r: i for i, r in enumerate(rows)}
    logits = model.proj_out(dec.layer_norm(x[:, [at[r] for r in rows]]))                  # (G, K, V) bf16
    lse = torch.cat([torch.logsumexp(logits[:, i:i + 512].float(), -1) for i in range(0, len(rows), 512)], 1)
    r = torch.tensor([row_of[par[n]] for n in scored], device=dev)
    lp = torch.zeros(G, N, device=dev)
    lp[:, scored] = logits[:, r, torch.tensor([toks[n] for n in scored], device=dev)].float() - lse[:, r]
    L = max(len(p) for p in paths) - len(prefix)
    Pt = torch.tensor([p[len(prefix):] + [0] * (L - len(p) + len(prefix)) for p in paths], device=dev)
    return lp[:, Pt].sum(-1).cpu().tolist()


def score_variants_tree(model, proc, encs, cands, kv=None, prune=False):
    """ascore.score_variants_tree through score_tree above."""
    allv = [ascore.surface_variants(c) for c in cands]
    flat = [x for v in allv for x in v]
    res = []
    for sc in score_tree(model, proc, encs, flat, kv, prune):
        out, k = [], 0
        for v in allv:
            out.append(float(np.logaddexp.reduce(sc[k:k + len(v)])))
            k += len(v)
        res.append(out)
    return res


def beam_kv(dec, members):
    """kv(l) for score_tree: the cross-attention keys/values this sentence's beam search computed, rows for `members`
    (indices of dec.models, all in one family), or None if that search wasn't a BeamGraph one."""
    if not dec.speed.get("beam_graph"):
        return None
    family = next(g for g in dec.families() if members[0] in g)
    fb = dec.models[family[0]][1].__dict__.get("_beam_graphs", {}).get(
        (len(family), dec.beams, beam_len(dec), 8 if dec.speed.get("bucket8") else 16))
    if fb is None or fb.ck is None or not fb.ready:
        return None
    rows = torch.tensor([family.index(i) for i in members], device=fb.ck.device)
    return lambda l: (fb.ck[l].index_select(0, rows), fb.cv[l].index_select(0, rows))


# --- the LM ----------------------------------------------------------------------------------------------------------

def lm_window(lm, cands, am, delta):
    """LM log-probs of the candidates in the acoustic window (P.window_pick looks at no others); NaN for the rest."""
    am = np.asarray(am)
    idx = np.flatnonzero(am >= am.max() - delta)
    out = np.full(len(cands), np.nan)
    out[idx] = [v[0] for v in lm.fast([cands[i] for i in idx])]
    return out


def lm_fill(dec, st, order, best):
    """The confidence model reads the LM score of the final sentence: if Claude moved it outside the window, score it."""
    rows, lm = st["rows"], st["lm"]
    for j in order:
        if np.isnan(lm[j]) and P.norm(rows[j][0]) == P.norm(best):
            lm[j] = dec.lm.fast([rows[j][0]])[0][0]


def free_unused(dec):
    """Family leaders' single-model search buffers (0.7 GB each): only a family of one searches with them."""
    fams = dec.families()
    for g in fams:
        if len(g) > 1:
            m0 = dec.models[g[0]][1]
            if "_fastbeam" in m0.__dict__:
                del m0.__dict__["_fastbeam"]
    torch.cuda.empty_cache()


__all__ = ["ALL", "options", "Shared", "encode", "BeamGraph", "nbest_group", "listen_group", "score_variants_tree", "beam_kv",
           "lm_window", "lm_fill", "free_unused", "LogitsProcessorList", "make_feats"]
