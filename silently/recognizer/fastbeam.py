"""
fastbeam.py: the same n-best beam search as ascore.nbest (transformers 4.57's generic beam search), with the decoder
step as one CUDA graph instead of hundreds of separate kernel launches. Live (2026-10-27) a step cost ~54 ms per
large model, almost all of it launch and Python overhead around ~2 ms of GPU work.

    import fastbeam
    fastbeam.install(model)   # after loading; ascore.nbest then passes it to generate() as custom_generate

Only the inner loop is replaced: transformers' generate() still prepares everything (logits processors such as
token suppression and no_repeat_ngram_size, the stopping criteria, max_length, the prompt), and the loop below is
_beam_search's, line for line, except where the model is called:
  - the prompt runs once for one beam (all beams start identical) and is copied to every beam's cache;
  - each later step is a captured CUDA graph over fixed buffers: the surviving beams' self-attention cache is
    gathered (the reorder transformers does after each step), the new token is written at its position, and the
    attention masks the unwritten rest of a fixed-length cache;
  - cross-attention keys and values are computed once per sentence for one copy of the audio and shared by all
    beams (the beams are passed as query positions against it), instead of once per beam.
Anything else (sampling, other beam counts, longer outputs) falls back to transformers' own loop.

GroupBeams / nbest_group (bottom): models that share one frozen decoder (freeze=decoder runs of the same base model)
search together, G encoders x 16 beams as one batched search (serve.Decoder(group_beams=True)).
"""

import torch
import torch.nn.functional as F
from transformers.generation.utils import GenerateBeamEncoderDecoderOutput


class FastBeams:
    G = 1  # groups (encoders) searched at once; GroupBeams below sets more

    def __init__(self, model, beams=16, max_len=160):
        self.m, self.dec, self.beams, self.max_len = model, model.model.decoder, beams, max_len
        cfg = model.config
        self.L, self.H = len(self.dec.layers), cfg.decoder_attention_heads
        self.D = cfg.d_model
        self.hd = self.D // self.H
        dev, dt = model.device, model.dtype
        self.k = torch.zeros(self.L, beams, self.H, max_len, self.hd, dtype=dt, device=dev)
        self.v = torch.zeros_like(self.k)
        self.ck = self.cv = None                     # (L, 1, H, S, hd): set per sentence
        self.ids = torch.zeros(beams, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.order = torch.arange(beams, device=dev)
        self.t = torch.arange(max_len, device=dev)
        self.logits = None
        self.graph = None
        self.hf_beam_search = model._beam_search     # the original, bound method (fallback)

    # --- the model, step by step -------------------------------------------------------------------------------

    def _heads(self, x, proj, n):
        return proj(x).view(x.shape[0], n, self.H, self.hd).transpose(1, 2)

    def _cross(self, layer, l, x):
        """Cross-attention for x (B, n, D), every row against the one shared copy of the audio."""
        B, n, _ = x.shape
        c = layer.encoder_attn
        q = (c.q_proj(x) * c.scaling).view(B, n, self.H, self.hd).transpose(1, 2)        # (B, H, n, hd)
        q = q.transpose(0, 1).reshape(1, self.H, B * n, self.hd)                        # rows as query positions
        o = F.scaled_dot_product_attention(q, self.ck[l], self.cv[l], scale=1.0)        # (1, H, B*n, hd)
        o = o.view(self.H, B, n, self.hd).permute(1, 2, 0, 3).reshape(B, n, self.D)
        return c.out_proj(o)

    def _ffn(self, layer, x):
        return layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))

    @torch.no_grad()
    def prefill(self, ids, enc):
        """The prompt (1, n) for one beam; fills every beam's cache positions 0..n-1. Returns (1, vocab) float32."""
        dec, n = self.dec, ids.shape[1]
        S = enc.shape[1]
        if self.ck is None or self.ck.shape[3] != S:
            shape = (self.L, 1, self.H, S, self.hd)
            self.ck = torch.zeros(shape, dtype=self.k.dtype, device=self.k.device)
            self.cv = torch.zeros_like(self.ck)
            self.graph = None
        for l, layer in enumerate(dec.layers):
            self.ck[l].copy_(self._heads(enc, layer.encoder_attn.k_proj, S))
            self.cv[l].copy_(self._heads(enc, layer.encoder_attn.v_proj, S))
        x = dec.embed_tokens(ids) + dec.embed_positions.weight[:n]
        for l, layer in enumerate(dec.layers):
            a = layer.self_attn
            h = layer.self_attn_layer_norm(x)
            q = (a.q_proj(h) * a.scaling).view(1, n, self.H, self.hd).transpose(1, 2)
            k, v = self._heads(h, a.k_proj, n), self._heads(h, a.v_proj, n)
            self.k[l, :, :, :n] = k
            self.v[l, :, :, :n] = v
            o = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1, scale=1.0)
            x = x + a.out_proj(o.transpose(1, 2).reshape(1, n, self.D))
            x = x + self._cross(layer, l, layer.encoder_attn_layer_norm(x))
            x = x + self._ffn(layer, x)
        return self.m.proj_out(dec.layer_norm(x))[:, -1].float()

    def _step(self):
        """One token for every beam: reads self.ids (B, 1), self.pos (1,), self.order (B,); writes self.logits."""
        self.k.copy_(self.k.index_select(1, self.order))
        self.v.copy_(self.v.index_select(1, self.order))
        dec, B = self.dec, self.beams
        mask = torch.where(self.t <= self.pos, 0.0, float("-inf")).to(self.k.dtype).view(1, 1, 1, -1)
        x = dec.embed_tokens(self.ids) + dec.embed_positions.weight[self.pos].view(1, 1, -1)
        for l, layer in enumerate(dec.layers):
            a = layer.self_attn
            h = layer.self_attn_layer_norm(x)
            q = (a.q_proj(h) * a.scaling).view(B, 1, self.H, self.hd).transpose(1, 2)
            self.k[l].index_copy_(2, self.pos, self._heads(h, a.k_proj, 1))
            self.v[l].index_copy_(2, self.pos, self._heads(h, a.v_proj, 1))
            o = F.scaled_dot_product_attention(q, self.k[l], self.v[l], attn_mask=mask, scale=1.0)
            x = x + a.out_proj(o.transpose(1, 2).reshape(B, 1, self.D))
            x = x + self._cross(layer, l, layer.encoder_attn_layer_norm(x))
            x = x + self._ffn(layer, x)
        out = self.m.proj_out(dec.layer_norm(x))[:, -1].float()
        if self.logits is None:
            self.logits = out
        else:
            self.logits.copy_(out)

    @torch.no_grad()
    def step(self, pos=None):  # pos: only GroupBeams uses it
        if self.graph is None:  # capture once per model (and audio length): warm up on a side stream first
            saved = self.k.clone(), self.v.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream().wait_stream(s)
            self.k.copy_(saved[0])
            self.v.copy_(saved[1])
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
            self.k.copy_(saved[0])  # (capturing doesn't run the step, but be safe)
            self.v.copy_(saved[1])
        self.graph.replay()
        return self.logits

    # --- transformers' _beam_search, with the model calls above ------------------------------------------------

    def beam_search(self, input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus=False,
                    **model_kwargs):
        m, g = self.m, generation_config
        batch_flat, cur_len = input_ids.shape[:2]
        if (g.num_beams != self.beams or batch_flat != self.G * g.num_beams or g.max_length > self.max_len or g.do_sample
                or synced_gpus or g.output_logits or g.output_attentions or g.output_hidden_states):
            return self.hf_beam_search(input_ids, logits_processor=logits_processor, stopping_criteria=stopping_criteria,
                                       generation_config=g, synced_gpus=synced_gpus, **model_kwargs)
        with torch.no_grad():
            return self._beam_search(input_ids, logits_processor, stopping_criteria, g, cur_len, model_kwargs)

    def _beam_search(self, input_ids, logits_processor, stopping_criteria, g, cur_len, model_kwargs):
        m = self.m
        pad_token_id, eos_token_id = g._pad_token_tensor, g._eos_token_tensor
        early_stopping, length_penalty, max_length = g.early_stopping, g.length_penalty, g.max_length
        num_beams, num_return_sequences = g.num_beams, g.num_return_sequences
        output_scores, return_dict_in_generate = g.output_scores, g.return_dict_in_generate
        batch_size = self.G
        vocab_size = m.config.get_text_config().vocab_size
        decoder_prompt_len = cur_len
        n_eos_tokens = eos_token_id.shape[0] if eos_token_id is not None else 0
        beams_to_keep = max(2, 1 + n_eos_tokens) * num_beams
        top_num_beam_mask = torch.cat((torch.ones((num_beams), dtype=torch.bool),
                                       torch.zeros((beams_to_keep - num_beams), dtype=torch.bool)), dim=0).to(input_ids.device)
        all_scores = () if (return_dict_in_generate and output_scores) else None

        output_fill_value = pad_token_id or eos_token_id[0] if eos_token_id is not None else -1
        running_sequences = torch.full((batch_size, num_beams, max_length), fill_value=output_fill_value,
                                       dtype=torch.int64, device=input_ids.device)
        running_sequences[:, :, :cur_len] = m._unflatten_beam_dim(input_ids, batch_size, num_beams)
        sequences = running_sequences.detach().clone()
        running_beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=input_ids.device)
        running_beam_scores[:, 1:] = -1e9
        beam_scores = torch.full((batch_size, num_beams), fill_value=-1e9, dtype=torch.float, device=input_ids.device)
        is_sent_finished = torch.zeros((batch_size, num_beams), dtype=torch.bool, device=input_ids.device)
        is_early_stop_heuristic_unsatisfied = torch.ones((batch_size, 1), dtype=torch.bool, device=input_ids.device)
        next_token_hits_stopping_criteria = torch.zeros((batch_size, num_beams), dtype=torch.bool, device=input_ids.device)
        running_beam_indices = torch.full((batch_size, num_beams, max_length - cur_len), fill_value=-1,
                                          dtype=torch.int32, device=input_ids.device)
        beam_indices = running_beam_indices.detach().clone()

        enc = model_kwargs["encoder_outputs"][0][::num_beams]  # one row per group (generate() repeat_interleaves)
        beam_idx = None
        this_peer_finished = False
        while not this_peer_finished:
            # a. the model (all beams' inputs are the last token of running_sequences)
            flat_running_sequences = m._flatten_beam_dim(running_sequences[:, :, :cur_len])
            if beam_idx is None:
                logits = self.prefill(input_ids[::num_beams], enc)                       # (G, vocab)
                logits = logits[:, None].expand(-1, num_beams, -1).reshape(batch_size * num_beams, -1)
            else:
                self.ids.copy_(flat_running_sequences[:, -1:])
                self.pos.fill_(cur_len - 1)
                self.order.copy_(beam_idx)
                logits = self.step(cur_len - 1)

            # b. log probs and processors
            log_probs = F.log_softmax(logits, dim=-1)
            log_probs = logits_processor(flat_running_sequences, log_probs)
            if all_scores is not None:
                all_scores += (log_probs.clone(),)
            log_probs = m._unflatten_beam_dim(log_probs, batch_size, num_beams)
            log_probs = log_probs + running_beam_scores[:, :, None]
            log_probs = torch.reshape(log_probs, (batch_size, num_beams * vocab_size))

            # c. top-K continuations
            topk_log_probs, topk_running_sequences, topk_running_beam_indices = m._get_top_k_continuations(
                accumulated_log_probs=log_probs, running_sequences=running_sequences,
                running_beam_indices=running_beam_indices, cur_len=cur_len, decoder_prompt_len=decoder_prompt_len,
                do_sample=False, beams_to_keep=beams_to_keep, num_beams=num_beams, vocab_size=vocab_size,
                batch_size=batch_size)

            # d. finished?
            next_token_hits_stopping_criteria = stopping_criteria(
                m._flatten_beam_dim(topk_running_sequences[:, :, : cur_len + 1]), all_scores)
            next_token_hits_stopping_criteria = m._unflatten_beam_dim(
                next_token_hits_stopping_criteria, batch_size, beams_to_keep)

            # e. running beams for the next step
            running_sequences, running_beam_scores, running_beam_indices = m._get_running_beams_for_next_iteration(
                topk_log_probs=topk_log_probs, topk_running_sequences=topk_running_sequences,
                topk_running_beam_indices=topk_running_beam_indices,
                next_token_hits_stopping_criteria=next_token_hits_stopping_criteria, num_beams=num_beams)

            # f. finished beams
            sequences, beam_scores, beam_indices, is_sent_finished = m._update_finished_beams(
                sequences=sequences, topk_running_sequences=topk_running_sequences, beam_scores=beam_scores,
                topk_log_probs=topk_log_probs, beam_indices=beam_indices,
                topk_running_beam_indices=topk_running_beam_indices,
                is_early_stop_heuristic_unsatisfied=is_early_stop_heuristic_unsatisfied,
                is_sent_finished=is_sent_finished, next_token_hits_stopping_criteria=next_token_hits_stopping_criteria,
                top_num_beam_mask=top_num_beam_mask, num_beams=num_beams, cur_len=cur_len,
                decoder_prompt_len=decoder_prompt_len, length_penalty=length_penalty, early_stopping=early_stopping)

            # g. the cache reorder (applied at the start of the next step) and the stopping condition
            beam_idx = m._flatten_beam_dim(running_beam_indices[..., cur_len - decoder_prompt_len]).long()
            cur_len = cur_len + 1
            is_early_stop_heuristic_unsatisfied = m._check_early_stop_heuristic(
                is_early_stop_heuristic_unsatisfied=is_early_stop_heuristic_unsatisfied,
                running_beam_scores=running_beam_scores, beam_scores=beam_scores, is_sent_finished=is_sent_finished,
                cur_len=cur_len, max_length=max_length, decoder_prompt_len=decoder_prompt_len,
                early_stopping=early_stopping, length_penalty=length_penalty)
            this_peer_finished = not m._beam_search_has_unfinished_sequences(
                is_early_stop_heuristic_unsatisfied, is_sent_finished, next_token_hits_stopping_criteria, early_stopping)

        sequences = m._flatten_beam_dim(sequences[:, :num_return_sequences, :])
        beam_scores = m._flatten_beam_dim(beam_scores[:, :num_return_sequences])
        beam_indices = m._flatten_beam_dim(beam_indices[:, :num_return_sequences, :])
        max_generated_length = ((beam_indices + 1).bool()).sum(dim=1).max()
        output_length = decoder_prompt_len + max_generated_length
        sequences = sequences[:, :output_length]
        beam_indices = beam_indices[:, :max_generated_length]
        if not return_dict_in_generate:
            return sequences
        return GenerateBeamEncoderDecoderOutput(sequences=sequences, sequences_scores=beam_scores if output_scores else None,
                                                scores=all_scores, beam_indices=beam_indices)


def install(model, beams=16, max_len=160):
    """Give the model a fast loop; ascore.nbest hands it to generate() as custom_generate (generate() picks its own
    _beam_search from the class, so it can't be swapped on the instance)."""
    fb = FastBeams(model, beams, max_len)

    def custom_generate(self, input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus=False,
                        **model_kwargs):
        return fb.beam_search(input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus,
                              **model_kwargs)
    fb.custom_generate = custom_generate
    model._fastbeam = fb
    return fb


# --- several encoders, one decoder ---------------------------------------------------------------------------------
# Runs that froze the decoder (args.freeze == "decoder") share it byte for byte with their base model (trained.pt
# holds only encoder weights), so their beam searches can be one search: G groups (one per encoder, each over its own
# encoder output) x `beams` beams = transformers' beam search with batch_size G. Each group's beams attend to their
# own audio; the self-attention cache is (L, G*beams, ...) and transformers' per-step reorder is already flat over it
# (_get_top_k_continuations adds batch * num_beams). A finished group is masked by transformers per batch row, so each
# group's n-best is the one its model would get alone, up to bf16 (the matmuls run at another batch size).

class GroupBeams(FastBeams):
    def __init__(self, model, groups, beams=16, max_len=160):
        self.m, self.dec, self.beams, self.max_len, self.G = model, model.model.decoder, beams, max_len, groups
        cfg = model.config
        self.L, self.H = len(self.dec.layers), cfg.decoder_attention_heads
        self.D = cfg.d_model
        self.hd = self.D // self.H
        self.N = groups * beams                      # rows of the batched search
        dev, dt = model.device, model.dtype
        self.k = torch.zeros(self.L, self.N, self.H, max_len, self.hd, dtype=dt, device=dev)
        self.v = torch.zeros_like(self.k)
        self.ck = self.cv = None                     # (L, G, H, S, hd): set per sentence
        self.ids = torch.zeros(self.N, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.order = torch.arange(self.N, device=dev)
        self.t = torch.arange(max_len, device=dev)
        self.logits = None
        self.graph = None                            # unused: one graph per cache bucket below
        self.graphs = {}                             # bucket (filled positions, rounded up) -> CUDA graph
        self.bucket = 16
        self.pool = None
        self.hf_beam_search = model._beam_search

    def _cross(self, layer, l, x):
        """x (G*b, n, D): group g's b rows (as query positions) against group g's audio."""
        GB, n, _ = x.shape
        G, H, hd = self.G, self.H, self.hd
        b = GB // G
        c = layer.encoder_attn
        q = (c.q_proj(x) * c.scaling).view(G, b, n, H, hd).permute(0, 3, 1, 2, 4).reshape(G, H, b * n, hd)
        o = F.scaled_dot_product_attention(q, self.ck[l], self.cv[l], scale=1.0)          # (G, H, b*n, hd)
        o = o.view(G, H, b, n, hd).permute(0, 2, 3, 1, 4).reshape(GB, n, self.D)
        return c.out_proj(o)

    @torch.no_grad()
    def prefill(self, ids, enc):
        """The prompt (G, n), one row per group, against enc (G, S, D); fills every beam's cache positions 0..n-1.
        Returns (G, vocab) float32."""
        dec, (G, n), B = self.dec, ids.shape, self.beams
        assert G == self.G and enc.shape[0] == G, (ids.shape, enc.shape, self.G)
        S = enc.shape[1]
        if self.ck is None or self.ck.shape[3] != S:
            shape = (self.L, G, self.H, S, self.hd)
            self.ck = torch.zeros(shape, dtype=self.k.dtype, device=self.k.device)
            self.cv = torch.zeros_like(self.ck)
            self.graphs = {}
        for l, layer in enumerate(dec.layers):
            self.ck[l].copy_(self._heads(enc, layer.encoder_attn.k_proj, S))
            self.cv[l].copy_(self._heads(enc, layer.encoder_attn.v_proj, S))
        x = dec.embed_tokens(ids) + dec.embed_positions.weight[:n]
        for l, layer in enumerate(dec.layers):
            a = layer.self_attn
            h = layer.self_attn_layer_norm(x)
            q = (a.q_proj(h) * a.scaling).view(G, n, self.H, self.hd).transpose(1, 2)
            k, v = self._heads(h, a.k_proj, n), self._heads(h, a.v_proj, n)              # (G, H, n, hd)
            self.k[l].view(G, B, self.H, self.max_len, self.hd)[:, :, :, :n] = k[:, None]
            self.v[l].view(G, B, self.H, self.max_len, self.hd)[:, :, :, :n] = v[:, None]
            o = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1, scale=1.0)
            x = x + a.out_proj(o.transpose(1, 2).reshape(G, n, self.D))
            x = x + self._cross(layer, l, layer.encoder_attn_layer_norm(x))
            x = x + self._ffn(layer, x)
        return self.m.proj_out(dec.layer_norm(x))[:, -1].float()

    def _step(self, T):
        """One token for every row (G*beams): reads self.ids, self.pos (< T), self.order (flat over groups). Only the
        first T cache positions are reordered and attended (the rest are unwritten): at G x 16 rows the full-length
        reorder was most of the step's memory traffic."""
        k, v = self.k[:, :, :, :T], self.v[:, :, :, :T]
        k.copy_(k.index_select(1, self.order))
        v.copy_(v.index_select(1, self.order))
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
        out = self.m.proj_out(dec.layer_norm(x))[:, -1].float()
        if self.logits is None:
            self.logits = out
        else:
            self.logits.copy_(out)

    @torch.no_grad()
    def step(self, pos=None):
        """pos: the position being written (host int; the loop knows it), picks the cache bucket's graph."""
        T = min(self.max_len, (int(pos) // self.bucket + 1) * self.bucket)
        if T not in self.graphs:  # capture once per (groups, audio length, bucket); all buckets share one memory pool
            saved = self.k.clone(), self.v.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step(T)
            torch.cuda.current_stream().wait_stream(s)
            self.k.copy_(saved[0])
            self.v.copy_(saved[1])
            del saved
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._step(T)
            self.graphs[T] = g
        self.graphs[T].replay()
        return self.logits


def group_beams(model, groups, beams=16, max_len=160):
    """The model's grouped loop for `groups` encoders (made on first use; one CUDA graph per group count)."""
    reg = getattr(model, "_fastbeam_groups", None)
    if reg is None:
        reg = model._fastbeam_groups = {}
    key = (groups, beams, max_len)
    if key not in reg:
        fb = GroupBeams(model, groups, beams, max_len)

        def custom_generate(self, input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus=False,
                            **model_kwargs):
            return fb.beam_search(input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus,
                                  **model_kwargs)
        fb.custom_generate = custom_generate
        reg[key] = fb
    return reg[key]


def same_decoder(args_a, args_b):
    """Do two runs (result.json args) share their decoder byte for byte? (same base model, decoder frozen)"""
    return args_a.get("freeze") == args_b.get("freeze") == "decoder" and args_a["model"] == args_b["model"]


@torch.no_grad()
def nbest_group(models, proc, xs=None, beams=16, max_new=48, prompt="", encs=None, max_len=160, **gen_kw):
    """One take, several models with the same frozen decoder: each model's n-best (as ascore.nbest gives for one take:
    [(text, sequence score), ...], deduplicated, best first), from ONE beam search with models[0]'s decoder over the
    stacked encoder outputs. xs: each model's prepared audio of the take (or encs: each model's encoder output
    (1, S, D), S the same for all). gen_kw as for ascore.nbest (e.g. no_repeat_ngram_size)."""
    from transformers.generation.utils import GenerationMixin
    from transformers.modeling_outputs import BaseModelOutput
    from silently.recognizer import ascore
    m0 = models[0]
    if encs is None:
        encs = [m.model.encoder(ascore.feats(proc, [x]).to(m.device)).last_hidden_state for m, x in zip(models, xs)]
    enc = torch.cat([e.to(m0.device) for e in encs])                                   # (G, S, D)
    G = enc.shape[0]
    tok = proc.tokenizer
    pre = (proc.get_prompt_ids(prompt).tolist() if prompt else []) + \
        tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    fb = group_beams(m0, G, beams, max_len)
    gen = GenerationMixin.generate(m0, encoder_outputs=BaseModelOutput(last_hidden_state=enc),
                                   decoder_input_ids=torch.tensor([pre] * G).to(m0.device),
                                   num_beams=beams, num_return_sequences=beams, max_new_tokens=max_new,
                                   return_dict_in_generate=True, output_scores=True,
                                   custom_generate=fb.custom_generate, **gen_kw)
    hyps = [h.strip() for h in proc.batch_decode(gen.sequences[:, len(pre):], skip_special_tokens=True)]
    scores = gen.sequences_scores.float().cpu().tolist()
    out = []
    for g in range(G):
        seen = {}
        for h, sc in zip(hyps[g * beams:(g + 1) * beams], scores[g * beams:(g + 1) * beams]):
            if h and h not in seen:
                seen[h] = sc
        out.append(list(seen.items()))
    return out


# --- a fast partial decode (the words so far, while the sentence is in progress; lab/ideas/stream_speed.md) ------------

@torch.no_grad()
def partial(model, proc, x, beams=1, max_new=48, **gen_kw):
    """One model's best guess at audio x (prepared), with its own small cache: `beams` = 1 is a greedy-like search.
    The model's FastBeams for the full search stays untouched, so this can run on a resident model of the recognizer."""
    from transformers.generation.utils import GenerationMixin
    from transformers.modeling_outputs import BaseModelOutput
    from silently.recognizer import ascore
    reg = model.__dict__.setdefault("_fastbeam_partial", {})
    if beams not in reg:
        fb = FastBeams(model, beams)

        def custom_generate(self, input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus=False,
                            **model_kwargs):
            return fb.beam_search(input_ids, logits_processor, stopping_criteria, generation_config, synced_gpus,
                                  **model_kwargs)
        fb.custom_generate = custom_generate
        reg[beams] = fb
    fb = reg[beams]
    tok = proc.tokenizer
    pre = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    enc = model.model.encoder(ascore.feats(proc, [x]).to(model.device)).last_hidden_state
    gen = GenerationMixin.generate(model, encoder_outputs=BaseModelOutput(last_hidden_state=enc),
                                   decoder_input_ids=torch.tensor([pre]).to(model.device), num_beams=beams,
                                   max_new_tokens=max_new, return_dict_in_generate=True, output_scores=True,
                                   custom_generate=fb.custom_generate, **gen_kw)
    return proc.batch_decode(gen.sequences[:, len(pre):], skip_special_tokens=True)[0].strip()
