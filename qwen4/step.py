"""Compiled decoding: the whole forward pass for a few tokens as one traced graph of custom kernels.

`Session` owns one conversation. Prompts go through the batched forward pass (`model.py`) and generated
tokens through the step traced here; both read and write the same `Cache`, whose attention buffers have
room to grow, so the step's shapes stay fixed and it is traced once with `mx.compile` and replayed. It is
retraced (10-20 ms) when the buffers grow (by a quarter at a time), for another number of tokens per step,
and once when the context passes the length where the sparse attention starts choosing (2,051 tokens).

Several sessions can be stepped together (`verify_many`, `draft_many`, `advance`): their tokens go through
the layers as the rows of one pass, so the weights (the projections, the shared expert, the output head)
are read once for all of them. Only the parts that hold a conversation's own state run per session on its
rows: the linear attention's recurrence, the attention over its cache, the n-gram block's convolution.
Every kernel computes a row the same way however many rows there are, so a session's logits are the same,
bit for bit, alone or in company (tests/qwen4_batch.py).

The cache buffers are updated in place: each is read before its update only by the update itself, and
the session hands its references to the step instead of keeping them.
"""

from __future__ import annotations

import copy
import weakref

import mlx.core as mx

from . import kernels_step as K
from . import surgery as surgery_
from .model import AttnState, Cache, Qwen4


class StepWeights:
    """The model's weights as the step kernels read them: views of the same arrays, nothing copied."""

    def __init__(self, model: Qwen4):
        c = model.cfg
        kw = K.as_kernel_weight
        w = model.w
        self.layers = []
        for i, L in enumerate(w.layers):
            S = {}
            for part in ("attn", "ffn"):
                P = L[f"hc_{part}"]
                S[f"hc_{part}"] = (P["norm"], P["norm"].reshape(-1), kw(P["down"]), kw(P["up"]))
            if c.recurrent[i]:
                S["proj"] = [kw(L["attn_qkv_gate"]), kw(L["ssm_beta_alpha"])]
                S["conv_w"] = L["ssm_conv1d"].astype(mx.float32)
                S["dt"], S["A"], S["ssm_norm"] = L["ssm_dt"], L["ssm_a"], L["ssm_norm"]
                S["out"] = kw(L["ssm_out"])
            else:
                S["proj"] = [kw(L[n]) for n in ("attn_q", "attn_k", "attn_v", "indexer.q_proj", "indexer.k_proj")]
                S["norms"] = tuple(L[n] for n in ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"))
                S["out"] = kw(L["attn_output"])
            if i == c.ple_layer:
                S["ple"] = [kw(L["ple_key"]), kw(L["ple_value"])]
                S["ple_norms"] = tuple(L[n].reshape(-1) for n in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"))
                S["ple_conv"] = L["ple_conv1d"]
            S["router"] = [K.F32M(L["router"]), K.F32M(L["sh_gate_inp"].reshape(1, -1))]
            for n in ("gate", "up", "down"):
                S[n] = kw(L[f"exp_{n}"])
                S[f"sh_{n}"] = kw(L[f"sh_{n}"])
            self.layers.append(S)
        P = w.out_hc
        self.out_hc = (P["norm"], P["norm"].reshape(-1), kw(P["down"]), kw(P["up"]))
        self.output = kw(w.output)
        self.draft_output = self.output  # the drafter's head: the first draft_vocab rows of it (`set_draft_vocab`)
        mx.eval(*[S["conv_w"] for S in self.layers if "conv_w" in S])
        self.mtp = None
        if model.mtp is not None:
            L = model.mtp
            S = {f"hc_{part}": (L[f"hc_{part}"]["norm"], L[f"hc_{part}"]["norm"].reshape(-1), kw(L[f"hc_{part}"]["down"]), kw(L[f"hc_{part}"]["up"]))
                 for part in ("attn", "ffn", "head")}
            S["proj"] = [kw(L[n]) for n in ("attn_q", "attn_k", "attn_v", "indexer.q_proj", "indexer.k_proj")]
            S["norms"] = tuple(L[n] for n in ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"))
            S["out"] = kw(L["attn_output"])
            S["router"] = [K.F32M(L["router"]), K.F32M(L["sh_gate_inp"].reshape(1, -1))]
            for n in ("gate", "up", "down"):
                S[n] = kw(L[f"exp_{n}"])
                S[f"sh_{n}"] = kw(L[f"sh_{n}"])
            S["eh_proj"], S["enorm"], S["hnorm"] = kw(L["eh_proj"]), L["enorm"], L["hnorm"]
            self.mtp = S


class Stepper:
    """The traced step for one model, shared by its sessions."""

    DRAFT_VOCAB = 98_304  # the MTP drafter guesses among ids below this (`set_draft_vocab`)

    def __init__(self, model: Qwen4, kv_dtype=mx.float16, fast_read: bool = False):
        self.model = model
        # prompts read with MLX's products in TF32 (their float32 inputs cut to 10 mantissa bits), up to 24k of
        # context attention in float16, and the 8-bit products on float16 inputs (`read_x16`, model._x16; without it
        # they too run in TF32): about twice as fast, the answers a little further from the decode step's
        # (tests/qwen4_prompt_exact.py). Decoding is the same.
        self.fast_read = fast_read
        self.read_x16 = fast_read
        self.x16_overflows = 0  # chunks read again with float32 products because a float16 one left its range
        self.cfg = c = model.cfg
        self.sw = StepWeights(model)
        self.draft_vocab = None
        self.kv_dtype = kv_dtype
        self.n_sel = c.idx_top_k // c.kpool
        half = c.rope_dims // 2
        self.inv_freq = c.rope_base ** (-mx.arange(0, half, dtype=mx.float32) * 2 / c.rope_dims)  # as model.rope
        self.iko = c.n_head * 2 * c.head_dim + 2 * c.n_kv_head * c.head_dim + c.idx_heads * c.idx_dim  # indexer keys in proj
        self._fns = {}
        self.compile = True
        self.set_draft_vocab(self.DRAFT_VOCAB)
        self.taps: tuple = ()  # layers k for which the step also returns what layer k + 1 reads of the residual streams (`dflash.tap_of`)

    def fn(self, nts: tuple, sparse: tuple, surgery: bool = False):
        """The step for len(nts) sessions feeding nts[b] tokens each (sparse[b]: past the dense length). With
        `surgery` it takes three more inputs (`surgery.rows_of`); without, it is the graph it always was."""
        key = (nts, sparse, surgery) if surgery else (nts, sparse)
        if key not in self._fns:
            def step(ids, e, pos, shift, states, rb=None, sv=None, bb=None, nts=nts, sparse=sparse):
                return self.forward(ids, e, pos, shift, states, nts, sparse, rb, sv, bb)

            self._fns[key] = mx.compile(step) if self.compile else step
        return self._fns[key]

    def mtp_fn(self, nts: tuple, sparse: tuple):
        key = ("mtp", nts, sparse)
        if key not in self._fns:
            def step(ids, h, pos, shift, states, nts=nts, sparse=sparse):
                return self.mtp_forward(ids, h, pos, shift, states, nts, sparse)

            self._fns[key] = mx.compile(step) if self.compile else step
        return self._fns[key]

    @staticmethod
    def _spans(nts: tuple) -> list[tuple[int, int]]:
        out, o = [], 0
        for n in nts:
            out.append((o, n))
            o += n
        return out

    @staticmethod
    def _part(x, span, B: int):
        """Session b's rows of x (x itself when there is one session, so a lone session's graph has no slices)."""
        return x if B == 1 else x[span[0] : span[0] + span[1]]

    @staticmethod
    def _join(parts: list):
        return parts[0] if len(parts) == 1 else mx.concatenate(parts)

    # --- pieces of a layer ------------------------------------------------------

    def _mix(self, R, P):
        norm, normf, down, up = P
        lo, fac = K.hc_pre(R, norm, down)
        return K.hc_post(R, normf, fac, lo, up, self.cfg.hc_rank), lo

    def _attn(self, L, R, sts: list, pos: list, shift: list, nts: tuple, sparse: tuple, rope_off: int = 0, bias: list | None = None):
        """Hyper-connection mixer, the projections of every row, each session's sparse attention over its own
        buffers sts[b] = [kv, kidx, pooled], then the output projection and residual of every row."""
        c = self.cfg
        y, lo = self._mix(R, L["hc_attn"])
        proj = K.matvec(L["proj"], y)
        B = len(nts)
        outs, new = [], []
        for b, span in enumerate(self._spans(nts)):
            o, st = self._attn_core(L, self._part(proj, span, B), sts[b], pos[b], shift[b], sparse[b], rope_off, None if bias is None else bias[b])
            outs.append(o)
            new.append(st)
        return K.out_combine(L["out"], self._join(outs), R, lo, c.hc_rank), new

    def _attn_core(self, L, proj, st, pos, shift, sparse: bool, rope_off: int, bias=None):
        """One session's attention: its rows of the projections in, the attention output of those rows out."""
        c = self.cfg
        kv, kidx, pooled = st
        mine = proj[:, self.iko :]
        kidx = mx.slice_update(kidx, mine if kidx.dtype == mine.dtype else mine.astype(kidx.dtype), pos, axes=(0,))
        q, kvn, iq, pooled_new = K.attn_prep(proj, kidx, pos, shift, self.inv_freq, *L["norms"], c.n_head, c.n_kv_head, c.head_dim,
                                             c.idx_heads, c.idx_dim, c.kpool, self.kv_dtype, rope_off)
        kv = mx.slice_update(kv, kvn, pos, axes=(0,))
        pooled = mx.slice_update(pooled, pooled_new, pos // c.kpool, axes=(0,))
        sel = None
        if sparse:
            sc = K.index_scores(iq, pooled, pos, c.kpool)
            if bias is not None:  # surgery: a passage pulled into the selection, or kept out of it
                sc = sc + bias
            sel = mx.argpartition(-sc, self.n_sel - 1, axis=-1)[:, : self.n_sel].astype(mx.uint32)
        o = K.attn(q, kv, pos, proj, sel, c.n_head, c.n_kv_head, c.head_dim, c.kpool, self.n_sel)
        return o, [kv, kidx, pooled]

    def _ffn(self, L, R, rb=None):
        c = self.cfg
        y, lo = self._mix(R, L["hc_ffn"])
        lg = K.matvec(L["router"], y)
        eid, wts, shg = K.route(lg if rb is None else lg + rb, c.n_expert_used)
        once = y.shape[0] in K.ONCE_ROWS  # rows that pick the same expert read it once (bit-identical)
        h = (K.experts_gate_up_once if once else K.experts_gate_up)(y, eid, L["gate"], L["up"], L["sh_gate"], L["sh_up"])
        return (K.experts_down_combine_once if once else K.experts_down_combine)(h, eid, wts, shg, L["down"], L["sh_down"], R, lo, c.hc_rank)

    def set_draft_vocab(self, n: int | None) -> None:
        """Let the MTP drafter guess only among token ids below n (None or 0: all of them; default DRAFT_VOCAB). Its
        head then reads n rows of the 248k-row output matrix, not all: each draft step reads the whole 0.54 GB
        matrix otherwise (~1 ms). BPE ids come roughly in order of frequency, so ids below 98,304 cover 99.7% of
        the model's own answers (below 65,536, 97.4%). Exact: the main model checks every guess; a token above n
        is just never guessed, so a few more drafts are rejected."""
        out = self.sw.output
        n = out.shape[0] if not n else min(n, out.shape[0])
        self.draft_vocab = n
        self.sw.draft_output = out if n == out.shape[0] else type(out)(*[a[:n] for a in out.arrays()])
        self._fns = {k: f for k, f in self._fns.items() if k[0] != "mtp"}

    def _head(self, R, P, out=None):
        h, _ = self._mix(R, P)
        return K.matvec([self.sw.output if out is None else out], h)

    # --- the passes -----------------------------------------------------------------

    def forward(self, ids: mx.array, e: mx.array, pos: list, shift: list, states: list, nts: tuple, sparse: tuple, rb=None, sv=None, bb=None):
        """B sessions' tokens as the rows of one pass: session b feeds nts[b] tokens, its rows following the
        previous session's. ids [N] uint32; e [N, 2048] the n-gram rows; pos[b] [1] uint32 the cache row of
        session b's first token, shift[b] [1] uint32 how far its rotary position is below the row (`Cache.shift`:
        0 without images); states[b] = [ple_hist, [[conv_hist, S] per recurrent layer], [[kv, kidx, pooled]
        per attention layer]].

        Returns logits [N, vocab], the residual streams after the last layer [N, HC, D], the B new states,
        whose recurrent parts are given as they are after each of the session's tokens ([nts[b], ...];
        `Session.accept` picks one), and the taps: [] or, with `self.taps`, [[N, len(taps) * D]].
        """
        c = self.cfg
        B, spans = len(nts), self._spans(nts)
        ple = [s[0] for s in states]
        lin = [[list(x) for x in s[1]] for s in states]
        att = [[list(x) for x in s[2]] for s in states]
        N = ids.shape[0]
        x = self.model.w.tok_embd.rows(ids)
        R = mx.contiguous(mx.broadcast_to(x[:, None, :], (N, c.hc, c.d)))
        li = ai = 0
        tapped = []
        for i, L in enumerate(self.sw.layers):
            if i == c.ple_layer:
                kvp = K.matvec(L["ple"], e)
                parts = []
                for b, span in enumerate(spans):
                    Rb, ple[b] = K.ple_apply(self._part(R, span, B), self._part(kvp, span, B), *L["ple_norms"], L["ple_conv"], ple[b], c.ple_ngram)
                    parts.append(Rb)
                R = self._join(parts)
            if c.recurrent[i]:
                y, lo = self._mix(R, L["hc_attn"])
                if i - 1 in self.taps:
                    tapped.append(y)
                proj = K.matvec(L["proj"], y)
                outs = []
                for b, span in enumerate(spans):
                    hist, S = lin[b][li]
                    o, S, hist = K.gdn(self._part(proj, span, B), hist, L["conv_w"], L["dt"], L["A"], L["ssm_norm"], S, c.lin_k_heads, c.lin_v_heads)
                    lin[b][li] = [hist, S]
                    outs.append(o)
                li += 1
                R = K.out_combine(L["out"], self._join(outs), R, lo, c.hc_rank)
            else:
                R, new = self._attn(L, R, [a[ai] for a in att], pos, shift, nts, sparse, bias=bb)
                for b in range(B):
                    att[b][ai] = new[b]
                ai += 1
            R = self._ffn(L, R, None if rb is None else rb[i])
            if sv is not None:
                R = R + sv[i]
        return self._head(R, self.sw.out_hc), R, [[ple[b], lin[b], att[b]] for b in range(B)], [mx.concatenate(tapped, axis=-1)] if tapped else []

    def mtp_forward(self, ids: mx.array, h: mx.array, pos: list, shift: list, sts: list, nts: tuple, sparse: tuple):
        """The MTP block over B sessions' pairs (h [N, HC, D], ids [N]; session b's nts[b] pairs at its rows pos[b]..,
        positions one later), each session over its own buffers sts[b] = [kv, kidx, pooled].

        Returns the logits of each session's last pair [B, vocab] (the draft for the position after it), the
        block's residual streams [N, HC, D] (a chained draft reads a session's last one as its h), and the new buffers.
        """
        c, M = self.cfg, self.sw.mtp
        N = ids.shape[0]
        en = mx.fast.rms_norm(self.model.w.tok_embd.rows(ids), M["enorm"], K.EPS)
        hn = mx.fast.rms_norm(h, None, K.EPS) * M["hnorm"]
        inp = mx.concatenate([mx.broadcast_to(en[:, None, :], (N, c.hc, c.d)), hn], axis=-1).reshape(N * c.hc, 2 * c.d)
        R = K.matvec([M["eh_proj"]], inp).reshape(N, c.hc, c.d)
        R, sts = self._attn(M, R, sts, pos, shift, nts, sparse, rope_off=1)
        R = self._ffn(M, R)
        if len(nts) == 1:
            last = R[-1:]
        else:
            last = R[mx.array([o + n - 1 for o, n in self._spans(nts)], dtype=mx.uint32)]
        return self._head(last, M["hc_head"], self.sw.draft_output), R, sts


class Session:
    """One conversation: `prefill` for prompts (the batched pass of model.py), `step` for generated tokens.

    Both work on the same `Cache`. A step takes the arrays out of the cache while it runs, so that each
    attention buffer has a single owner and its update is written in place, and puts the new ones back.
    """

    def __init__(self, stepper: Stepper, prefill_chunk: int = 2048):
        self.stepper = stepper
        self.model = stepper.model
        self.cfg = stepper.cfg
        self.prefill_chunk = prefill_chunk
        self.cache = self.model.new_cache(kv_dtype=stepper.kv_dtype)
        self.last_residual = None
        self.last_taps = None  # with `Stepper.taps`: the last verify's taps [NT, len(taps) * D]
        self.surgery = None  # a `surgery.Surgery`: what this session's decode steps do differently (forks take it along)
        self._pending = None
        self._ahead = None  # (position, tokens, future of their n-gram rows): fetched while the chunk before ran
        self._hinted = (-1, 0)  # (i, n): the n-gram rows of the n tokens to go in at cache.tokens[i] were just hinted

    @property
    def n_tokens(self) -> int:
        return self.cache.pos

    def _take(self) -> list:
        c = self.cache
        lin, att = [], []
        for st in c.layers:
            if isinstance(st, AttnState):
                att.append([st.kv, st.kidx, st.pooled])
                st.kv = st.kidx = st.pooled = None
            else:
                lin.append([st.conv, st.S])
                st.conv = st.S = None
        state = [c.ple_hist, lin, att]
        c.ple_hist = None
        return state

    def fork(self, keep: bool = False) -> "Session":
        """An independent copy that goes on from here, on the same attention buffers (`model.Shared`): the copy
        writes its rows after this session's, which stays as it is, so nothing is copied. (If this session was
        the buffers' writer the copy now is; whichever of several sessions on the buffers cannot write them gets
        a copy of its own rows when it first writes.) With `keep`, this session stays the writer: `snapshot`."""
        s = Session(self.stepper, self.prefill_chunk)
        c = self.cache
        sh = c.shared
        s.cache = Cache(pos=c.pos, tokens=list(c.tokens), layers=[st if isinstance(st, AttnState) else copy.copy(st) for st in c.layers],
                        ple_hist=c.ple_hist, shared=sh, kv_dtype=c.kv_dtype, mtp=c.mtp, mtp_n=c.mtp_n, mtp_hs=list(c.mtp_hs), images=list(c.images))
        if not keep and sh.writer is not None and sh.writer() is c:
            sh.writer = weakref.ref(s.cache)
        s.surgery = self.surgery
        return s

    def snapshot(self, apart: bool = False) -> "Session":
        """A copy to keep while this session goes on writing: it shares the attention buffers and costs only the
        small states. With `apart` it copies its rows instead, so that it does not hold on to the buffers of a
        conversation that outgrows it (a short common head of many conversations)."""
        s = self.fork(keep=True)
        if apart:
            self.model.detach(s.cache)
        return s

    def attn_nbytes(self) -> int:
        """Bytes of the attention buffers, which sessions forked from one another share."""
        sts = self.cache.layers + ([self.cache.mtp] if self.cache.mtp is not None else [])
        return sum(a.nbytes for st in sts if isinstance(st, AttnState) for a in (st.kv, st.kidx, st.pooled) if a is not None)

    def nbytes(self) -> int:
        """Bytes of the arrays this session holds (shared ones counted in full)."""
        arrs = [self.cache.ple_hist] + list(self.cache.mtp_hs)
        for st in self.cache.layers + ([self.cache.mtp] if self.cache.mtp is not None else []):
            arrs += [a for a in vars(st).values() if isinstance(a, mx.array)]
        seen, n = set(), 0
        for a in arrs:
            if a is not None and id(a) not in seen:
                seen.add(id(a))
                n += a.nbytes
        return n

    def reserve(self, n: int) -> None:
        """Make room in the attention buffers for n more tokens now, at once. Grown chunk by chunk, a long prompt's
        buffers are copied each time they grow by a quarter (~28 copies of everything from nothing to 500k, the old
        ones left in MLX's buffer cache, or held by kept sessions that stand on them)."""
        self.model.ensure_room(self.cache, self.cache.pos + n)

    def prefill(self, tokens: list[int], ahead: list[int] | None = None, images: list | None = None) -> mx.array:
        """Ingest tokens through the batched pass; returns the logits [vocab] after the last one.

        The n-gram rows of each chunk are read from the table (on disk where not in the page cache) while the GPU
        runs the chunk before; `ahead`, the tokens the next call will bring, has their rows read during the last chunk.

        images: [(i, nx, ny, rows [nx * ny, d])], the vision encoder's rows for tokens i .. i + nx * ny - 1, which
        hold the image's ids (`model.image_ids`). An image may begin before these tokens (i < 0: a call that goes on
        inside it) or end after them.
        """
        model, cache = self.model, self.cache
        base = cache.pos
        for i, nx, ny, _ in images or []:
            if (base + i, nx, ny) not in cache.images:
                assert not cache.images or cache.images[-1][0] < base + i, "images out of order"
                cache.images.append((base + i, nx, ny))
        chunks = [tokens[s : s + self.prefill_chunk] for s in range(0, len(tokens), self.prefill_chunk)]
        logits = None
        for i, ch in enumerate(chunks):
            got = self._ahead
            self._ahead = None
            if got is not None and got[0] == cache.pos and got[1] == ch:
                fut = got[2]
            else:
                fut = model.ple_fetch(model.ple_rows_after(cache.tokens, ch))
            e = mx.array(fut.result())
            # the next chunk's rows: hinted and gathered off this thread (`ple_fetch` returns at once) while the GPU runs
            # this one; asked for only once this one's are in, which they would slow
            nxt = chunks[i + 1] if i + 1 < len(chunks) else ahead
            nxt_fut = model.ple_fetch(model.ple_rows_after(cache.tokens[len(cache.tokens) - self.cfg.ple_ngram :] + list(ch), nxt)) if nxt else None
            with mx.config.scoped_update(MLX_ENABLE_TF32=int(self.stepper.fast_read)):  # the setting when the graph runs is what counts
                at = cache.pos - base  # this chunk's image rows: the part of each image inside it
                rows = [(max(j, at) - at, r[max(j, at) - j : at + len(ch) - j]) for j, nx, ny, r in images or [] if j < at + len(ch) and j + nx * ny > at]
                lin = [st for st in cache.layers if not isinstance(st, AttnState)]
                x16 = self.stepper.read_x16
                # what the chunk replaces (the attention rows it writes are only written again)
                before = (cache.pos, len(cache.tokens), cache.ple_hist, [(st.conv, st.S) for st in lin], cache.mtp_n, list(cache.mtp_hs)) if x16 else None
                logits = model(ch, cache, last_only=True, e=e, f16_attn=self.stepper.fast_read, rows=rows, x16=x16)  # runs the chunk (with the MTP block, inside)
                mx.eval(logits, cache.ple_hist, [(st.conv, st.S) for st in lin], cache.finite)  # the states too: unevaluated, they keep the chunk's activations alive
                if cache.finite is not None and not cache.finite.item():
                    # a float16 product left float16's range (never seen: the largest values are 30 times inside it):
                    # the chunk again, from where it began, with float32 products
                    cache.pos, n_tok, cache.ple_hist, states, cache.mtp_n, cache.mtp_hs = before
                    del cache.tokens[n_tok:]
                    for st, (conv, S) in zip(lin, states):
                        st.conv, st.S = conv, S
                    self.stepper.x16_overflows += 1
                    logits = model(ch, cache, last_only=True, e=e, f16_attn=self.stepper.fast_read, rows=rows)
                    mx.eval(logits, cache.ple_hist, [(st.conv, st.S) for st in lin])
                before = cache.finite = None
            if nxt:
                self._ahead = (cache.pos, list(nxt), nxt_fut)
        return logits[-1]

    def verify(self, tokens: list[int]) -> mx.array:
        """Run tokens through the compiled step without committing to them; returns their logits [NT, vocab].

        `accept(a)` then keeps the first a of them: the recurrent states are taken as they were after token a,
        and the attention rows written for the rest are overwritten later (nothing reads past the context; the
        buffers are back in the cache as soon as the pass has run, for the sessions that share them).
        `last_residual` holds the residual streams after the last layer, for every token [NT, HC, D].
        """
        return verify_many([self], [tokens])[0]

    def _verify_inputs(self, tokens: list[int]):
        assert self._pending is None, "verify() again before accept()"
        NT = len(tokens)
        cache = self.cache
        self.model.ensure_room(cache, cache.pos + NT)
        at, n = self._hinted
        self._hinted = (-1, 0)
        hinted = min(n, NT) if at == len(cache.tokens) else 0  # those rows' pages are not asked for again
        cache.tokens.extend(tokens)
        e = self.model.ple_embed(self.model.ple_rows(cache, NT), hinted)
        if self.surgery is not None:
            e = self.surgery.ple(e, self.model.real_ids(cache.tokens[-NT - 2 :]), NT, self.cfg.ple_heads_per_ngram, self.cfg.ple_dim)
        pos = mx.array([cache.pos], dtype=mx.uint32)
        sparse = (cache.pos + NT) // self.cfg.kpool > self.stepper.n_sel
        return e, pos, sparse, self._take()

    def _shift(self, row: int, rope_off: int = 0) -> mx.array:
        """`Cache.shift` for a step that writes from `row` on. The step turns a block's key to its first member's
        position counting from the last image, so that block must begin after it (a few text tokens follow an
        image in any prompt: the image's end marker and the turn's)."""
        kp = self.cfg.kpool
        if row // kp * kp + rope_off < self.cache.text_from():
            raise ValueError("a decode step right after an image: read at least a block of text after it with prefill first")
        return mx.array([self.cache.shift], dtype=mx.uint32)

    def accept(self, a: int) -> None:
        """Keep the first a (1..NT) tokens of the last `verify`."""
        NT, new = self._pending
        assert 1 <= a <= NT
        self._pending = None
        i = a - 1
        c = self.cache
        c.ple_hist = new[0][i]
        lin = iter(new[1])
        for st in c.layers:
            if not isinstance(st, AttnState):
                h, S = next(lin)
                st.conv, st.S = h[i], S[i]
        self.cache.pos += a
        del self.cache.tokens[self.cache.pos :]
        if self.cache.mtp is not None:
            self.cache.mtp_hs.append(self.last_residual[:a])

    def step(self, tokens: list[int]) -> mx.array:
        """Feed a few tokens through the compiled step and keep them all; returns their logits [NT, vocab]."""
        logits = self.verify(tokens)
        self.accept(len(tokens))
        return logits

    MTP_MAX = 4  # pairs one MTP step takes; more pending (after plain steps) are caught up by the batched pass first

    def _draft_inputs(self, token: int, k: int):
        """The pairs the MTP block is owed (each kept position's residual with the token after it, the last
        being `token`), and the block's buffers, taken out of the cache."""
        c = self.cache
        if c.pos - c.mtp_n > self.MTP_MAX:
            self.model.mtp_catch_up(c)
        H = c.mtp_pending()
        toks = self.model.real_ids(c.tokens[c.mtp_n + 1 : c.pos]) + [token]
        n, row0 = len(toks), c.mtp_n
        assert H is not None and H.shape[0] == n, (None if H is None else H.shape, n)
        self.model.ensure_room(c, row0 + n + k)
        st = [c.mtp.kv, c.mtp.kidx, c.mtp.pooled]
        c.mtp.kv = c.mtp.kidx = c.mtp.pooled = None
        sparse = (row0 + n) // self.cfg.kpool > self.stepper.n_sel
        return toks, H, mx.array([row0], dtype=mx.uint32), st, sparse

    def draft(self, token: int, k: int) -> list[int]:
        """k tokens the MTP block guesses will follow `token` (the next token, not yet fed to the session).

        The block first reads the pairs it is owed, which also gives the first guess (`draft_many`); then each
        further guess reads the block's own output with the previous guess. Only the block's rows change; the
        guessed pairs' rows (past mtp_n) are rewritten by the next call with the main model's residuals.
        """
        first, R = _draft_first([self], [token], k, lazy=k > 1)
        if k == 1:
            return first
        c, cfg = self.cache, self.cfg
        st = [c.mtp.kv, c.mtp.kidx, c.mtp.pooled]
        c.mtp.kv = c.mtp.kidx = c.mtp.pooled = None
        d = first.astype(mx.uint32).reshape(1)  # not evaluated: the guesses are chained in one graph, evaluated once
        out = [d]
        for j in range(1, k):
            r = c.mtp_n + j - 1
            logits, R, new = self.stepper.mtp_fn((1,), ((r + 1) // cfg.kpool > self.stepper.n_sel,))(d, R[-1:], [mx.array([r], dtype=mx.uint32)], [self._shift(r, 1)], [st])
            st = new[0]
            d = mx.argmax(logits[-1]).astype(mx.uint32).reshape(1)
            out.append(d)
        c.mtp.kv, c.mtp.kidx, c.mtp.pooled = st
        drafts = mx.concatenate(out)
        mx.eval(drafts, st)
        return drafts.tolist()


def verify_many(sessions: list[Session], tokens: list[list[int]], choose: list | None = None):
    """`Session.verify` for several sessions in one pass: their tokens are the rows of one step, which reads the
    weights once for all of them. Returns each session's logits [len(tokens[b]), vocab]; each then `accept`s.

    choose: a picker per session (logits [n, vocab] -> [n] tokens, lazy); the picks are then made in the same
    evaluation as the pass (one wait for the GPU, not two), and (logits, picks as a list of ints, sessions' rows
    one after another) is returned."""
    stepper = sessions[0].stepper
    for s in sessions:  # before any takes its buffers out: one that shares another's copies its rows from them
        s.model.own(s.cache)
    if len(sessions) > 1:  # every session's n-gram rows asked for before any is read: their pages come in together
        for s, toks in zip(sessions, tokens):
            c, (at, n), g = s.cache, s._hinted, s.cfg.ple_ngram
            n = n if at == len(c.tokens) else 0
            if n < len(toks):
                s.model.ple_hint(s.model.ple_rows_after(c.tokens[max(0, len(c.tokens) - g) :] + toks[:n], toks[n:]))
            s._hinted = (len(c.tokens), len(toks))
    es, pos, sparse, states = [], [], [], []
    for s, toks in zip(sessions, tokens):
        e, p, sp, st = s._verify_inputs(toks)
        es.append(e)
        pos.append(p)
        sparse.append(sp)
        states.append(st)
    nts = tuple(len(t) for t in tokens)
    ids = mx.array([t for toks in tokens for t in toks], dtype=mx.uint32)
    shift = [s._shift(s.cache.pos) for s in sessions]
    if any(s.surgery is not None for s in sessions):
        extra = surgery_.rows_of([s.surgery for s in sessions], nts, stepper.cfg, [st[2][0][2].shape[0] for st in states])
        logits, R, new, F = stepper.fn(nts, tuple(sparse), True)(ids, Stepper._join(es), pos, shift, states, *extra)
    else:
        logits, R, new, F = stepper.fn(nts, tuple(sparse))(ids, Stepper._join(es), pos, shift, states)
    del states, st  # the old buffers must have no other owner (the loop's `st` too), or their updates copy instead of writing in place
    B, spans = len(sessions), Stepper._spans(nts)
    out = [Stepper._part(logits, span, B) for span in spans]
    picks = None
    if choose is not None:
        ps = [ch(lg) for ch, lg in zip(choose, out)]
        picks = ps[0] if len(ps) == 1 else mx.concatenate(ps)
    mx.eval(logits, R, new, F, *([picks] if picks is not None else []))
    for s, span, nw in zip(sessions, spans, new):
        att = iter(nw[2])  # the attention buffers go back at once: other sessions may stand on them
        for st in s.cache.layers:
            if isinstance(st, AttnState):
                st.kv, st.kidx, st.pooled = next(att)
        s._pending = (span[1], nw[:2])
        s.last_residual = Stepper._part(R, span, B)
        s.last_taps = Stepper._part(F[0], span, B) if F else None
    return out if choose is None else (out, picks.tolist())


def _draft_first(sessions: list[Session], tokens: list[int], k: int = 1, lazy: bool = False):
    """Each session's first MTP guess after its next token, in one pass of the block; returns the guesses and
    the block's residual streams (for a chained guess when there is one session). lazy: the guesses as an
    mx.array, not evaluated (a chained guess builds on them, and all are evaluated together)."""
    stepper = sessions[0].stepper
    for s in sessions:  # as in verify_many
        s.model.own(s.cache)
    ins = [s._draft_inputs(t, k) for s, t in zip(sessions, tokens)]
    nts = tuple(len(x[0]) for x in ins)
    ids = mx.array([t for x in ins for t in x[0]], dtype=mx.uint32)
    H = Stepper._join([x[1] for x in ins])
    sts = [x[3] for x in ins]
    shift = [s._shift(s.cache.mtp_n, 1) for s in sessions]
    logits, R, new = stepper.mtp_fn(nts, tuple(x[4] for x in ins))(ids, H, [x[2] for x in ins], shift, sts)
    del sts, ins  # the old buffers must have no other owner, or their updates copy instead of writing in place
    drafts = mx.argmax(logits, axis=-1)
    if not lazy:
        mx.eval(drafts, new)
    for s, n, st in zip(sessions, nts, new):
        c = s.cache
        c.mtp_n += n
        c.mtp_hs = []
        c.mtp.kv, c.mtp.kidx, c.mtp.pooled = st
    return (drafts if lazy else drafts.tolist()), R


def draft_many(sessions: list[Session], tokens: list[int]) -> list[int]:
    """`Session.draft(token, 1)` for several sessions in one pass of the MTP block."""
    return _draft_first(sessions, tokens)[0]


class Lane:
    """One conversation being decoded: its session, how it picks tokens (choose(logits [n, vocab]) -> [n] token
    ids, an mx.array that may still be lazy), the token it feeds next (`t`, already chosen), and its counts."""

    def __init__(self, sess: Session, choose, n_draft: int = 1):
        self.sess, self.choose = sess, choose
        self.n_draft = n_draft if sess.cache.mtp is not None else 0
        self.t: int | None = None
        self.drafted = self.accepted = self.passes = 0

    def start(self, logits: mx.array) -> int:
        """Choose the first token from the logits [vocab] after the prompt."""
        self.t = int(self.choose(logits[None]).tolist()[0])
        return self.t


def advance(lanes: list[Lane], stop_ids=(), draft: bool = True) -> list[list[int]]:
    """Feed every lane's next token (and its MTP drafts) in one pass; returns, per lane, the tokens that follow it:
    the drafts kept, then the newly chosen next token (now the lane's `t`). A lane whose `t` is a stop token must
    not be advanced.

    With drafting, the main model checks [t, d1..dk], a token is drawn from each of its k + 1 distributions, and
    the drafts are kept while they equal those draws: the draws are what plain steps would have drawn one at a
    time, so drafting changes how fast tokens come, not which. Several lanes draft one token each (in one pass
    of the block); a lane alone may chain more.
    """
    stop = set(stop_ids)
    for ln in lanes:  # the rows of each lane's next token are known now: their pages come in while the drafter runs
        m, c = ln.sess.model, ln.sess.cache
        m.ple_hint(m.ple_rows_after(c.tokens, [ln.t]))
        ln.sess._hinted = (len(c.tokens), 1)  # verify does not ask for them again
    drafts: dict[int, list[int]] = {}
    drafting = [ln for ln in lanes if draft and ln.n_draft > 0]
    if len(drafting) == 1 and len(lanes) == 1:
        ln = drafting[0]
        drafts[id(ln)] = ln.sess.draft(ln.t, ln.n_draft)
    elif drafting:
        for ln, d in zip(drafting, draft_many([ln.sess for ln in drafting], [ln.t for ln in drafting])):
            drafts[id(ln)] = [d]
    fed = [[ln.t] + drafts.get(id(ln), []) for ln in lanes]
    _, ys_all = verify_many([ln.sess for ln in lanes], fed, [ln.choose for ln in lanes])
    out, o = [], 0
    for ln, f in zip(lanes, fed):
        ys, d = ys_all[o : o + len(f)], f[1:]
        o += len(f)
        a = 0
        while a < len(d) and ys[a] == d[a] and d[a] not in stop:
            a += 1
        ln.sess.accept(a + 1)
        if a < len(d) and hasattr(ln.choose, "used"):  # draws made for rows that are not kept (`Chooser.used`)
            ln.choose.used(a + 1)
        ln.drafted += len(d)
        ln.accepted += a
        ln.passes += 1
        ln.t = ys[a]
        out.append(d[:a] + [ys[a]])
    return out


class Decoder:
    """The tokens of one turn of one session, from the main model's distribution (`advance` with one lane).

    choose(logits [n, vocab]) -> [n] tokens (an mx.array), one drawn from each row. A stop token is never fed
    to the session.
    """

    def __init__(self, sess: Session, choose, n_draft: int = 1, stop_ids=()):
        self.lane = Lane(sess, choose, n_draft)
        self.stop = set(stop_ids)

    n_draft = property(lambda self: self.lane.n_draft)
    drafted = property(lambda self: self.lane.drafted)
    accepted = property(lambda self: self.lane.accepted)
    passes = property(lambda self: self.lane.passes)

    def tokens(self, logits: mx.array):
        """Yields token after token, starting from the logits [vocab] after the prompt. The caller stops when it likes;
        the session then holds every yielded token but the last."""
        t = self.lane.start(logits)
        yield t
        while t not in self.stop:
            for t in advance([self.lane], self.stop)[0]:  # only the last can be a stop token: no draft is kept past one
                yield t
