"""The forward pass in operations MLX can differentiate, with LoRA factors on the attention projections: what an
adapter is trained through (scripts/qwen4_lora_train.py), written out as `--lora` reads it (lora.py).

It is the prompt pass of model.py on whole sequences at once ([B, T], each from an empty context), with what that
pass does in Metal kernels done in plain operations:

- the gated delta rule (kernels.py) in its chunked form, `gated_delta_chunked`: within a chunk of C tokens the
  deltas solve a unit lower-triangular system that does not depend on the state the chunk starts from, so its
  inverse is found for every chunk at once and the chunks then follow each other in a few matrix products;
- sparse attention: causal SDPA while no token sees more than `idx_top_k // kpool` (512) complete blocks
  (T <= 2,051); past that, frozen indexer block selection (`stop_gradient`, matching model.py) with masked SDPA
  up to `MASKED_TRAIN_MAX` (8,192) and query-chunked block-gather attention beyond it, all in float32. Keys and
  values stay float32 (the engine's cache rounds them to float16 unless `--kv f32`).

Everything else is model.py's own (the mixers, the experts, the n-gram block's arithmetic), so the two agree to
rounding: tests/qwen4_train.py. The experts picked for a token and their order are constants of a step, as is every
weight but the factors.

The factors are held in the GGUF's layout (`Lora.factors`): W @ x + scale * B @ (A @ x) on the first 8,192 rows of
attn_qkv_gate, on ssm_out, and on attn_q, attn_k, attn_v, attn_output. Against matrices held at Q8_0 that is
Q8(W) + scale * B @ A, where the merged model has Q8(W + scale * B @ A): the same matrix with another rounding.
With `--no-q8` on both sides the merged model is this pass (to BF16's rounding of the sum).
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()

from . import kernels_step as K
from . import model as M
from .lora import TARGETS, target_rows
from .model import EPS, Qwen4, rms_norm, rope

CHUNK = 64
MASKED_TRAIN_MAX = 8192
SPARSE_Q_CHUNK = 32
LOSS_CHUNK = 512


# --------------------------------------------------------------------------- the gated delta rule


def _unit_lower_inverse(A: mx.array) -> mx.array:
    """The inverse of unit lower-triangular matrices [..., C, C], C a power of two: block forward substitution,
    doubling the block (inv [[P, 0], [Y, Q]] = [[P', 0], [-Q' Y P', Q']])."""
    C = A.shape[-1]
    lead = A.shape[:-2]
    X = mx.ones((*lead, C, 1, 1), dtype=A.dtype)  # the diagonal blocks' inverses [..., C / b, b, b]
    b = 1
    while b < C:
        n = C // (2 * b)
        r = mx.arange(n)[:, None, None] * (2 * b) + b + mx.arange(b)[None, :, None]
        c = mx.arange(n)[:, None, None] * (2 * b) + mx.arange(b)[None, None, :]
        Y = A[..., r, c]  # [..., n, b, b] each pair's lower-left block
        X = X.reshape(*lead, n, 2, b, b)
        P, Q = X[..., 0, :, :], X[..., 1, :, :]
        low = -(Q @ Y @ P)
        top = mx.concatenate([P, mx.zeros_like(P)], axis=-1)
        X = mx.concatenate([top, mx.concatenate([low, Q], axis=-1)], axis=-2)
        b *= 2
    return X.reshape(*lead, C, C)


def gated_delta_chunked(q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array, state: mx.array | None = None,
                        chunk: int = CHUNK) -> tuple[mx.array, mx.array]:
    """kernels.gated_delta for sequences, differentiable. q, k [B, T, HK, D] (l2-normed), v [B, T, HV, D],
    g, beta [B, T, HV], state [B, HV, D (value), D (key)] or None (zeros). Returns out [B, T, HV, D] and the state.

    Per token and value head h (key head h % HK), with a = exp(g):
        S <- a S;  delta = beta (v - S^T k);  S <- S + k delta^T;  out = S^T q / sqrt(D)
    Over a chunk that starts from S0, with G the running sum of g and D[t, s] = exp(G[t] - G[s]) for s <= t:
        delta[t] + beta[t] sum_{s<t} D[t, s] (k[s].k[t]) delta[s] = beta[t] (v[t] - exp(G[t]) S0^T k[t])
        out[t] sqrt(D) = exp(G[t]) S0^T q[t] + sum_{s<=t} D[t, s] (k[s].q[t]) delta[s]
        S = exp(G[C-1]) S0 + sum_s D[C-1, s] k[s] delta[s]^T
    """
    B, T, HK, D = q.shape
    HV = v.shape[2]
    C = chunk
    pad = -T % C
    if pad:  # tokens that change nothing: beta 0, g 0
        z = lambda x: mx.concatenate([x, mx.zeros((B, pad, *x.shape[2:]), dtype=x.dtype)], axis=1)  # noqa: E731
        q, k, v, g, beta = z(q), z(k), z(v), z(g), z(beta)
    n = (T + pad) // C
    rep = HV // HK

    def heads(x, H):  # [B, n*C, H, ...] -> [B, n, H, C, ...]
        return x.reshape(B, n, C, H, *x.shape[3:]).swapaxes(2, 3)

    qc, kc, vc = heads(q, HK), heads(k, HK), heads(v, HV)  # [B, n, H, C, D]
    gc, bc = heads(g, HV), heads(beta, HV)  # [B, n, HV, C]
    kt = kc.swapaxes(-1, -2)
    tile = lambda x: mx.tile(x, (1, 1, rep) + (1,) * (x.ndim - 3))  # noqa: E731  key head h % HK for value head h
    kk, qk = tile(kc @ kt), tile(qc @ kt)  # [B, n, HV, C, C]: k[t].k[s], q[t].k[s]
    G = mx.cumsum(gc, axis=-1)
    low = mx.tril(mx.ones((C, C), dtype=mx.bool_))  # s <= t
    decay = mx.where(low, mx.exp(mx.where(low, G[..., :, None] - G[..., None, :], 0.0)), 0.0)  # D[t, s]
    strict = mx.tril(mx.ones((C, C)), k=-1)
    inv = _unit_lower_inverse(mx.eye(C) + bc[..., :, None] * decay * kk * strict)
    out_w = decay * qk  # [B, n, HV, C, C]
    last = decay[..., C - 1, :]  # [B, n, HV, C]
    eg = mx.exp(G)
    kv, qv = tile(kc), tile(qc)  # [B, n, HV, C, D]

    S = mx.zeros((B, HV, D, D)) if state is None else state
    outs = []
    for i in range(n):
        St = S.swapaxes(-1, -2)  # [B, HV, key, value]
        rhs = bc[:, i, :, :, None] * (vc[:, i] - eg[:, i, :, :, None] * (kv[:, i] @ St))
        delta = inv[:, i] @ rhs  # [B, HV, C, D (value)]
        outs.append(eg[:, i, :, :, None] * (qv[:, i] @ St) + out_w[:, i] @ delta)
        S = eg[:, i, :, C - 1, None, None] * S + (delta * last[:, i, :, :, None]).swapaxes(-1, -2) @ kv[:, i]
    out = mx.stack(outs, axis=1) * (D**-0.5)  # [B, n, HV, C, D]
    return out.swapaxes(2, 3).reshape(B, n * C, HV, D)[:, :T], S


# --------------------------------------------------------------------------- factors


def new_factors(model: Qwen4, rank: int = 32, seed: int = 0) -> dict:
    """{GGUF tensor name: {"A": [rank, in], "B": [out, rank]}} for every matrix an adapter may sit on: A uniform in
    +-1/sqrt(in) (as PEFT), B zero, so the model starts as the base model."""
    c = model.cfg
    key = mx.random.key(seed)
    out = {}
    for i in range(c.n_layer):
        for kind in (k for k in TARGETS.values() if (k in ("attn_qkv_gate", "ssm_out")) == bool(c.recurrent[i])):
            name = f"blk.{i}.{kind}.weight"
            W = model.w.layers[i][kind]
            n_in = W.w.shape[-1] * (4 if isinstance(W, M.Q8) else 1)
            n_out = target_rows(name, W.w.shape[-2])
            key, sub = mx.random.split(key)
            out[name] = {"A": mx.random.uniform(-1.0, 1.0, (rank, n_in), key=sub) / math.sqrt(n_in), "B": mx.zeros((n_out, rank))}
    return out


# --------------------------------------------------------------------------- the pass


def sparse_block_gather_attn(q: mx.array, k: mx.array, v: mx.array, sel: mx.array, kp: int,
                             q_chunk: int = SPARSE_Q_CHUNK) -> mx.array:
    """Differentiable O(T) block-sparse attention matching `model.py:_visible`.
    q: [B, H, T, D], k/v: [B, Hkv, T, D], sel: [B, T, budget] uint32 (frozen indexer picks).
    Returns [B, H, T, D]."""
    B, H, T, D = q.shape
    Hkv = k.shape[1]
    g = H // Hkv
    budget = sel.shape[-1]
    q5 = q.reshape(B, Hkv, g, T, D)
    offs = mx.arange(kp, dtype=mx.int32)
    b_off = mx.arange(B, dtype=mx.int32)[:, None, None] * T
    k_flat = k.transpose(0, 2, 1, 3).reshape(B * T, Hkv, D)
    v_flat = v.transpose(0, 2, 1, 3).reshape(B * T, Hkv, D)
    scale = D**-0.5
    K_tot = budget * kp + kp
    outs = []
    for s in range(0, T, q_chunk):
        e = min(s + q_chunk, T)
        C = e - s
        t_idx = mx.arange(s, e, dtype=mx.int32)
        nvis = (t_idx + 1) // kp
        sb = sel[:, s:e, :].astype(mx.int32)
        vb = sb < nvis[None, :, None]
        sb_safe = mx.where(vb, sb, 0)
        blk_pos = (sb_safe[..., None] * kp + offs).reshape(B, C, budget * kp)
        blk_valid = mx.broadcast_to(vb[..., None], (B, C, budget, kp)).reshape(B, C, budget * kp)

        tail_start = (t_idx // kp) * kp
        tail_raw = tail_start[:, None] + offs[None, :]
        tail_valid = (tail_raw <= t_idx[:, None]) & (tail_raw >= nvis[:, None] * kp)
        tail_pos = mx.broadcast_to(mx.where(tail_valid, tail_raw, 0)[None, :, :], (B, C, kp))
        tail_valid_b = mx.broadcast_to(tail_valid[None, :, :], (B, C, kp))

        k_idx = mx.concatenate([blk_pos, tail_pos], axis=-1)
        k_ok = mx.concatenate([blk_valid, tail_valid_b], axis=-1)
        flat_idx = (b_off + k_idx).reshape(-1)
        k_g = k_flat[flat_idx].reshape(B, C, K_tot, Hkv, D).transpose(0, 3, 1, 2, 4)  # [B, Hkv, C, K_tot, D]
        v_g = v_flat[flat_idx].reshape(B, C, K_tot, Hkv, D).transpose(0, 3, 1, 2, 4)
        qc = q5[:, :, :, s:e, :].transpose(0, 1, 3, 2, 4)  # [B, Hkv, C, g, D]
        sc = (qc @ k_g.swapaxes(-1, -2)) * scale
        sc = mx.where(k_ok[:, None, :, None, :], sc, -mx.inf)
        oc = mx.softmax(sc, axis=-1) @ v_g
        outs.append(oc.transpose(0, 1, 3, 2, 4).reshape(B, H, C, D))
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


class Forward:
    def __init__(self, model: Qwen4, chunk: int = CHUNK, checkpoint: bool = False, masked_max: int = MASKED_TRAIN_MAX):
        self.model = model
        self.chunk = chunk
        self.checkpoint = checkpoint
        self.masked_max = masked_max
        self.max_tokens = 1 << 20

    def _lora(self, fac: dict | None, scale: float, i: int, kind: str, x: mx.array) -> mx.array | None:
        f = fac.get(f"blk.{i}.{kind}.weight") if fac else None
        if f is None:
            return None
        return ((x @ f["A"].T) @ f["B"].T) * scale

    def _apply(self, L, fac, scale, i, kind, x):
        y = L[kind] @ x
        d = self._lora(fac, scale, i, kind, x)
        return y if d is None else y + d

    def _ple(self, L: dict, R: mx.array, e: mx.array, B: int, T: int) -> mx.array:
        """model.ple for B sequences from an empty context (the conv's history zero). R [B*T, hc, d]."""
        c = self.model.cfg
        N = B * T
        key = rms_norm((L["ple_key"] @ e).reshape(N, c.hc, c.d), None) * L["ple_norm_key"]
        query = rms_norm(R, None) * L["ple_norm_query"]
        s = (key * query).sum(-1) / math.sqrt(c.d)
        gate = mx.sigmoid(mx.sign(s) * mx.sqrt(mx.maximum(mx.abs(s), 1e-6)))
        value = L["ple_value"] @ e
        gated = gate[:, :, None] * value[:, None, :]
        cn = (rms_norm(gated, None) * L["ple_norm_conv"]).reshape(B, T, c.hc * c.d)
        w, K, dil = L["ple_conv1d"], c.ple_conv_kernel, c.ple_ngram
        H = (K - 1) * dil
        xx = mx.concatenate([mx.zeros((B, H, c.hc * c.d)), cn], axis=1)
        conv = 0
        for k in range(K):
            lag = (K - 1 - k) * dil
            conv = conv + xx[:, H - lag : H - lag + T] * w[:, k]
        return R + gated + M.nn_silu(conv).reshape(N, c.hc, c.d)

    def _linear(self, L, fac, scale, i, x, B, T):
        c = self.model.cfg
        nk, nv, D = c.lin_k_heads, c.lin_v_heads, c.lin_dim
        N = B * T
        kd = nk * D
        nq = 2 * kd + nv * D
        qkvz = L["attn_qkv_gate"] @ x
        qkv, z = qkvz[:, :nq], qkvz[:, nq:]
        d = self._lora(fac, scale, i, "attn_qkv_gate", x)
        if d is not None:
            qkv = qkv + d
        beta, g = M._beta_g(L["ssm_beta_alpha"] @ x, L["ssm_dt"], L["ssm_a"])
        w, K = L["ssm_conv1d"], c.conv_kernel
        xx = mx.concatenate([mx.zeros((B, K - 1, nq)), qkv.reshape(B, T, nq)], axis=1)
        conv = xx[:, 0:T] * w[:, 0]
        for k in range(1, K):
            conv = conv + xx[:, k : k + T] * w[:, k]
        conv = M.nn_silu(conv)
        q = M._l2(conv[..., :kd].reshape(B, T, nk, D))
        k = M._l2(conv[..., kd : 2 * kd].reshape(B, T, nk, D))
        v = conv[..., 2 * kd :].reshape(B, T, nv, D)
        o, _ = gated_delta_chunked(q, k, v, g.reshape(B, T, nv), beta.reshape(B, T, nv), chunk=self.chunk)
        o = M._norm_gate(o.reshape(N, nv, D), L["ssm_norm"], z.reshape(N, nv, D)).reshape(N, nv * D)
        return self._apply(L, fac, scale, i, "ssm_out", o)

    def _select_blocks(self, L: dict, x: mx.array, B: int, T: int, allow_eval: bool = False) -> mx.array:
        """Frozen sparse indexer block selection [B, T, budget] uint32, matching `model.py:sparse_attn`."""
        c = self.model.cfg
        kp = c.kpool
        budget = c.idx_top_k // kp
        nb = T // kp
        x_det = mx.stop_gradient(x)
        raw = (L["indexer.k_proj"] @ x_det).astype(mx.float32).reshape(B, T, c.idx_dim)
        blocks = raw[:, : nb * kp].reshape(B, nb, kp, c.idx_dim).mean(axis=2)  # [B, nb, idx_dim]
        pos_b = mx.arange(nb) * kp
        pos_t = mx.tile(mx.arange(T), B)
        qi = (L["indexer.q_proj"] @ x_det).reshape(B * T, c.idx_heads, c.idx_dim)
        qi = rope(rms_norm(qi, L["indexer.q_norm"]), pos_t, c.rope_dims, c.rope_base).reshape(B, T, c.idx_heads, c.idx_dim)
        rows = max(1, min(T, (1 << 26) // nb))
        if 64 < rows < T:
            rows = (rows // 64) * 64
        sels = []
        for b in range(B):
            pooled_b = rope(rms_norm(blocks[b], L["indexer.k_norm"])[:, None, :], pos_b, c.rope_dims, c.rope_base)[:, 0]
            parts = []
            for s in range(0, T, rows):
                e = min(s + rows, T)
                sc = K.index_scores_many(qi[b, s:e], pooled_b, nb, pos0=s, KPOOL=kp, fast=False)
                parts.append(K.top_blocks(sc, s, kp, budget))
                if allow_eval and rows < T:
                    mx.eval(parts[-1])
            sels.append(parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0))
        return mx.stop_gradient(mx.stack(sels, axis=0))

    def _sparse(self, L, fac, scale, i, x, B, T, sel: mx.array | None = None):
        c = self.model.cfg
        H, Hkv, D, kp = c.n_head, c.n_kv_head, c.head_dim, c.kpool
        N = B * T
        pos = mx.tile(mx.arange(T), B)
        qg = self._apply(L, fac, scale, i, "attn_q", x).reshape(N, H, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        q = rope(rms_norm(q, L["attn_q_norm"]), pos, c.rope_dims, c.rope_base)
        k = rope(rms_norm(self._apply(L, fac, scale, i, "attn_k", x).reshape(N, Hkv, D), L["attn_k_norm"]), pos, c.rope_dims, c.rope_base)
        v = self._apply(L, fac, scale, i, "attn_v", x).reshape(N, Hkv, D)
        q = q.reshape(B, T, H, D).transpose(0, 2, 1, 3)  # [B, H, T, D]
        k = k.reshape(B, T, Hkv, D).transpose(0, 2, 1, 3)  # [B, Hkv, T, D]
        v = v.reshape(B, T, Hkv, D).transpose(0, 2, 1, 3)
        budget = c.idx_top_k // kp
        if T // kp <= budget:
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask="causal")
        else:
            if sel is None:
                sel = self._select_blocks(L, x, B, T)
            if T <= self.masked_max:
                vis = mx.stack([M._visible(sel[b], 0, T, kp) for b in range(B)], axis=0)[:, None]
                mask = mx.where(vis, mx.array(0.0, dtype=mx.float32), mx.array(-mx.inf, dtype=mx.float32))
                o = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=mask)
            else:
                o = sparse_block_gather_attn(q, k, v, sel, kp)
        o = o.transpose(0, 2, 1, 3).reshape(N, H, D) * mx.sigmoid(gate)
        return self._apply(L, fac, scale, i, "attn_output", o.reshape(N, H * D))

    def _layer(self, i: int, L: dict, R: mx.array, fac: dict | None, scale: float, B: int, T: int,
               e: mx.array | None, pick: mx.array | None, sel: mx.array | None = None) -> mx.array:
        m, c = self.model, self.model.cfg
        if e is not None:
            R = self._ple(L, R, e, B, T)
        y, inj = m.hc_mix(R, L["hc_attn"])
        y = self._linear(L, fac, scale, i, y, B, T) if c.recurrent[i] else self._sparse(L, fac, scale, i, y, B, T, sel=sel)
        R = m.hc_combine(R, y, inj)
        y, inj = m.hc_mix(R, L["hc_ffn"])
        return m.hc_combine(R, m.moe(L, y, pick=pick, diff=True), inj)

    def residual(self, tokens: list[list[int]], fac: dict | None = None, scale: float = 1.0,
                 picks: list | None = None, sels: list | None = None) -> mx.array:
        """The residual streams after the last layer [B * T, hc, d] for B sequences of T tokens each.
        picks: a list that is filled with each layer's choice of experts if empty, and gives them if not (the loss is
        then smooth in the factors: a token's experts changing is a jump).
        sels: optional list parallel to `picks` holding frozen sparse-indexer block picks per layer for T > 2,051."""
        m, c = self.model, self.model.cfg
        B, T = len(tokens), len(tokens[0])
        assert all(len(t) == T for t in tokens) and T <= self.max_tokens, (T, self.max_tokens)
        N = B * T
        need_sparse = T // c.kpool > c.idx_top_k // c.kpool
        x = m.w.tok_embd.rows(mx.array([t for seq in tokens for t in seq]))
        R = mx.broadcast_to(x[:, None, :], (N, c.hc, c.d))
        for i, L in enumerate(m.w.layers):
            e = m.ple_embed(np.concatenate([m.ple_rows_of(list(seq), 0, T) for seq in tokens])) if i == c.ple_layer else None
            fill_pick = picks is not None and len(picks) <= i
            fill_sel = sels is not None and len(sels) <= i
            if fill_pick or fill_sel:
                if e is not None:
                    R = self._ple(L, R, e, B, T)
                y, inj = m.hc_mix(R, L["hc_attn"])
                if c.recurrent[i]:
                    if fill_sel:
                        sels.append(None)
                    y = self._linear(L, fac, scale, i, y, B, T)
                else:
                    if fill_sel:
                        s_i = self._select_blocks(L, y, B, T, allow_eval=True) if need_sparse else None
                        if s_i is not None:
                            mx.eval(s_i)
                        sels.append(s_i)
                    sel_i = sels[i] if sels is not None else None
                    y = self._sparse(L, fac, scale, i, y, B, T, sel=sel_i)
                R = m.hc_combine(R, y, inj)
                y, inj = m.hc_mix(R, L["hc_ffn"])
                if fill_pick:
                    out_moe = m.moe(L, y, tap=lambda p, idx: picks.append(idx), diff=True)
                    mx.eval(picks[i])
                    R = m.hc_combine(R, out_moe, inj)
                else:
                    pick_i = picks[i] if picks is not None else None
                    R = m.hc_combine(R, m.moe(L, y, pick=pick_i, diff=True), inj)
                continue
            pick = picks[i] if picks is not None else None
            sel = sels[i] if sels is not None else None
            if self.checkpoint and fac is not None:
                kinds = ("attn_qkv_gate", "ssm_out") if c.recurrent[i] else ("attn_q", "attn_k", "attn_v", "attn_output")
                fac_i = {f"blk.{i}.{k}.weight": fac[f"blk.{i}.{k}.weight"] for k in kinds if f"blk.{i}.{k}.weight" in fac}
                if fac_i:
                    R = mx.checkpoint(lambda r, f, _i=i, _L=L, _e=e, _p=pick, _s=sel: self._layer(_i, _L, r, f, scale, B, T, _e, _p, _s))(R, fac_i)
                else:
                    R = mx.checkpoint(lambda r, _i=i, _L=L, _e=e, _p=pick, _s=sel: self._layer(_i, _L, r, None, scale, B, T, _e, _p, _s))(R)
            else:
                R = self._layer(i, L, R, fac, scale, B, T, e, pick, sel)
        return R

    def hidden(self, tokens: list[list[int]], fac: dict | None = None, scale: float = 1.0,
               picks: list | None = None, sels: list | None = None) -> mx.array:
        """The final pre-head hidden states `[B, T, d]`."""
        h, _ = self.model.hc_mix(self.residual(tokens, fac, scale, picks, sels), self.model.w.out_hc)
        return h.reshape(len(tokens), len(tokens[0]), -1)

    def logits(self, tokens: list[list[int]], fac: dict | None = None, scale: float = 1.0,
               picks: list | None = None, sels: list | None = None) -> mx.array:
        """[B, T, vocab]."""
        h = self.hidden(tokens, fac, scale, picks, sels)
        B, T, d = h.shape
        return (self.model.w.output @ h.reshape(B * T, d)).reshape(B, T, -1)


# --------------------------------------------------------------------------- losses, and factors in and out


def log_probs(logits: mx.array) -> mx.array:
    lg = logits.astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def next_token_loss(fwd: Forward, tokens: list[list[int]], mask: mx.array, fac: dict | None, scale: float = 1.0,
                    chunk: int = LOSS_CHUNK, picks: list | None = None, sels: list | None = None) -> mx.array:
    """-log p of each next token, averaged where mask [B, T - 1] is 1 (mask[b, t]: token t + 1 of sequence b counts).
    Projects the output head in checkpointed slices of `chunk` tokens so peak memory stays bounded at long T."""
    h = fwd.hidden([s[:-1] for s in tokens], fac, scale, picks, sels)
    hf = h.reshape(-1, h.shape[-1])
    tgt = mx.array([s[1:] for s in tokens]).reshape(-1)
    mf = mask.reshape(-1).astype(mx.float32)
    N = hf.shape[0]
    out_w = fwd.model.w.output
    if chunk <= 0 or N <= chunk:
        lp = log_probs(out_w @ hf)
        nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
        return (nll * mf).sum() / mf.sum()

    total = mx.array(0.0, dtype=mx.float32)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        tc, mc = tgt[s:e], mf[s:e]

        def chunk_sum(hc: mx.array, _tc=tc, _mc=mc) -> mx.array:
            lp = log_probs(out_w @ hc)
            nll = -mx.take_along_axis(lp, _tc[:, None], axis=-1)[:, 0]
            return (nll * _mc).sum()

        c_fn = mx.checkpoint(chunk_sum) if (fwd.checkpoint and fac is not None) else chunk_sum
        total = total + c_fn(hf[s:e])
    return total / mf.sum()


def kl_to(base_lp: mx.array, fwd: Forward, tokens: list[list[int]], mask: mx.array, fac: dict, scale: float = 1.0) -> mx.array:
    """KL(base || with the factors) per token, averaged where mask [B, T] is 1. base_lp: `log_probs` of the pass
    without factors on the same tokens."""
    lp = log_probs(fwd.logits(tokens, fac, scale))
    kl = (mx.exp(base_lp) * (base_lp - lp)).sum(-1)
    return (kl * mask).sum() / mask.sum()


def chunked_kl_to(base_h: mx.array, fwd: Forward, tokens: list[list[int]], mask: mx.array, fac: dict, scale: float = 1.0,
                  chunk: int = LOSS_CHUNK, picks: list | None = None, sels: list | None = None) -> mx.array:
    """Chunked KL(base || with the factors) taking `base_h = stop_gradient(fwd.hidden(tokens))` `[B, T, d]`
    instead of materializing full `[B, T, vocab]` base log-probabilities."""
    h = fwd.hidden(tokens, fac, scale, picks, sels)
    hf = h.reshape(-1, h.shape[-1])
    bf = mx.stop_gradient(base_h).reshape(-1, base_h.shape[-1])
    mf = mask.reshape(-1).astype(mx.float32)
    N = hf.shape[0]
    out_w = fwd.model.w.output

    if chunk <= 0 or N <= chunk:
        blp = mx.stop_gradient(log_probs(out_w @ bf))
        lp = log_probs(out_w @ hf)
        return ((mx.exp(blp) * (blp - lp)).sum(-1) * mf).sum() / mf.sum()
    total = mx.array(0.0, dtype=mx.float32)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        bc, mc = bf[s:e], mf[s:e]

        def chunk_sum(hc: mx.array, _bc=bc, _mc=mc) -> mx.array:
            blp = mx.stop_gradient(log_probs(out_w @ _bc))
            lp = log_probs(out_w @ hc)
            return ((mx.exp(blp) * (blp - lp)).sum(-1) * _mc).sum()

        c_fn = mx.checkpoint(chunk_sum) if (fwd.checkpoint and fac is not None) else chunk_sum
        total = total + c_fn(hf[s:e])
    return total / mf.sum()


def factors_of(lora) -> dict:
    """A `lora.Lora`'s factors as `Forward` takes them (its scale is `lora.scale`)."""
    return {n: dict(zip("AB", map(mx.array, lora.factors(n)))) for n in lora.targets}


def save(path, fac: dict, alpha: float, meta: dict | None = None):
    """Write factors as the adapter `--lora` reads (lora.save), at scale alpha / rank."""
    from .lora import save as write

    return write(path, {n: (np.array(f["A"]), np.array(f["B"])) for n, f in fac.items()}, alpha, meta)
