"""DFlash2, a block drafter for Qwen4 (an experiment; `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0).

Where the MTP block guesses one token after another, this small model (5 layers, 395M weights) guesses the next
seven at once. It never reads the conversation's tokens: for every token the main model has taken in, it is
handed the main model's residual after layers 19, 23, 27, 31 and 35 (`taps`), which it turns into keys and
values for its own attention (`context`). A block is the last chosen token (the anchor) and seven mask tokens,
embedded with the main model's table; after its five layers the main model's output head scores each mask
slot, the best sixteen tokens of each slot are kept, and a small pairwise table (the selector) walks the slots
in order, choosing each token given the one chosen before it (`propose`). The main model then checks
[anchor, d1..d7] in one pass, as it checks MTP's drafts.

The forward pass follows SGLang's serving code (sgl-project/sglang at c19e9c7d, `srt/models/dflash.py`) and
SpecForge's trainer. One thing is not in either: how Qwen4's four residual streams become the one vector a tap
is. `tests/qwen4_dflash.py taps` measures the candidates; `TAP` is the one that drafts.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()

from . import kernels_step as K

EPS = 1e-6
DEFAULT_DIR = Path.home() / "models" / "qwen4" / "dflash2"
TAP = "mix"  # a tap = what the layer after it reads of the four residual streams (`tap_of`)


def find() -> Path | None:
    return DEFAULT_DIR if (DEFAULT_DIR / "model.safetensors").exists() else None


def rms(x: mx.array, w: mx.array) -> mx.array:
    return mx.fast.rms_norm(x, w, EPS)


def tap_of(model, k: int, R: mx.array, how: str = TAP) -> mx.array:
    """The residual streams R [T, hc, d] after layer k -> the tap [T, d].

    "mix"  what layer k + 1's attention reads of them: each stream normed, gated, and the four averaged
           (`Qwen4.hc_mix` with that layer's mixer). The one that drafts: 4.0 tokens a pass on the test prompts.
    "mean" the plain mean of the streams (2.8 tokens a pass); "nmean" the mean of the normed streams, ungated;
    "out"  the streams through the model's last mixer, the one before the output head; "s0".."s3" one stream.
    """
    R = R.astype(mx.float32)
    if how == "mix":
        return model.hc_mix(R, model.w.layers[k + 1]["hc_attn"])[0]
    if how == "out":
        return model.hc_mix(R, model.w.out_hc)[0]
    if how == "nmean":
        return (R * mx.rsqrt((R * R).mean(axis=-1, keepdims=True) + EPS) * model.w.layers[k + 1]["hc_attn"]["norm"]).mean(axis=1)
    if how == "mean":
        return R.mean(axis=1)
    return R[:, int(how[1:])]


@dataclass
class _Conv:
    base: mx.array  # [side, tap, d]
    proj: object  # K.BF or Q8 [side * tap * groups, d]


@dataclass
class _Layer:
    """The matrices as BF16 (`K.BF`, read by `K.matvec`) or Q8_0 (`Q8`, read by `mx.quantized_matmul`); norms in float32."""

    in_norm: mx.array
    post_norm: mx.array
    q: object
    k: object
    v: object
    o: object
    q_norm: mx.array
    k_norm: mx.array
    gate: object
    up: object
    down: object
    attn_conv: _Conv
    mlp_conv: _Conv
    kv32: mx.array | None  # [k ; v] in float32 when BF16, for a prompt's worth of context at once
    qkv: object = None  # fused [q; k; v] Q8 when q8=True
    gu: object = None  # fused [gate; up] Q8 when q8=True
    kv: object = None  # fused [k; v] Q8 when q8=True (slices qkv with zero extra bytes)


class Taps:
    """Set as `model.tap` for a prompt pass: keeps the residual streams after the layers asked for, a dict
    {layer: [T, hc, d]} per pass in `passes`."""

    def __init__(self, layers):
        self.layers, self.got, self.passes = set(layers), {}, []

    def router(self, i, probs, idx) -> None:
        pass

    def residual(self, i: int, R: mx.array) -> None:
        if i in self.layers:
            self.got[i] = R

    def end(self, T: int) -> None:
        mx.eval(list(self.got.values()))
        self.passes.append(self.got)
        self.got = {}


class DFlash2:
    def __init__(self, path: Path | str = DEFAULT_DIR, q8: bool = False):
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        d = cfg["dflash_config"]
        assert cfg["architectures"] == ["DFlash2DraftModel"] and cfg["is_causal"] and not cfg.get("use_gemma_norm") and d["attention_mode"] == "gqa"
        assert d.get("final_logit_softcapping") is None and d.get("output_multiplier", 1.0) == 1.0 and d.get("attention_value_scale") is None
        self.q8 = q8
        self.taps = tuple(d["target_layer_ids"])
        self.block, self.mask_id = d["block_size"], d["mask_token_id"]
        self.top_k, self.window, self.group = d["selector_top_k"], cfg["sliding_window"], d["conv_group_size"]
        self.H, self.HKV, self.DH, self.d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["hidden_size"]
        w = mx.load(str(path / "model.safetensors"))
        if q8:
            from .model import Q8, quantize_q8

        arrs = []

        def f(name):  # a small tensor, in float32
            arrs.append(w[name].astype(mx.float32))
            return arrs[-1]

        def q8_arr(mat):
            assert mat.dtype == mx.bfloat16, mat.dtype
            q = quantize_q8(mat)
            arrs.extend((q.w, q.scales, q.biases))
            return q

        def m(name):  # a matrix, as the kernels read BF16 (or Q8 when q8=True)
            if q8:
                return q8_arr(w[name])
            assert w[name].dtype == mx.bfloat16, w[name].dtype
            arrs.append(w[name].view(mx.uint16))
            return K.BF(arrs[-1])

        def conv(p):
            return _Conv(f(p + ".base_kernel"), m(p + ".kernel_projection.weight"))

        if q8:
            self.fc = q8_arr(w["fc.weight"])
            self.fc32 = None
        else:
            self.fc, self.fc32 = m("fc.weight"), f("fc.weight")
        self.hidden_norm, self.norm = f("hidden_norm.weight"), f("norm.weight")
        self.layers = []
        for i in range(cfg["num_hidden_layers"]):
            p = f"layers.{i}."
            if q8:
                qkv = q8_arr(mx.concatenate([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"], w[p + "self_attn.v_proj.weight"]]))
                q_rows = self.H * self.DH
                kv = Q8(qkv.w[q_rows:], qkv.scales[q_rows:], qkv.biases[q_rows:])  # shares buffers with qkv
                gu = q8_arr(mx.concatenate([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]]))
                self.layers.append(_Layer(f(p + "input_layernorm.weight"), f(p + "post_attention_layernorm.weight"),
                                          None, None, None, m(p + "self_attn.o_proj.weight"),
                                          f(p + "self_attn.q_norm.weight"), f(p + "self_attn.k_norm.weight"),
                                          None, None, m(p + "mlp.down_proj.weight"),
                                          conv(p + "attention_conv"), conv(p + "mlp_conv"), None, qkv=qkv, gu=gu, kv=kv))
            else:
                km, vm = m(p + "self_attn.k_proj.weight"), m(p + "self_attn.v_proj.weight")
                kv32 = mx.concatenate([f(p + "self_attn.k_proj.weight"), f(p + "self_attn.v_proj.weight")])
                arrs.append(kv32)
                self.layers.append(_Layer(f(p + "input_layernorm.weight"), f(p + "post_attention_layernorm.weight"),
                                          m(p + "self_attn.q_proj.weight"), km, vm,
                                          m(p + "self_attn.o_proj.weight"), f(p + "self_attn.q_norm.weight"), f(p + "self_attn.k_norm.weight"),
                                          m(p + "mlp.gate_proj.weight"), m(p + "mlp.up_proj.weight"), m(p + "mlp.down_proj.weight"),
                                          conv(p + "attention_conv"), conv(p + "mlp_conv"), kv32))
        self.hp = f("candidate_selector.hidden_projection.weight")
        self.A = w["candidate_selector.predecessor_codebook"]  # rows: the token chosen before (BF16; a few rows are read a pass)
        self.B = w["candidate_selector.successor_codebook"]  # rows: the candidate
        self.inv_freq = cfg["rope_theta"] ** (-mx.arange(0, self.DH, 2, dtype=mx.float32) / self.DH)
        arrs += [self.A, self.B, self.inv_freq]
        mx.eval(arrs)
        self.nbytes = sum(a.nbytes for a in arrs)

    # --- pieces -------------------------------------------------------------

    @staticmethod
    def _qmm(mat, x: mx.array) -> mx.array:
        """Q8_0 matrix-vector/matrix product on float16 inputs (Apple Silicon matrix-unit path)."""
        xh = x if x.dtype == mx.float16 else x.astype(mx.float16)
        return mx.quantized_matmul(xh, mat.w, mat.scales, mat.biases, transpose=True, group_size=32, bits=8)

    @staticmethod
    def _apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        a, b = mx.split(x, 2, axis=-1)
        return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)

    def rope(self, x: mx.array, pos: mx.array) -> mx.array:
        """x [n, heads, DH] turned to positions pos [n]: every pair (i, i + DH/2), the whole head."""
        ang = pos.astype(mx.float32)[:, None] * self.inv_freq
        return self._apply_rope(x, mx.cos(ang)[:, None, :], mx.sin(ang)[:, None, :])

    def _conv_batched(self, x: mx.array, delta: mx.array, base: mx.array) -> mx.array:
        """Batched block conv with strict lane isolation (slot 0 of every lane sees prev = 0).
        x [B, block, d]; delta [B, block, tap, groups]; base [tap, d]."""
        coef = base[None, None] + mx.repeat(delta, self.group, axis=-1)
        prev = mx.concatenate([mx.zeros_like(x[:, :1, :]), x[:, :-1, :]], axis=1)
        return coef[:, :, 0] * x + coef[:, :, 1] * prev

    def _conv_in_batched(self, C: _Conv, u: mx.array):
        """Pre-sublayer conv and post-sublayer kernel deltas for batched u [B, block, d]."""
        B, blk, d = u.shape
        u2 = u.reshape(B * blk, d)
        dl = (self._qmm(C.proj, u2).astype(mx.float32) if self.q8 else K.matvec([C.proj], u2)).reshape(B, blk, 2, 2, d // self.group)
        return self._conv_batched(u, dl[:, :, 0], C.base[0]), dl[:, :, 1]

    def _context_at(self, F: mx.array, pos: mx.array, dtype: mx.Dtype | None = None) -> list[mx.array]:
        """Taps F [N, 5 * d] at positions pos [N] int32 -> flat [k0, v0, ..., k_{L-1}, v_{L-1}], each [HKV, N, DH]."""
        n = self.HKV * self.DH
        out_dt = dtype if dtype is not None else (mx.float16 if self.q8 else mx.float32)
        ang = pos.astype(mx.float32)[:, None] * self.inv_freq
        cos, sin = mx.cos(ang)[:, None, :], mx.sin(ang)[:, None, :]
        flat = []
        if self.q8:
            C = rms(self._qmm(self.fc, F).astype(mx.float32), self.hidden_norm)
            C16 = C.astype(mx.float16)
            for L in self.layers:
                kv = self._qmm(L.kv, C16)
                k = self._apply_rope(rms(kv[:, :n].astype(mx.float32).reshape(-1, self.HKV, self.DH), L.k_norm), cos, sin)
                v = kv[:, n:].reshape(-1, self.HKV, self.DH)
                flat.append(k.astype(out_dt).transpose(1, 0, 2))
                flat.append((v if v.dtype == out_dt else v.astype(out_dt)).transpose(1, 0, 2))
        else:
            N = F.shape[0]
            F32 = F if F.dtype == mx.float32 else F.astype(mx.float32)
            few = N <= 16  # a pass's new tokens: the kernels; a prompt: MLX's products
            C = rms(K.matvec([self.fc], F32) if few else F32 @ self.fc32.T, self.hidden_norm)
            kv = K.matvec([x for L in self.layers for x in (L.k, L.v)], C) if few else mx.concatenate([C @ L.kv32.T for L in self.layers], axis=-1)
            for i, L in enumerate(self.layers):
                k = self._apply_rope(rms(kv[:, 2 * i * n : (2 * i + 1) * n].reshape(N, self.HKV, self.DH), L.k_norm), cos, sin)
                v = kv[:, (2 * i + 1) * n : (2 * i + 2) * n].reshape(N, self.HKV, self.DH)
                flat.append((k if k.dtype == out_dt else k.astype(out_dt)).transpose(1, 0, 2))
                flat.append((v if v.dtype == out_dt else v.astype(out_dt)).transpose(1, 0, 2))
        return flat

    def _context_gnd(self, F: mx.array, pos0, dtype: mx.Dtype | None = None) -> list[mx.array]:
        """Taps F [N, 5 * d] at positions pos0.. -> flat [k0, v0, ..., k_{L-1}, v_{L-1}], each [HKV, N, DH]."""
        return self._context_at(F, pos0 + mx.arange(F.shape[0], dtype=mx.int32), dtype)

    def context(self, F: mx.array, pos0: int) -> list:
        """The main model's taps F [N, 5 * d] of positions pos0.. as each layer's keys and values, (K, V) [N, HKV, DH]."""
        flat = self._context_gnd(F, pos0)
        return [(flat[2 * i].transpose(1, 0, 2), flat[2 * i + 1].transpose(1, 0, 2)) for i in range(len(self.layers))]

    def mask(self, n_ctx: int, L: int) -> mx.array:
        """What block row i (position L + i) may see of n_ctx context rows (positions L - n_ctx .. L - 1) and the
        block's own rows: [B, n_ctx + B], 0 or -inf. Causal, and no further back than `window` positions."""
        B = self.block
        q = L + np.arange(B)[:, None]
        k = np.concatenate([np.arange(L - n_ctx, L), L + np.arange(B)])[None]
        ok = (k <= q) & (q - k < self.window) & (k >= 0)
        return mx.array(np.where(ok, 0.0, -np.inf).astype(np.float32))

    def _hidden_batched(self, x: mx.array, pos: mx.array, layer_ctxs: list, masks: mx.array) -> mx.array:
        """Batched 5-layer pass sharing all weight reads across B lanes, with strict per-lane conv & SDPA.
        x [B, block, d] f32; pos [B, block] i32; layer_ctxs: per-layer ([cK_0..], [cV_0..]) each [G, W, DH];
        masks [B, 1, block, W + block] bool."""
        B, blk, d = x.shape
        H, G, DH, M = self.H, self.HKV, self.DH, B * blk
        scale = DH**-0.5
        ang = pos.astype(mx.float32)[..., None] * self.inv_freq
        cos, sin = mx.cos(ang)[:, :, None, :], mx.sin(ang)[:, :, None, :]
        sdpa_dt = layer_ctxs[0][0][0].dtype
        for L, (cKs, cVs) in zip(self.layers, layer_ctxs):
            u, d_out = self._conv_in_batched(L.attn_conv, rms(x, L.in_norm))
            u2 = u.reshape(M, d)
            qkv = self._qmm(L.qkv, u2) if self.q8 else K.matvec([L.q, L.k, L.v], u2)
            q = self._apply_rope(rms(qkv[:, : H * DH].astype(mx.float32).reshape(B, blk, H, DH), L.q_norm), cos, sin)
            k = self._apply_rope(rms(qkv[:, H * DH : (H + G) * DH].astype(mx.float32).reshape(B, blk, G, DH), L.k_norm), cos, sin)
            v = qkv[:, (H + G) * DH :].reshape(B, blk, G, DH)
            q_s = (q if q.dtype == sdpa_dt else q.astype(sdpa_dt)).transpose(0, 2, 1, 3)  # [B, H, blk, DH]
            k_s = (k if k.dtype == sdpa_dt else k.astype(sdpa_dt)).transpose(0, 2, 1, 3)  # [B, G, blk, DH]
            v_s = (v if v.dtype == sdpa_dt else v.astype(sdpa_dt)).transpose(0, 2, 1, 3)  # [B, G, blk, DH]
            aos = []
            for b in range(B):
                keys_b = mx.concatenate([cKs[b], k_s[b]], axis=1)[None]
                vals_b = mx.concatenate([cVs[b], v_s[b]], axis=1)[None]
                aos.append(mx.fast.scaled_dot_product_attention(q_s[b : b + 1], keys_b, vals_b, scale=scale, mask=masks[b : b + 1]))
            ao = (aos[0] if B == 1 else mx.concatenate(aos, axis=0)).transpose(0, 2, 1, 3).reshape(M, H * DH)
            if self.q8:
                a = self._qmm(L.o, ao).astype(mx.float32)
            else:
                a = K.matvec([L.o], ao.astype(mx.float32) if ao.dtype != mx.float32 else ao)
            x = x + self._conv_batched(a.reshape(B, blk, d), d_out, L.attn_conv.base[1])
            u, d_out = self._conv_in_batched(L.mlp_conv, rms(x, L.post_norm))
            u2 = u.reshape(M, d)
            if self.q8:
                gu = self._qmm(L.gu, u2)
                mid = gu.shape[1] // 2
                g = gu[:, :mid].astype(mx.float32)
                # exact power-of-2 prescale keeps SwiGLU -> down_proj well inside float16 range on extreme activations
                act = (g * mx.sigmoid(g) * gu[:, mid:].astype(mx.float32) * 0.03125).astype(mx.float16)
                m = self._qmm(L.down, act).astype(mx.float32) * 32.0
            else:
                gu = K.matvec([L.gate, L.up], u2)
                mid = gu.shape[1] // 2
                g, up = gu[:, :mid], gu[:, mid:]
                m = K.matvec([L.down], g * mx.sigmoid(g) * up)
            x = x + self._conv_batched(m.reshape(B, blk, d), d_out, L.mlp_conv.base[1])
        return rms(x, self.norm)

    def hidden(self, x: mx.array, pos: mx.array, ctx: list, mask: mx.array) -> mx.array:
        """The block through the five layers and the last norm. x [B, d] (anchor, then masks); pos [B];
        ctx: per layer (K, V) [n_ctx, HKV, DH]; mask [B, n_ctx + B]."""
        layer_ctxs = [([cK.transpose(1, 0, 2)], [cV.transpose(1, 0, 2)]) for cK, cV in ctx]
        bmask = (mask if mask.dtype == mx.bool_ else (mask == 0))[None, None, :, :]
        return self._hidden_batched(x[None], pos[None], layer_ctxs, bmask)[0]

    def lattice_batched(self, h: mx.array, anchors: mx.array, head) -> tuple[mx.array, mx.array]:
        """Batched slot candidates and selector scores. h [B, block, d]; anchors [B];
        head: [B * E, d] -> logits [B * E, vocab] (f16 or f32).
        Returns cand [B, E, top_k] and score [B, E, top_k, top_k] (f32)."""
        B, blk, d = h.shape
        E = blk - 1
        hs = h[:, 1:, :]
        U = head(hs.reshape(B * E, d))
        k, BE, n, ch = self.top_k, B * E, U.shape[1], 128
        # the k likeliest of the vocabulary: they lie in the k chunks with the largest maxima, so only those are sorted
        if n <= k * ch:
            j = mx.argpartition(-U, k - 1, axis=-1)[:, :k]
            cand, unary = j, mx.take_along_axis(U, j, axis=-1)
        else:
            Up = (mx.concatenate([U, mx.full((BE, -n % ch), -mx.inf, dtype=U.dtype)], axis=1) if n % ch else U).reshape(BE, -1, ch)
            top = mx.argpartition(-Up.max(axis=-1), k - 1, axis=-1)[:, :k]
            sub = mx.take_along_axis(Up, top[:, :, None], axis=1).reshape(BE, k * ch)
            j = mx.argpartition(-sub, k - 1, axis=-1)[:, :k]
            cand, unary = mx.take_along_axis(top, j // ch, axis=-1) * ch + j % ch, mx.take_along_axis(sub, j, axis=-1)
        unary = unary.astype(mx.float32)
        order = mx.argsort(-unary, axis=-1)
        cand = mx.take_along_axis(cand, order, axis=-1).reshape(B, E, k)
        unary = mx.take_along_axis(unary, order, axis=-1).reshape(B, E, k)
        pred = mx.concatenate([mx.broadcast_to(anchors.reshape(B, 1, 1).astype(cand.dtype), (B, 1, k)), cand[:, :-1, :]], axis=1)
        left = self.A[pred].astype(mx.float32) * (hs @ self.hp.T)[:, :, None, :]  # [B, E, p, r]
        return cand, unary[:, :, None, :] + left @ self.B[cand].astype(mx.float32).transpose(0, 1, 3, 2)

    def lattice(self, h: mx.array, anchor: mx.array, head) -> tuple[mx.array, mx.array]:
        """The slots' candidates and their scores. h [B, d] from `hidden`; anchor [1] the block's first token;
        head: [n, d] -> logits [n, vocab] (the main model's output head).
        Returns cand [B - 1, top_k] (each slot's likeliest tokens, best first) and score [B - 1, top_k, top_k]:
        score[e, p, c] is candidate c of slot e when the slot before chose its candidate p (slot 0: any p, the
        anchor comes before it)."""
        cand, score = self.lattice_batched(h[None], anchor.reshape(1), head)
        return cand[0], score[0]

    @staticmethod
    def walk(cand: np.ndarray, score: np.ndarray) -> tuple[list[int], list[float]]:
        """The drafts, slot after slot (each the best candidate given the one chosen before), and how sure the
        selector is of each (its probability among the slot's candidates)."""
        out, sure, p = [], [], 0
        for e in range(cand.shape[0]):
            s = score[e, p]
            p = int(s.argmax())
            z = np.exp(s - s.max())
            out.append(int(cand[e, p]))
            sure.append(float(z[p] / z.sum()))
        return out, sure

    def draft(self, model, anchor: int, L: int, ctx: list) -> tuple[list[int], list[float]]:
        """Seven guesses for positions L + 1 .. after `anchor` at position L. ctx: per layer (K, V) of the positions
        before L (the last `window` of them are enough)."""
        n = ctx[0][0].shape[0]
        ids = mx.array([anchor] + [self.mask_id] * (self.block - 1), dtype=mx.uint32)
        x = model.w.tok_embd.rows(ids).astype(mx.float32)
        h = self.hidden(x, mx.arange(L, L + self.block), ctx, self.mask(n, L))
        cand, score = self.lattice(h, ids[:1], lambda hs: model.w.output @ hs)
        mx.eval(cand, score)  # (eager: `Drafting` is the traced form)
        return self.walk(np.array(cand), np.array(score))


class Drafting:
    """One conversation's side of the drafter: each layer's keys and values for the last `window` positions the
    main model has taken in, held in a fixed-size float16 ring buffer so the block pass is traced once."""

    def __init__(self, D: DFlash2, stepper, use_draft_vocab: bool = True):
        self.D = D
        self.runner = DFlashRunner(D, stepper, min_sure=0.0)
        if not use_draft_vocab:
            self.runner.set_vocab(None)
        self.state = self.runner.new_state()

    @property
    def ctx(self):
        return self.state.ctx

    @property
    def n(self) -> int:
        return self.state.n

    @property
    def seconds(self) -> float:
        return self.runner.seconds

    def extend(self, F: mx.array) -> None:
        """Take in the taps F [N, 5 * d] of the next N positions (lazily: evaluated with the next draft)."""
        self.runner.extend(self.state, F, lazy=True)

    def draft(self, anchor: int) -> tuple[list[int], list[float]]:
        """Seven guesses for what follows `anchor` (the next token, not yet fed to the main model), and the
        selector's confidence in each."""
        t0 = time.perf_counter()
        D, st = self.D, self.state
        if st.buf_n:
            self.runner.extend_many([st], mode="lazy")
        ids = mx.array([[anchor] + [D.mask_id] * (D.block - 1)], dtype=mx.uint32)
        L_arr = mx.array([st.n], dtype=mx.int32)
        cand, score = self.runner._fn_for(1)(ids, L_arr, *st.ctx)
        mx.eval(cand, score, *st.ctx)
        st.pending = 0
        out = D.walk(np.array(cand[0]), np.array(score[0]))
        self.runner.seconds += time.perf_counter() - t0
        return out

    def close(self) -> None:
        self.runner.close()


@dataclass
class DFlashState:
    """One conversation's sliding-window DFlash2 context: 2 * n_layers float16 ring buffers of shape [HKV, W, DH]
    (`W = window`, SDPA-native head-first layout). Copy-on-write via MLX refcount lets `Session.fork` / `snapshot`
    share `ctx` zero-copy while sole owners update in place.

    `n` is always the logical position (`cache.pos == ctx_n + buf_n`); accepted decode taps are buffered in `buf`
    and batch-projected across lanes via `DFlashRunner.extend_many` right before drafting or at `BUF_FLUSH`."""

    ctx: tuple[mx.array, ...]
    n: int = 0
    pending: int = 0  # >0 when ctx has unevaluated or async_eval-scheduled updates
    buf: tuple[mx.array, ...] = ()
    buf_n: int = 0


class DFlashRunner:
    """Shared compiled DFlash2 drafter owned by a `Stepper`, serving any number of sessions via `DFlashState`."""

    LAZY_MAX = 4   # flush direct `extend()` calls after this many lazy steps
    BUF_FLUSH = 16  # batch-flush buffered decode taps across lanes once any lane reaches this many tokens
    BUF_MAX = 32   # standalone safety cap on un-flushed buffered tokens per session

    def __init__(self, D: DFlash2, stepper, min_sure: float = 0.5):
        assert all(stepper.cfg.recurrent[k + 1] for k in D.taps), "the step hands back a tap where the next layer's read is made: a recurrent layer"
        assert all(k + 1 != stepper.cfg.ple_layer for k in D.taps), "tapped layers cannot collide with ple_layer"
        self.D = D
        self.W = D.window
        self.min_sure = float(min_sure)
        self.tap_dtype = mx.float16 if D.q8 else mx.float32
        self.buf_flush = min(self.BUF_FLUSH, max(1, self.W // 2))
        self.buf_max = min(self.BUF_MAX, self.W)
        self._tok_embd = stepper.model.w.tok_embd
        self._out_m = stepper.model.w.output
        self._sw = stepper.sw
        self._zero_ctx = tuple(mx.zeros((D.HKV, self.W, D.DH), dtype=mx.float16) for _ in range(2 * len(D.layers)))
        mx.eval(self._zero_ctx)
        h = hashlib.sha256()
        for a in (D.hidden_norm, D.norm, D.hp):
            h.update(np.asarray(a, dtype=np.float32).tobytes())
        self.fingerprint = {
            "v": 2,
            "ctx": "f16",
            "taps": list(D.taps),
            "block": D.block,
            "window": D.window,
            "q8": bool(D.q8),
            "weights": h.hexdigest()[:16],
        }
        self.seconds = 0.0
        self.vocab = 0
        self._head_fn = None
        self._fns: dict[int, object] = {}
        self._extend_fns: dict[int, object] = {}
        self._proj_fns: dict[int, object] = {}
        self.set_vocab(stepper.draft_vocab)

    def set_vocab(self, n: int | None) -> None:
        """Restrict the drafter's head to the first `n` token ids (None or 0: full vocabulary)."""
        from .model import Q8

        out_rows = self._sw.output.shape[0]
        n = out_rows if not n else max(self.D.top_k, min(int(n), out_rows))
        if n == self.vocab and self._head_fn is not None:
            return
        self.vocab = n
        if isinstance(self._out_m, Q8):
            w, s, b = self._out_m.w[:n], self._out_m.scales[:n], self._out_m.biases[:n]
            self._head_fn = lambda hs, w=w, s=s, b=b: mx.quantized_matmul(
                hs if hs.dtype == mx.float16 else hs.astype(mx.float16), w, s, b, transpose=True, group_size=32, bits=8)
        else:
            out = self._sw.output
            head = out if n == out_rows else type(out)(*[a[:n] for a in out.arrays()])
            self._head_fn = lambda hs, h=head: K.matvec([h], hs)
        self._fns.clear()

    def _project(self, F: mx.array, pos: mx.array) -> tuple[mx.array, ...]:
        """Project batched taps `F [N, 5*d]` at positions `pos [N]` into 2*L `[HKV, N, DH]` float16 arrays."""
        N = F.shape[0]
        if N <= 64:
            fn = self._proj_fns.get(N)
            if fn is None:
                if len(self._proj_fns) >= 64:
                    self._proj_fns.clear()
                fn = self._proj_fns[N] = mx.compile(lambda x, p: tuple(self.D._context_at(x, p, mx.float16)))
            return fn(F, pos)
        return tuple(self.D._context_at(F, pos, mx.float16))

    def _extend_fn(self, N: int):
        fn = self._extend_fns.get(N)
        if fn is None:
            def step(F: mx.array, pos0: mx.array, head: mx.array, *old):
                flat = self.D._context_gnd(F, pos0, mx.float16)
                return tuple(mx.slice_update(o, a, head, axes=(1,)) for o, a in zip(old, flat))

            fn = self._extend_fns[N] = mx.compile(step)
        return fn

    def _fn_for(self, B: int):
        fn = self._fns.get(B)
        if fn is None:
            fn = self._fns[B] = mx.compile(lambda ids, L_arr, *flat_ctx, b=B: self._block_many(b, ids, L_arr, flat_ctx))
        return fn

    def new_state(self) -> DFlashState:
        return DFlashState(self._zero_ctx, 0, 0)

    def buffer(self, state: DFlashState, F: mx.array) -> None:
        """Buffer accepted raw taps `F [a, 5*d]` on `state` to be batch-projected across lanes in `extend_many`."""
        n = F.shape[0]
        if n == 0:
            return
        if F.dtype != self.tap_dtype:
            F = F.astype(self.tap_dtype)
        state.buf = state.buf + (F,)
        state.buf_n += n
        state.n += n
        if state.buf_n >= self.buf_max:
            self.extend_many([state], mode="async")

    def extend_many(self, states: list[DFlashState], mode: str = "lazy") -> None:
        """Batch-project buffered taps of all non-empty `states` in one weight read and scatter into each ring buffer.
        `mode`: 'lazy' (caller evals, e.g. draft_many), 'async' (mx.async_eval, non-blocking), or 'sync' (mx.eval)."""
        seen: set[int] = set()
        act: list[DFlashState] = []
        for st in states:
            if st.buf_n > 0 and id(st) not in seen:
                seen.add(id(st))
                act.append(st)
        if not act:
            return
        W = self.W
        if len(act) == 1:
            st = act[0]
            F_i = st.buf[0] if len(st.buf) == 1 else mx.concatenate(st.buf, axis=0)
            n_i = st.buf_n
            ctx_n = st.n - n_i
            if n_i > W:
                trim = n_i - W
                F_i = F_i[trim:]
                ctx_n += trim
                n_i = W
            head = ctx_n % W
            if n_i <= self.D.block and head + n_i <= W:
                old = st.ctx
                st.ctx = ()
                new_ctx = self._extend_fn(n_i)(F_i, mx.array([ctx_n], dtype=mx.int32), mx.array([head], dtype=mx.uint32), *old)
                del old
                st.ctx = new_ctx
                st.buf = ()
                st.buf_n = 0
                if mode == "sync":
                    mx.eval(*st.ctx)
                    st.pending = 0
                elif mode == "async":
                    mx.async_eval(*st.ctx)
                    st.pending = 1
                else:
                    st.pending += 1
                return
        f_parts: list[mx.array] = []
        pos_parts: list[np.ndarray] = []
        spans: list[tuple[int, int, int]] = []  # (offset, n_i, ctx_n)
        off = 0
        for st in act:
            F_i = st.buf[0] if len(st.buf) == 1 else mx.concatenate(st.buf, axis=0)
            n_i = st.buf_n
            ctx_n = st.n - n_i
            if n_i > W:
                trim = n_i - W
                F_i = F_i[trim:]
                ctx_n += trim
                n_i = W
            f_parts.append(F_i)
            pos_parts.append(np.arange(ctx_n, ctx_n + n_i, dtype=np.int32))
            spans.append((off, n_i, ctx_n))
            off += n_i
        F_all = f_parts[0] if len(f_parts) == 1 else mx.concatenate(f_parts, axis=0)
        pos_all = mx.array(pos_parts[0] if len(pos_parts) == 1 else np.concatenate(pos_parts), dtype=mx.int32)
        flat = self._project(F_all, pos_all)
        z_arr = mx.array([0], dtype=mx.uint32)
        single = len(act) == 1
        for st, (o_i, n_i, ctx_n) in zip(act, spans):
            head = ctx_n % W
            old = st.ctx
            st.ctx = ()  # drop extra owner so sole-owner `slice_update` mutates in place; shared snapshots CoW
            if n_i == W:
                if head == 0:
                    new_ctx = tuple(a if single else mx.contiguous(a[:, o_i : o_i + n_i, :]) for a in flat)
                else:
                    split = W - head
                    new_ctx = tuple(
                        mx.concatenate([a[:, o_i + split : o_i + n_i, :], a[:, o_i : o_i + split, :]], axis=1) for a in flat
                    )
            elif head + n_i <= W:
                h_arr = mx.array([head], dtype=mx.uint32)
                if single:
                    new_ctx = tuple(mx.slice_update(o, a, h_arr, axes=(1,)) for o, a in zip(old, flat))
                else:
                    new_ctx = tuple(mx.slice_update(o, a[:, o_i : o_i + n_i, :], h_arr, axes=(1,)) for o, a in zip(old, flat))
            else:
                n1 = W - head
                h_arr = mx.array([head], dtype=mx.uint32)
                if single:
                    new_ctx = tuple(
                        mx.slice_update(mx.slice_update(o, a[:, :n1, :], h_arr, axes=(1,)), a[:, n1:, :], z_arr, axes=(1,))
                        for o, a in zip(old, flat)
                    )
                else:
                    new_ctx = tuple(
                        mx.slice_update(
                            mx.slice_update(o, a[:, o_i : o_i + n1, :], h_arr, axes=(1,)),
                            a[:, o_i + n1 : o_i + n_i, :],
                            z_arr,
                            axes=(1,),
                        )
                        for o, a in zip(old, flat)
                    )
            del old
            st.ctx = new_ctx
            st.buf = ()
            st.buf_n = 0
        if mode == "sync":
            mx.eval(*(a for st in act for a in st.ctx))
            for st in act:
                st.pending = 0
        elif mode == "async":
            mx.async_eval(*(a for st in act for a in st.ctx))
            for st in act:
                st.pending = 1
        else:
            for st in act:
                st.pending += 1

    def extend(self, state: DFlashState, F: mx.array, skipped: int = 0, lazy: bool = True) -> None:
        """Ingest taps `F [N, len(taps) * d]` at positions `state.n + skipped ..` into `state`'s ring buffer."""
        W = self.W
        if state.buf_n > 0:
            if F.shape[0] >= W:
                state.buf = ()
                state.buf_n = 0
            elif skipped == 0:
                F_cur = F if F.dtype == self.tap_dtype else F.astype(self.tap_dtype)
                F = mx.concatenate([*state.buf, F_cur], axis=0)
                state.n -= state.buf_n
                state.buf = ()
                state.buf_n = 0
            else:
                self.extend_many([state], mode="lazy")
        extra = max(0, F.shape[0] - W)
        if extra:
            F = F[extra:]
            skipped += extra
        N = F.shape[0]
        if N == 0:
            state.n += skipped
            if not lazy and state.pending:
                mx.eval(*state.ctx)
                state.pending = 0
            return
        pos0 = state.n + skipped
        head = pos0 % W
        old = state.ctx
        state.ctx = ()  # drop extra owner so sole-owner `slice_update` mutates in place; shared snapshots CoW
        if N == W:
            flat = self.D._context_gnd(F, pos0, mx.float16)
            if head == 0:
                new_ctx = tuple(flat)
            else:
                split = W - head
                new_ctx = tuple(mx.concatenate([a[:, split:, :], a[:, :split, :]], axis=1) for a in flat)
        elif N <= self.D.block and head + N <= W:
            new_ctx = self._extend_fn(N)(F, mx.array([pos0], dtype=mx.int32), mx.array([head], dtype=mx.uint32), *old)
        else:
            flat = self.D._context_gnd(F, pos0, mx.float16)
            if head + N <= W:
                h_arr = mx.array([head], dtype=mx.uint32)
                new_ctx = tuple(mx.slice_update(o, a, h_arr, axes=(1,)) for o, a in zip(old, flat))
            else:
                n1 = W - head
                h_arr = mx.array([head], dtype=mx.uint32)
                z_arr = mx.array([0], dtype=mx.uint32)
                new_ctx = tuple(
                    mx.slice_update(mx.slice_update(o, a[:, :n1, :], h_arr, axes=(1,)), a[:, n1:, :], z_arr, axes=(1,))
                    for o, a in zip(old, flat)
                )
        del old
        state.ctx = new_ctx
        state.n += skipped + N
        state.pending += 1
        if not lazy or state.pending >= self.LAZY_MAX:
            mx.eval(*state.ctx)
            state.pending = 0

    def eval_state(self, state: DFlashState) -> None:
        if state.buf_n:
            self.extend_many([state], mode="sync")
        elif state.pending:
            mx.eval(*state.ctx)
            state.pending = 0

    def _block_many(self, B: int, ids: mx.array, L_arr: mx.array, flat_ctx: tuple):
        D, W = self.D, self.W
        blk, L_n = D.block, len(D.layers)
        s = mx.arange(W, dtype=mx.int32)[None, :]
        head = L_arr[:, None] % W
        delta = mx.where(s < head, head - s, W + head - s)
        slot_pos = L_arr[:, None] - delta
        pos = L_arr[:, None] + mx.arange(blk, dtype=mx.int32)[None, :]
        k_pos = mx.concatenate([slot_pos, pos], axis=1)[:, None, :]
        q_pos = pos[:, :, None]
        masks = ((k_pos <= q_pos) & ((q_pos - k_pos) < D.window) & (k_pos >= 0))[:, None, :, :]
        x = self._tok_embd.rows(ids.reshape(-1)).astype(mx.float32).reshape(B, blk, -1)
        layer_ctxs = [
            ([flat_ctx[b * 2 * L_n + 2 * i] for b in range(B)], [flat_ctx[b * 2 * L_n + 2 * i + 1] for b in range(B)])
            for i in range(L_n)
        ]
        h = D._hidden_batched(x, pos, layer_ctxs, masks)
        return D.lattice_batched(h, ids[:, 0], self._head_fn)

    MIN_VALID_MASS = 0.05  # stop constrained drafting when valid top-16 probability mass drops below this

    def _walk_greedy(self, cand: np.ndarray, score: np.ndarray, width: int, fsm=None, ban=None) -> list[int]:
        """Greedy lattice walk constrained by an optional `JsonFsm` and/or `ban` token set."""
        out, p_idx, prod = [], 0, 1.0
        spec_states = fsm.states if fsm is not None else None
        K = cand.shape[1]
        for e in range(width):
            if fsm is not None and fsm.is_done_states(spec_states):
                break
            c_ids = cand[e]
            raw = score[e, p_idx].astype(np.float64)
            valid = fsm.mask_np(spec_states)[c_ids].copy() if fsm is not None else np.ones(K, dtype=np.bool_)
            if ban:
                for j in range(K):
                    if int(c_ids[j]) in ban:
                        valid[j] = False
            if not valid.any():
                break
            raw_ex = np.exp(raw - raw.max())
            u_probs = raw_ex / raw_ex.sum()
            v_mass = float(u_probs[valid].sum())
            if v_mass < self.MIN_VALID_MASS:
                break
            c_e = float(u_probs[valid].max() / v_mass)
            if not (prod * c_e >= self.min_sure):
                break
            prod *= c_e
            v_idx = np.flatnonzero(valid)
            c_idx = int(v_idx[int(np.argmax(raw[v_idx]))])
            d_tok = int(c_ids[c_idx])
            if fsm is not None:
                if d_tok == fsm.stop_id:
                    break
                nxt = fsm.next_states(spec_states, d_tok)
                out.append(d_tok)
                p_idx = c_idx
                if nxt is None:
                    break
                spec_states = nxt
            else:
                out.append(d_tok)
                p_idx = c_idx
        return out

    def _walk_spec(self, cand: np.ndarray, score: np.ndarray, width: int, pick, uniforms: np.ndarray,
                   fsm=None, ban=None) -> list[int]:
        """Sample drafts from the 16-candidate lattice for exact Leviathan rejection sampling (`Chooser._spec_verify`).

        The cumulative confidence cutoff is evaluated *before* drawing slot `e` (using only prior drafts d_0..d_{e-1}),
        so conditional on drafting slot `e`, `d_e ~ q_e` unconditionally and target marginals remain exact (including
        under `JsonFsm` / `ban` masking, where `q_e` is strictly normalized over the valid subset of `cand[e]`).
        """
        s = pick.sampling
        out, q_ds, q_ids_list, q_p_list, p_idx, prod = [], [], [], [], 0, 1.0
        spec_states = fsm.states if fsm is not None else None
        K = cand.shape[1]
        constrained = fsm is not None or bool(ban)
        for e in range(width):
            if fsm is not None and fsm.is_done_states(spec_states):
                break
            c_ids = cand[e]
            raw = score[e, p_idx].astype(np.float64)
            if constrained:
                valid = fsm.mask_np(spec_states)[c_ids].copy() if fsm is not None else np.ones(K, dtype=np.bool_)
                if ban:
                    for j in range(K):
                        if int(c_ids[j]) in ban:
                            valid[j] = False
                if not valid.any():
                    break
                raw_ex = np.exp(raw - raw.max())
                u_probs = raw_ex / raw_ex.sum()
                v_mass = float(u_probs[valid].sum())
                if v_mass < self.MIN_VALID_MASS:
                    break
                c_e = float(u_probs[valid].max() / v_mass)
                if not (prod * c_e >= self.min_sure):
                    break
                prod *= c_e
                v_idx = np.flatnonzero(valid)
                lg = raw[v_idx] / s.temperature
                loc = np.argsort(-lg, kind="stable")
                order = v_idx[loc]
                lg_s = lg[loc]
            else:
                # Pre-draw cutoff uses unscaled selector certainty (same scale as `DFlash2.walk`, independent of
                # request temperature) and depends only on prior drafts d_0..d_{e-1}, preserving exact target marginals.
                raw_ex = np.exp(raw - raw.max())
                c_e = float(raw_ex.max() / raw_ex.sum())
                if not (prod * c_e >= self.min_sure):
                    break
                prod *= c_e
                lg = raw / s.temperature
                order = np.argsort(-lg, kind="stable")
                lg_s = lg[order]
            if 0 < s.top_k < len(lg_s):
                order = order[: s.top_k]
                lg_s = lg_s[: s.top_k]
            ex = np.exp(lg_s - lg_s[0])
            p = ex / ex.sum()
            if s.top_p < 1.0 or s.min_p > 0.0:
                keep = (np.cumsum(p) - p) < s.top_p
                if s.min_p > 0.0:
                    keep = keep & (p >= s.min_p * p[0])
                keep[0] = True
                p = np.where(keep, p, 0.0)
                p /= p.sum()
            p32 = p.astype(np.float32)
            p32 /= p32.sum()
            nz = np.flatnonzero(p32 > 0.0)
            cdf = np.cumsum(p32[nz], dtype=np.float64)
            cdf /= cdf[-1]
            j = int(nz[min(int(np.searchsorted(cdf, float(uniforms[e]), side="right")), len(nz) - 1)])
            c_idx = int(order[j])
            q_p = np.zeros(K, dtype=np.float32)
            q_p[order] = p32
            d_tok = int(c_ids[c_idx])
            out.append(d_tok)
            q_ds.append(float(q_p[c_idx]))
            q_ids_list.append(c_ids)
            q_p_list.append(q_p)
            p_idx = c_idx
            if fsm is not None:
                if d_tok == fsm.stop_id:
                    break
                nxt = fsm.next_states(spec_states, d_tok)
                if nxt is None:
                    break
                spec_states = nxt
        if out:
            if hasattr(pick, "draft_record_batch"):
                pick.draft_record_batch(out, q_ds, np.stack(q_ids_list), np.stack(q_p_list))
            else:
                for d_tok, q_d, q_ids, q_p in zip(out, q_ds, q_ids_list, q_p_list):
                    pick.draft_record(d_tok, q_d, q_ids, q_p)
        return out

    def draft_many(self, states: list[DFlashState], anchors: list[int], widths: list[int], picks: list | None = None,
                   fsms: list | None = None, bans: list | None = None) -> list[list[int]]:
        """Draft up to `widths[i]` tokens for each lane in one batched weight pass (strict per-lane isolation)."""
        D = self.D
        if picks is not None:
            for p in picks:
                if p is not None:
                    p.draft_reset()
        clamped = [min(int(w), D.block - 1) for w in widths]
        act = [i for i, w in enumerate(clamped) if w > 0]
        if not act:
            return [[] for _ in widths]
        t0 = time.perf_counter()
        # Flush buffered decode taps for all active drafting lanes in ONE batched weight pass (folded into draft eval)
        self.extend_many([states[i] for i in act], mode="lazy")
        B = len(act)
        ids = mx.array([[anchors[i]] + [D.mask_id] * (D.block - 1) for i in act], dtype=mx.uint32)
        L_arr = mx.array([states[i].n for i in act], dtype=mx.int32)
        flat_ctx = [a for i in act for a in states[i].ctx]
        cand, score = self._fn_for(B)(ids, L_arr, *flat_ctx)
        u_map: dict[int, mx.array] = {}
        if picks is not None:
            for b, i in enumerate(act):
                if picks[i] is not None:
                    u_map[b] = picks[i].draft_uniforms(clamped[i])
        mx.eval(cand, score, *u_map.values(), *flat_ctx)
        for i in act:
            states[i].pending = 0
        cand_np, score_np = np.array(cand), np.array(score)
        out: list[list[int]] = [[] for _ in widths]
        for b, i in enumerate(act):
            w = clamped[i]
            fsm_i = None if fsms is None else fsms[i]
            ban_i = None if bans is None else bans[i]
            if b in u_map:
                out[i] = self._walk_spec(cand_np[b], score_np[b], w, picks[i], np.array(u_map[b]), fsm=fsm_i, ban=ban_i)
            elif fsm_i is not None or ban_i:
                out[i] = self._walk_greedy(cand_np[b], score_np[b], w, fsm=fsm_i, ban=ban_i)
            else:
                ds, sure = D.walk(cand_np[b], score_np[b])
                chosen, prod = [], 1.0
                for k in range(w):
                    prod *= sure[k]
                    if not (prod >= self.min_sure):
                        break
                    chosen.append(ds[k])
                out[i] = chosen
        self.seconds += time.perf_counter() - t0
        return out

    def draft(self, state: DFlashState, anchor: int, width: int, pick=None, fsm=None, ban=None) -> list[int]:
        """Up to `width` guesses following `anchor`, stopping once cumulative confidence drops below `min_sure`."""
        return self.draft_many(
            [state], [anchor], [width],
            picks=[pick] if pick is not None else None,
            fsms=[fsm] if fsm is not None else None,
            bans=[ban] if ban is not None else None,
        )[0]

    def close(self) -> None:
        self._fns.clear()
        self._extend_fns.clear()
        self._proj_fns.clear()
        self.D = self._head_fn = self._zero_ctx = self._tok_embd = self._out_m = self._sw = None
