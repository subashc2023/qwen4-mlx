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

    def rope(self, x: mx.array, pos: mx.array) -> mx.array:
        """x [n, heads, DH] turned to positions pos [n]: every pair (i, i + DH/2), the whole head."""
        ang = pos.astype(mx.float32)[:, None] * self.inv_freq
        cos, sin = mx.cos(ang)[:, None, :], mx.sin(ang)[:, None, :]
        h = self.DH // 2
        a, b = x[..., :h], x[..., h:]
        return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)

    def _conv(self, x: mx.array, delta: mx.array, base: mx.array) -> mx.array:
        """y_t = k_t0 * x_t + k_t1 * x_(t-1) within the block (its first row has no row before it).
        x [B, d]; delta [B, tap, groups]; base [tap, d]."""
        coef = base[None] + mx.repeat(delta, self.group, axis=-1)
        prev = mx.concatenate([mx.zeros_like(x[:1]), x[:-1]])
        return coef[:, 0] * x + coef[:, 1] * prev

    def _conv_in(self, C: _Conv, u: mx.array):
        """The convolution before a sublayer, and the kernel for the one after it (both from the sublayer's normed input)."""
        dl = (C.proj @ u if self.q8 else K.matvec([C.proj], u)).reshape(u.shape[0], 2, 2, self.d // self.group)
        return self._conv(u, dl[:, 0], C.base[0]), dl[:, 1]

    def context(self, F: mx.array, pos0: int) -> list:
        """The main model's taps F [N, 5 * d] of positions pos0.. as each layer's keys and values, (K, V) [N, HKV, DH]."""
        N, n = F.shape[0], self.HKV * self.DH
        if self.q8:
            C = rms(self.fc @ F, self.hidden_norm)
            pos = mx.arange(pos0, pos0 + N)
            kv = mx.concatenate([L.kv @ C for L in self.layers], axis=-1)
        else:
            few = N <= 16  # a pass's new tokens: the kernels; a prompt: MLX's products
            C = rms(K.matvec([self.fc], F) if few else F @ self.fc32.T, self.hidden_norm)
            pos = mx.arange(pos0, pos0 + N)
            kv = K.matvec([x for L in self.layers for x in (L.k, L.v)], C) if few else mx.concatenate([C @ L.kv32.T for L in self.layers], axis=-1)
        out = []
        for i, L in enumerate(self.layers):
            k, v = kv[:, 2 * i * n : (2 * i + 1) * n], kv[:, (2 * i + 1) * n : (2 * i + 2) * n]
            out.append((self.rope(rms(k.reshape(N, self.HKV, self.DH), L.k_norm), pos), v.reshape(N, self.HKV, self.DH)))
        return out

    def mask(self, n_ctx: int, L: int) -> mx.array:
        """What block row i (position L + i) may see of n_ctx context rows (positions L - n_ctx .. L - 1) and the
        block's own rows: [B, n_ctx + B], 0 or -inf. Causal, and no further back than `window` positions."""
        B = self.block
        q = L + np.arange(B)[:, None]
        k = np.concatenate([np.arange(L - n_ctx, L), L + np.arange(B)])[None]
        ok = (k <= q) & (q - k < self.window) & (k >= 0)
        return mx.array(np.where(ok, 0.0, -np.inf).astype(np.float32))

    def hidden(self, x: mx.array, pos: mx.array, ctx: list, mask: mx.array) -> mx.array:
        """The block through the five layers and the last norm. x [B, d] (anchor, then masks); pos [B];
        ctx: per layer (K, V) [n_ctx, HKV, DH]; mask [B, n_ctx + B]."""
        B, H, G, DH = x.shape[0], self.H, self.HKV, self.DH
        for L, (cK, cV) in zip(self.layers, ctx):  # (K is the kernels module here: the keys are `keys`)
            u, d_out = self._conv_in(L.attn_conv, rms(x, L.in_norm))
            qkv = L.qkv @ u if self.q8 else K.matvec([L.q, L.k, L.v], u)
            q = self.rope(rms(qkv[:, : H * DH].reshape(B, H, DH), L.q_norm), pos)
            k = self.rope(rms(qkv[:, H * DH : (H + G) * DH].reshape(B, G, DH), L.k_norm), pos)
            v = qkv[:, (H + G) * DH :].reshape(B, G, DH)
            keys = mx.concatenate([cK, k]).transpose(1, 2, 0)[:, None]  # [G, 1, DH, n]
            vals = mx.concatenate([cV, v]).transpose(1, 0, 2)[:, None]  # [G, 1, n, DH]
            qg = q.reshape(B, G, H // G, DH).transpose(1, 2, 0, 3)  # [G, H/G, B, DH]: key head g serves query heads g * H/G ..
            p = mx.softmax((qg @ keys) * DH**-0.5 + mask, axis=-1)
            ao = (p @ vals).transpose(2, 0, 1, 3).reshape(B, H * DH)
            a = L.o @ ao if self.q8 else K.matvec([L.o], ao)
            x = x + self._conv(a, d_out, L.attn_conv.base[1])
            u, d_out = self._conv_in(L.mlp_conv, rms(x, L.post_norm))
            gu = L.gu @ u if self.q8 else K.matvec([L.gate, L.up], u)
            g, up = gu[:, : gu.shape[1] // 2], gu[:, gu.shape[1] // 2 :]
            act = g * mx.sigmoid(g) * up
            m = L.down @ act if self.q8 else K.matvec([L.down], act)
            x = x + self._conv(m, d_out, L.mlp_conv.base[1])
        return rms(x, self.norm)

    def lattice(self, h: mx.array, anchor: mx.array, head) -> tuple[mx.array, mx.array]:
        """The slots' candidates and their scores. h [B, d] from `hidden`; anchor [1] the block's first token;
        head: [n, d] -> logits [n, vocab] (the main model's output head).
        Returns cand [B - 1, top_k] (each slot's likeliest tokens, best first) and score [B - 1, top_k, top_k]:
        score[e, p, c] is candidate c of slot e when the slot before chose its candidate p (slot 0: any p, the
        anchor comes before it)."""
        hs = h[1:]
        U = head(hs).astype(mx.float32)
        k = self.top_k
        # the k likeliest of the vocabulary: they lie in the k chunks with the largest maxima, so only those are sorted
        E, n, ch = U.shape[0], U.shape[1], 512
        if n <= k * ch:
            j = mx.argpartition(-U, k - 1, axis=-1)[:, :k]
            cand, unary = j, mx.take_along_axis(U, j, axis=-1)
        else:
            Up = (mx.concatenate([U, mx.full((E, -n % ch), -mx.inf)], axis=1) if n % ch else U).reshape(E, -1, ch)
            top = mx.argpartition(-Up.max(axis=-1), k - 1, axis=-1)[:, :k]
            sub = mx.take_along_axis(Up, top[:, :, None], axis=1).reshape(E, k * ch)
            j = mx.argpartition(-sub, k - 1, axis=-1)[:, :k]
            cand, unary = mx.take_along_axis(top, j // ch, axis=-1) * ch + j % ch, mx.take_along_axis(sub, j, axis=-1)
        order = mx.argsort(-unary, axis=-1)
        cand, unary = mx.take_along_axis(cand, order, axis=-1), mx.take_along_axis(unary, order, axis=-1)
        pred = mx.concatenate([mx.broadcast_to(anchor.reshape(1, 1).astype(cand.dtype), (1, k)), cand[:-1]])
        left = self.A[pred].astype(mx.float32) * (hs @ self.hp.T)[:, None, :]  # [E, p, r]
        return cand, unary[:, None, :] + left @ self.B[cand].astype(mx.float32).transpose(0, 2, 1)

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
    """One conversation's side of the drafter: each layer's keys and values for the last `window` - 1 positions the
    main model has taken in (older ones are out of every block's sight), in buffers of a fixed size so the block's
    pass is traced once."""

    def __init__(self, D: DFlash2, stepper, use_draft_vocab: bool = True):
        from .model import Q8

        self.D, self.model, self.n = D, stepper.model, 0
        assert all(stepper.cfg.recurrent[k + 1] for k in D.taps), "the step hands back a tap where the next layer's read is made: a recurrent layer"
        out_m = stepper.model.w.output
        n = stepper.sw.draft_output.shape[0] if use_draft_vocab else stepper.sw.output.shape[0]
        if isinstance(out_m, Q8):
            # At NT = block - 1 (7 rows), MLX's quantized_matmul uses matrix units (~4.5x faster than K.matvec Q8M)
            self._head_fn = lambda hs, w=out_m.w[:n], s=out_m.scales[:n], b=out_m.biases[:n]: mx.quantized_matmul(
                hs, w, s, b, transpose=True, group_size=32, bits=8)
        else:
            head = stepper.sw.draft_output if use_draft_vocab else stepper.sw.output
            self._head_fn = lambda hs, h=head: K.matvec([h], hs)
        W = D.window - 1
        self.ctx = [mx.zeros((W, D.HKV, D.DH)) for _ in range(2 * len(D.layers))]  # K, V of each layer
        self._fn = mx.compile(self._block)
        self.seconds = 0.0

    def extend(self, F: mx.array) -> None:
        """Take in the taps F [N, 5 * d] of the next N positions (lazily: evaluated with the next draft)."""
        W = self.D.window - 1
        skip = max(0, F.shape[0] - W)  # more than a window at once (a prompt): only its end can be seen
        F = F[skip:]
        N = F.shape[0]
        new = self.D.context(F, self.n + skip)
        flat = [a for kv in new for a in kv]
        self.ctx = [a if N >= W else mx.concatenate([old[N:], a]) for old, a in zip(self.ctx, flat)]
        self.n += skip + N

    def _block(self, ids, pos, mask, *ctx):
        D = self.D
        x = self.model.w.tok_embd.rows(ids).astype(mx.float32)
        h = D.hidden(x, pos, [(ctx[2 * i], ctx[2 * i + 1]) for i in range(len(D.layers))], mask)
        return D.lattice(h, ids[:1], self._head_fn)

    def draft(self, anchor: int) -> tuple[list[int], list[float]]:
        """Seven guesses for what follows `anchor` (the next token, not yet fed to the main model), and the
        selector's confidence in each."""
        import time

        t0 = time.perf_counter()
        D, L = self.D, self.n
        ids = mx.array([anchor] + [D.mask_id] * (D.block - 1), dtype=mx.uint32)
        cand, score = self._fn(ids, mx.arange(L, L + D.block), D.mask(D.window - 1, L), *self.ctx)
        mx.eval(cand, score, self.ctx)
        out = D.walk(np.array(cand), np.array(score))
        self.seconds += time.perf_counter() - t0
        return out


@dataclass
class DFlashState:
    """One conversation's sliding-window DFlash2 context: 2 * n_layers immutable arrays of shape [W, HKV, DH]
    (`W = window - 1`). Immutability lets `Session.fork` / `snapshot` share `ctx` zero-copy."""

    ctx: tuple[mx.array, ...]
    n: int = 0
    pending: int = 0  # lazy `extend` calls since last `mx.eval(ctx)`


class DFlashRunner:
    """Shared compiled DFlash2 drafter owned by a `Stepper`, serving any number of sessions via `DFlashState`."""

    LAZY_MAX = 4  # flush lazy `extend` graphs after this many non-drafting steps

    def __init__(self, D: DFlash2, stepper, min_sure: float = 0.5):
        assert all(stepper.cfg.recurrent[k + 1] for k in D.taps), "the step hands back a tap where the next layer's read is made: a recurrent layer"
        assert all(k + 1 != stepper.cfg.ple_layer for k in D.taps), "tapped layers cannot collide with ple_layer"
        self.D = D
        self.min_sure = float(min_sure)
        self._tok_embd = stepper.model.w.tok_embd
        self._out_m = stepper.model.w.output
        self._sw = stepper.sw
        W = D.window - 1
        self._zero_ctx = tuple(mx.zeros((W, D.HKV, D.DH), dtype=mx.float32) for _ in range(2 * len(D.layers)))
        mx.eval(self._zero_ctx)
        h = hashlib.sha256()
        for a in (D.hidden_norm, D.norm, D.hp):
            h.update(np.asarray(a, dtype=np.float32).tobytes())
        self.fingerprint = {
            "taps": list(D.taps),
            "block": D.block,
            "window": D.window,
            "q8": bool(D.q8),
            "weights": h.hexdigest()[:16],
        }
        self.seconds = 0.0
        self.vocab = 0
        self._head_fn = None
        self._fn = None
        self.set_vocab(stepper.draft_vocab)

    def set_vocab(self, n: int | None) -> None:
        """Restrict the drafter's head to the first `n` token ids (None or 0: full vocabulary)."""
        from .model import Q8

        out_rows = self._sw.output.shape[0]
        n = out_rows if not n else max(self.D.top_k, min(int(n), out_rows))
        if n == self.vocab and self._fn is not None:
            return
        self.vocab = n
        if isinstance(self._out_m, Q8):
            w, s, b = self._out_m.w[:n], self._out_m.scales[:n], self._out_m.biases[:n]
            self._head_fn = lambda hs, w=w, s=s, b=b: mx.quantized_matmul(hs, w, s, b, transpose=True, group_size=32, bits=8)
        else:
            out = self._sw.output
            head = out if n == out_rows else type(out)(*[a[:n] for a in out.arrays()])
            self._head_fn = lambda hs, h=head: K.matvec([h], hs)
        self._fn = mx.compile(self._block)

    def new_state(self) -> DFlashState:
        return DFlashState(self._zero_ctx, 0, 0)

    def extend(self, state: DFlashState, F: mx.array, skipped: int = 0, lazy: bool = True) -> None:
        """Ingest taps `F [N, len(taps) * d]` at positions `state.n + skipped ..` into `state`."""
        W = self.D.window - 1
        extra = max(0, F.shape[0] - W)
        if extra:
            F = F[extra:]
            skipped += extra
        N = F.shape[0]
        if N == 0:
            state.n += skipped
            return
        new = self.D.context(F, state.n + skipped)
        flat = [a for kv in new for a in kv]
        state.ctx = tuple(a if N >= W else mx.concatenate([old[N:], a]) for old, a in zip(state.ctx, flat))
        state.n += skipped + N
        state.pending += 1
        if not lazy or state.pending >= self.LAZY_MAX:
            mx.eval(state.ctx)
            state.pending = 0

    def eval_state(self, state: DFlashState) -> None:
        if state.pending:
            mx.eval(state.ctx)
            state.pending = 0

    def _block(self, ids: mx.array, L_arr: mx.array, *ctx):
        D = self.D
        B, W = D.block, D.window - 1
        pos = L_arr + mx.arange(B, dtype=mx.int32)
        k = mx.concatenate([L_arr + mx.arange(-W, 0, dtype=mx.int32), pos])[None, :]
        q = pos[:, None]
        ok = (k <= q) & ((q - k) < D.window) & (k >= 0)
        mask = mx.where(ok, mx.array(0.0, dtype=mx.float32), mx.array(-mx.inf, dtype=mx.float32))
        x = self._tok_embd.rows(ids).astype(mx.float32)
        h = D.hidden(x, pos, [(ctx[2 * i], ctx[2 * i + 1]) for i in range(len(D.layers))], mask)
        return D.lattice(h, ids[:1], self._head_fn)

    def _walk_spec(self, cand: np.ndarray, score: np.ndarray, width: int, pick, uniforms: np.ndarray) -> list[int]:
        """Sample drafts from the 16-candidate lattice for exact Leviathan rejection sampling (`Chooser._spec_verify`).

        The cumulative confidence cutoff is evaluated *before* drawing slot `e` (using only `max(q_e)` from prior
        drafts), so conditional on drafting slot `e`, `d_e ~ q_e` unconditionally and target marginals remain exact.
        """
        s = pick.sampling
        out, p_idx, prod = [], 0, 1.0
        for e in range(width):
            raw = score[e, p_idx].astype(np.float64)
            # Pre-draw cutoff uses unscaled selector certainty (same scale as `DFlash2.walk`, independent of
            # request temperature) and depends only on prior drafts d_0..d_{e-1}, preserving exact target marginals.
            raw_ex = np.exp(raw - raw.max())
            c_e = float(raw_ex.max() / raw_ex.sum())
            if prod * c_e < self.min_sure:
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
            q_p = np.zeros(cand.shape[1], dtype=np.float32)
            q_p[order] = p32
            d_tok = int(cand[e, c_idx])
            pick.draft_record(d_tok, float(q_p[c_idx]), cand[e], q_p)
            out.append(d_tok)
            p_idx = c_idx
        return out

    def draft(self, state: DFlashState, anchor: int, width: int, pick=None) -> list[int]:
        """Up to `width` guesses following `anchor`, stopping once cumulative confidence drops below `min_sure`."""
        if pick is not None:
            pick.draft_reset()
        D = self.D
        width = min(int(width), D.block - 1)
        if width <= 0:
            return []
        t0 = time.perf_counter()
        ids = mx.array([anchor] + [D.mask_id] * (D.block - 1), dtype=mx.uint32)
        L_arr = mx.array([state.n], dtype=mx.int32)
        cand, score = self._fn(ids, L_arr, *state.ctx)
        if pick is not None:
            u = pick.draft_uniforms(width)
            mx.eval(cand, score, u, state.ctx)
            state.pending = 0
            out = self._walk_spec(np.array(cand), np.array(score), width, pick, np.array(u))
        else:
            mx.eval(cand, score, state.ctx)
            state.pending = 0
            ds, sure = D.walk(np.array(cand), np.array(score))
            out, prod = [], 1.0
            for k in range(width):
                prod *= sure[k]
                if prod < self.min_sure:
                    break
                out.append(ds[k])
        self.seconds += time.perf_counter() - t0
        return out

    def close(self) -> None:
        self.D = self._fn = self._head_fn = self._zero_ctx = self._tok_embd = self._out_m = self._sw = None
