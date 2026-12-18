"""Differentiable DFlash2 forward, multi-anchor packing, losses, shard I/O, and offline eval (pure MLX).

Trains drop-in domain-adapted checkpoints for `RadixArk/Qwen4-35B-A3B-Dflash2` (81 BF16 tensors) without
touching `qwen4/dflash.py`, `qwen4/model.py`, `qwen4/step.py`, or `qwen4/server.py`.

Every mathematical operation matches `qwen4/dflash.py` bit-for-bit up to dtype rounding:
  - Target context `C = rms(F @ fc.T, hidden_norm)` projected once per packed window across all M anchors.
  - Strict per-block causal dynamic convolutions (slot 0 always sees prev = 0; never crosses block boundaries).
  - Multi-anchor causal + sliding-window SDPA: query `(m, r)` at position `P_m + r` attends ONLY to
    same-sequence context positions `pos_ctx < P_m` within `< sliding_window`, and its own block's slots `<= r`.
  - Checkpointed chunked full-vocab LM head (caps peak logit memory <= ~380 MB at `head_chunk=128`) for
    exponentially decayed unary CE, optional top-K teacher KD (with full-vocab logsumexp), and 16-way
    predecessor-conditioned candidate selector CE.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()

from .dflash import DFlash2, EPS, rms

# Expected weight key names for a standard 5-layer DFlash2DraftModel (81 tensors total).
def expected_weight_keys(n_layers: int) -> set[str]:
    keys = {
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    }
    for i in range(n_layers):
        p = f"layers.{i}."
        keys.update({
            p + "input_layernorm.weight",
            p + "post_attention_layernorm.weight",
            p + "self_attn.q_proj.weight",
            p + "self_attn.k_proj.weight",
            p + "self_attn.v_proj.weight",
            p + "self_attn.o_proj.weight",
            p + "self_attn.q_norm.weight",
            p + "self_attn.k_norm.weight",
            p + "mlp.gate_proj.weight",
            p + "mlp.up_proj.weight",
            p + "mlp.down_proj.weight",
            p + "attention_conv.base_kernel",
            p + "attention_conv.kernel_projection.weight",
            p + "mlp_conv.base_kernel",
            p + "mlp_conv.kernel_projection.weight",
        })
    return keys


CODEBOOK_KEYS = frozenset({
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
})
HP_KEY = "candidate_selector.hidden_projection.weight"


@dataclass(frozen=True)
class DFlashTrainConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    sliding_window: int
    rope_theta: float
    block_size: int
    mask_token_id: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    vocab_size: int
    target_layer_ids: tuple[int, ...]

    @classmethod
    def from_json(cls, cfg: dict) -> "DFlashTrainConfig":
        d = cfg["dflash_config"]
        assert cfg["architectures"] == ["DFlash2DraftModel"] and cfg["is_causal"]
        assert not cfg.get("use_gemma_norm") and d["attention_mode"] == "gqa"
        assert d.get("final_logit_softcapping") is None and d.get("output_multiplier", 1.0) == 1.0
        assert d.get("attention_value_scale") is None
        return cls(
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg["head_dim"]),
            sliding_window=int(cfg["sliding_window"]),
            rope_theta=float(cfg["rope_theta"]),
            block_size=int(d["block_size"]),
            mask_token_id=int(d["mask_token_id"]),
            conv_group_size=int(d["conv_group_size"]),
            selector_rank=int(d["selector_rank"]),
            selector_top_k=int(d["selector_top_k"]),
            vocab_size=int(cfg["vocab_size"]),
            target_layer_ids=tuple(int(x) for x in d["target_layer_ids"]),
        )


def load_dflash_weights(path: Path | str, *, master_f32: bool = True) -> tuple[dict[str, mx.array], dict, DFlashTrainConfig]:
    """Load all DFlash2 checkpoint tensors (FP32 master weights when master_f32=True) + raw config dict."""
    path = Path(path).expanduser()
    raw_cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg = DFlashTrainConfig.from_json(raw_cfg)
    raw = mx.load(str(path / "model.safetensors"))
    expected = expected_weight_keys(cfg.num_hidden_layers)
    if set(raw.keys()) != expected:
        missing = sorted(expected - set(raw.keys()))
        extra = sorted(set(raw.keys()) - expected)
        raise ValueError(f"unexpected DFlash2 weight keys: missing={missing}, extra={extra}")
    weights = {k: (v.astype(mx.float32) if master_f32 else v) for k, v in raw.items()}
    mx.eval(weights)
    return weights, raw_cfg, cfg


def split_trainable(weights: dict[str, mx.array], scope: str) -> tuple[dict[str, mx.array], dict[str, mx.array], dict[str, list[str]]]:
    """Split weights into (trainable, frozen, group_keys) per scope in {'backbone', 'backbone+hp', 'all'}.

    Groups:
      - 'decay': 2D backbone matrices (weight decay enabled)
      - 'nodecay': 1D norms, base_kernel, and selector hidden_projection (weight decay = 0)
      - 'codebook': predecessor/successor codebooks (weight decay = 0, reduced LR; only in scope='all')
    """
    if scope not in ("backbone", "backbone+hp", "all"):
        raise ValueError(f"unsupported scope {scope!r}; expected 'backbone', 'backbone+hp', or 'all'")
    trainable: dict[str, mx.array] = {}
    frozen: dict[str, mx.array] = {}
    groups: dict[str, list[str]] = {"decay": [], "nodecay": [], "codebook": []}
    for k, v in sorted(weights.items()):
        is_cb = k in CODEBOOK_KEYS
        is_hp = k == HP_KEY
        if is_cb and scope != "all":
            frozen[k] = v.astype(mx.bfloat16)
        elif is_hp and scope == "backbone":
            frozen[k] = v.astype(mx.float32)
        else:
            trainable[k] = v.astype(mx.float32)
            if is_cb:
                groups["codebook"].append(k)
            elif is_hp or v.ndim != 2 or k.endswith(".base_kernel") or "norm" in k:
                groups["nodecay"].append(k)
            else:
                groups["decay"].append(k)
    mx.eval(trainable, frozen)
    return trainable, frozen, groups


def save_dflash_checkpoint(
    out_dir: Path | str,
    weights: dict[str, mx.array],
    raw_cfg: dict,
    meta: dict | None = None,
    *,
    init_dir: Path | str | None = None,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
) -> Path:
    """Atomically write an exact 81-tensor BF16 DFlash2 checkpoint (`model.safetensors` + verbatim `config.json`)."""
    out = Path(out_dir).expanduser().resolve()
    if init_dir is not None and out == Path(init_dir).expanduser().resolve():
        raise ValueError(f"refusing to overwrite init checkpoint directory: {out}")
    n_layers = int(raw_cfg["num_hidden_layers"])
    expected = expected_weight_keys(n_layers)
    if set(weights.keys()) != expected:
        missing = sorted(expected - set(weights.keys()))
        extra = sorted(set(weights.keys()) - expected)
        raise ValueError(f"cannot export DFlash2 checkpoint: missing={missing}, extra={extra}")

    out.mkdir(parents=True, exist_ok=True)
    bf16_weights: dict[str, mx.array] = {}
    for k in sorted(expected):
        v = weights[k]
        if expected_shapes is not None and tuple(v.shape) != tuple(expected_shapes[k]):
            raise ValueError(f"shape mismatch for {k}: got {tuple(v.shape)}, expected {tuple(expected_shapes[k])}")
        vb = v if v.dtype == mx.bfloat16 else v.astype(mx.bfloat16)
        if not bool(mx.all(mx.isfinite(vb))):
            raise ValueError(f"non-finite values detected in {k}; aborting save")
        bf16_weights[k] = vb
    mx.eval(bf16_weights)

    tmp = out / ".model.tmp.safetensors"
    dst = out / "model.safetensors"
    mx.save_safetensors(str(tmp), bf16_weights, metadata={"format": "pt"})
    tmp.replace(dst)

    cfg_dst = out / "config.json"
    cfg_tmp = out / "config.json.tmp"
    if init_dir is not None and (Path(init_dir).expanduser() / "config.json").exists():
        shutil.copyfile(Path(init_dir).expanduser() / "config.json", cfg_tmp)
        cfg_tmp.replace(cfg_dst)
    else:
        cfg_tmp.write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")
        cfg_tmp.replace(cfg_dst)

    if meta is not None:
        meta_tmp = out / "train_meta.json.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        meta_tmp.replace(out / "train_meta.json")
    return dst


def _dequantize_mat_to_bf16(mat, chunk: int = 16384) -> mx.array:
    """Convert a Q8, Dense, or raw mx.array matrix [V, d] to BF16 in memory-bounded row chunks."""
    from .model import Dense, Q8

    if isinstance(mat, Dense):
        return mat.w.astype(mx.bfloat16)
    if isinstance(mat, Q8):
        rows = mat.w.shape[0]
        parts = []
        for s in range(0, rows, chunk):
            e = min(rows, s + chunk)
            dq = mx.dequantize(
                mat.w[s:e],
                mat.scales[s:e].astype(mx.float32),
                mat.biases[s:e].astype(mx.float32),
                group_size=32,
                bits=8,
            ).astype(mx.bfloat16)
            mx.eval(dq)
            parts.append(dq)
        out = mx.concatenate(parts, axis=0)
        mx.eval(out)
        return out
    arr = mat.astype(mx.bfloat16)
    mx.eval(arr)
    return arr


def head_fingerprint(embed_w: mx.array, lm_head_w: mx.array) -> str:
    """Fast 16-hex-char fingerprint over deterministic sample slices of embed_tokens and lm_head."""
    h = hashlib.sha256()
    for arr in (embed_w, lm_head_w):
        h.update(f"{arr.shape}:{arr.dtype}".encode("utf-8"))
        # Hash first 64 rows and last 64 rows as raw uint16 bits (fast and deterministic)
        n = arr.shape[0]
        s0 = arr[: min(64, n)].astype(mx.bfloat16).view(mx.uint16)
        s1 = arr[max(0, n - 64) :].astype(mx.bfloat16).view(mx.uint16)
        mx.eval(s0, s1)
        h.update(np.array(s0).tobytes())
        h.update(np.array(s1).tobytes())
    return h.hexdigest()[:16]


def export_embed_and_head(
    gguf_or_model,
    out_path: Path | str,
    *,
    chunk: int = 16384,
    dense_q8: bool = False,
) -> dict:
    """Export frozen `embed_tokens.weight` and `lm_head.weight` (BF16) to a portable `.safetensors` file.

    Accepts either a GGUF path (reads ONLY `token_embd.weight` and `output.weight`, skipping all 40 MoE layers,
    completing in ~3 s and <3 GB RAM) or an already-loaded `Qwen4` model instance.
    """
    from .gguf import BF16, F16, F32, GGUF, Q8_0
    from .model import Qwen4, _q8, quantize_q8

    out_path = Path(out_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    source_name = ""
    source_q8 = bool(dense_q8)

    if isinstance(gguf_or_model, Qwen4):
        embed_bf16 = _dequantize_mat_to_bf16(gguf_or_model.w.tok_embd, chunk=chunk)
        lm_head_bf16 = _dequantize_mat_to_bf16(gguf_or_model.w.output, chunk=chunk)
        source_name = "loaded_qwen4"
        source_q8 = bool(gguf_or_model.w.dense_q8)
    else:
        gpath = Path(gguf_or_model).expanduser()
        source_name = gpath.name
        g = GGUF(str(gpath))
        try:
            def _read_bf16(name: str, quant_to_q8: bool) -> mx.array:
                t = g.tensors[name]
                if t.ggml_type == Q8_0:
                    q = _q8(g.read(name))
                    return _dequantize_mat_to_bf16(q, chunk=chunk)
                if t.ggml_type == BF16:
                    # GGUF.read(BF16) returns raw uint16 bit patterns; reinterpret, never cast numerically!
                    arr = mx.array(g.read(name)).view(mx.bfloat16)
                    if quant_to_q8:
                        return _dequantize_mat_to_bf16(quantize_q8(arr), chunk=chunk)
                    mx.eval(arr)
                    return arr
                if t.ggml_type in (F16, F32):
                    arr = mx.array(g.read(name)).astype(mx.bfloat16)
                    mx.eval(arr)
                    return arr
                # Other quantized block types (e.g. Q4_0/Q4_1/NVFP4): dequantize via GGUF or raise
                arr = mx.array(g.dequant(name)).astype(mx.bfloat16)
                mx.eval(arr)
                return arr

            embed_bf16 = _read_bf16("token_embd.weight", False)
            lm_head_bf16 = _read_bf16("output.weight", dense_q8)
        finally:
            g.close()

    fp = head_fingerprint(embed_bf16, lm_head_bf16)
    meta = {
        "vocab_size": str(lm_head_bf16.shape[0]),
        "hidden_size": str(lm_head_bf16.shape[1]),
        "source_gguf": source_name,
        "source_q8": "true" if source_q8 else "false",
        "head_sha256_16": fp,
    }
    tmp = out_path.with_name("." + out_path.stem + ".tmp.safetensors")
    mx.save_safetensors(
        str(tmp),
        {"embed_tokens.weight": embed_bf16, "lm_head.weight": lm_head_bf16},
        metadata=meta,
    )
    tmp.replace(out_path)
    return meta


def load_head(path: Path | str) -> tuple[mx.array, mx.array]:
    """Load frozen (embed_tokens, lm_head) BF16 matrices from `embed_and_head.safetensors`."""
    d = mx.load(str(Path(path).expanduser()))
    emb = d["embed_tokens.weight"]
    head = d["lm_head.weight"]
    mx.eval(emb, head)
    return emb, head


# --------------------------------------------------------------------------- multi-anchor forward

def _rope_neox(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    a, b = mx.split(x, 2, axis=-1)
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def _mm(x: mx.array, w: mx.array, gemm_dt: mx.Dtype) -> mx.array:
    """Linear `x @ w.T` in `gemm_dt` (BF16 or FP32), returning FP32."""
    xm = x if x.dtype == gemm_dt else x.astype(gemm_dt)
    wm = w if w.dtype == gemm_dt else w.astype(gemm_dt)
    out = xm @ wm.T
    return out if out.dtype == mx.float32 else out.astype(mx.float32)


def _dyn_conv(x: mx.array, delta: mx.array, base: mx.array, group: int) -> mx.array:
    """Strict per-block causal dynamic conv (`slot 0` sees `prev = 0`, never crosses block boundaries).
    x: [M, B, d]; delta: [M, B, 2, d // group]; base: [2, d]."""
    coef = base[None, None] + mx.repeat(delta, group, axis=-1)
    prev = mx.concatenate([mx.zeros_like(x[:, :1, :]), x[:, :-1, :]], axis=1)
    return coef[:, :, 0] * x + coef[:, :, 1] * prev


def build_multi_anchor_mask(
    pos_ctx: np.ndarray,
    seq_id_ctx: np.ndarray,
    pos_anchor: np.ndarray,
    seq_id_blk: np.ndarray,
    block_size: int,
    sliding_window: int,
) -> np.ndarray:
    """Build exact boolean attention mask `[M * B, T_p + M * B]` matching `DFlash2.mask`.

    Query `(m, r)` at position `q = pos_anchor[m] + r` attends to:
      - Context `j` iff `seq_id_blk[m] == seq_id_ctx[j]` AND `pos_ctx[j] < pos_anchor[m]`
        AND `(pos_anchor[m] + r) - pos_ctx[j] < sliding_window`.
      - Block col `(m', c)` iff `m' == m` AND `c <= r`.
    """
    M = int(pos_anchor.shape[0])
    B = int(block_size)
    T_p = int(pos_ctx.shape[0])
    Q = M * B

    m_q = np.repeat(np.arange(M, dtype=np.int32), B)
    r_q = np.tile(np.arange(B, dtype=np.int32), M)
    p_a = pos_anchor[m_q].astype(np.int64)
    q_pos = p_a + r_q.astype(np.int64)
    sid_q = seq_id_blk[m_q]

    mask = np.zeros((Q, T_p + Q), dtype=np.bool_)
    if T_p > 0:
        p_c = pos_ctx.astype(np.int64)[None, :]
        same_seq = sid_q[:, None] == seq_id_ctx[None, :]
        before_anchor = p_c < p_a[:, None]
        in_win = (q_pos[:, None] - p_c) < int(sliding_window)
        mask[:, :T_p] = same_seq & before_anchor & in_win

    # Block-diagonal lower-triangular mask for intra-block causal attention
    tril = np.tril(np.ones((B, B), dtype=np.bool_))
    for m in range(M):
        s = m * B
        mask[s : s + B, T_p + s : T_p + s + B] = tril
    return mask


class DFlashForward:
    """Differentiable MLX forward pass matching `qwen4/dflash.py` across M packed anchor blocks."""

    def __init__(self, cfg: DFlashTrainConfig, *, gemm_dtype: mx.Dtype = mx.bfloat16):
        self.cfg = cfg
        self.gemm_dtype = gemm_dtype
        self.inv_freq = cfg.rope_theta ** (-mx.arange(0, cfg.head_dim, 2, dtype=mx.float32) / cfg.head_dim)
        mx.eval(self.inv_freq)

    def hidden(
        self,
        weights: dict[str, mx.array],
        F_ctx: mx.array,
        pos_ctx: mx.array,
        blk_emb: mx.array,
        pos_anchor: mx.array,
        attn_mask: mx.array,
    ) -> mx.array:
        """Compute post-norm block hidden states `[M, B, d]` (FP32).

        F_ctx: `[T_p, len(taps) * d]` (may have `T_p == 0`)
        pos_ctx: `[T_p]` int32
        blk_emb: `[M, B, d]` float32 (frozen target token embeddings for `[anchor, MASK, ..., MASK]`)
        pos_anchor: `[M]` int32
        attn_mask: `[1, 1, M*B, T_p + M*B]` float32 additive mask (`0.0` or `-1e9` / `-inf`)
        """
        cfg = self.cfg
        M, B, d = blk_emb.shape
        T_p = int(F_ctx.shape[0])
        H, G, DH = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        scale = DH**-0.5
        dt = self.gemm_dtype

        # Context hidden state computed ONCE across all M anchors
        if T_p > 0:
            C = rms(_mm(F_ctx, weights["fc.weight"], dt), weights["hidden_norm.weight"].astype(mx.float32))
            ang_ctx = pos_ctx.astype(mx.float32)[:, None] * self.inv_freq
            cos_ctx = mx.cos(ang_ctx)[:, None, :]
            sin_ctx = mx.sin(ang_ctx)[:, None, :]
        else:
            C = cos_ctx = sin_ctx = None

        pos_blk = pos_anchor.astype(mx.int32)[:, None] + mx.arange(B, dtype=mx.int32)[None, :]
        ang_blk = pos_blk.astype(mx.float32)[..., None] * self.inv_freq
        cos_blk = mx.cos(ang_blk)[:, :, None, :]
        sin_blk = mx.sin(ang_blk)[:, :, None, :]

        x = blk_emb.astype(mx.float32)
        for i in range(cfg.num_hidden_layers):
            p = f"layers.{i}."
            u = rms(x, weights[p + "input_layernorm.weight"].astype(mx.float32))
            dl_a = _mm(u, weights[p + "attention_conv.kernel_projection.weight"], dt).reshape(
                M, B, 2, 2, d // cfg.conv_group_size
            )
            a_base = weights[p + "attention_conv.base_kernel"].astype(mx.float32)
            u = _dyn_conv(u, dl_a[:, :, 0], a_base[0], cfg.conv_group_size)

            q_norm = weights[p + "self_attn.q_norm.weight"].astype(mx.float32)
            k_norm = weights[p + "self_attn.k_norm.weight"].astype(mx.float32)
            wq = weights[p + "self_attn.q_proj.weight"]
            wk = weights[p + "self_attn.k_proj.weight"]
            wv = weights[p + "self_attn.v_proj.weight"]

            q = _rope_neox(rms(_mm(u, wq, dt).reshape(M, B, H, DH), q_norm), cos_blk, sin_blk)
            k = _rope_neox(rms(_mm(u, wk, dt).reshape(M, B, G, DH), k_norm), cos_blk, sin_blk)
            v = _mm(u, wv, dt).reshape(M, B, G, DH)

            # Flatten (M, B) -> Q = M*B with batch=1 for single GQA SDPA call
            Q_sdpa = q.reshape(1, M * B, H, DH).transpose(0, 2, 1, 3)  # [1, H, Q, DH]
            K_blk = k.reshape(1, M * B, G, DH).transpose(0, 2, 1, 3)   # [1, G, Q, DH]
            V_blk = v.reshape(1, M * B, G, DH).transpose(0, 2, 1, 3)   # [1, G, Q, DH]

            if T_p > 0:
                cK = _rope_neox(rms(_mm(C, wk, dt).reshape(T_p, G, DH), k_norm), cos_ctx, sin_ctx)
                cV = _mm(C, wv, dt).reshape(T_p, G, DH)
                K_all = mx.concatenate([cK.transpose(1, 0, 2)[None], K_blk], axis=2)
                V_all = mx.concatenate([cV.transpose(1, 0, 2)[None], V_blk], axis=2)
            else:
                K_all, V_all = K_blk, V_blk

            if dt == mx.bfloat16:
                ao = mx.fast.scaled_dot_product_attention(
                    Q_sdpa.astype(mx.bfloat16),
                    K_all.astype(mx.bfloat16),
                    V_all.astype(mx.bfloat16),
                    scale=scale,
                    mask=attn_mask.astype(mx.bfloat16),
                ).astype(mx.float32)
            else:
                ao = mx.fast.scaled_dot_product_attention(
                    Q_sdpa,
                    K_all,
                    V_all,
                    scale=scale,
                    mask=attn_mask,
                )
            ao = ao.transpose(0, 2, 1, 3).reshape(M, B, H * DH)
            a_out = _mm(ao, weights[p + "self_attn.o_proj.weight"], dt)
            x = x + _dyn_conv(a_out, dl_a[:, :, 1], a_base[1], cfg.conv_group_size)

            u = rms(x, weights[p + "post_attention_layernorm.weight"].astype(mx.float32))
            dl_m = _mm(u, weights[p + "mlp_conv.kernel_projection.weight"], dt).reshape(
                M, B, 2, 2, d // cfg.conv_group_size
            )
            m_base = weights[p + "mlp_conv.base_kernel"].astype(mx.float32)
            u = _dyn_conv(u, dl_m[:, :, 0], m_base[0], cfg.conv_group_size)

            gate = _mm(u, weights[p + "mlp.gate_proj.weight"], dt)
            up = _mm(u, weights[p + "mlp.up_proj.weight"], dt)
            m_out = _mm(gate * mx.sigmoid(gate) * up, weights[p + "mlp.down_proj.weight"], dt)
            x = x + _dyn_conv(m_out, dl_m[:, :, 1], m_base[1], cfg.conv_group_size)

        return rms(x, weights["norm.weight"].astype(mx.float32))


# --------------------------------------------------------------------------- loss

def _topk_candidates(U: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Exact top-k token indices and values along axis=-1 for `U [N, V]` (descending order)."""
    N, V = U.shape
    ch = 128
    if V <= k * ch:
        idx = mx.stop_gradient(mx.argpartition(-U, k - 1, axis=-1)[:, :k])
        vals = mx.take_along_axis(U, idx, axis=-1)
    else:
        pad = -V % ch
        Up = (mx.concatenate([U, mx.full((N, pad), -mx.inf, dtype=U.dtype)], axis=1) if pad else U).reshape(N, -1, ch)
        top = mx.stop_gradient(mx.argpartition(-Up.max(axis=-1), k - 1, axis=-1)[:, :k])
        sub = mx.take_along_axis(Up, top[:, :, None], axis=1).reshape(N, k * ch)
        j = mx.stop_gradient(mx.argpartition(-sub, k - 1, axis=-1)[:, :k])
        idx = mx.stop_gradient(mx.take_along_axis(top, j // ch, axis=-1) * ch + j % ch)
        vals = mx.take_along_axis(sub, j, axis=-1)
    order = mx.stop_gradient(mx.argsort(-vals, axis=-1))
    return mx.stop_gradient(mx.take_along_axis(idx, order, axis=-1)), mx.take_along_axis(vals, order, axis=-1)


def dflash_loss(
    fwd: DFlashForward,
    trainable: dict[str, mx.array],
    frozen: dict[str, mx.array],
    batch: dict[str, mx.array],
    embed_w: mx.array,
    lm_head_w: mx.array,
    *,
    gamma: float = 7.0,
    kd_alpha: float = 0.0,
    kd_temp: float = 1.0,
    sel_weight: float = 0.5,
    sel_miss_policy: str = "omit",
    sel_detach_backbone: bool = True,
    head_chunk: int = 128,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute `(total_loss, metrics_dict)` for one packed multi-anchor batch.

    `batch` keys (mx.array):
      - `F_ctx`: `[T_p, 5*d]`
      - `pos_ctx`: `[T_p]` int32
      - `blk_ids`: `[M, B]` int32 (`[anchor, mask_id, ..., mask_id]`)
      - `pos_anchor`: `[M]` int32
      - `attn_mask`: `[1, 1, M*B, T_p + M*B]` float32 (`0.0` / `-1e9`)
      - `targets`: `[M, E]` int32 (`tokens[a_m + 1 + e]`)
      - `prev_ids`: `[M, E]` int32 (`tokens[a_m + e]`, teacher-forced predecessor)
      - `slot_valid`: `[M, E]` float32 (`0.0` or `1.0`)
      - Optional `kd_ids`: `[M, E, K_kd]` int32, `kd_logits`: `[M, E, K_kd]` float32, `kd_valid`: `[M, E]` float32
    """
    weights = {**frozen, **trainable}
    cfg = fwd.cfg
    dt = fwd.gemm_dtype

    blk_emb = mx.stop_gradient(embed_w[batch["blk_ids"]].astype(mx.float32))
    h = fwd.hidden(weights, batch["F_ctx"], batch["pos_ctx"], blk_emb, batch["pos_anchor"], batch["attn_mask"])
    hs = h[:, 1:, :]  # [M, E, d]
    M, E, d = hs.shape
    N = M * E

    if gamma > 0.0:
        decay = mx.exp(-mx.arange(E, dtype=mx.float32) / float(gamma))
    else:
        decay = mx.ones((E,), dtype=mx.float32)
    slot_w = batch["slot_valid"].astype(mx.float32) * decay[None, :]  # [M, E]
    hs_flat = hs.reshape(N, d)
    y_flat = batch["targets"].reshape(N)
    prev_flat = batch["prev_ids"].reshape(N)
    w_flat = slot_w.reshape(N)

    use_kd = kd_alpha > 0.0 and ("kd_ids" in batch) and ("kd_logits" in batch)
    if use_kd:
        K_kd = int(batch["kd_ids"].shape[-1])
        kd_ids_flat = batch["kd_ids"].reshape(N, K_kd)
        kd_lg_flat = batch["kd_logits"].reshape(N, K_kd).astype(mx.float32)
        kd_valid_flat = batch.get("kd_valid", batch["slot_valid"]).reshape(N).astype(mx.float32)
    else:
        kd_ids_flat = kd_lg_flat = kd_valid_flat = None

    use_sel = sel_weight > 0.0
    K_sel = cfg.selector_top_k
    hp = weights[HP_KEY].astype(mx.float32)
    A_cb = weights["candidate_selector.predecessor_codebook"]
    B_cb = weights["candidate_selector.successor_codebook"]
    lm_w = lm_head_w if lm_head_w.dtype == dt else lm_head_w.astype(dt)
    lm_w = mx.stop_gradient(lm_w)

    def _chunk_body(hs_c, hp_w, A_w, B_w, y_c, w_c, prev_c, kd_i_c, kd_l_c, kd_v_c):
        # Full-vocab unary logits in FP32
        xm = hs_c if hs_c.dtype == dt else hs_c.astype(dt)
        U = (xm @ lm_w.T).astype(mx.float32)  # [C, V]
        y_idx = mx.stop_gradient(y_c)
        prev_idx = mx.stop_gradient(prev_c)

        # 1. Hard CE
        lse = mx.logsumexp(U, axis=-1)
        y_lg = mx.take_along_axis(U, y_idx[:, None], axis=-1)[:, 0]
        ce_vec = lse - y_lg
        ce_sum = (ce_vec * w_c).sum()

        # 2. Optional Top-K KD (full-vocab logsumexp denominator prevents mass leakage outside top-K)
        if use_kd:
            kd_idx = mx.stop_gradient(kd_i_c)
            inv_t = 1.0 / float(kd_temp)
            if kd_temp == 1.0:
                lse_t = lse
                stu_k = mx.take_along_axis(U, kd_idx, axis=-1) - lse_t[:, None]
            else:
                U_t = U * inv_t
                lse_t = mx.logsumexp(U_t, axis=-1)
                stu_k = mx.take_along_axis(U_t, kd_idx, axis=-1) - lse_t[:, None]
            t_scaled = kd_l_c * inv_t
            t_logp = t_scaled - mx.logsumexp(t_scaled, axis=-1, keepdims=True)
            t_p = mx.exp(t_logp)
            kd_vec = (float(kd_temp) ** 2) * (t_p * (t_logp - stu_k)).sum(axis=-1)
            # Blend per-slot using kd_v_c so slots without teacher KD cleanly fall back to hard CE
            eff_a = float(kd_alpha) * kd_v_c
            unary_vec = (1.0 - eff_a) * ce_vec + eff_a * kd_vec
            kd_sum = (kd_vec * w_c * kd_v_c).sum()
            kd_wsum = (w_c * kd_v_c).sum()
        else:
            unary_vec = ce_vec
            kd_sum = mx.array(0.0, dtype=mx.float32)
            kd_wsum = mx.array(0.0, dtype=mx.float32)

        unary_sum = (unary_vec * w_c).sum()

        # 3. Candidate Selector 16-way CE
        if use_sel:
            cand, unary = _topk_candidates(U, K_sel)  # [C, K], [C, K]
            cand = mx.stop_gradient(cand)
            if sel_detach_backbone:
                unary_in = mx.stop_gradient(unary)
                hs_in = mx.stop_gradient(hs_c)
            else:
                unary_in = unary
                hs_in = hs_c

            match = cand == y_idx[:, None]  # [C, K]
            hit = mx.any(match, axis=-1)  # [C]
            if sel_miss_policy == "replace":
                # Replace the lowest-ranked candidate slot with gold token when missed
                miss = ~hit
                gold_u = mx.stop_gradient(y_lg) if sel_detach_backbone else y_lg
                cand = mx.stop_gradient(
                    mx.concatenate([cand[:, :-1], mx.where(miss, y_idx, cand[:, -1])[:, None]], axis=-1)
                )
                unary_in = mx.concatenate(
                    [unary_in[:, :-1], mx.where(miss, gold_u, unary_in[:, -1])[:, None]], axis=-1
                )
                match = cand == y_idx[:, None]
                sel_active = w_c
            elif sel_miss_policy == "omit":
                sel_active = w_c * hit.astype(mx.float32)
            else:
                raise ValueError(f"unsupported sel_miss_policy {sel_miss_policy!r}")

            tgt_k = mx.stop_gradient(mx.argmax(match.astype(mx.int32), axis=-1))  # [C]
            # Bilinear transition score: unary + (A[prev] * (hs @ hp.T)) @ B[cand].T
            a_rows = A_w[prev_idx].astype(mx.float32)  # [C, r]
            b_rows = B_w[cand].astype(mx.float32)      # [C, K, r]
            proj = hs_in @ hp_w.T                      # [C, r]
            left = a_rows * proj                       # [C, r]
            sel_logits = unary_in + (b_rows @ left[:, :, None])[:, :, 0]  # [C, K]
            sel_ce = mx.logsumexp(sel_logits, axis=-1) - mx.take_along_axis(sel_logits, tgt_k[:, None], axis=-1)[:, 0]
            sel_sum = (sel_ce * sel_active).sum()
            sel_wsum = sel_active.sum()
            hit_sum = (hit.astype(mx.float32) * w_c).sum()
        else:
            sel_sum = mx.array(0.0, dtype=mx.float32)
            sel_wsum = mx.array(0.0, dtype=mx.float32)
            hit_sum = mx.array(0.0, dtype=mx.float32)

        return unary_sum, ce_sum, kd_sum, kd_wsum, sel_sum, sel_wsum, hit_sum

    use_ckpt = head_chunk < N
    dummy = mx.zeros((1,), dtype=mx.float32)

    def _make_slice(y_s, w_s, p_s, ki_s, kl_s, kv_s):
        def _eval_slice(hs_c, hp_w, A_w, B_w):
            return _chunk_body(hs_c, hp_w, A_w, B_w, y_s, w_s, p_s, ki_s, kl_s, kv_s)

        return mx.checkpoint(_eval_slice) if use_ckpt else _eval_slice

    unary_sum = ce_sum = kd_sum = kd_wsum = sel_sum = sel_wsum = hit_sum = mx.array(0.0, dtype=mx.float32)
    step = max(1, int(head_chunk))
    for s in range(0, N, step):
        e = min(N, s + step)
        fn = _make_slice(
            y_flat[s:e],
            w_flat[s:e],
            prev_flat[s:e],
            kd_ids_flat[s:e] if use_kd else dummy,
            kd_lg_flat[s:e] if use_kd else dummy,
            kd_valid_flat[s:e] if use_kd else dummy,
        )
        u_s, c_s, k_s, kw_s, sl_s, sw_s, h_s = fn(hs_flat[s:e], hp, A_cb, B_cb)
        unary_sum = unary_sum + u_s
        ce_sum = ce_sum + c_s
        kd_sum = kd_sum + k_s
        kd_wsum = kd_wsum + kw_s
        sel_sum = sel_sum + sl_s
        sel_wsum = sel_wsum + sw_s
        hit_sum = hit_sum + h_s

    w_tot = w_flat.sum()
    w_den = mx.maximum(w_tot, 1.0)
    unary_loss = unary_sum / w_den
    ce_loss = ce_sum / w_den
    kd_loss = kd_sum / mx.maximum(kd_wsum, 1.0)
    sel_loss = mx.where(sel_wsum > 0.0, sel_sum / mx.maximum(sel_wsum, 1.0), 0.0)
    sel_hit = hit_sum / w_den
    total = unary_loss + (float(sel_weight) * sel_loss if use_sel else 0.0)
    metrics = {
        "total": total,
        "unary": unary_loss,
        "ce": ce_loss,
        "kd": kd_loss,
        "sel": sel_loss,
        "sel_hit": sel_hit,
        "w_sum": w_tot,
    }
    return total, metrics


# --------------------------------------------------------------------------- shard reader & packer

@dataclass
class LoadedShard:
    path: Path
    split: str
    tokens: np.ndarray          # [N_tok] int32
    taps: mx.array              # [N_tok, 5*d] bfloat16 (stays on unified memory; zero-copy slice!)
    loss_mask: np.ndarray       # [N_tok] uint8
    seq_offsets: np.ndarray     # [N_seq + 1] int64
    seq_pos_offsets: np.ndarray # [N_seq] int32
    kd_ids: np.ndarray | None   # [N_mask, K_kd] int32
    kd_logits: np.ndarray | None  # [N_mask, K_kd] float16
    kd_index: np.ndarray | None   # [N_tok] int32 (-1 if unmasked, else index into kd_ids/kd_logits)

    @property
    def n_seqs(self) -> int:
        return int(self.seq_offsets.shape[0]) - 1


def load_shard(path: Path | str, split: str = "train") -> LoadedShard:
    """Load one `.safetensors` tap shard; keeps `taps` as BF16 `mx.array` to avoid double-RAM copies."""
    p = Path(path).expanduser()
    d = mx.load(str(p))
    tokens = np.array(d["tokens"], dtype=np.int32)
    taps = d["taps"]
    loss_mask = np.array(d["loss_mask"], dtype=np.uint8)
    seq_offsets = np.array(d["seq_offsets"], dtype=np.int64)
    seq_pos_offsets = np.array(d["seq_pos_offsets"], dtype=np.int32)
    kd_ids = np.array(d["kd_ids"], dtype=np.int32) if "kd_ids" in d else None
    kd_logits = np.array(d["kd_logits"], dtype=np.float16) if "kd_logits" in d else None
    kd_index = None
    if kd_ids is not None:
        m = loss_mask != 0
        kd_index = np.full(tokens.shape[0], -1, dtype=np.int32)
        kd_index[m] = np.arange(int(m.sum()), dtype=np.int32)
        assert kd_ids.shape[0] == int(m.sum()), f"{p.name}: kd_ids rows {kd_ids.shape[0]} != masked {int(m.sum())}"
    mx.eval(taps)
    return LoadedShard(p, split, tokens, taps, loss_mask, seq_offsets, seq_pos_offsets, kd_ids, kd_logits, kd_index)


def eligible_anchors(loss_mask: np.ndarray) -> np.ndarray:
    """Local indices `a` within a sequence where `a + 1 < L` and `loss_mask[a + 1] == 1`
    and (either `loss_mask[a] == 1` or `a == first_masked - 1` when `a >= 0`).

    Wait: including `a = span_start - 1` (the last prompt/header token before the first assistant token)
    teaches DFlash2 to draft the very first assistant token too! However, if the first assistant token
    itself is the first anchor (as in `qwen4/step.py` where `prefill` produces token 0 and DFlash2 drafts
    from token 0 onward), `loss_mask[a] == 1` AND `loss_mask[a + 1] == 1` matches `step.py` exactly.
    """
    L = int(loss_mask.shape[0])
    if L < 2:
        return np.empty((0,), dtype=np.int32)
    ok = (loss_mask[:-1] != 0) & (loss_mask[1:] != 0)
    return np.flatnonzero(ok).astype(np.int32)


def pack_windows(
    samples: list[dict],
    *,
    block_size: int = 8,
    mask_token_id: int = 248077,
    sliding_window: int = 2048,
    use_kd: bool = False,
) -> dict[str, mx.array]:
    """Pack a list of sliced sequence windows into one multi-anchor training batch dict of `mx.array`s.

    Each item in `samples` has:
      - `taps`: `mx.array [T_i, 5*d]` (context taps for `[c0 : c1]`)
      - `pos_ctx`: `np.ndarray [T_i]` int32
      - `tokens`: `np.ndarray [L_i]` int32 (full local sequence)
      - `loss_mask`: `np.ndarray [L_i]` uint8
      - `pos_offset`: int (true absolute position of local index 0)
      - `anchors`: `np.ndarray [M_i]` int32 (local indices into `tokens`)
      - optional `kd_ids`: `np.ndarray [N_mask, K_kd]` int32, `kd_logits`: `np.ndarray [N_mask, K_kd]` float16,
        `kd_index`: `np.ndarray [L_i]` int32
    """
    B = int(block_size)
    E = B - 1
    ctx_taps_list = []
    pos_ctx_list = []
    sid_ctx_list = []

    blk_ids_list = []
    pos_anchor_list = []
    sid_blk_list = []
    targets_list = []
    prev_ids_list = []
    slot_valid_list = []

    kd_ids_list = []
    kd_lg_list = []
    kd_val_list = []
    K_kd = 0
    if use_kd:
        for s in samples:
            if s.get("kd_ids") is not None:
                K_kd = int(s["kd_ids"].shape[1])
                break
        if K_kd == 0:
            use_kd = False

    for sid, s in enumerate(samples):
        t_ctx = s["taps"]
        T_i = int(t_ctx.shape[0])
        if T_i > 0:
            ctx_taps_list.append(t_ctx)
            pos_ctx_list.append(s["pos_ctx"].astype(np.int32))
            sid_ctx_list.append(np.full(T_i, sid, dtype=np.int32))

        toks = s["tokens"]
        lmask = s["loss_mask"]
        L_i = int(toks.shape[0])
        p0 = int(s["pos_offset"])
        anchors = s["anchors"]
        M_i = int(anchors.shape[0])

        blk = np.full((M_i, B), mask_token_id, dtype=np.int32)
        blk[:, 0] = toks[anchors]
        tgt = np.zeros((M_i, E), dtype=np.int32)
        prv = np.zeros((M_i, E), dtype=np.int32)
        val = np.zeros((M_i, E), dtype=np.float32)

        s_kd_ids = s.get("kd_ids")
        s_kd_lg = s.get("kd_logits")
        s_kd_idx = s.get("kd_index")
        has_kd = use_kd and s_kd_ids is not None and s_kd_lg is not None and s_kd_idx is not None
        if use_kd:
            kdi = np.zeros((M_i, E, K_kd), dtype=np.int32)
            kdl = np.zeros((M_i, E, K_kd), dtype=np.float32)
            kdv = np.zeros((M_i, E), dtype=np.float32)

        for mi, a in enumerate(anchors):
            a = int(a)
            contig = True
            for e in range(E):
                pos_t = a + 1 + e
                if contig and pos_t < L_i and lmask[pos_t] != 0:
                    tgt[mi, e] = int(toks[pos_t])
                    prv[mi, e] = int(toks[pos_t - 1])
                    val[mi, e] = 1.0
                    if has_kd:
                        ki = int(s_kd_idx[pos_t])
                        if ki >= 0:
                            kdi[mi, e] = s_kd_ids[ki]
                            kdl[mi, e] = s_kd_lg[ki].astype(np.float32)
                            kdv[mi, e] = 1.0
                else:
                    contig = False

        blk_ids_list.append(blk)
        pos_anchor_list.append((anchors + p0).astype(np.int32))
        sid_blk_list.append(np.full(M_i, sid, dtype=np.int32))
        targets_list.append(tgt)
        prev_ids_list.append(prv)
        slot_valid_list.append(val)
        if use_kd:
            kd_ids_list.append(kdi)
            kd_lg_list.append(kdl)
            kd_val_list.append(kdv)

    if ctx_taps_list:
        F_ctx = mx.concatenate(ctx_taps_list, axis=0)
        pos_ctx = np.concatenate(pos_ctx_list, axis=0)
        sid_ctx = np.concatenate(sid_ctx_list, axis=0)
    else:
        d_tap = int(samples[0]["taps"].shape[1])
        F_ctx = mx.zeros((0, d_tap), dtype=mx.bfloat16)
        pos_ctx = np.empty((0,), dtype=np.int32)
        sid_ctx = np.empty((0,), dtype=np.int32)

    blk_ids = np.concatenate(blk_ids_list, axis=0)
    pos_anchor = np.concatenate(pos_anchor_list, axis=0)
    sid_blk = np.concatenate(sid_blk_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    prev_ids = np.concatenate(prev_ids_list, axis=0)
    slot_valid = np.concatenate(slot_valid_list, axis=0)

    bmask = build_multi_anchor_mask(pos_ctx, sid_ctx, pos_anchor, sid_blk, B, sliding_window)
    # Additive float32 mask (-inf disallowed, 0.0 allowed) for MLX SDPA
    amask = np.where(bmask, 0.0, -np.inf).astype(np.float32)[None, None, :, :]

    out = {
        "F_ctx": F_ctx,
        "pos_ctx": mx.array(pos_ctx, dtype=mx.int32),
        "blk_ids": mx.array(blk_ids, dtype=mx.int32),
        "pos_anchor": mx.array(pos_anchor, dtype=mx.int32),
        "attn_mask": mx.array(amask, dtype=mx.float32),
        "targets": mx.array(targets, dtype=mx.int32),
        "prev_ids": mx.array(prev_ids, dtype=mx.int32),
        "slot_valid": mx.array(slot_valid, dtype=mx.float32),
    }
    if use_kd:
        out["kd_ids"] = mx.array(np.concatenate(kd_ids_list, axis=0), dtype=mx.int32)
        out["kd_logits"] = mx.array(np.concatenate(kd_lg_list, axis=0), dtype=mx.float32)
        out["kd_valid"] = mx.array(np.concatenate(kd_val_list, axis=0), dtype=mx.float32)
    return out


class ShardDataset:
    """Streams packed multi-anchor training batches from a directory of `.safetensors` tap shards."""

    def __init__(self, data_dir: Path | str, split: str = "train"):
        self.root = Path(data_dir).expanduser()
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.split = split
        self.entries = [s for s in self.manifest["shards"] if s["split"] == split]
        self.sliding_window = int(self.manifest.get("sliding_window", 2048))
        self.kd_top_k = int(self.manifest.get("kd_top_k", 0))
        self._cache: dict[str, LoadedShard] = {}

    def load_all(self) -> list[LoadedShard]:
        out = []
        for e in self.entries:
            fn = e["file"]
            if fn not in self._cache:
                self._cache[fn] = load_shard(self.root / fn, split=self.split)
            out.append(self._cache[fn])
        return out

    def _window_from_seq(
        self,
        shard: LoadedShard,
        seq_idx: int,
        rng: np.random.Generator,
        *,
        anchors_per_seq: int,
        span_max: int,
    ) -> dict | None:
        s0 = int(shard.seq_offsets[seq_idx])
        s1 = int(shard.seq_offsets[seq_idx + 1])
        toks = shard.tokens[s0:s1]
        lmask = shard.loss_mask[s0:s1]
        p0 = int(shard.seq_pos_offsets[seq_idx])
        elig = eligible_anchors(lmask)
        if elig.size == 0:
            return None

        # Bound context length <= sliding_window - 1 + span_max (~4095) even on 100k-token traces
        if int(elig[-1] - elig[0]) > span_max:
            start_a = int(elig[rng.integers(0, elig.size)])
            lo_a = max(int(elig[0]), min(start_a, int(elig[-1]) - span_max))
            hi_a = lo_a + span_max
            cand = elig[(elig >= lo_a) & (elig <= hi_a)]
            if cand.size == 0:
                cand = elig
        else:
            cand = elig

        k = min(int(anchors_per_seq), int(cand.size))
        chosen = np.sort(rng.choice(cand, size=k, replace=False)).astype(np.int32)
        c0 = max(0, int(chosen[0]) - (self.sliding_window - 1))
        c1 = int(chosen[-1])  # strictly < max anchor + 0: max anchor reads up to chosen[-1] - 1

        item = {
            "taps": shard.taps[s0 + c0 : s0 + c1],
            "pos_ctx": np.arange(p0 + c0, p0 + c1, dtype=np.int32),
            "tokens": toks,
            "loss_mask": lmask,
            "pos_offset": p0,
            "anchors": chosen,
        }
        if shard.kd_ids is not None and shard.kd_logits is not None and shard.kd_index is not None:
            item["kd_ids"] = shard.kd_ids
            item["kd_logits"] = shard.kd_logits
            item["kd_index"] = shard.kd_index[s0:s1]
        return item

    def iter_batches(
        self,
        *,
        cfg: DFlashTrainConfig,
        seed: int = 0,
        anchors_per_seq: int = 32,
        pack_max_ctx: int = 4096,
        pack_max_anchors: int = 64,
        span_max: int = 2048,
        use_kd: bool = False,
        infinite: bool = True,
    ):
        """Yield packed multi-anchor batches with zero-padding greedy bin packing."""
        rng = np.random.default_rng(seed)
        shards = self.load_all()
        if not shards:
            raise ValueError(f"no {self.split!r} shards in {self.root}")

        while True:
            order = [(si, qi) for si, sh in enumerate(shards) for qi in range(sh.n_seqs)]
            rng.shuffle(order)
            cur: list[dict] = []
            cur_ctx = 0
            cur_anc = 0

            yielded = 0
            for si, qi in order:
                w = self._window_from_seq(
                    shards[si],
                    qi,
                    rng,
                    anchors_per_seq=min(anchors_per_seq, pack_max_anchors),
                    span_max=span_max,
                )
                if w is None:
                    continue
                w_ctx = int(w["taps"].shape[0])
                w_anc = int(w["anchors"].shape[0])
                if cur and (cur_ctx + w_ctx > pack_max_ctx or cur_anc + w_anc > pack_max_anchors):
                    yielded += 1
                    yield pack_windows(
                        cur,
                        block_size=cfg.block_size,
                        mask_token_id=cfg.mask_token_id,
                        sliding_window=cfg.sliding_window,
                        use_kd=use_kd,
                    )
                    cur, cur_ctx, cur_anc = [], 0, 0
                cur.append(w)
                cur_ctx += w_ctx
                cur_anc += w_anc

            if cur:
                yielded += 1
                yield pack_windows(
                    cur,
                    block_size=cfg.block_size,
                    mask_token_id=cfg.mask_token_id,
                    sliding_window=cfg.sliding_window,
                    use_kd=use_kd,
                )
            if yielded == 0:
                raise ValueError(f"split {self.split!r} in {self.root} has zero eligible anchors")
            if not infinite:
                break


# --------------------------------------------------------------------------- fast offline evaluation

def _contiguous_masked_spans(loss_mask: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous `[start, end)` intervals where `loss_mask != 0`."""
    spans: list[tuple[int, int]] = []
    n = int(loss_mask.shape[0])
    i = 0
    while i < n:
        if loss_mask[i] != 0:
            j = i + 1
            while j < n and loss_mask[j] != 0:
                j += 1
            if j - i >= 2:
                spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def eval_offline(
    dflash_path: Path | str,
    shards: list[LoadedShard],
    embed_w: mx.array,
    lm_head_w: mx.array,
    *,
    q8: bool = False,
    draft_vocab: int = 0,
    min_sure: float = 0.5,
    max_seqs: int = 0,
) -> dict:
    """Fast exact speculative simulation on harvested tap shards (no 35B GGUF needed).

    Walks every contiguous supervised span with `DFlash2` (`q8=False` or `q8=True`) and reports:
      - `tok_per_pass`: selector walk (`min_sure=0.0`, full 7 drafts)
      - `tok_per_pass_sure`: selector walk truncated by running confidence `min_sure` (+ `drafted_per_pass`, `kept_rate`)
      - `unary_tok_per_pass`: unary argmax (`cand[:, 0]`) walk & `selector_lift`
      - `survival`: `[p(kept >= 1), ..., p(kept >= E)]`
      - `slot_top1`, `slot_top16`: per-slot accuracy / candidate recall across all visited anchors
    """
    D = DFlash2(dflash_path, q8=q8)
    E = D.block - 1
    eff_vocab = max(D.top_k, int(draft_vocab)) if draft_vocab else 0
    head_mat = lm_head_w[:eff_vocab] if eff_vocab and eff_vocab < lm_head_w.shape[0] else lm_head_w
    head_dt = mx.bfloat16 if head_mat.dtype == mx.bfloat16 else mx.float32
    head_use = head_mat if head_mat.dtype == head_dt else head_mat.astype(head_dt)
    mx.eval(head_use)

    def head_fn(hs: mx.array) -> mx.array:
        xm = hs if hs.dtype == head_dt else hs.astype(head_dt)
        return (xm @ head_use.T).astype(mx.float32)

    # Track stats for selector (full), selector (min_sure), and unary-only walks
    sel_passes = sel_kept = 0
    sure_passes = sure_drafted = sure_kept = 0
    un_passes = un_kept = 0
    hist = np.zeros(D.block, dtype=np.int64)
    slot_top1 = np.zeros(E, dtype=np.int64)
    slot_top16 = np.zeros(E, dtype=np.int64)
    slot_cnt = np.zeros(E, dtype=np.int64)
    n_seqs_done = 0

    for sh in shards:
        for qi in range(sh.n_seqs):
            if max_seqs and n_seqs_done >= max_seqs:
                break
            s0 = int(sh.seq_offsets[qi])
            s1 = int(sh.seq_offsets[qi + 1])
            toks = sh.tokens[s0:s1]
            lmask = sh.loss_mask[s0:s1]
            p0 = int(sh.seq_pos_offsets[qi])
            spans = _contiguous_masked_spans(lmask)
            if not spans:
                continue
            n_seqs_done += 1

            F_seq = sh.taps[s0:s1].astype(mx.float32)
            ctx_all = D.context(F_seq, p0)
            mx.eval(ctx_all)

            # Cache (cand, score) per local anchor so selector / min_sure / unary reuse forward passes where aligned
            cache_anchor: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            def probe(local_a: int) -> tuple[np.ndarray, np.ndarray]:
                got = cache_anchor.get(local_a)
                if got is not None:
                    return got
                abs_L = p0 + local_a
                lo = max(0, local_a - (D.window - 1))
                ctx = [(K[lo:local_a], V[lo:local_a]) for K, V in ctx_all]
                ids = mx.array([int(toks[local_a])] + [D.mask_id] * E, dtype=mx.uint32)
                x = embed_w[ids].astype(mx.float32)
                h = D.hidden(x, mx.arange(abs_L, abs_L + D.block, dtype=mx.int32), ctx, D.mask(local_a - lo, abs_L))
                cand_mx, score_mx = D.lattice(h, ids[:1], head_fn)
                mx.eval(cand_mx, score_mx)
                res = (np.array(cand_mx), np.array(score_mx))
                cache_anchor[local_a] = res
                return res

            for sp0, sp1 in spans:
                # 1. Selector walk (full E drafts)
                a = sp0
                while a + 1 < sp1:
                    cand, score = probe(a)
                    drafts, _ = D.walk(cand, score)
                    avail = min(E, sp1 - a - 1)
                    for e in range(avail):
                        y = int(toks[a + 1 + e])
                        slot_cnt[e] += 1
                        if int(cand[e, 0]) == y:
                            slot_top1[e] += 1
                        if y in cand[e]:
                            slot_top16[e] += 1
                    n = 0
                    while n < avail and drafts[n] == int(toks[a + 1 + n]):
                        n += 1
                    sel_passes += 1
                    sel_kept += n
                    hist[n] += 1
                    a += n + 1

                # 2. Selector walk with min_sure cutoff
                a = sp0
                while a + 1 < sp1:
                    cand, score = probe(a)
                    drafts, sure = D.walk(cand, score)
                    avail = min(E, sp1 - a - 1)
                    k = 0
                    p_run = 1.0
                    while k < avail:
                        p_run *= sure[k]
                        if p_run < min_sure:
                            break
                        k += 1
                    n = 0
                    while n < k and drafts[n] == int(toks[a + 1 + n]):
                        n += 1
                    sure_passes += 1
                    sure_drafted += k
                    sure_kept += n
                    a += n + 1

                # 3. Unary-only walk (`cand[:, 0]`)
                a = sp0
                while a + 1 < sp1:
                    cand, _ = probe(a)
                    avail = min(E, sp1 - a - 1)
                    n = 0
                    while n < avail and int(cand[n, 0]) == int(toks[a + 1 + n]):
                        n += 1
                    un_passes += 1
                    un_kept += n
                    a += n + 1

        if max_seqs and n_seqs_done >= max_seqs:
            break

    sel_tpp = (sel_kept + sel_passes) / max(sel_passes, 1)
    sure_tpp = (sure_kept + sure_passes) / max(sure_passes, 1)
    un_tpp = (un_kept + un_passes) / max(un_passes, 1)
    tot_h = max(int(hist.sum()), 1)
    return {
        "n_seqs": n_seqs_done,
        "passes": sel_passes,
        "tok_per_pass": float(sel_tpp),
        "unary_tok_per_pass": float(un_tpp),
        "selector_lift": float(sel_tpp - un_tpp),
        "tok_per_pass_sure": float(sure_tpp),
        "drafted_per_pass_sure": float(sure_drafted / max(sure_passes, 1)),
        "kept_rate_sure": float(sure_kept / max(sure_drafted, 1)),
        "survival": [float(hist[j:].sum() / tot_h) for j in range(1, D.block)],
        "slot_top1": [float(slot_top1[e] / max(int(slot_cnt[e]), 1)) for e in range(E)],
        "slot_top16": [float(slot_top16[e] / max(int(slot_cnt[e]), 1)) for e in range(E)],
        "q8": q8,
        "draft_vocab": draft_vocab,
    }
