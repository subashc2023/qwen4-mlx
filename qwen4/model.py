"""Qwen4-35B-A3B forward pass in MLX: the reference path, written for correctness first.

See MODEL.md for what each part does. One conversation at a time; activations in float32.
Q8_0 weights become MLX 8-bit affine arrays (exact); BF16 weights stay BF16 and are promoted
to float32 inside the matmul.
"""

from __future__ import annotations

import ctypes
import math
import mmap
import threading
import time
import weakref
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()

from pathlib import Path

from .gguf import BF16, F16, F32, GGUF, Q8_0
from . import kernels_step as K
from .kernels import gated_delta

EPS = 1e-6

# madvise through ctypes, not mmap.madvise: it lets go of the GIL while the kernel works, so a prompt chunk's ~32k
# calls on a thread of their own leave the main thread free (`Qwen4.ple_fetch`)
_madvise = ctypes.CDLL(None, use_errno=True).madvise
_madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

# Forms of the prompt pass (tests/qwen4_prompt_exact.py compares them on what the model writes after a prompt):
PROMPT_ATTN_F16 = False  # a chunk's attention in float16 through MLX's kernel (the queries rounded, the cache's
#   float16 keys and values as they are), and past 2,051 tokens through a mask of each token's selected blocks up to
#   MASKED_ATTN_MAX of context (faster than attn_many up to ~32k): ~10% faster prompts, but answers move ~2.5x further
#   from the step's (median KL 1.2e-5 against 4.5e-6, 2026-12-05), so off: float32, attn_many past 2,051
MASKED_ATTN_MAX = 12288  # past this length, tiled `attn_many(..., fast=True)` beats masked SDPA (~12.3 ms vs 16.8-25.5 ms)
MOE_LHS = False  # the experts' input rows read through lhs_indices: ~3x slower (the old form)
_x16 = False  # set while the graph of a chunk read with `x16` is built (`Qwen4.__call__`): the chunk's 8-bit products
#   (the dense Q8_0 matrices and the experts) take float16 inputs. MLX then runs them on the GPU's matrix units
#   whatever TF32 says, ~1.4x faster than TF32's float32 products and half as far from the exact ones (3.5e-4
#   against 7e-4 of a product's size). Their results stay float16 up to the next fused stretch, which reads them
#   as float32: no pass over a chunk's tensors only to change their type. Inputs and results stay far inside
#   float16's range (largest seen 2,000 and 420, on junk prompts; it ends at 65,504), and `Cache.finite` tells
#   whether they did (`Session.prefill` reads the chunk again in float32 if not)

ROPE_SECTIONS = (11, 11, 10)  # rotated pairs turned by a position's time, height and width (`rope_sections`)
IMAGE_BASE = 1 << 30  # ids from here up, in a token list, are image rows (`image_ids`); below 2**31, as token lists are int32


# --------------------------------------------------------------------------- config


@dataclass
class Config:
    n_layer: int  # trunk layers (40); the MTP block is layer n_layer
    d: int
    hc: int
    hc_rank: int
    n_vocab: int
    # linear attention
    lin_k_heads: int
    lin_v_heads: int
    lin_dim: int
    conv_kernel: int
    # sparse attention
    n_head: int
    n_kv_head: int
    head_dim: int
    rope_dims: int
    rope_base: float
    idx_heads: int
    idx_dim: int
    idx_top_k: int
    kpool: int
    # MoE
    n_expert: int
    n_expert_used: int
    # n-gram block
    ple_layer: int
    ple_ngram: int
    ple_heads_per_ngram: int
    ple_conv_kernel: int
    ple_dim: int
    ple_eos: int
    ple_image: int  # the token an image row hashes as (and whose embedding the MTP block reads for it)
    ple_mult: list[int]
    ple_offsets: list[int]
    ple_vocab: list[int]
    recurrent: list[bool] = field(default_factory=list)

    @classmethod
    def from_gguf(cls, g: GGUF) -> "Config":
        m = g.metadata
        a = "qwen4exp."
        ratios = [r for r in m[a + "attention.compress_ratios"] if r]
        return cls(
            n_layer=m[a + "block_count"] - m.get(a + "nextn_predict_layers", 0),
            d=m[a + "embedding_length"],
            hc=m[a + "hyper_connection.count"],
            hc_rank=m[a + "hyper_connection.low_rank"],
            n_vocab=g.tensors["output.weight"].shape[0],
            lin_k_heads=m[a + "ssm.group_count"],
            lin_v_heads=m[a + "ssm.time_step_rank"],
            lin_dim=m[a + "ssm.state_size"],
            conv_kernel=m[a + "ssm.conv_kernel"],
            n_head=m[a + "attention.head_count"],
            n_kv_head=m[a + "attention.head_count_kv"],
            head_dim=m[a + "attention.key_length"],
            rope_dims=m[a + "rope.dimension_count"],
            rope_base=float(m[a + "rope.freq_base"]),
            idx_heads=m[a + "attention.indexer.head_count"],
            idx_dim=m[a + "attention.indexer.key_length"],
            idx_top_k=m[a + "attention.indexer.top_k"],
            kpool=ratios[0],
            n_expert=m[a + "expert_count"],
            n_expert_used=m[a + "expert_used_count"],
            ple_layer=m[a + "ple.layers"][0],
            ple_ngram=m[a + "ple.ngram_size"],
            ple_heads_per_ngram=m[a + "ple.heads_per_ngram"],
            ple_conv_kernel=m[a + "ple.conv_kernel"],
            ple_dim=m[a + "embedding_length_per_layer_input"],
            ple_eos=m[a + "ple.eos_token_id"],
            ple_image=m.get(a + "ple.image_token_id") or m[a + "ple.eos_token_id"],
            ple_mult=list(m[a + "ple.layer_multipliers"]),
            ple_offsets=list(m[a + "ple.head_offsets"]),
            ple_vocab=list(m[a + "ple.head_vocab_sizes"]),
            recurrent=list(m[a + "attention.recurrent_layers"]),
        )


# --------------------------------------------------------------------------- weights


@dataclass
class Q8:
    """A Q8_0 matrix as MLX 8-bit affine arrays: w uint32 [..., out, in/4], scales/biases f16 [..., out, in/32]."""

    w: mx.array
    scales: mx.array
    biases: mx.array

    def __matmul__(self, x: mx.array) -> mx.array:  # W @ x for x [..., in], in float32
        y = self.mm(x)
        return y.astype(mx.float32) if _x16 else y

    def mm(self, x: mx.array) -> mx.array:
        """W @ x as the pass multiplies: where `_x16` is set, on float16 inputs with a float16 result (for a fused
        stretch to read); W @ x otherwise."""
        if _x16:
            x = x.astype(mx.float16)
        return mx.quantized_matmul(x, self.w, self.scales, self.biases, transpose=True, group_size=32, bits=8)

    def rows(self, idx: mx.array) -> mx.array:
        """Rows idx, dequantized to float32."""
        return mx.dequantize(self.w[idx], self.scales[idx].astype(mx.float32), self.biases[idx].astype(mx.float32), group_size=32, bits=8)


class Dense:
    """A float matrix [out, in] (BF16, F16 or F32)."""

    def __init__(self, w: mx.array):
        self.w = w

    def __matmul__(self, x: mx.array) -> mx.array:
        if _x16:
            x = x.astype(mx.float32)  # a float matrix multiplies in float32 in every form
        return x @ self.w.T

    def mm(self, x: mx.array) -> mx.array:
        return self @ x


def _q8(a: mx.array | np.ndarray) -> Q8:
    """Raw Q8_0 blocks (..., nb, 34), uint8, to MLX 8-bit affine arrays. q + 128 as uint8, scale d, bias -128 d."""
    if not isinstance(a, mx.array):  # numpy blocks (tests, scripts); the loader passes MLX's own
        a = mx.array(a)
    scales = a[..., :2].flatten().view(mx.float16).reshape(a.shape[:-1])
    q = mx.bitwise_xor(a[..., 2:], mx.array(0x80, dtype=mx.uint8))
    w = mx.contiguous(q).reshape(*a.shape[:-2], a.shape[-2] * 32).view(mx.uint32)
    return Q8(w, scales, scales * -128)


def _load(g: "_ReadAhead", name: str):
    a = g.read(name)
    return _q8(a) if g.tensors[name].ggml_type == Q8_0 else a


def quantize_q8(w: mx.array) -> Q8:
    """A float matrix [..., C] to Q8_0, the way llama.cpp's quantize does it: per 32 values d = amax / 127,
    q = round(w / d) with the float32 d, then d stored as f16."""
    shape = w.shape
    x = w.astype(mx.float32).reshape(*shape[:-1], shape[-1] // 32, 32)
    d = mx.abs(x).max(axis=-1, keepdims=True) / 127.0
    inv = mx.where(d > 0, 1.0 / mx.where(d > 0, d, 1.0), 0.0)
    q = mx.clip(mx.round(x * inv), -127, 127).astype(mx.int16) + 128
    wq = q.astype(mx.uint8).reshape(*shape[:-1], shape[-1]).view(mx.uint32)
    scales = d[..., 0].astype(mx.float16)
    return Q8(wq, scales, scales * -128)


def _mat(g: GGUF, name: str, dense_q8: bool = False, lora=None):
    w = _load(g, name)
    d = lora.delta(name, g.tensors[name].shape) if lora is not None else None
    if d is not None:  # a LoRA adapter merged in (lora.py): W + scale * B @ A in float32, back to BF16
        if isinstance(w, Q8) or w.dtype != mx.bfloat16:
            raise ValueError(f"{name}: an adapter can be merged into BF16 matrices only")
        w = (w.astype(mx.float32) + mx.array(d)).astype(mx.bfloat16)
    if isinstance(w, Q8):
        return w
    if dense_q8 and w.dtype == mx.bfloat16:
        return quantize_q8(w)
    return Dense(w)


ENGRAM = "per_layer_token_embd.weight"  # the n-gram table


def find_engram(gguf: str | Path) -> Path | None:
    """The n-gram table (the "engram") as BF16 in a file of its own, where there is one: `engram/*engram-BF16*.gguf*`
    beside the quant's folder, as unsloth's repository lays it out (its files end in `.gguf_file`), or in the folder
    of the GGUF itself. The table is 20.5B values of which a token reads sixteen rows of 128, from disk, so BF16
    costs no memory and no time over the Q8_0 table a quant comes with, only 41 GB of disk against 22."""
    d = Path(gguf).resolve().parent
    for folder in (d.parent / "engram", d):
        found = sorted(folder.glob("*engram-BF16*.gguf*"))
        if found:
            return found[0]
    return None


_alloc = mx.fast.metal_kernel(name="qwen4_alloc", input_names=["x"], output_names=["out"], source="")


def empty(shape, dtype=mx.uint8) -> mx.array:
    """An array whose memory nothing writes, to be filled through its buffer (`memoryview`) once evaluated: a file
    read straight into MLX's memory. (mx.zeros writes it, and `mx.array` of a numpy buffer copies it: either way a
    second pass over fresh memory, on the thread that makes it.)"""
    if math.prod(shape) == 0:
        return mx.zeros(shape, dtype)
    return _alloc(inputs=[mx.array(0, mx.uint8)], output_shapes=[tuple(shape)], output_dtypes=[dtype], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                  stream=mx.gpu)[0]


_MX = {F32: mx.float32, F16: mx.float16, BF16: mx.bfloat16}


def _shaped(t, a: mx.array) -> mx.array:
    """A tensor's bytes (uint8) in `GGUF.raw`'s shape, BF16 as bfloat16: Q8_0 as (..., blocks, 34) uint8."""
    if t.ggml_type == Q8_0:
        return a.reshape(*t.shape[:-1], t.shape[-1] // 32, 34)
    if t.ggml_type not in _MX:
        raise ValueError(f"{t.name}: ggml type {t.ggml_type} is not loaded")
    return a.view(_MX[t.ggml_type]).reshape(t.shape)


def read_mx(g: GGUF, names) -> dict[str, mx.array]:
    """Tensors of `g` as MLX arrays (`_shaped`), read with file reads straight into MLX's memory, several at once."""
    ts = [g.tensors[n] for n in names]
    bufs = [empty((t.nbytes,)) for t in ts]
    mx.eval(bufs)
    with ThreadPoolExecutor(4, thread_name_prefix="qwen4-read") as ex:
        list(ex.map(lambda t, mv: t.file.read_into(mv, t.offset), ts, [memoryview(b) for b in bufs]))
    return {t.name: _shaped(t, b) for t, b in zip(ts, bufs)}


class _ReadAhead:
    """The loader's reads, straight into MLX's memory (`empty`), with the next layer's tensors read on a thread of
    their own while the current layer's are converted (the conversion holds the GPU, the reads the disk). At most one
    layer ahead: about a gigabyte of reads waiting."""

    def __init__(self, g: GGUF):
        self.g, self.tensors = g, g.tensors
        self._ahead: dict[str, tuple[mx.array, Future]] = {}
        self._ex = ThreadPoolExecutor(1, thread_name_prefix="qwen4-read-ahead")

    def ahead(self, prefix: str) -> None:
        """Start reading every tensor whose name starts with `prefix` (the n-gram table never). The arrays are made
        here, on the caller's thread: the reading thread only fills their memory."""
        ts = [t for name, t in self.tensors.items() if name.startswith(prefix) and name != ENGRAM and name not in self._ahead]
        bufs = [empty((t.nbytes,)) for t in ts]
        mx.eval(bufs)
        for t, b in zip(ts, bufs):
            self._ahead[t.name] = (b, self._ex.submit(t.file.read_into, memoryview(b), t.offset))

    def read(self, name: str) -> mx.array:
        """The tensor as `_shaped` gives it."""
        t = self.tensors[name]
        b, f = self._ahead.pop(name, (None, None))
        if f is not None:
            f.result()
        else:
            b = empty((t.nbytes,))
            mx.eval(b)
            t.file.read_into(memoryview(b), t.offset)
        return _shaped(t, b)

    def close(self) -> None:
        """Drop reads nobody asked for (a tensor of the file the model does not use) and stop the thread."""
        for _, f in self._ahead.values():
            f.cancel()
        self._ex.shutdown(wait=True)  # before the arrays go: a read under way writes into one
        self._ahead.clear()


class Weights:
    def __init__(self, g: GGUF, cfg: Config, verbose: bool = False, dense_q8: bool = False, lora=None, engram: GGUF | None = None):
        """dense_q8: hold the BF16 projection matrices as Q8_0 (half the bytes a token reads; close to the
        checkpoint, not equal). lora: a `lora.Lora` merged into the attention matrices."""
        t0 = time.time()
        self.cfg = cfg
        self.dense_q8 = dense_q8
        self.lora_tag = lora.tag if lora is not None and lora.scale else None

        file = g
        g = _ReadAhead(file)  # what the weights are read through; `file` for the n-gram table, read in place
        g.ahead("blk.0.")

        def mat(name):
            return _mat(g, name, dense_q8, lora)

        try:
            self.tok_embd = _load(g, "token_embd.weight")
            self.output = mat("output.weight")
            self.out_hc = {
                "norm": _load(g, "output_hc_norm.weight").reshape(cfg.hc, cfg.d),
                "down": mat("output_hc_down.weight"),
                "up": mat("output_hc_up.weight"),
            }
            self.layers = []
            for i in range(cfg.n_layer):
                p = f"blk.{i}."
                if i + 1 < cfg.n_layer:
                    g.ahead(f"blk.{i + 1}.")
                L = {}
                for part in ("attn", "ffn"):
                    L[f"hc_{part}"] = {
                        "norm": _load(g, p + f"hc_{part}_norm.weight").reshape(cfg.hc, cfg.d),
                        "down": mat(p + f"hc_{part}_down_inject.weight"),
                        "up": mat(p + f"hc_{part}_up.weight"),
                    }
                if cfg.recurrent[i]:
                    for n in ("attn_qkv_gate", "ssm_beta_alpha", "ssm_out"):
                        L[n] = mat(p + n + ".weight")
                    L["ssm_conv1d"] = _load(g, p + "ssm_conv1d.weight")
                    L["ssm_dt"] = _load(g, p + "ssm_dt.bias")
                    L["ssm_a"] = _load(g, p + "ssm_a")
                    L["ssm_norm"] = _load(g, p + "ssm_norm.weight")
                else:
                    for n in ("attn_q", "attn_k", "attn_v", "attn_output", "indexer.q_proj", "indexer.k_proj"):
                        L[n] = mat(p + n + ".weight")
                    for n in ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"):
                        L[n] = _load(g, p + n + ".weight")
                if i == cfg.ple_layer:
                    for n in ("ple_key", "ple_value"):
                        L[n] = mat(p + n + ".weight")
                    for n in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                        L[n] = _load(g, p + n + ".weight").reshape(cfg.hc, cfg.d)
                    L["ple_conv1d"] = _load(g, p + "ple_conv1d.weight").astype(mx.float32).reshape(cfg.hc * cfg.d, cfg.ple_conv_kernel)
                L["router"] = _load(g, p + "ffn_gate_inp.weight")
                for n in ("gate", "up", "down"):
                    L[f"exp_{n}"] = _load(g, p + f"ffn_{n}_exps.weight")
                    L[f"sh_{n}"] = mat(p + f"ffn_{n}_shexp.weight")
                L["sh_gate_inp"] = _load(g, p + "ffn_gate_inp_shexp.weight").reshape(-1)
                mx.eval(_arrays(L))
                self.layers.append(L)
                if verbose:
                    print(f"\r  layer {i + 1}/{cfg.n_layer}  {time.time() - t0:5.1f} s", end="", flush=True)
            mx.eval(self.tok_embd.w, self.output.w, _arrays(self.out_hc))
        finally:
            g.close()
        g = file
        # the n-gram table stays on disk: BF16 bits [rows, 128] from a file of its own (`engram`), else as the GGUF
        # has it, Q8_0: (rows, 4 blocks, 34 bytes)
        src = g if engram is None else engram
        t = src.tensors[ENGRAM]
        if t.ggml_type not in (BF16, Q8_0):
            raise ValueError(f"{ENGRAM}: the n-gram table is read as BF16 or Q8_0, not ggml type {t.ggml_type}")
        if engram is not None and ENGRAM in g and tuple(t.shape) != tuple(g.tensors[ENGRAM].shape):
            raise ValueError(f"{ENGRAM}: {tuple(t.shape)} in the engram file, {tuple(g.tensors[ENGRAM].shape)} in the model's")
        self.ple_table = src.raw(ENGRAM)
        # where its bytes are in the mapped file, for `Qwen4.ple_hint`
        self.ple_map, self.ple_off, self.ple_row_bytes = t.file.mm, t.offset, self.ple_table[0].nbytes
        self.ple_form = "bf16" if t.ggml_type == BF16 else "q8"
        self._ple_file = t.file  # keeps the shard mapped (even when `engram is None`); assigned after `ple_table` so teardown drops the view first
        self.engram = engram  # keeps its file mapped
        if lora is not None:
            lora.check()
        if verbose:
            print(f"\r  loaded in {time.time() - t0:.1f} s, {mx.get_active_memory() / 2**30:.1f} GB")

    def close(self) -> None:
        """Release the n-gram table's mapped view and close its underlying file(s)."""
        self.ple_table = None
        self.ple_map = None
        engram, self.engram = self.engram, None
        ple_file, self._ple_file = self._ple_file, None
        if engram is not None:
            engram.close()
        elif ple_file is not None:
            ple_file.close()


def load_mtp(path: str, cfg: Config, dense_q8: bool = False) -> dict:
    """The MTP block (layer n_layer) from a GGUF: a layer dict with the trunk's keys plus the "nextn" pieces.

    The drafter file `mtp-...-Q8_0.gguf` holds it at Q8_0 (its own copies of the embedding and output head are
    not loaded: the trunk's are used)."""
    p = f"blk.{cfg.n_layer}."
    g = _ReadAhead(GGUF(path))
    g.ahead(p)  # read while the first of them convert

    def mat(name):
        return _mat(g, name, dense_q8)

    try:
        L = {}
        for part in ("attn", "ffn"):
            L[f"hc_{part}"] = {"norm": _load(g, p + f"hc_{part}_norm.weight").reshape(cfg.hc, cfg.d),
                               "down": mat(p + f"hc_{part}_down_inject.weight"), "up": mat(p + f"hc_{part}_up.weight")}
        for n in ("attn_q", "attn_k", "attn_v", "attn_output", "indexer.q_proj", "indexer.k_proj"):
            L[n] = mat(p + n + ".weight")
        for n in ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"):
            L[n] = _load(g, p + n + ".weight")
        L["router"] = _load(g, p + "ffn_gate_inp.weight")
        for n in ("gate", "up", "down"):
            L[f"exp_{n}"] = _load(g, p + f"ffn_{n}_exps.weight")
            L[f"sh_{n}"] = mat(p + f"ffn_{n}_shexp.weight")
        L["sh_gate_inp"] = _load(g, p + "ffn_gate_inp_shexp.weight").reshape(-1)
        L["eh_proj"] = mat(p + "nextn.eh_proj.weight")
        L["enorm"] = _load(g, p + "nextn.enorm.weight")
        L["hnorm"] = _load(g, p + "nextn.hnorm.weight").reshape(cfg.hc, cfg.d)
        L["hc_head"] = {"norm": _load(g, p + "nextn.hc_head_norm.weight").reshape(cfg.hc, cfg.d),
                        "down": mat(p + "nextn.hc_head_down.weight"), "up": mat(p + "nextn.hc_head_up.weight")}
        mx.eval(_arrays(L))
    finally:
        g.close()
    return L


def _arrays(obj):
    if isinstance(obj, mx.array):
        return [obj]
    if isinstance(obj, Q8):
        return [obj.w, obj.scales, obj.biases]
    if isinstance(obj, Dense):
        return [obj.w]
    if isinstance(obj, dict):
        return [a for v in obj.values() for a in _arrays(v)]
    return []


# --------------------------------------------------------------------------- cache


@dataclass
class LinState:
    conv: mx.array  # [conv_kernel - 1, channels] float32, oldest first
    S: mx.array  # [HV, 128 (value), 128 (key)] float32


@dataclass
class AttnState:
    """Buffers with room for `Cache.cap` tokens; rows past `Cache.pos` are not part of the context."""

    kv: mx.array | None = None  # [suffix_cap, 2, Hkv, D] writable suffix (whole cache when prefix_n == 0; int8: [.., `K.kv_width`])
    pooled: mx.array | None = None  # [suffix_cap // kpool, idx_dim] f32 writable suffix of pooled block keys
    prefix_kv: mx.array | None = None  # [prefix_n, 2, Hkv, kv_width] read-only zero-copy view, or None iff prefix_n == 0
    prefix_pooled: mx.array | None = None  # [prefix_n // kpool, idx_dim] f32 read-only zero-copy view, or None iff prefix_n == 0


class Shared:
    """What the caches that share one set of attention buffers (the same `AttnState` objects) have in common: the
    buffers' room, which cache may write them, and every cache on them.

    A conversation only appends: the writer writes rows from its own position on, and every other cache on the
    buffers stands at or before that position and reads only its own rows. So a kept copy of a conversation costs
    its small states, not the buffers (~13-23 KB a token), and the conversation goes on without copying them.
    `Qwen4.own` gives a cache that is about to write either the buffers (it is the writer, or there is none and
    no cache stands past it) or a writable suffix of its own (`detach`), sharing the frozen prefix zero-copy when
    the shared prefix is at least `Qwen4.PREFIX_MIN` tokens. With `read_only=True`, no cache may ever write or
    grow `kv`/`pooled` in place.
    """

    def __init__(self, cap: int = 0, read_only: bool = False,
                 prefix_n: int = 0, prefix_shared: "Shared | None" = None, prefix_bytes: int = 0):
        self.cap = cap  # suffix buffer token capacity (st.kv.shape[0])
        self.read_only = read_only  # True: no cache may ever write or grow st.kv / st.pooled in place
        self.prefix_n = prefix_n  # aligned read-only prefix length (multiple of kpool; 0 = single-segment)
        self.prefix_shared = prefix_shared  # frozen Shared owning backing prefix buffers (for Shelf dedup; None iff prefix_n == 0)
        self.prefix_bytes = prefix_bytes  # backing nbytes of prefix_shared (accurate even if prefix_kv is a shorter slice)
        self.writer = None  # weakref to the Cache that may write suffix, if any
        self.members = weakref.WeakSet()


@dataclass(eq=False)
class Cache:
    """One conversation's context, in the form both the prompt pass (here) and the decode step (step.py) use.

    The attention buffers are updated in place: each array has a single owner (the `AttnState` that the caches
    of `shared` have in common), and MLX reuses an array's memory for an update when it has one.
    """

    pos: int = 0
    tokens: list[int] = field(default_factory=list)  # every token so far, for the n-gram hash
    layers: list = field(default_factory=list)
    ple_hist: mx.array | None = None  # [(K-1)*ngram, hc*d] the n-gram conv's history
    kidx_tail: list = field(default_factory=list)  # per attention layer: [kpool - 1, idx_dim] float32 raw indexer keys of the unfinished block
    shared: Shared = field(default_factory=Shared)
    kv_dtype: mx.Dtype = mx.float16
    # the MTP block (when the model has one): its own attention buffers, where row r holds the pair
    # (residual of position r, token of position r + 1) at position r + 1; mtp_n rows are filled, and
    # mtp_hs holds the trunk's residuals of positions mtp_n .. pos - 1 (arrays [k, hc, d], in order),
    # waiting for their next token
    mtp: AttnState | None = None
    mtp_kidx_tail: mx.array | None = None  # [kpool - 1, idx_dim] float32 raw indexer keys of the MTP block's unfinished block
    mtp_n: int = 0
    mtp_hs: list = field(default_factory=list)
    # the images in the context, in order: (first row, rows across, rows down). Their rows hold the vision
    # encoder's output in place of token embeddings, and `tokens` holds ids from IMAGE_BASE up there (`image_ids`)
    images: list = field(default_factory=list)
    finite: mx.array | None = None  # after a chunk read with float16 products (`Qwen4.__call__`, x16): whether
    #   every residual of the chunk is finite, i.e. no product left float16's range (unevaluated; None otherwise)
    _lin_sliced: bool = False  # True when `accept(a)` with NT > 1 left small states as views into [NT, ...] arrays

    def __post_init__(self):
        self.shared.members.add(self)

    def rope_at(self, rows: np.ndarray) -> np.ndarray:
        """The rotary positions of cache rows: `rows` itself while the context has no image, else [n, 3] (time,
        height, width). Text counts on in all three; an image of nx x ny rows starting where the count is t stands
        at (t, t + its row, t + its column), and the count goes on from t + max(nx, ny) after it."""
        rows = np.asarray(rows, dtype=np.int64)
        if not self.images:
            return rows
        out = np.repeat(rows[:, None], 3, axis=1)
        off = 0
        for r0, nx, ny in self.images:
            n = nx * ny
            t = r0 + off
            i = rows - r0
            inside = (i >= 0) & (i < n)
            out[inside] = np.stack([np.full(i.shape, t), t + i // nx, t + i % nx], axis=1)[inside]
            off += max(nx, ny) - n
            out[i >= n] = (rows + off)[i >= n, None]
        return out

    @property
    def shift(self) -> int:
        """Rows minus rotary position, for text after the last image."""
        return sum(nx * ny - max(nx, ny) for _, nx, ny in self.images)

    def text_from(self) -> int:
        """The first row from which every row is text."""
        return max((r0 + nx * ny for r0, nx, ny in self.images), default=0)

    @property
    def prefix_n(self) -> int:
        return self.shared.prefix_n

    @property
    def cap(self) -> int:
        return self.shared.prefix_n + self.shared.cap

    @cap.setter
    def cap(self, n: int) -> None:
        assert n >= self.shared.prefix_n, (n, self.shared.prefix_n)
        self.shared.cap = n - self.shared.prefix_n

    def mtp_pending(self) -> mx.array | None:
        """The pending residuals as one array [pos - mtp_n, hc, d] (None if there are none)."""
        if not self.mtp_hs:
            return None
        if len(self.mtp_hs) > 1:
            self.mtp_hs = [mx.concatenate(self.mtp_hs)]
        return self.mtp_hs[0]


# --------------------------------------------------------------------------- helpers


def rms_norm(x: mx.array, w: mx.array | None, eps: float = EPS) -> mx.array:
    return mx.fast.rms_norm(x, w, eps)


def rope_sections(half: int, sections: tuple) -> list[int]:
    """Which of a position's three parts (time, height, width) turns each of the `half` rotated pairs: interleaved
    t, h, w, t, h, w, ... while a part has pairs left (`sections`), time otherwise. (ggml's IMROPE.)"""
    return [k if i < 3 * sections[k] else 0 for i in range(half) for k in [i % 3]]


def image_ids(digest: bytes, n: int) -> list[int]:
    """The ids that stand for an image's n rows in a token list: consecutive from a place its digest picks, so that
    two prompts agree on a row exactly when they agree on the image (and the row), as they do on a token."""
    h = int.from_bytes(digest[:8], "little")
    return [IMAGE_BASE + (h + i) % IMAGE_BASE for i in range(n)]


def rope(x: mx.array, pos: mx.array, dims: int, base: float, sections: tuple = ROPE_SECTIONS) -> mx.array:
    """NEOX-style rotation of the first `dims` of the last axis. x [..., T, H, D]; pos [T], or [T, 3] where
    images are in the context (`Cache.rope_at`)."""
    half = dims // 2
    inv = base ** (-mx.arange(0, half, dtype=mx.float32) * 2 / dims)
    pos = pos.astype(mx.float32)
    if pos.ndim == 2:
        pos = pos[:, mx.array(rope_sections(half, sections))]  # [T, half]
    else:
        pos = pos[:, None]
    ang = pos * inv[None, :]  # [T, half]
    cos, sin = mx.cos(ang)[:, None, :], mx.sin(ang)[:, None, :]
    x1, x2, rest = x[..., :half], x[..., half:dims], x[..., dims:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def _tail(x: mx.array, n: int) -> mx.array:
    """The last n rows of x as an array of its own. (A slice shares its parent's memory: a cache's conv histories,
    cut from a prompt chunk's activations, kept 67 MB a layer alive, ~2 GB a kept session, until its next pass.)"""
    return x[mx.arange(x.shape[0] - n, x.shape[0])]


def causal_conv(x: mx.array, hist: mx.array, w: mx.array, dilation: int = 1) -> tuple[mx.array, mx.array]:
    """Depthwise causal conv. x [T, C], hist [(K-1)*dilation, C], w [C, K] with tap K-1 on the newest token.

    Returns y [T, C] and the new history.
    """
    K = w.shape[1]
    T = x.shape[0]
    xx = mx.concatenate([hist, x], axis=0)
    H = hist.shape[0]
    y = 0
    for k in range(K):
        lag = (K - 1 - k) * dilation
        y = y + xx[H - lag : H - lag + T] * w[:, k]
    return y, _tail(xx, H)


# --------------------------------------------------------------------------- fused pieces of the prompt pass
# Elementwise stretches of the batched pass, compiled so that MLX fuses each into one or two kernels: on a
# 2,048-token chunk the unfused versions made several passes over 64 MB float32 tensors each (~40% of
# the time). Same arithmetic; compiled per input shape (a chunk's length), so they are traced a few times.


@mx.compile
def _hc_norm(R: mx.array, norm: mx.array) -> mx.array:
    """rms_norm per stream, times the norm weights, flattened: R [T, hc, d] -> [T, hc*d]."""
    ms = (R * R).mean(axis=-1, keepdims=True)
    return (R * mx.rsqrt(ms + EPS) * norm).reshape(R.shape[0], -1)


@mx.compile
def _hc_mix(xn: mx.array, gate: mx.array, hc_lo: mx.array) -> mx.array:
    """The mixer's output: mean over the streams of xn * sigmoid(gate). xn, gate [T, hc*d]; hc_lo [hc] picks the shape."""
    hc = hc_lo.shape[0]
    a = (xn * mx.sigmoid(gate)).reshape(xn.shape[0], hc, -1)
    y = a[:, 0]
    for i in range(1, hc):
        y = y + a[:, i]
    return y / hc


@mx.compile
def _silu_scaled(lo: mx.array, inv: mx.array) -> mx.array:
    x = lo * inv
    return x * mx.sigmoid(x)


@mx.compile
def _combine(R: mx.array, y: mx.array, inject: mx.array) -> mx.array:
    return R + (2 * mx.sigmoid(inject))[:, :, None] * y[:, None, :]


@mx.compile
def _conv_silu(xx: mx.array, w: mx.array) -> mx.array:
    """Depthwise causal conv (kernel K, dilation 1) and silu over xx = [K-1 history rows; T new rows]."""
    K = w.shape[1]
    T = xx.shape[0] - (K - 1)
    y = xx[0:T] * w[:, 0]
    for k in range(1, K):
        y = y + xx[k : k + T] * w[:, k]
    return y * mx.sigmoid(y)


@mx.compile
def _l2(x: mx.array) -> mx.array:
    return x * mx.rsqrt((x * x).sum(-1, keepdims=True) + EPS)


@mx.compile
def _beta_g(ba: mx.array, dt: mx.array, a: mx.array) -> tuple[mx.array, mx.array]:
    nv = dt.shape[0]
    return mx.sigmoid(ba[:, :nv]), mx.logaddexp(ba[:, nv:] + dt, 0.0) * a


@mx.compile
def _norm_gate(o: mx.array, w: mx.array, z: mx.array) -> mx.array:
    ms = (o * o).mean(axis=-1, keepdims=True)
    return o * mx.rsqrt(ms + EPS) * w * mx.sigmoid(z)


@mx.compile
def _silu_mul(g: mx.array, u: mx.array) -> mx.array:
    return g * mx.sigmoid(g) * u


# The same stretches where the 8-bit products run on float16 inputs (`_x16`): float16 comes in from a product
# and goes out to the next one, the arithmetic between is float32.


@mx.compile
def _hc_norm16(R: mx.array, norm: mx.array) -> tuple[mx.array, mx.array]:
    """_hc_norm written in float16 for the mixer's product, and each stream's scale [T, hc, 1] (for `_hc_mix16`)."""
    s = mx.rsqrt((R * R).mean(axis=-1, keepdims=True) + EPS)
    return (R * s * norm).astype(mx.float16).reshape(R.shape[0], -1), s


@mx.compile
def _hc_mix16(R: mx.array, s: mx.array, norm: mx.array, gate: mx.array, hc_lo: mx.array) -> mx.array:
    """_hc_mix, the normed streams made again from R and their scales (float32: they were written in float16 only)."""
    hc = hc_lo.shape[0]
    a = R * s * norm * mx.sigmoid(gate.astype(mx.float32).reshape(R.shape))
    y = a[:, 0]
    for i in range(1, hc):
        y = y + a[:, i]
    return y / hc


@mx.compile
def _conv_silu16(xx: mx.array, w: mx.array) -> mx.array:
    K = w.shape[1]
    T = xx.shape[0] - (K - 1)
    w = w.astype(mx.float32)
    y = xx[0:T].astype(mx.float32) * w[:, 0]
    for k in range(1, K):
        y = y + xx[k : k + T].astype(mx.float32) * w[:, k]
    return y * mx.sigmoid(y)


@mx.compile
def _norm_gate16(o: mx.array, w: mx.array, z: mx.array) -> mx.array:
    ms = (o * o).mean(axis=-1, keepdims=True)
    return (o * mx.rsqrt(ms + EPS) * w * mx.sigmoid(z.astype(mx.float32))).astype(mx.float16)


@mx.compile
def _silu_mul16(g: mx.array, u: mx.array) -> mx.array:
    g = g.astype(mx.float32)
    return (g * mx.sigmoid(g) * u.astype(mx.float32)).astype(mx.float16)


def _visible(sel: mx.array, pos0: int, n: int, kpool: int) -> mx.array:
    """attn_many's visibility as a mask [T, n]: token pos0 + i sees the complete blocks among sel[i] that end at or
    before it, and the keys of its own unfinished block up to itself."""
    T = sel.shape[0]
    r = mx.arange(pos0, pos0 + T)[:, None]
    nb = n // kpool
    blk = mx.put_along_axis(mx.zeros((T, nb + 1), dtype=mx.bool_), mx.minimum(sel, nb).astype(mx.int32), mx.array(True), axis=1)[:, :nb]
    blk = blk & (mx.arange(nb)[None, :] < (r + 1) // kpool)
    keys = mx.repeat(blk, kpool, axis=1)
    if nb * kpool < n:
        keys = mx.concatenate([keys, mx.zeros((T, n - nb * kpool), dtype=mx.bool_)], axis=1)
    j = mx.arange(n)[None, :]
    return keys | ((j >= r + 1 - (r + 1) % kpool) & (j <= r))


@mx.compile
def _moe_out(y: mx.array, w: mx.array, sh: mx.array, sh_logit: mx.array) -> mx.array:
    """sum over the picked experts of w_e * y_e, plus the shared expert times sigmoid of its gate. y [T, k, d]."""
    out = y[:, 0] * w[:, 0:1]
    for j in range(1, y.shape[1]):
        out = out + y[:, j] * w[:, j : j + 1]
    return out + sh * mx.sigmoid(sh_logit)[:, None]


# --------------------------------------------------------------------------- model


class Qwen4:
    def __init__(self, weights: Weights, mtp: dict | None = None):
        self.w = weights
        self.cfg = weights.cfg
        self.mtp = mtp
        self._inv_hc = mx.array(1.0 / self.cfg.hc)
        self._hc_shape = mx.zeros((self.cfg.hc,))
        self._ple_cond = threading.Condition()
        self._ple_active = 0

    def close(self) -> None:
        """Wait for any in-flight n-gram prefetch and close mapped weight files cleanly."""
        self.ple_drain()
        if hasattr(self.w, "close"):
            self.w.close()

    @classmethod
    def from_gguf(cls, path: str, verbose: bool = False, dense_q8: bool = False, mtp_path: str | None = None, lora=None,
                  engram: str | Path | None = "auto") -> "Qwen4":
        """mtp_path: a GGUF holding the MTP block (the drafter file), to draft tokens with; None = no drafting.
        lora: a `lora.Lora` (or the path of one) merged into the attention matrices.
        engram: the file to read the n-gram table from. "auto" (the default) is the BF16 table `find_engram` finds,
        and the GGUF's own (Q8_0 in the 8-bit quants) with a line on stderr where there is none; None is the GGUF's
        own without a word (what a comparison with llama.cpp on the same file wants)."""
        if lora is not None and not hasattr(lora, "delta"):
            from .lora import Lora

            lora = Lora(lora)
        g = GGUF(path)
        cfg = Config.from_gguf(g)
        if engram == "auto":
            engram = find_engram(path)
            if engram is None and g.tensors[ENGRAM].ggml_type != BF16:
                import sys

                print(f"qwen4: no BF16 n-gram table (engram/*engram-BF16*.gguf*) beside {Path(path).resolve().parent}: reading the GGUF's own", file=sys.stderr)
        w = Weights(g, cfg, verbose=verbose, dense_q8=dense_q8, lora=lora, engram=GGUF(engram) if engram is not None else None)
        return cls(w, load_mtp(mtp_path, cfg) if mtp_path else None)

    MARGIN = 16  # rows kept free at the end of the attention buffers (the decode step writes a few past the context)
    PREFIX_MIN = 2048  # aligned prefix length at or above which `detach` shares the prefix zero-copy instead of copying it

    def new_cache(self, kv_dtype=mx.float16) -> Cache:
        """kv_dtype: float16 (default; llama.cpp keeps its cache in f16 too), float32 (exact) or int8 (8 bits an
        element with a float16 scale per 32, `K.kv8`: about half of float16's bytes)."""
        c = self.cfg
        layers, kidx_tail = [], []
        for i in range(c.n_layer):
            if c.recurrent[i]:
                ch = 2 * c.lin_k_heads * c.lin_dim + c.lin_v_heads * c.lin_dim
                layers.append(LinState(mx.zeros((c.conv_kernel - 1, ch)), mx.zeros((c.lin_v_heads, c.lin_dim, c.lin_dim))))
            else:
                layers.append(AttnState())
                kidx_tail.append(mx.zeros((c.kpool - 1, c.idx_dim), dtype=mx.float32))
        hist = mx.zeros(((c.ple_conv_kernel - 1) * c.ple_ngram, c.hc * c.d))
        mtp_tail = mx.zeros((c.kpool - 1, c.idx_dim), dtype=mx.float32) if self.mtp is not None else None
        return Cache(layers=layers, ple_hist=hist, kidx_tail=kidx_tail, kv_dtype=kv_dtype,
                     mtp=AttnState() if self.mtp is not None else None, mtp_kidx_tail=mtp_tail)

    def own(self, cache: Cache, min_n: int = 0) -> None:
        """Before `cache` writes its attention buffers: it stays on the shared ones if it is their writer, or if
        their writer is gone and no other cache on them stands past it (it is then the writer); otherwise it
        gets buffers of its own (`detach`). A `read_only` shared set always detaches."""
        sh = cache.shared
        if sh.read_only:
            self.detach(cache, min_n=min_n)
            return
        w = sh.writer() if sh.writer is not None else None
        if w is cache:
            return
        if w is None and all(m.pos <= cache.pos and m.mtp_n <= cache.mtp_n for m in sh.members if m is not cache):
            sh.writer = weakref.ref(cache)
            return
        self.detach(cache, min_n=min_n)

    def detach(self, cache: Cache, min_n: int = 0, read_only: bool = False) -> None:
        """Give `cache` attention buffers of its own (or a compact read-only copy when `read_only=True`).

        For writable detaches (`read_only=False`) past `PREFIX_MIN`, freezes the source buffers read-only and
        gives `cache` a small writable suffix sharing the prefix zero-copy (strictly 2 segments max). Sized for
        `min_n` if larger than `cache.pos` so a subsequent `reserve()` does not copy suffix rows a second time."""
        c, kp = self.cfg, self.cfg.kpool
        old_sh = cache.shared
        old_pn = old_sh.prefix_n
        attn_sts = [st for st in cache.layers if isinstance(st, AttnState)] + ([cache.mtp] if cache.mtp is not None else [])

        if cache.cap == 0:
            cache.layers = [AttnState() if isinstance(st, AttnState) else st for st in cache.layers]
            if cache.mtp is not None:
                cache.mtp = AttnState()
            old_sh.members.discard(cache)
            cache.shared = Shared(0, read_only=read_only)
            cache.shared.members.add(cache)
            cache.shared.writer = None if read_only else weakref.ref(cache)
            return

        if read_only:
            tight = old_pn == 0 and old_sh.cap <= cache.pos + max(cache.pos // 4, 2048)
            # Case 1a: already compact single-segment read-only
            if old_sh.read_only and tight:
                return
            # Case 1b: zero-copy freeze in place when already tight single-segment >= PREFIX_MIN
            if tight and cache.pos >= self.PREFIX_MIN and all(st.kv is not None for st in attn_sts):
                old_sh.read_only = True
                old_sh.writer = None
                return
            # Case 1c: flatten / compact into tight contiguous single-segment read-only buffers
            cap = min(cache.cap, -(-(cache.pos + self.MARGIN) // 1024) * 1024)
            if cap < cache.pos + self.MARGIN:
                cap = -(-(cache.pos + self.MARGIN) // 1024) * 1024

            def flatten_rows(st: AttnState, n: int) -> AttnState:
                assert st.kv is not None, "the buffers are out of the cache (a pass is running on them)"
                nb = n // kp
                if old_pn > 0:
                    sn, snb = n - old_pn, nb - old_pn // kp
                    kv_parts = [st.prefix_kv] + ([st.kv[:sn]] if sn else []) + ([mx.zeros((cap - n, *st.kv.shape[1:]), dtype=st.kv.dtype)] if cap > n else [])
                    p_parts = [st.prefix_pooled] + ([st.pooled[:snb]] if snb else []) + ([mx.zeros((cap // kp - nb, c.idx_dim))] if cap // kp > nb else [])
                else:
                    kv_parts = ([st.kv[:n]] if n else []) + ([mx.zeros((cap - n, *st.kv.shape[1:]), dtype=st.kv.dtype)] if cap > n else [])
                    p_parts = ([st.pooled[:nb]] if nb else []) + ([mx.zeros((cap // kp - nb, c.idx_dim))] if cap // kp > nb else [])
                new = AttnState(kv_parts[0] if len(kv_parts) == 1 else mx.concatenate(kv_parts),
                                p_parts[0] if len(p_parts) == 1 else mx.concatenate(p_parts))
                mx.eval(new.kv, new.pooled)
                return new

            cache.layers = [flatten_rows(st, cache.pos) if isinstance(st, AttnState) else st for st in cache.layers]
            if cache.mtp is not None:
                cache.mtp = flatten_rows(cache.mtp, cache.mtp_n)
            old_sh.members.discard(cache)
            cache.shared = Shared(cap, read_only=True)
            cache.shared.members.add(cache)
            return

        # Case 2a: already two-segment -> keep frozen prefix zero-copy, copy only suffix rows
        if old_pn > 0:
            suf_n = cache.pos - old_pn
            need_suf = max(cache.pos, min_n) - old_pn + self.MARGIN
            fit = min(old_sh.cap, -(-max(suf_n + self.MARGIN, 1024) // 1024) * 1024)
            suf_cap = fit if need_suf <= fit else -(-max(need_suf, fit + fit // 4, 1024) // 1024) * 1024

            def copy_suffix(st: AttnState, n: int) -> AttnState:
                assert st.kv is not None, "the buffers are out of the cache (a pass is running on them)"
                sn, snb = n - old_pn, n // kp - old_pn // kp
                skv = mx.concatenate([st.kv[:sn], mx.zeros((suf_cap - sn, *st.kv.shape[1:]), dtype=st.kv.dtype)]) if sn else mx.zeros((suf_cap, *st.kv.shape[1:]), dtype=st.kv.dtype)
                sp = mx.concatenate([st.pooled[:snb], mx.zeros((suf_cap // kp - snb, c.idx_dim))]) if snb else mx.zeros((suf_cap // kp, c.idx_dim))
                mx.eval(skv, sp)
                return AttnState(skv, sp, st.prefix_kv, st.prefix_pooled)

            cache.layers = [copy_suffix(st, cache.pos) if isinstance(st, AttnState) else st for st in cache.layers]
            if cache.mtp is not None:
                cache.mtp = copy_suffix(cache.mtp, cache.mtp_n)
            old_sh.members.discard(cache)
            cache.shared = Shared(suf_cap, read_only=False, prefix_n=old_pn,
                                  prefix_shared=old_sh.prefix_shared, prefix_bytes=old_sh.prefix_bytes)
            cache.shared.members.add(cache)
            cache.shared.writer = weakref.ref(cache)
            return

        # Case 2b: single-segment >= PREFIX_MIN -> freeze source buffers read-only and split onto a small suffix
        base_pos = min(cache.pos, cache.mtp_n) if cache.mtp is not None else cache.pos
        cand_pn = (base_pos // kp) * kp
        if cand_pn >= self.PREFIX_MIN:
            assert all(st.kv is not None for st in attn_sts), "the buffers are out of the cache (a pass is running on them)"
            prefix_bytes = sum(a.nbytes for st in attn_sts for a in (st.kv, st.pooled) if a is not None)
            old_sh.read_only = True
            old_sh.writer = None
            need_suf = max(cache.pos, min_n) - cand_pn + self.MARGIN
            suf_cap = -(-max(need_suf, 1024) // 1024) * 1024
            pb = cand_pn // kp

            def split_rows(st: AttnState, n: int) -> AttnState:
                pref_kv = st.kv[:cand_pn]
                pref_pooled = st.pooled[:pb]
                sn, snb = n - cand_pn, n // kp - pb
                skv = mx.concatenate([st.kv[cand_pn:n], mx.zeros((suf_cap - sn, *st.kv.shape[1:]), dtype=st.kv.dtype)]) if sn else mx.zeros((suf_cap, *st.kv.shape[1:]), dtype=st.kv.dtype)
                sp = mx.concatenate([st.pooled[pb : n // kp], mx.zeros((suf_cap // kp - snb, c.idx_dim))]) if snb else mx.zeros((suf_cap // kp, c.idx_dim))
                mx.eval(pref_kv, pref_pooled, skv, sp)
                return AttnState(skv, sp, pref_kv, pref_pooled)

            cache.layers = [split_rows(st, cache.pos) if isinstance(st, AttnState) else st for st in cache.layers]
            if cache.mtp is not None:
                cache.mtp = split_rows(cache.mtp, cache.mtp_n)
            old_sh.members.discard(cache)
            cache.shared = Shared(suf_cap, read_only=False, prefix_n=cand_pn,
                                  prefix_shared=old_sh, prefix_bytes=prefix_bytes)
            cache.shared.members.add(cache)
            cache.shared.writer = weakref.ref(cache)
            return

        # Case 2c: small single-segment (< PREFIX_MIN) -> copy rows whole without freezing old_sh
        fit = min(cache.cap, -(-(cache.pos + self.MARGIN) // 1024) * 1024)
        if min_n + self.MARGIN <= fit:
            cap = fit
        else:
            cap = -(-max(min_n + self.MARGIN, fit + fit // 4, 1024) // 1024) * 1024

        def own_rows(st: AttnState, n: int) -> AttnState:
            assert st.kv is not None, "the buffers are out of the cache (a pass is running on them)"
            nb = n // kp
            new = AttnState(mx.concatenate([st.kv[:n], mx.zeros((cap - n, *st.kv.shape[1:]), dtype=st.kv.dtype)]),
                            mx.concatenate([st.pooled[:nb], mx.zeros((cap // kp - nb, c.idx_dim))]))
            mx.eval(new.kv, new.pooled)
            return new

        cache.layers = [own_rows(st, cache.pos) if isinstance(st, AttnState) else st for st in cache.layers]
        if cache.mtp is not None:
            cache.mtp = own_rows(cache.mtp, cache.mtp_n)
        old_sh.members.discard(cache)
        cache.shared = Shared(cap, read_only=False)
        cache.shared.members.add(cache)
        cache.shared.writer = weakref.ref(cache)

    def ensure_room(self, cache: Cache, n: int) -> None:
        """Make the attention buffers the cache's to write (`own`), and grow the writable buffer (the suffix when
        two-segment) to hold n total tokens (by a quarter at least, in steps of 1,024 rows). Everything that writes
        the buffers calls this first."""
        self.own(cache, n)
        if n + self.MARGIN <= cache.cap:
            return
        c, pn = self.cfg, cache.prefix_n
        old_suf = cache.shared.cap
        suf_cap = -(-max(n - pn + self.MARGIN, old_suf + old_suf // 4, 1024) // 1024) * 1024
        add = suf_cap - old_suf
        for st in cache.layers + ([cache.mtp] if cache.mtp is not None else []):
            if not isinstance(st, AttnState):
                continue
            fresh = (mx.zeros((add, 2, c.n_kv_head, K.kv_width(c.head_dim, cache.kv_dtype)), dtype=cache.kv_dtype),
                     mx.zeros((add // c.kpool, c.idx_dim)))
            if st.kv is None:
                st.kv, st.pooled = fresh
            else:
                st.kv = mx.concatenate([st.kv, fresh[0]])
                st.pooled = mx.concatenate([st.pooled, fresh[1]])
            del fresh
            mx.eval(st.kv, st.pooled)
        cache.shared.cap = suf_cap

    # --- hyper-connections ------------------------------------------------

    def hc_mix(self, R: mx.array, P: dict) -> tuple[mx.array, mx.array | None]:
        """R [T, hc, d] -> mixed [T, d], inject logits [T, hc] (None for the output mixer)."""
        c = self.cfg
        if _x16:
            xn, scale = _hc_norm16(R, P["norm"])
        else:
            xn = _hc_norm(R, P["norm"])
        lo = P["down"] @ xn
        inject = None
        if lo.shape[-1] > c.hc_rank:
            lo, inject = lo[:, : c.hc_rank], lo[:, c.hc_rank :] / c.hc
        gate = P["up"].mm(_silu_scaled(lo, self._inv_hc))
        if _x16:
            return _hc_mix16(R, scale, P["norm"], gate, self._hc_shape), inject
        return _hc_mix(xn, gate, self._hc_shape), inject

    @staticmethod
    def hc_combine(R: mx.array, y: mx.array, inject: mx.array) -> mx.array:
        return _combine(R, y, inject)

    # --- n-gram block -----------------------------------------------------

    def real_ids(self, tokens: list[int]) -> list[int]:
        """Token ids with the image rows' ids (`image_ids`) as the image token."""
        if not tokens or max(tokens) < IMAGE_BASE:
            return tokens
        return [t if t < IMAGE_BASE else self.cfg.ple_image for t in tokens]

    def ple_rows(self, cache: Cache, n_new: int) -> np.ndarray:
        """Table rows [T, n_heads] for the last n_new tokens of cache.tokens (see MODEL.md)."""
        return self.ple_rows_of(cache.tokens, len(cache.tokens) - n_new, n_new)

    def ple_rows_after(self, context: list[int], new: list[int]) -> np.ndarray:
        """Table rows for tokens `new` following `context` (only its last ple_ngram - 1 tokens matter)."""
        tail = context[len(context) - (self.cfg.ple_ngram - 1) :] if context else []
        return self.ple_rows_of(tail + list(new), len(tail), len(new))

    def ple_rows_of(self, toks: list[int], start: int, n_new: int) -> np.ndarray:
        """Table rows [n_new, n_heads] for toks[start : start + n_new], with the tokens before start as their context."""
        c = self.cfg
        g, eos, h = c.ple_ngram, c.ple_eos, c.ple_heads_per_ngram
        # only the tokens these rows hash: a decode step passes the whole conversation, and turning 400k tokens into an
        # array (or scanning them for image ids) took 2.6 ms a call
        lo = max(0, start - (g - 1))
        t = np.asarray(toks[lo : start + n_new], dtype=np.int64)
        t = np.where(t >= IMAGE_BASE, c.ple_image, t)  # an image row hashes as the image token (`real_ids`)
        p = np.arange(n_new) + (start - lo)  # each new token's place in t
        ctx = np.empty((n_new, g), dtype=np.int64)
        ctx[:, 0] = t[p]
        cut = np.zeros(n_new, dtype=bool)  # the context ends at the start or at an end-of-text token: eos from there on
        for s in range(1, g):
            before = np.where(p - s >= 0, t[np.maximum(p - s, 0)], -1)
            cut |= (before < 0) | (before == eos)
            ctx[:, s] = np.where(cut, eos, before)
        prods = ctx.astype(np.uint64) * np.array(c.ple_mult[:g], dtype=np.uint64)  # wraps modulo 2^64, as the hash means to
        mixed = np.bitwise_xor.accumulate(prods, axis=1)  # [:, n - 1]: the hash of the n-gram
        vocab = np.array(c.ple_vocab, dtype=np.uint64)
        offs = np.array(c.ple_offsets, dtype=np.uint64)
        rows = np.empty((n_new, (g - 1) * h), dtype=np.int64)
        for n in range(2, g + 1):
            hs = slice((n - 2) * h, (n - 1) * h)
            rows[:, hs] = (mixed[:, n - 1 : n] % vocab[hs] + offs[hs]).astype(np.int64)
        return rows

    PLE_THREADS = 32  # the table is read from disk where it is not in the page cache: one row a page fault, so read in parallel
    _ple_pool: ThreadPoolExecutor | None = None
    _ple_hinter: ThreadPoolExecutor | None = None  # one thread: the kernel takes madvise calls one at a time anyway

    def _ple_part(self, rows: np.ndarray) -> np.ndarray:
        blk = self.w.ple_table[rows]
        if self.w.ple_form == "bf16":  # [n, 128] bits: the upper half of a float32's
            return (blk.astype(np.uint32) << 16).view(np.float32)
        # Q8_0 [n, 4, 34]: a float16 scale, then 32 bytes
        d = blk[..., :2].copy().view(np.float16).astype(np.float32)  # [n, 4, 1]
        q = blk[..., 2:].view(np.int8).astype(np.float32)
        return q * d  # [n, 4, 32]

    def ple_hint(self, rows: np.ndarray) -> None:
        """Tell the system which table rows will be read soon (madvise WILLNEED on their pages): the pages not in the
        page cache are then read from disk together, without waiting for one another. The table (41 GB at BF16) is
        mostly not cached: 48 such rows, a decode pass's, took 4.7 ms read one after another and 0.5 ms after the hint;
        a prompt chunk's ~32k rows 850 ms with 32 threads and 195 ms after the hint. A cached row costs ~1.5 us more."""
        w = self.w
        pg = mmap.PAGESIZE
        start = w.ple_off + rows.reshape(-1).astype(np.int64) * w.ple_row_bytes
        pages = np.unique(np.concatenate([start // pg, (start + w.ple_row_bytes - 1) // pg]))
        if pages.size == 0:
            return
        # runs of neighbouring pages as one call each
        cut = np.flatnonzero(np.diff(pages) != 1) + 1
        a, b = np.concatenate([[0], cut]), np.concatenate([cut, [pages.size]])
        at = np.frombuffer(w.ple_map, dtype=np.uint8).ctypes.data  # where the file is mapped
        for p, n in zip((at + pages[a] * pg).tolist(), ((pages[b - 1] - pages[a] + 1) * pg).tolist()):
            _madvise(p, n, mmap.MADV_WILLNEED)

    def _ple_lock(self) -> threading.Condition:
        cond = getattr(self, "_ple_cond", None)
        if cond is None:
            cond = self._ple_cond = threading.Condition()
            self._ple_active = 0
        return cond

    def ple_drain(self) -> None:
        """Wait until every background n-gram fetch for this model has finished (so unloading drops all refs to `self`)."""
        cond = self._ple_lock()
        with cond:
            while self._ple_active > 0:
                cond.wait()

    def ple_fetch(self, rows: np.ndarray, hinted: int = 0) -> Future:
        """Start gathering and dequantizing table rows [T, n_heads]; the future's result is [T, n_heads * ple_dim] float32
        (numpy). The rows' pages are asked for first (`ple_hint`; those of rows[:hinted] were just asked for already).
        A decode pass's few rows are read here, at once; a large gather (a prompt chunk's) is split over PLE_THREADS
        threads, and it and its hint run off the caller's thread: it returns at once, and the hint (~200 ms a chunk
        where the table is not cached) runs while the GPU does the chunk before."""
        T = rows.shape[0]
        flat = rows.reshape(-1)
        n = 1 if flat.size < 256 else min(self.PLE_THREADS, flat.size // 128)
        if n == 1:
            self.ple_hint(rows[hinted:])
            fut: Future = Future()
            fut.set_result(self._ple_part(flat).reshape(T, -1))
            return fut
        if Qwen4._ple_pool is None:
            Qwen4._ple_pool = ThreadPoolExecutor(self.PLE_THREADS, thread_name_prefix="qwen4-ple")
            Qwen4._ple_hinter = ThreadPoolExecutor(1, thread_name_prefix="qwen4-ple-hint")
        pool, out = Qwen4._ple_pool, Future()
        cancel_ev = threading.Event()
        out.add_done_callback(lambda f: cancel_ev.set() if f.cancelled() else None)
        cond = self._ple_lock()
        with cond:
            self._ple_active += 1

        def finish():
            with cond:
                self._ple_active -= 1
                if self._ple_active == 0:
                    cond.notify_all()

        def read_part(p):
            if cancel_ev.is_set():
                return None
            return self._ple_part(p)

        # no task waits on another (the last part to finish joins them), so no number of fetches at once can leave
        # the pool's threads all waiting
        def start():
            if cancel_ev.is_set() or out.cancelled():
                finish()
                return
            try:
                self.ple_hint(rows[hinted:])
                if cancel_ev.is_set() or out.cancelled():
                    finish()
                    return
                parts = [pool.submit(read_part, p) for p in np.array_split(flat, n)]
            except BaseException as e:
                try:
                    out.set_exception(e)
                except InvalidStateError:
                    pass
                finish()
                return
            left, lock = [n], threading.Lock()

            def done(_):
                with lock:
                    left[0] -= 1
                    if left[0]:
                        return
                try:
                    if not (cancel_ev.is_set() or out.cancelled()):
                        vals = [f.result() for f in parts]
                        if not (cancel_ev.is_set() or out.cancelled()) and all(v is not None for v in vals):
                            out.set_result(np.concatenate(vals).reshape(T, -1))
                except InvalidStateError:
                    pass
                except BaseException as e:
                    try:
                        out.set_exception(e)
                    except InvalidStateError:
                        pass
                finally:
                    finish()

            for f in parts:
                f.add_done_callback(done)

        try:
            Qwen4._ple_hinter.submit(start)
        except BaseException:
            finish()
            raise
        return out

    def ple_embed(self, rows: np.ndarray, hinted: int = 0) -> mx.array:
        """Gather and dequantize table rows -> [T, n_heads * ple_dim] float32."""
        return mx.array(self.ple_fetch(rows, hinted).result())

    def ple(self, L: dict, R: mx.array, e: mx.array, cache: Cache) -> mx.array:
        c = self.cfg
        T = R.shape[0]
        key = rms_norm((L["ple_key"] @ e).reshape(T, c.hc, c.d), None) * L["ple_norm_key"]
        query = rms_norm(R, None) * L["ple_norm_query"]
        s = (key * query).sum(-1) / math.sqrt(c.d)  # [T, hc]
        gate = mx.sigmoid(mx.sign(s) * mx.sqrt(mx.maximum(mx.abs(s), 1e-6)))
        value = L["ple_value"] @ e  # [T, d]
        gated = gate[:, :, None] * value[:, None, :]  # [T, hc, d]
        cn = (rms_norm(gated, None) * L["ple_norm_conv"]).reshape(T, c.hc * c.d)
        conv, cache.ple_hist = causal_conv(cn, cache.ple_hist, L["ple_conv1d"], dilation=c.ple_ngram)
        conv = nn_silu(conv).reshape(T, c.hc, c.d)
        return R + gated + conv

    # --- token mixers -----------------------------------------------------

    def linear_attn(self, L: dict, x: mx.array, st: LinState, lora: tuple | None = None) -> mx.array:
        c = self.cfg
        T = x.shape[0]
        nk, nv, D = c.lin_k_heads, c.lin_v_heads, c.lin_dim
        if _x16:
            xh = x.astype(mx.float16)
            qkvz = L["attn_qkv_gate"].mm(xh)  # float16 [T, 2 kd + 2 nv D] (float32 from a float matrix)
            kd = nk * D
            qkv, z = qkvz[:, : 2 * kd + nv * D], qkvz[:, 2 * kd + nv * D :]
            if lora is not None:
                qkv = qkv.astype(mx.float32) + (x @ lora[0]) @ lora[1]
            beta, g = _beta_g(L["ssm_beta_alpha"] @ xh, L["ssm_dt"], L["ssm_a"])
            xx = mx.concatenate([st.conv.astype(qkv.dtype), qkv], axis=0)
            st.conv = _tail(xx, st.conv.shape[0]).astype(mx.float32)
            conv = _conv_silu16(xx, L["ssm_conv1d"])
            q = _l2(conv[:, :kd].reshape(T, nk, D))
            k = _l2(conv[:, kd : 2 * kd].reshape(T, nk, D))
            v = conv[:, 2 * kd :].reshape(T, nv, D)
            o, st.S = gated_delta(q, k, v, g, beta, st.S)
            o_ng = _norm_gate16(o, L["ssm_norm"], z.reshape(T, nv, D)).reshape(T, nv * D)
            out = L["ssm_out"].mm(o_ng)
            if lora is not None:
                out = out.astype(mx.float32) + (o_ng.astype(mx.float32) @ lora[2]) @ lora[3]
            return out
        qkvz = L["attn_qkv_gate"] @ x
        kd = nk * D
        qkv, z = qkvz[:, : 2 * kd + nv * D], qkvz[:, 2 * kd + nv * D :]
        if lora is not None:
            qkv = qkv + (x @ lora[0]) @ lora[1]
        beta, g = _beta_g(L["ssm_beta_alpha"] @ x, L["ssm_dt"], L["ssm_a"])
        xx = mx.concatenate([st.conv, qkv], axis=0)
        st.conv = _tail(xx, st.conv.shape[0])
        conv = _conv_silu(xx, L["ssm_conv1d"])
        q = _l2(conv[:, :kd].reshape(T, nk, D))
        k = _l2(conv[:, kd : 2 * kd].reshape(T, nk, D))
        v = conv[:, 2 * kd :].reshape(T, nv, D)
        o, st.S = gated_delta(q, k, v, g, beta, st.S)
        o_flat = _norm_gate(o, L["ssm_norm"], z.reshape(T, nv, D)).reshape(T, nv * D)
        out = L["ssm_out"] @ o_flat
        if lora is not None:
            out = out + (o_flat @ lora[2]) @ lora[3]
        return out

    def sparse_attn(self, L: dict, x: mx.array, st: AttnState, pos0: int, tail: mx.array, rope_off: int = 0, f16: bool = False,
                    cache: Cache | None = None, lora: tuple | None = None) -> tuple[mx.array, mx.array]:
        """Sparse attention of T tokens written at cache rows pos0..pos0+T-1 and rotated to the position of row
        + rope_off (`cache.rope_at`; the row itself without a cache). tail [kpool - 1, idx_dim] holds the raw
        indexer keys of the unfinished block before pos0; returns (output, new_tail).
        f16: a chunk's attention in float16 where that is faster (as PROMPT_ATTN_F16)."""
        c = self.cfg
        T = x.shape[0]
        H, Hkv, D, kp = c.n_head, c.n_kv_head, c.head_dim, c.kpool
        n = pos0 + T
        pn = cache.prefix_n if cache is not None else 0
        pb = pn // kp
        assert pos0 >= pn, (pos0, pn)
        at = (lambda rows: mx.array(cache.rope_at(rows))) if cache is not None and cache.images else mx.array
        pos = at(np.arange(pos0, n) + rope_off)

        x32 = x
        if _x16:
            x = x.astype(mx.float16)  # once, for the layer's products
        qg_flat = L["attn_q"] @ x
        k_flat = L["attn_k"] @ x
        v_flat = L["attn_v"] @ x
        if lora is not None:
            qkv_A, q_B, k_B, v_B, out_A, out_B = lora
            r = q_B.shape[0]
            h = x32 @ qkv_A
            qg_flat = qg_flat + h[:, :r] @ q_B
            k_flat = k_flat + h[:, r : 2 * r] @ k_B
            v_flat = v_flat + h[:, 2 * r :] @ v_B
        qg = qg_flat.reshape(T, H, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        q = rope(rms_norm(q, L["attn_q_norm"]), pos, c.rope_dims, c.rope_base)
        k = rope(rms_norm(k_flat.reshape(T, Hkv, D), L["attn_k_norm"]), pos, c.rope_dims, c.rope_base)
        v = v_flat.reshape(T, Hkv, D)
        q8, q4 = st.kv.dtype == mx.int8, st.kv.dtype == mx.uint8
        kvn = mx.stack([k, v], axis=1)
        st.kv[pos0 - pn : n - pn] = K.kv8(kvn) if q8 else K.kv4(kvn) if q4 else kvn.astype(st.kv.dtype)

        # indexer keys: pool complete blocks from the prior tail + new raw keys; keep only the new unfinished block's tail
        r0, r1 = pos0 % kp, n % kp
        b0, b1 = pos0 // kp, n // kp
        raw = (L["indexer.k_proj"] @ x).astype(mx.float32)
        comb = mx.concatenate([tail[:r0], raw], axis=0) if r0 else raw
        if b1 > b0:
            blocks = comb[: (b1 - b0) * kp].reshape(b1 - b0, kp, c.idx_dim).mean(axis=1)
            blocks = rope(rms_norm(blocks, L["indexer.k_norm"])[:, None, :], at(np.arange(b0, b1) * kp + rope_off), c.rope_dims, c.rope_base)[:, 0]
            st.pooled[b0 - pb : b1 - pb] = blocks
        if r1 == 0:
            new_tail = mx.zeros((kp - 1, c.idx_dim), dtype=mx.float32)
        elif r1 < kp - 1:
            new_tail = mx.concatenate([comb[comb.shape[0] - r1 :], mx.zeros((kp - 1 - r1, c.idx_dim), dtype=mx.float32)], axis=0)
        else:
            new_tail = _tail(comb, r1)

        budget = c.idx_top_k // kp
        f16 = (f16 or PROMPT_ATTN_F16) and T >= 64 and st.kv.dtype != mx.float32  # a prompt chunk, not a few tokens
        if n // kp <= budget or (f16 and n <= MASKED_ATTN_MAX):
            # plain causal while no token sees more than `budget` complete blocks (every block is kept), then (float16
            # only) with a mask of each token's selected blocks: more work than reading only those keys, but faster up
            # to ~32k of context (at 12k, 13 ms a layer against attn_many's 28)
            mask = "causal" if n // kp <= budget else _visible(self._select(L, x, st, pos0, T, pos, pn, fast=f16), pos0, n, kp)[None, None]
            dt = mx.float16 if f16 else mx.float32
            deq = (lambda a: K.kv8_floats(a, D, dt)) if q8 else (lambda a: K.kv4_floats(a, D, dt)) if q4 else (lambda a: a.astype(dt))
            if pn > 0:
                suf = st.kv[: n - pn]
                seen = mx.concatenate([deq(st.prefix_kv), deq(suf)], axis=0)
            else:
                seen = deq(st.kv[:n])  # the cache as the decode step reads it
            kk = seen[:, 0].transpose(1, 0, 2)[None]
            vv = seen[:, 1].transpose(1, 0, 2)[None]
            o = mx.fast.scaled_dot_product_attention(q.astype(dt).transpose(1, 0, 2)[None], kk, vv, scale=D**-0.5, mask=mask)
            o = o[0].transpose(1, 0, 2).astype(mx.float32) * mx.sigmoid(gate)
        else:
            sel = self._select(L, x, st, pos0, T, pos, pn, fast=f16)
            if pn > 0:
                o = K.attn_many(q, st.kv, mx.array([pos0], dtype=mx.uint32), qg.reshape(T, H * 2 * D), sel, H, Hkv, D, kp, budget,
                                st.prefix_kv, mx.array([pn], dtype=mx.uint32), fast=f16)
            else:
                o = K.attn_many(q, st.kv, mx.array([pos0], dtype=mx.uint32), qg.reshape(T, H * 2 * D), sel, H, Hkv, D, kp, budget, fast=f16)
        o_flat = o.reshape(T, H * D)
        out = L["attn_output"].mm(o_flat)
        if lora is not None:
            out = out.astype(mx.float32) + (o_flat @ out_A) @ out_B
        return out, new_tail

    def _select(self, L: dict, x: mx.array, st: AttnState, pos0: int, T: int, pos: mx.array, pn: int = 0, fast: bool = False) -> mx.array:
        """The top blocks by indexer score for each of T tokens [T, budget] (uint32; blocks a token cannot see yet
        rank last and are skipped by the attention). pos: the tokens' rotary positions."""
        c = self.cfg
        budget = c.idx_top_k // c.kpool
        nb = (pos0 + T) // c.kpool
        qi = (L["indexer.q_proj"] @ x).reshape(T, c.idx_heads, c.idx_dim)
        qi = rope(rms_norm(qi, L["indexer.q_norm"]), pos, c.rope_dims, c.rope_base)
        pb = pn // c.kpool if pn > 0 else 0
        pref = st.prefix_pooled if pn > 0 else None
        rows = max(1, min(T, (1 << 26) // nb))  # tokens per pass: scores of at most ~256 MB (no 4x intermediate)
        if 64 < rows < T:
            rows = (rows // 64) * 64
        out = []
        for s in range(0, T, rows):
            e = min(s + rows, T)
            score = K.index_scores_many(qi[s:e], st.pooled, nb, pos0=pos0 + s, KPOOL=c.kpool, pref_pooled=pref, pb=pb, fast=fast)
            # in ascending order, so the attention walks each token's blocks through memory in order
            out.append(K.top_blocks(score, pos0 + s, c.kpool, budget))
            if rows < T:
                mx.eval(out[-1])
        return out[0] if len(out) == 1 else mx.concatenate(out)

    # --- MoE ----------------------------------------------------------------

    def moe(self, L: dict, x: mx.array, tap=None, pick: mx.array | None = None, diff: bool = False,
            router_bias: mx.array | None = None, reap_tap=None) -> mx.array:
        """pick: the experts to use [T, k] in place of the k the router ranks first (train.py's gradient check).
        diff: keep pure differentiable MLX ops (no custom Metal kernels lacking VJP; used by train.py).
        router_bias: optional [E] or [E + 1] router logit bias (e.g. `-inf` pruned-expert mask); last entry biases shared gate.
        reap_tap: optional callback `(norms [T, k], w [T, k], idx [T, k])` for REAP saliency profiling."""
        c = self.cfg
        T = x.shape[0]
        logits = x @ L["router"].T
        if router_bias is not None:
            logits = logits + router_bias[: c.n_expert]
        probs = mx.softmax(logits, axis=-1)
        k = c.n_expert_used
        # the choice is a constant to a gradient (train.py); rank on logits when biased so `-inf` never wins ties
        if pick is None:
            rank_src = logits if router_bias is not None else probs
            idx = mx.stop_gradient(mx.argpartition(-rank_src, k - 1, axis=-1)[:, :k])
        else:
            idx = pick
        if tap is not None:
            tap(probs, idx)
        w = mx.take_along_axis(probs, idx, axis=-1)
        w = w / w.sum(-1, keepdims=True)
        sh_bias = router_bias[c.n_expert] if (router_bias is not None and router_bias.shape[0] > c.n_expert) else None

        if _x16:  # as below with the rows in expert order, float16 between the products
            flat = idx.reshape(-1)
            order = mx.argsort(flat)
            ids = flat[order]
            xh = x.astype(mx.float16)
            use_k = not diff and c.d % 4 == 0
            xe = K.moe_gather_x(xh, order, k) if use_k else xh[(order // k).astype(mx.uint32)][:, None, :]  # [T * k, 1, d]

            def gq16(Wq: Q8, a):
                return mx.gather_qmm(a, Wq.w, Wq.scales, Wq.biases, rhs_indices=ids, transpose=True, group_size=32, bits=8, sorted_indices=True)

            y = gq16(L["exp_down"], _silu_mul16(gq16(L["exp_gate"], xe), gq16(L["exp_up"], xe)))
            sh = L["sh_down"].mm(_silu_mul16(L["sh_gate"].mm(xh), L["sh_up"].mm(xh)))
            sh_g = x @ L["sh_gate_inp"]
            if sh_bias is not None:
                sh_g = sh_g + sh_bias
            inv = K.invert_perm(order) if use_k else mx.argsort(order)
            if reap_tap is not None:
                yf = y.reshape(T * k, c.d).astype(mx.float32)
                reap_tap(mx.sqrt((yf * yf).sum(axis=-1))[inv].reshape(T, k), w, idx)
            if use_k:
                return K.moe_unperm_out(y, inv, w, sh, sh_g)
            return _moe_out(y[inv].reshape(T, k, c.d), w, sh, sh_g)

        sort = T * k >= 64
        use_k = sort and not diff and not MOE_LHS and c.d % 4 == 0
        if sort:
            # (token, expert) pairs in expert order, each pair's input row copied into place: with the rows in
            # the order of their experts MLX runs its tiled kernel; reading them through lhs_indices instead takes
            # a row-by-row path ~3x slower (11.1 ms against 3.5 ms for a 2,048-token chunk's gate)
            flat = idx.reshape(-1)
            order = mx.argsort(flat)
            inv = K.invert_perm(order) if use_k else mx.argsort(order)
            ids = flat[order]
            if MOE_LHS:
                src = (order // k).astype(mx.uint32)
                xe = x[:, None, :]  # [T, 1, d]
            elif use_k:
                xe, src = K.moe_gather_x(x, order, k), None
            else:
                src = (order // k).astype(mx.uint32)
                xe, src = x[src][:, None, :], None  # [T * k, 1, d]
        else:
            ids, src = idx, None
            xe = x[:, None, None, :]  # [T, 1, 1, d]

        def gq(Wq: Q8, a, lhs):
            return mx.gather_qmm(a, Wq.w, Wq.scales, Wq.biases, lhs_indices=lhs, rhs_indices=ids, transpose=True, group_size=32, bits=8,
                                 sorted_indices=sort)

        h = _silu_mul(gq(L["exp_gate"], xe, src), gq(L["exp_up"], xe, src))
        y = gq(L["exp_down"], h, None)
        sh = L["sh_down"] @ _silu_mul(L["sh_gate"] @ x, L["sh_up"] @ x)
        sh_g = x @ L["sh_gate_inp"]
        if sh_bias is not None:
            sh_g = sh_g + sh_bias
        if reap_tap is not None:
            if sort:
                yf = y.reshape(T * k, c.d)
                norms = mx.sqrt((yf * yf).sum(axis=-1))[inv].reshape(T, k)
            else:
                yf = y.reshape(T, k, c.d)
                norms = mx.sqrt((yf * yf).sum(axis=-1))
            reap_tap(norms, w, idx)
        if use_k:
            return K.moe_unperm_out(y, inv, w, sh, sh_g)
        y = (y[inv] if sort else y).reshape(T, k, c.d)
        return _moe_out(y, w, sh, sh_g)

    # --- whole model --------------------------------------------------------

    def __call__(self, tokens: list[int], cache: Cache, last_only: bool = True, e: mx.array | None = None, f16_attn: bool = False,
                 rows: list | None = None, x16: bool = False, tap_at: dict | None = None, lora=None,
                 router_bias: mx.array | None = None) -> mx.array:
        """Run tokens after what cache holds. Returns logits [T, vocab] (or [1, vocab]). e: their n-gram rows, if
        already fetched (`ple_fetch`). f16_attn: the trunk's attention in float16 where that is faster.
        rows: [(i, array [n, d])], the vision encoder's rows for tokens i .. i + n - 1, which are image rows (their
        images already in `cache.images`). x16: a chunk's 8-bit products on float16 inputs (see `_x16`; the head's
        stay float32), and `cache.finite` set for the caller to check. tap_at: optional dict `{layer_idx: None}`
        populated with each requested layer's attention-input `hc_mix` `[T, d]` in float32 (zero extra compute).
        lora: optional `RuntimeLora` applied unmerged to attention projections.
        router_bias: optional `[n_layer, E (+1)]` router logit bias applied during prefill."""
        global _x16
        was, _x16 = _x16, x16 and len(tokens) >= 64  # a prompt chunk, not a few tokens
        try:
            R = self._trunk(tokens, cache, e, f16_attn, rows, tap_at, lora=lora, router_bias=router_bias)
            cache.finite = mx.isfinite(R).all() if _x16 else None
        finally:
            _x16 = was
        if last_only:
            R = R[-1:]
        h, _ = self.hc_mix(R, self.w.out_hc)
        return self.w.output @ h

    def _trunk(self, tokens: list[int], cache: Cache, e: mx.array | None, f16_attn: bool, rows: list | None,
               tap_at: dict | None = None, lora=None, router_bias: mx.array | None = None) -> mx.array:
        """The layers over tokens (and the MTP block over the pairs they complete); the residual streams [T, hc, d]."""
        c = self.cfg
        T = len(tokens)
        tap = getattr(self, "tap", None)  # a `surgery.Tap` recording this pass, if set
        reap_on = tap is not None and getattr(tap, "reap", False)
        active_lora = lora if (lora is not None and lora.packed is not None) else None
        self.ensure_room(cache, cache.pos + T)
        cache.tokens.extend(tokens)
        x = self.w.tok_embd.rows(mx.array(self.real_ids(tokens)))  # [T, d]
        if rows:
            parts, at = [], 0
            for i, r in sorted(rows, key=lambda ir: ir[0]):
                parts += [x[at:i], r.astype(x.dtype)]
                at = i + r.shape[0]
            x = mx.concatenate(parts + [x[at:]])
            assert x.shape[0] == T
        R = mx.broadcast_to(x[:, None, :], (T, c.hc, c.d))
        li = ai = 0
        for i, L in enumerate(self.w.layers):
            if i == c.ple_layer:
                if e is None:
                    e = self.ple_embed(self.ple_rows(cache, T))
                R = self.ple(L, R, e, cache)
            y, inj = self.hc_mix(R, L["hc_attn"])
            if tap_at is not None and i in tap_at:
                tap_at[i] = y.astype(mx.float32)
            st = cache.layers[i]
            if c.recurrent[i]:
                y = self.linear_attn(L, y, st, lora=None if active_lora is None else active_lora.lin_layer(li))
                li += 1
            else:
                y, cache.kidx_tail[ai] = self.sparse_attn(
                    L, y, st, cache.pos, cache.kidx_tail[ai], f16=f16_attn, cache=cache,
                    lora=None if active_lora is None else active_lora.att_layer(ai),
                )
                ai += 1
            R = self.hc_combine(R, y, inj)
            y, inj = self.hc_mix(R, L["hc_ffn"])
            rb_i = None if router_bias is None else router_bias[i]
            rtap = (lambda n, w, idx, i=i: tap.expert_norms(i, n, w, idx)) if reap_on else None
            R = self.hc_combine(
                R,
                self.moe(L, y, None if tap is None else (lambda p, k, i=i: tap.router(i, p, k)), router_bias=rb_i, reap_tap=rtap),
                inj,
            )
            if tap is not None:
                tap.residual(i, R)
        if tap is not None:
            tap.end(T)
        cache.pos += T
        if cache.mtp is not None:
            cache.mtp_hs.append(R)
            self.mtp_catch_up(cache)
        return R

    # --- the MTP block --------------------------------------------------------

    def mtp_input(self, tokens: mx.array, h: mx.array) -> mx.array:
        """The MTP block's residual streams for pairs (h [T, hc, d], next token): eh_proj @ [enorm(embed) ; hnorm(h)] per stream."""
        c, M = self.cfg, self.mtp
        T = h.shape[0]
        en = rms_norm(self.w.tok_embd.rows(tokens), M["enorm"])
        hn = rms_norm(h, None) * M["hnorm"]
        inp = mx.concatenate([mx.broadcast_to(en[:, None, :], (T, c.hc, c.d)), hn], axis=-1)
        return (M["eh_proj"] @ inp.reshape(T * c.hc, 2 * c.d)).reshape(T, c.hc, c.d)

    def mtp_layer(self, R: mx.array, st: AttnState, row0: int, tail: mx.array, cache: Cache | None = None) -> tuple[mx.array, mx.array]:
        """The MTP block's attention and MoE over pairs at rows row0.. (the positions of rows row0 + 1 ..)."""
        L = self.mtp
        y, inj = self.hc_mix(R, L["hc_attn"])
        y, tail = self.sparse_attn(L, y, st, row0, tail, rope_off=1, cache=cache)
        R = self.hc_combine(R, y, inj)
        y, inj = self.hc_mix(R, L["hc_ffn"])
        return self.hc_combine(R, self.moe(L, y), inj), tail

    def mtp_catch_up(self, cache: Cache) -> None:
        """Run the MTP block over every pair whose next token the cache holds (all pending residuals but the last)."""
        H = cache.mtp_pending()
        n = 0 if H is None else H.shape[0] - 1
        if n <= 0:
            return
        row0 = cache.mtp_n
        toks = mx.array(self.real_ids(cache.tokens[row0 + 1 : row0 + 1 + n]))  # an image row as the image token
        self.ensure_room(cache, row0 + n)
        st = cache.mtp
        for s in range(0, n, 2048):  # at most a chunk at a time (a prompt pass hands over one chunk; plain steps pile up)
            e = min(s + 2048, n)
            R = self.mtp_input(toks[s:e], H[s:e])
            R, cache.mtp_kidx_tail = self.mtp_layer(R, st, row0 + s, cache.mtp_kidx_tail, cache)
            mx.eval(R, st.kv, st.pooled, cache.mtp_kidx_tail)
        cache.mtp_n += n
        cache.mtp_hs = [_tail(H, H.shape[0] - n)]
        mx.eval(cache.mtp_hs)


def nn_silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def nn_softplus(x: mx.array) -> mx.array:
    return mx.logaddexp(x, 0.0)
