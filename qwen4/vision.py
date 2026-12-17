"""The vision encoder: an image to the rows the language model reads in place of token embeddings.

The weights are llama.cpp's "mmproj" GGUF (projector `qwen3vl_merger`): a ViT of 27 layers over 16x16 patches (width
1,152, 16 heads, a learned 48x48 position grid resized to the image, 2-D rotary positions in the attention) and a
merger that turns each 2x2 patches into one row of the language model's width. An image of H x W pixels (multiples
of 32) gives (H / 32) x (W / 32) rows, row-major.

    vis = Vision.from_gguf(path)
    rows, nx, ny = vis.encode(vis.prepare(decode(data)))      # data: the bytes of a PNG, JPEG, ...

`prepare` sizes the image as llama.cpp does for this model (`fit`: both sides to multiples of 32, the whole within
`min_rows` .. `max_rows` rows; Pillow's bicubic, which is what llama.cpp's resize reproduces) and scales it to
[-1, 1]. Against llama.cpp on the same pixels the rows agree to a cosine of 0.995-0.998 each (`tests/qwen4_vision.py`;
llama.cpp's GELU reads a float16 table). The encoder runs in float32: its attention does not bear float16 keys
(rows move 8% when the keys and values are rounded).
"""

from __future__ import annotations

import math
from pathlib import Path

import io

import mlx.core as mx
import numpy as np

from .gguf import BF16, F16, F32, GGUF
from .model import read_mx

EPS = 1e-6
ROWS_MAX = 1 << 26  # query rows x keys per attention pass (x 16 heads x 4 bytes of scores: ~4 GB)


MIN_ROWS, MAX_ROWS = 8, 4096  # llama.cpp's limits for this model: 4,096 rows is 2,048 x 2,048 pixels


def decode(data: bytes) -> np.ndarray:
    """An image file's bytes as uint8 [h, w, 3]: turned as its EXIF orientation says, transparent parts on white."""
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"))


def fit(w: int, h: int, cell: int = 32, min_rows: int = MIN_ROWS, max_rows: int = MAX_ROWS) -> tuple[int, int]:
    """The size (w, h) an image is resized to: each side to the nearest multiple of `cell`, or, if that is more
    than max_rows cells (fewer than min_rows), scaled down (up) keeping its shape. (llama.cpp's
    `calc_size_preserved_ratio`, in float32 with halves rounded to even, as there.)"""
    f = np.float32
    lo, hi = min_rows * cell * cell, max_rows * cell * cell
    tw = max(cell, int(np.rint(f(w) / f(cell))) * cell)
    th = max(cell, int(np.rint(f(h) / f(cell))) * cell)
    if tw * th > hi:
        beta = np.sqrt(f(h) * f(w) / f(hi))
        th = max(cell, int(np.floor(f(h) / beta / f(cell))) * cell)
        tw = max(cell, int(np.floor(f(w) / beta / f(cell))) * cell)
    elif tw * th < lo:
        beta = np.sqrt(f(lo) / (f(h) * f(w)))
        th = int(np.ceil(f(h) * beta / f(cell))) * cell
        tw = int(np.ceil(f(w) * beta / f(cell))) * cell
    return tw, th


def sized(rgb: np.ndarray, cell: int = 32, min_rows: int = MIN_ROWS, max_rows: int = MAX_ROWS) -> np.ndarray:
    """uint8 [h, w, 3] resized to what `fit` says: Pillow's bicubic (llama.cpp's resize gives the same bytes)."""
    from PIL import Image

    h, w, _ = rgb.shape
    tw, th = fit(w, h, cell, min_rows, max_rows)
    if (tw, th) != (w, h):
        rgb = np.asarray(Image.fromarray(rgb).resize((tw, th), Image.BICUBIC))
    return rgb


def _layer_norm(x: mx.array, w: mx.array, b: mx.array) -> mx.array:
    return mx.fast.layer_norm(x, w, b, EPS)


def _gelu(x: mx.array) -> mx.array:
    """GELU in its tanh form (the checkpoint's `gelu_pytorch_tanh`, ggml's `ggml_gelu`)."""
    return 0.5 * x * (1 + mx.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class Vision:
    def __init__(self, g: GGUF, dtype: mx.Dtype = mx.float32):
        m = g.metadata
        if m.get("clip.projector_type") != "qwen3vl_merger":
            raise ValueError(f"{g.files[0].path}: projector {m.get('clip.projector_type')!r}, not qwen3vl_merger")
        self.patch = int(m["clip.vision.patch_size"])
        self.merge = int(m["clip.vision.spatial_merge_size"])
        self.d = int(m["clip.vision.embedding_length"])
        self.heads = int(m["clip.vision.attention.head_count"])
        self.n_layer = int(m["clip.vision.block_count"])
        self.out = int(m["clip.vision.projection_dim"])
        self.mean = np.array(m["clip.vision.image_mean"], dtype=np.float32)
        self.std = np.array(m["clip.vision.image_std"], dtype=np.float32)
        if any(m.get("clip.vision.is_deepstack_layers", [])):
            raise ValueError("deepstack layers are not implemented")
        self.dtype = dtype

        # read straight into MLX's memory (`read_mx`), and widened there: copying out of the mapped file and widening
        # in numpy took ~0.3 s at the first image
        r = read_mx(g, [n for n, ti in g.tensors.items() if ti.ggml_type in (F32, F16, BF16)])

        def f32(name: str) -> mx.array:  # what `GGUF.dequant` gives: F16 and BF16 widen to float32 exactly
            return r[name].astype(mx.float32) if name in r else mx.array(g.dequant(name))

        def t(name: str, dt=dtype) -> mx.array:
            return f32(name).astype(dt)

        # a still image is its own second frame: the two temporal kernels add up
        pe = f32("v.patch_embd.weight") + f32("v.patch_embd.weight.1")  # [d, 3, p, p]
        self.patch_w = pe.reshape(self.d, -1).astype(dtype)  # [d, 3 * p * p], a patch read as (channel, y, x)
        self.patch_b = t("v.patch_embd.bias")
        pos = np.array(f32("v.position_embd.weight"))  # [side * side, d], row-major
        self.side = math.isqrt(pos.shape[0])
        self.pos = pos.reshape(self.side, self.side, self.d)
        self.layers = [
            {k: t(f"v.blk.{i}.{k}") for k in ("ln1.weight", "ln1.bias", "attn_qkv.weight", "attn_qkv.bias", "attn_out.weight", "attn_out.bias",
                                             "ln2.weight", "ln2.bias", "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias")}
            for i in range(self.n_layer)
        ]
        self.post_w, self.post_b = t("v.post_ln.weight"), t("v.post_ln.bias")
        self.mm = [(t(f"mm.{i}.weight"), t(f"mm.{i}.bias")) for i in (0, 2)]
        mx.eval(self.patch_w, self.patch_b, self.layers, self.post_w, self.post_b, self.mm)

    @classmethod
    def from_gguf(cls, path: str | Path, dtype: mx.Dtype = mx.float32) -> "Vision":
        return cls(GGUF(path, skip_keys=()), dtype)

    # --- the image -----------------------------------------------------------

    @property
    def cell(self) -> int:
        """Pixels a row of the output covers, each way."""
        return self.patch * self.merge

    def prepare(self, rgb: np.ndarray, min_rows: int = MIN_ROWS, max_rows: int = MAX_ROWS) -> np.ndarray:
        """uint8 [h, w, 3] to the float32 [H, W, 3] `encode` reads: resized (`sized`), then (x / 255 - mean) / std."""
        rgb = sized(rgb, self.cell, min_rows, max_rows)
        return (rgb.astype(np.float32) / np.float32(255.0) - self.mean) / self.std

    def _order(self, gh: int, gw: int) -> np.ndarray:
        """Patch indices (row-major over a gh x gw grid) in the encoder's order: the 2x2 patches of each output row together."""
        m = self.merge
        idx = np.arange(gh * gw).reshape(gh // m, m, gw // m, m)
        return idx.transpose(0, 2, 1, 3).reshape(-1)

    def _pos_embd(self, gh: int, gw: int) -> np.ndarray:
        """The learned position grid resized to gh x gw: bilinear, corners aligned."""
        s = self.side
        if (gh, gw) == (s, s):
            return self.pos.reshape(-1, self.d)
        ys = np.arange(gh, dtype=np.float32) * ((s - 1) / (gh - 1) if gh > 1 else 0.0)
        xs = np.arange(gw, dtype=np.float32) * ((s - 1) / (gw - 1) if gw > 1 else 0.0)
        y0, x0 = np.minimum(ys.astype(np.int64), s - 1), np.minimum(xs.astype(np.int64), s - 1)
        y1, x1 = np.minimum(y0 + 1, s - 1), np.minimum(x0 + 1, s - 1)
        fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
        p = self.pos
        top = p[y0][:, x0] * (1 - fx) + p[y0][:, x1] * fx
        bot = p[y1][:, x0] * (1 - fx) + p[y1][:, x1] * fx
        return (top * (1 - fy) + bot * fy).reshape(-1, self.d)

    # --- the encoder ---------------------------------------------------------

    def _rope(self, gh: int, gw: int, order: np.ndarray) -> tuple[mx.array, mx.array]:
        """cos and sin [n, 1, D / 2] of each patch's rotation: the first half of the pairs by its row, the second by its column."""
        D = self.d // self.heads
        q = D // 4
        inv = 10000.0 ** (-np.arange(q, dtype=np.float32) / q)
        y, x = np.divmod(order, gw)
        ang = np.concatenate([y[:, None] * inv[None], x[:, None] * inv[None]], axis=1).astype(np.float32)  # [n, D / 2]
        return mx.array(np.cos(ang))[:, None, :].astype(self.dtype), mx.array(np.sin(ang))[:, None, :].astype(self.dtype)

    def _attn(self, L: dict, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        n, H = x.shape[0], self.heads
        D = self.d // H
        qkv = (x @ L["attn_qkv.weight"].T + L["attn_qkv.bias"]).reshape(n, 3, H, D)

        def rot(a: mx.array) -> mx.array:
            a0, a1 = a[..., : D // 2], a[..., D // 2 :]
            return mx.concatenate([a0 * cos - a1 * sin, a0 * sin + a1 * cos], axis=-1)

        q, k, v = rot(qkv[:, 0]).transpose(1, 0, 2)[None], rot(qkv[:, 1]).transpose(1, 0, 2)[None], qkv[:, 2].transpose(1, 0, 2)[None]
        rows = max(1, ROWS_MAX // n)
        o = [mx.fast.scaled_dot_product_attention(q[:, :, s : s + rows], k, v, scale=D**-0.5) for s in range(0, n, rows)]
        o = o[0] if len(o) == 1 else mx.concatenate(o, axis=2)
        return o[0].transpose(1, 0, 2).reshape(n, self.d) @ L["attn_out.weight"].T + L["attn_out.bias"]

    def encode(self, img: np.ndarray) -> tuple[mx.array, int, int]:
        """img: float32 [H, W, 3] as `prepare` gives it. Returns (rows [ny * nx, out] float32, nx, ny)."""
        H, W, _ = img.shape
        p, c = self.patch, self.cell
        if H % c or W % c:
            raise ValueError(f"image of {W}x{H} pixels: both must be multiples of {c}")
        gh, gw = H // p, W // p
        order = self._order(gh, gw)
        patches = img.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3).reshape(gh * gw, 3 * p * p)[order]
        x = mx.array(patches).astype(self.dtype) @ self.patch_w.T + self.patch_b
        x = x + mx.array(self._pos_embd(gh, gw)[order]).astype(self.dtype)
        cos, sin = self._rope(gh, gw, order)
        for L in self.layers:
            x = x + self._attn(L, _layer_norm(x, L["ln1.weight"], L["ln1.bias"]), cos, sin)
            h = _layer_norm(x, L["ln2.weight"], L["ln2.bias"])
            x = x + _gelu(h @ L["ffn_up.weight"].T + L["ffn_up.bias"]) @ L["ffn_down.weight"].T + L["ffn_down.bias"]
            mx.eval(x)
        x = _layer_norm(x, self.post_w, self.post_b).reshape(-1, self.merge**2 * self.d)
        (w0, b0), (w1, b1) = self.mm
        out = (_gelu(x @ w0.T + b0) @ w1.T + b1).astype(mx.float32)
        mx.eval(out)
        return out, gw // self.merge, gh // self.merge
