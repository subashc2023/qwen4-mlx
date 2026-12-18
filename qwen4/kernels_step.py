"""Metal kernels of the decode step: one dispatch per stage of a layer.

A decode step is a chain of GPU dispatches that each wait for the one before, and a dispatch costs a
few microseconds however little it does, so each stage of a layer is one kernel here: the
hyper-connection mixer in two (its RMS norm folded into the first), each projection in one (the
residual add of the hyper-connections folded into the output projections), the whole linear-attention
core in one, and the MoE in four.

Every kernel takes NT tokens of one conversation (1 when decoding, a few when checking drafts) and
reads each weight once for all of them. Activations are float32 and weights are read as stored: BF16
bits, Q8_0 as MLX 8-bit arrays (q + 128 in bytes, an f16 scale per 32; the bias is -128 * scale and is
not read), F32. A row of a weight matrix is reduced by one 32-thread SIMD group.

The arithmetic is the reference path's (`model.py`) with sums taken in another order, so the two
differ by float rounding (tests/qwen4_step.py checks them against each other).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import mlx.core as mx

from . import init_mlx

init_mlx()

EPS = 1e-6

_HEADER = """
inline float4 bf4(uint2 q) {
    return float4(as_type<float>(q.x << 16), as_type<float>(q.x & 0xFFFF0000u),
                  as_type<float>(q.y << 16), as_type<float>(q.y & 0xFFFF0000u));
}
inline float4 u8f(uint q) { return float4(as_type<uchar4>(q)) - 128.0f; }
inline float sigm(float x) { return 1.0f / (1.0f + metal::exp(-x)); }
inline float4 ld4(const device float* p) { return *(const device float4*)p; }
"""

_SG_HEADER = "#include <metal_simdgroup_matrix>\n" + _HEADER
_NAX_HEADER = (
    "#include <metal_stdlib>\n"
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
)
_NAX_OK: bool | None = None


def _has_nax() -> bool:
    """True on Apple GPUs with Metal 4 MPP matmul2d (M5+ / applegpu_g17+). Cached after first check."""
    global _NAX_OK
    if _NAX_OK is None:
        try:
            arch = str(mx.device_info().get("architecture", ""))
            m = re.search(r"applegpu_g(\d+)", arch)
            _NAX_OK = bool(m and int(m.group(1)) >= 17)
        except Exception:
            _NAX_OK = False
    return _NAX_OK

_F32 = mx.float32
_KERNELS: dict = {}


def _kernel(key, inputs, outputs, source, header: str = _HEADER):
    k = _KERNELS.get(key)
    if k is None:
        name = re.sub(r"\W+", "_", "qwen4_" + "_".join(str(p) for p in key)).strip("_")
        k = _KERNELS[key] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source, header=header)
    return k


# --------------------------------------------------------------------------- the 8-bit and 4-bit key/value caches

KV8_BLOCK = 32  # elements under one scale (GGML's Q8_0 block); the kernels' lanes rely on 32
KV4_BLOCK = 32  # elements under one (scale, min) pair (affine 4-bit unsigned)


def kv_width(DH: int, kv_dtype) -> int:
    """The last axis of a key/value buffer: DH floats, (int8) DH codes + f16 scale per 32, or (uint8) DH/2
    packed 4-bit nibbles + f16 scale and f16 min per 32."""
    if kv_dtype == mx.int8:
        return DH + 2 * (DH // KV8_BLOCK)
    if kv_dtype == mx.uint8:
        return DH // 2 + 4 * (DH // KV4_BLOCK)
    return DH


def kv8(x: mx.array) -> mx.array:
    """Vectors [..., DH] in the 8-bit form [..., kv_width]: per block of 32, scale = float16(max |x| / 127) and
    codes = round(x / scale), as the decode step's kernel writes them (`attn_prep`)."""
    *lead, DH = x.shape
    b = x.astype(mx.float32).reshape(*lead, DH // KV8_BLOCK, KV8_BLOCK)
    s = mx.minimum(mx.abs(b).max(axis=-1, keepdims=True) / 127.0, 65504.0).astype(mx.float16)
    sf = s.astype(mx.float32)
    inv = mx.where(sf > 0, 1.0 / mx.maximum(sf, 1e-30), 0.0)
    codes = mx.clip(mx.round(b * inv), -127, 127).astype(mx.int8).reshape(*lead, DH)
    return mx.concatenate([codes, mx.contiguous(s.reshape(*lead, DH // KV8_BLOCK)).view(mx.int8)], axis=-1)


def kv8_floats(q: mx.array, DH: int, dtype=mx.float32) -> mx.array:
    """The vectors [..., DH] an 8-bit buffer [..., kv_width] holds."""
    lead = q.shape[:-1]
    s = mx.contiguous(q[..., DH:]).view(mx.float16).astype(dtype)
    return (q[..., :DH].astype(dtype).reshape(*lead, DH // KV8_BLOCK, KV8_BLOCK) * s[..., None]).reshape(*lead, DH)


def kv4(x: mx.array) -> mx.array:
    """Vectors [..., DH] in the 4-bit affine form [..., kv_width] (uint8): per block of 32, byte 16*m+i holds
    q(32*m+i) | (q(32*m+i+16) << 4), followed by DH//32 f16 scales and DH//32 f16 mins (`attn_prep` bit-exact)."""
    *lead, DH = x.shape
    md = DH // KV4_BLOCK
    b = x.astype(mx.float32).reshape(*lead, md, KV4_BLOCK)
    lo = b.min(axis=-1, keepdims=True)
    hi = b.max(axis=-1, keepdims=True)
    hm = mx.clip(lo, -65504.0, 65504.0).astype(mx.float16)
    hs = mx.minimum(mx.maximum(hi - lo, 0.0) / 15.0, 65504.0).astype(mx.float16)
    mf, sf = hm.astype(mx.float32), hs.astype(mx.float32)
    inv = mx.where(sf > 0, 1.0 / mx.maximum(sf, 1e-30), 0.0)
    codes = mx.clip(mx.round((b - mf) * inv), 0, 15).astype(mx.uint8)
    packed = (codes[..., :16] | (codes[..., 16:] << 4)).reshape(*lead, DH // 2)
    s_bytes = mx.contiguous(hs.reshape(*lead, md)).view(mx.uint8)
    m_bytes = mx.contiguous(hm.reshape(*lead, md)).view(mx.uint8)
    return mx.concatenate([packed, s_bytes, m_bytes], axis=-1)


def kv4_floats(q: mx.array, DH: int, dtype=mx.float32) -> mx.array:
    """The vectors [..., DH] a 4-bit buffer [..., kv_width] (uint8) holds."""
    lead = q.shape[:-1]
    md = DH // KV4_BLOCK
    half_d = DH // 2
    packed = q[..., :half_d].reshape(*lead, md, 16)
    vals = mx.concatenate([(packed & 0x0F).astype(mx.float32), (packed >> 4).astype(mx.float32)], axis=-1)
    s = mx.contiguous(q[..., half_d : half_d + 2 * md]).view(mx.float16).astype(mx.float32)
    m = mx.contiguous(q[..., half_d + 2 * md :]).view(mx.float16).astype(mx.float32)
    out = (vals * s[..., None] + m[..., None]).reshape(*lead, DH)
    return mx.clip(out, -65504.0, 65504.0).astype(mx.float16) if dtype == mx.float16 else out.astype(dtype)


def _kv_rows(kv: mx.array, HKV: int, DH: int, two_seg: bool = False) -> tuple[str, str, str, str]:
    """How an attention kernel reads cache row `row`, key/value head `g`: a tag for the kernel's name, the
    declarations, and element lane + 32 * m of the key and of the value as float expressions.
    When `two_seg` is set, expects `pn` (uint) and input buffer `pref_kv` in scope."""
    if kv.dtype == mx.int8:
        VS = kv_width(DH, mx.int8)
        if two_seg:
            decl = f"""bool in_p = row < pn;
            size_t ridx = in_p ? size_t(row) : size_t(row - pn);
            const device char* base_kv = (const device char*)(in_p ? pref_kv : kv);
            const device char* kr = base_kv + ((ridx * 2 + 0) * {HKV} + g) * {VS};
            const device char* vr = base_kv + ((ridx * 2 + 1) * {HKV} + g) * {VS};
            const device half* ks = (const device half*)(kr + {DH});
            const device half* vs = (const device half*)(vr + {DH});"""
        else:
            decl = f"""const device char* kr = (const device char*)kv + ((size_t(row) * 2 + 0) * {HKV} + g) * {VS};
            const device char* vr = (const device char*)kv + ((size_t(row) * 2 + 1) * {HKV} + g) * {VS};
            const device half* ks = (const device half*)(kr + {DH});
            const device half* vs = (const device half*)(vr + {DH});"""
        return "q8", decl, "float(ks[m]) * float(kr[lane + 32 * m])", "float(vs[m]) * float(vr[lane + 32 * m])"
    if kv.dtype == mx.uint8:
        VS = kv_width(DH, mx.uint8)
        HD = DH // 2
        MS = 2 * (DH // KV4_BLOCK)
        if two_seg:
            decl = f"""bool in_p = row < pn;
            size_t ridx = in_p ? size_t(row) : size_t(row - pn);
            const device uchar* base_kv = (const device uchar*)(in_p ? pref_kv : kv);
            const device uchar* kr = base_kv + ((ridx * 2 + 0) * {HKV} + g) * {VS};
            const device uchar* vr = base_kv + ((ridx * 2 + 1) * {HKV} + g) * {VS};
            const device half* ks = (const device half*)(kr + {HD});
            const device half* km = (const device half*)(kr + {HD + MS});
            const device half* vs = (const device half*)(vr + {HD});
            const device half* vm = (const device half*)(vr + {HD + MS});"""
        else:
            decl = f"""const device uchar* kr = (const device uchar*)kv + ((size_t(row) * 2 + 0) * {HKV} + g) * {VS};
            const device uchar* vr = (const device uchar*)kv + ((size_t(row) * 2 + 1) * {HKV} + g) * {VS};
            const device half* ks = (const device half*)(kr + {HD});
            const device half* km = (const device half*)(kr + {HD + MS});
            const device half* vs = (const device half*)(vr + {HD});
            const device half* vm = (const device half*)(vr + {HD + MS});"""
        k_expr = "float(ks[m]) * float((lane < 16u) ? (kr[16 * m + lane] & 0x0Fu) : (kr[16 * m + (lane - 16u)] >> 4u)) + float(km[m])"
        v_expr = "float(vs[m]) * float((lane < 16u) ? (vr[16 * m + lane] & 0x0Fu) : (vr[16 * m + (lane - 16u)] >> 4u)) + float(vm[m])"
        return "q4", decl, k_expr, v_expr
    t = "half" if kv.dtype == mx.float16 else "float"
    if two_seg:
        decl = f"""bool in_p = row < pn;
            size_t ridx = in_p ? size_t(row) : size_t(row - pn);
            const device {t}* base_kv = in_p ? pref_kv : kv;
            const device {t}* kr = base_kv + ((ridx * 2 + 0) * {HKV} + g) * {DH};
            const device {t}* vr = base_kv + ((ridx * 2 + 1) * {HKV} + g) * {DH};"""
    else:
        decl = f"""const device {t}* kr = kv + ((size_t(row) * 2 + 0) * {HKV} + g) * {DH};
            const device {t}* vr = kv + ((size_t(row) * 2 + 1) * {HKV} + g) * {DH};"""
    return t, decl, "float(kr[lane + 32 * m])", "float(vr[lane + 32 * m])"


# --------------------------------------------------------------------------- weights as the kernels read them


@dataclass
class BF:
    """BF16 matrix [R, C] as uint16 bits."""

    w: mx.array

    kind = "bf16"

    @property
    def shape(self):
        return self.w.shape

    def arrays(self):
        return [self.w]


@dataclass
class Q8M:
    """Q8_0 matrix [..., R, C]: bytes q + 128 as uint32 words [..., R, C/4], f16 scales [..., R, C/32]."""

    w: mx.array
    scales: mx.array

    kind = "q8"

    @property
    def shape(self):
        return (*self.w.shape[:-1], self.w.shape[-1] * 4)

    def arrays(self):
        return [self.w, self.scales]


@dataclass
class F32M:
    w: mx.array

    kind = "f32"

    @property
    def shape(self):
        return self.w.shape

    def arrays(self):
        return [self.w]


def as_kernel_weight(m) -> BF | Q8M | F32M:
    """From model.py's Dense / Q8 / raw array."""
    from .model import Q8, Dense

    if isinstance(m, Q8):
        return Q8M(m.w, m.scales)
    w = m.w if isinstance(m, Dense) else m
    if w.dtype == mx.bfloat16:
        return BF(w.view(mx.uint16))
    if w.dtype == mx.float32:
        return F32M(w)
    raise TypeError(w.dtype)


def _row_dot(kind: str, W: str, S: str, row: str, C: int, xs: str, acc: str) -> str:
    """Thread t's share of row `row` of matrix W ([*, C]) dotted with xs + k * C for each token k, into acc[k]."""
    if kind == "bf16":
        return f"""{{
        const device ushort* wr = {W} + ({row}) * {C};
        for (uint c = t * 4; c < {C}; c += 128) {{
            float4 wv = bf4(*(const device uint2*)(wr + c));
            for (uint k = 0; k < NT; ++k) {acc}[k] += dot(wv, ld4({xs} + k * {C} + c));
        }}
    }}"""
    if kind == "f32":
        return f"""{{
        const device float* wr = {W} + ({row}) * {C};
        for (uint c = t * 4; c < {C}; c += 128) {{
            float4 wv = ld4(wr + c);
            for (uint k = 0; k < NT; ++k) {acc}[k] += dot(wv, ld4({xs} + k * {C} + c));
        }}
    }}"""
    assert kind == "q8" and C % 512 == 0
    return f"""{{
        const device uint* wr = {W} + ({row}) * {C // 4};
        const device half* sr = {S} + ({row}) * {C // 32};
        for (uint c = t * 16; c < {C}; c += 512) {{
            uint4 q = *(const device uint4*)(wr + c / 4);
            float s = float(sr[c / 32]);
            float4 w0 = u8f(q.x), w1 = u8f(q.y), w2 = u8f(q.z), w3 = u8f(q.w);
            for (uint k = 0; k < NT; ++k) {{
                const device float* xk = {xs} + k * {C} + c;
                {acc}[k] += s * (dot(w0, ld4(xk)) + dot(w1, ld4(xk + 4)) + dot(w2, ld4(xk + 8)) + dot(w3, ld4(xk + 12)));
            }}
        }}
    }}"""


def _w_inputs(mats, prefix="w"):
    names, arrays = [], []
    for i, m in enumerate(mats):
        names.append(f"{prefix}{i}")
        arrays.append(m.arrays()[0])
        if m.kind == "q8":
            names.append(f"{prefix}{i}s")
            arrays.append(m.arrays()[1])
    return names, arrays


def _w_ref(m, i, prefix="w"):
    W = f"{prefix}{i}" if m.kind != "bf16" else f"((const device ushort*){prefix}{i})"
    S = f"{prefix}{i}s" if m.kind == "q8" else ""
    return W, S


# --------------------------------------------------------------------------- matvec over stacked matrices


def matvec(mats: list, x: mx.array) -> mx.array:
    """[NT, sum of rows] = x @ concat(mats).T. Each matrix [R_i, C], any kind; x [NT, C] float32."""
    NT, C = x.shape
    rows = [m.shape[0] for m in mats]
    RT = sum(rows)
    kinds = tuple(m.kind for m in mats)
    key = ("mv", NT, C, kinds, tuple(rows))
    names, arrays = _w_inputs(mats)
    body, lo = [], 0
    for i, m in enumerate(mats):
        W, S = _w_ref(m, i)
        cond = "if" if i == 0 else "else if"
        body.append(f"    {cond} (r < {lo + rows[i]}) " + _row_dot(m.kind, W, S, f"r - {lo}", C, "x", "acc"))
        lo += rows[i]
    src = f"""
    uint t = thread_position_in_grid.x;
    uint r = thread_position_in_grid.y;
    float acc[NT];
    for (uint k = 0; k < NT; ++k) acc[k] = 0.0f;
{chr(10).join(body)}
    for (uint k = 0; k < NT; ++k) {{
        float v = simd_sum(acc[k]);
        if (t == 0) out[k * {RT} + r] = v;
    }}
"""
    k = _kernel(key, names + ["x"], ["out"], src.replace("NT", str(NT)))
    return k(inputs=arrays + [x], grid=(32, RT, 1), threadgroup=(32, 2, 1), output_shapes=[(NT, RT)], output_dtypes=[_F32])[0]


# --------------------------------------------------------------------------- hyper-connection mixer


def hc_pre(R: mx.array, norm: mx.array, down: Q8M) -> tuple[mx.array, mx.array]:
    """The mixer's first half. R [NT, HC, D]; norm [HC, D]; down Q8 [ROWS, HC*D].

    Returns lo [NT, ROWS] = (down @ (rms_norm(R per stream) * norm).flatten()) / HC, and the RMS
    factors [NT, HC].
    """
    NT, HC, D = R.shape
    ROWS = down.shape[0]
    C = HC * D
    assert down.kind == "q8" and D % 512 == 0
    src = f"""
    uint t = thread_position_in_grid.x;
    uint r = thread_position_in_grid.y;
    const device uint* wr = w + r * {C // 4};
    const device half* sr = ws + r * {C // 32};
    float acc[NT][{HC}], ss[NT][{HC}];
    for (uint k = 0; k < NT; ++k) for (uint s = 0; s < {HC}; ++s) {{ acc[k][s] = 0.0f; ss[k][s] = 0.0f; }}
    for (uint s = 0; s < {HC}; ++s) {{
        for (uint c = s * {D} + t * 16; c < (s + 1) * {D}; c += 512) {{
            uint4 q = *(const device uint4*)(wr + c / 4);
            float sc = float(sr[c / 32]);
            float4 w0 = u8f(q.x), w1 = u8f(q.y), w2 = u8f(q.z), w3 = u8f(q.w);
            float4 n0 = ld4(nw + c), n1 = ld4(nw + c + 4), n2 = ld4(nw + c + 8), n3 = ld4(nw + c + 12);
            for (uint k = 0; k < NT; ++k) {{
                const device float* xk = R + k * {C} + c;
                float4 x0 = ld4(xk), x1 = ld4(xk + 4), x2 = ld4(xk + 8), x3 = ld4(xk + 12);
                ss[k][s] += dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
                acc[k][s] += sc * (dot(w0, x0 * n0) + dot(w1, x1 * n1) + dot(w2, x2 * n2) + dot(w3, x3 * n3));
            }}
        }}
    }}
    for (uint k = 0; k < NT; ++k) {{
        float tot = 0.0f;
        for (uint s = 0; s < {HC}; ++s) {{
            float f = metal::rsqrt(simd_sum(ss[k][s]) / {D}.0f + {EPS});
            tot += f * simd_sum(acc[k][s]);
            if (r == 0 && t == 0) fac[k * {HC} + s] = f;
        }}
        if (t == 0) lo[k * {ROWS} + r] = tot / {HC}.0f;
    }}
"""
    k = _kernel(("hcpre", NT, HC, D, ROWS), ["w", "ws", "nw", "R"], ["lo", "fac"], src.replace("NT", str(NT)))
    lo, fac = k(inputs=[down.w, down.scales, norm, R], grid=(32, ROWS, 1), threadgroup=(32, 2, 1),
                output_shapes=[(NT, ROWS), (NT, HC)], output_dtypes=[_F32, _F32])
    return lo, fac


def hc_post(R: mx.array, norm: mx.array, fac: mx.array, lo: mx.array, up, rank: int) -> mx.array:
    """The mixer's second half: y [NT, D] = mean over streams of xn * sigmoid(up @ silu(lo[:, :rank])).

    up [HC*D, rank], BF16 or Q8.
    """
    NT, HC, D = R.shape
    ROWS = lo.shape[1]
    assert rank == 256
    if up.kind == "bf16":
        load = f"""
            uint4 q = *(const device uint4*)((const device ushort*)w + j * {rank} + t * 8);
            float4 wa = bf4(q.xy), wb = bf4(q.zw);"""
        names, arrays = ["w"], [up.w]
    else:
        load = f"""
            uint2 q = *(const device uint2*)(w + j * {rank // 4} + t * 2);
            float sc = float(ws[j * {rank // 32} + t / 4]);
            float4 wa = sc * u8f(q.x), wb = sc * u8f(q.y);"""
        names, arrays = ["w", "ws"], [up.w, up.scales]
    src = f"""
    uint t = thread_position_in_grid.x;
    uint d = thread_position_in_grid.y;
    float4 sa[NT], sb[NT];
    for (uint k = 0; k < NT; ++k) {{
        float4 a = ld4(lo + k * {ROWS} + t * 8), b = ld4(lo + k * {ROWS} + t * 8 + 4);
        sa[k] = a / (1.0f + metal::exp(-a));
        sb[k] = b / (1.0f + metal::exp(-b));
    }}
    float g[NT][{HC}];
    for (uint s = 0; s < {HC}; ++s) {{
        uint j = s * {D} + d;
        {load}
        for (uint k = 0; k < NT; ++k) g[k][s] = simd_sum(dot(wa, sa[k]) + dot(wb, sb[k]));
    }}
    if (t < NT) {{
        uint k = t;
        float y = 0.0f;
        for (uint s = 0; s < {HC}; ++s) {{
            float xn = R[(k * {HC} + s) * {D} + d] * fac[k * {HC} + s] * nw[s * {D} + d];
            y += xn * sigm(g[k][s]);
        }}
        out[k * {D} + d] = y / {HC}.0f;
    }}
"""
    assert NT <= 32
    k = _kernel(("hcpost", NT, HC, D, ROWS, up.kind), names + ["nw", "R", "fac", "lo"], ["out"], src.replace("NT", str(NT)))
    return k(inputs=arrays + [norm, R, fac, lo], grid=(32, D, 1), threadgroup=(32, 2, 1), output_shapes=[(NT, D)], output_dtypes=[_F32])[0]


def _combine_epilogue(HC: int, D: int, ROWS: int, rank: int, val: str) -> str:
    """Lanes 0..HC-1 write stream s of token k: Rn = R + 2 sigmoid(inj) * val (val known to every lane)."""
    return f"""
        if (t < {HC}) {{
            uint o = (k * {HC} + t) * {D} + d;
            Rn[o] = R[o] + 2.0f * sigm(lo[k * {ROWS} + {rank} + t]) * {val};
        }}"""


def out_combine(w: BF, x: mx.array, R: mx.array, lo: mx.array, rank: int) -> mx.array:
    """R + 2 sigmoid(inject) * (w @ x): an output projection and the hyper-connection residual add.

    w [D, C] BF16; x [NT, C]; R [NT, HC, D]; lo [NT, ROWS] holds the inject logits at rank..rank+HC.
    """
    NT, HC, D = R.shape
    C = x.shape[1]
    ROWS = lo.shape[1]
    assert w.shape == (D, C)
    src = f"""
    uint t = thread_position_in_grid.x;
    uint d = thread_position_in_grid.y;
    float acc[NT];
    for (uint k = 0; k < NT; ++k) acc[k] = 0.0f;
    {_row_dot(w.kind, *_w_ref(w, 0), "d", C, "x", "acc")}
    for (uint k = 0; k < NT; ++k) {{
        float y = simd_sum(acc[k]);
        {_combine_epilogue(HC, D, ROWS, rank, "y")}
    }}
"""
    names, arrays = _w_inputs([w])
    k = _kernel(("outc", NT, HC, D, C, ROWS, w.kind), names + ["x", "R", "lo"], ["Rn"], src.replace("NT", str(NT)))
    return k(inputs=arrays + [x, R, lo], grid=(32, D, 1), threadgroup=(32, 2, 1), output_shapes=[R.shape], output_dtypes=[_F32])[0]


# --------------------------------------------------------------------------- linear attention (Gated DeltaNet)


def gdn(proj: mx.array, hist: mx.array, conv_w: mx.array, dt: mx.array, A: mx.array, norm: mx.array, S: mx.array,
        HK: int, HV: int) -> tuple[mx.array, mx.array, mx.array]:
    """The linear-attention core for NT tokens, one threadgroup of 1024 threads per value head.

    proj [NT, P]: qkv (2*HK*128 + HV*128) | z (HV*128) | beta (HV) | alpha (HV), the projection's output.
    hist [K-1, CH] the conv inputs of the last K-1 tokens, oldest first; conv_w [CH, K].
    S [HV, 128 (value j), 128 (key i)]: S[h, j, i] is the reference's S_ij.
    Returns out [NT, HV*128] (normed and gated, ready for ssm_out), and S [NT, HV, 128, 128] and hist
    [NT, K-1, CH] as they are after each token.
    """
    NT, P = proj.shape
    DK = DV = 128
    CH = 2 * HK * DK + HV * DV
    K = conv_w.shape[1]
    assert K == 4 and hist.shape == (K - 1, CH) and P == CH + HV * DV + 2 * HV
    ZO, BO = CH, CH + HV * DV
    src = f"""
    uint tid = thread_position_in_threadgroup.x;
    uint h = threadgroup_position_in_grid.y;
    uint sg = tid / 32, lane = tid % 32;
    uint kh = h % {HK};
    threadgroup float qs[{DK}], ks[{DK}], vs[{DV}], os[{DV}], red[16], gb[2];

    int ch = -1;
    if (tid < {DK}) ch = kh * {DK} + tid;
    else if (tid < {2 * DK}) ch = {HK * DK} + kh * {DK} + (tid - {DK});
    else if (tid < {2 * DK + DV}) ch = {2 * HK * DK} + h * {DV} + (tid - {2 * DK});
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (ch >= 0) {{
        w0 = hist[ch]; w1 = hist[{CH} + ch]; w2 = hist[{2 * CH} + ch];
        float4 cw = ld4(conv_w + ch * 4);
        c0 = cw.x; c1 = cw.y; c2 = cw.z; c3 = cw.w;
    }}
    float4 s[4];
    for (uint m = 0; m < 4; ++m) s[m] = ld4(S + ((h * {DV} + sg * 4 + m) * {DK} + lane * 4));

    for (uint tt = 0; tt < NT; ++tt) {{
        const device float* p = proj + tt * {P};
        float xc = 0.0f;
        if (ch >= 0) {{
            float cur = p[ch];
            float y = c0 * w0 + c1 * w1 + c2 * w2 + c3 * cur;
            w0 = w1; w1 = w2; w2 = cur;
            xc = y / (1.0f + metal::exp(-y));
        }}
        float sq = simd_sum(tid < {2 * DK} ? xc * xc : 0.0f);
        if (lane == 0 && sg < 8) red[sg] = sq;
        if (tid == 1023) {{
            float beta = sigm(p[{BO} + h]);
            float a = p[{BO + HV} + h] + dt[h];
            float sp = metal::max(a, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(a)));
            gb[0] = metal::exp(sp * A[h]);
            gb[1] = beta;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < {DK}) qs[tid] = xc * metal::rsqrt(red[0] + red[1] + red[2] + red[3] + {EPS});
        else if (tid < {2 * DK}) ks[tid - {DK}] = xc * metal::rsqrt(red[4] + red[5] + red[6] + red[7] + {EPS});
        else if (tid < {2 * DK + DV}) vs[tid - {2 * DK}] = xc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gv = gb[0], b = gb[1];
        float4 k4 = float4(ks[lane * 4], ks[lane * 4 + 1], ks[lane * 4 + 2], ks[lane * 4 + 3]);
        float4 q4 = float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
        for (uint m = 0; m < 4; ++m) {{
            float4 sv = s[m] * gv;
            float kv = simd_sum(dot(sv, k4));
            float delta = (vs[sg * 4 + m] - kv) * b;
            sv += k4 * delta;
            float o = simd_sum(dot(sv, q4));
            s[m] = sv;
            if (lane == 0) os[sg * 4 + m] = o * metal::rsqrt(float({DK}));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = tid < {DV} ? os[tid] : 0.0f;
        float sq2 = simd_sum(ov * ov);
        if (lane == 0 && sg < 4) red[8 + sg] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < {DV}) {{
            float f = metal::rsqrt((red[8] + red[9] + red[10] + red[11]) / {DV}.0f + {EPS});
            out[tt * {HV * DV} + h * {DV} + tid] = ov * f * nw[tid] * sigm(p[{ZO} + h * {DV} + tid]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // the state and conv history after this token (a pass checking drafts keeps the last accepted one)
        device float* so = S_out + tt * {HV * DV * DK};
        for (uint m = 0; m < 4; ++m) *(device float4*)(so + ((h * {DV} + sg * 4 + m) * {DK} + lane * 4)) = s[m];
        if (ch >= 0 && (tid >= {2 * DK} || h < {HK})) {{
            device float* ho = hist_out + tt * {3 * CH};
            ho[ch] = w0; ho[{CH} + ch] = w1; ho[{2 * CH} + ch] = w2;
        }}
    }}
"""
    k = _kernel(("gdn", NT, HK, HV), ["proj", "hist", "conv_w", "dt", "A", "nw", "S"], ["out", "S_out", "hist_out"], src.replace("NT", str(NT)))
    return tuple(k(inputs=[proj, hist, conv_w, dt, A, norm, S], grid=(1024, HV, 1), threadgroup=(1024, 1, 1),
                   output_shapes=[(NT, HV * DV), (NT, *S.shape), (NT, *hist.shape)], output_dtypes=[_F32, _F32, _F32]))


# --------------------------------------------------------------------------- MoE


def route(logits: mx.array, k: int) -> tuple[mx.array, mx.array, mx.array]:
    """logits [NT, E + 1] (the router's E, then the shared expert's gate) -> ids [NT, k] uint32,
    weights [NT, k] (softmax, top k, renormalised), shared gate [NT] (its sigmoid)."""
    NT, E1 = logits.shape
    E = E1 - 1
    assert E == 256
    src = f"""
    uint e = thread_position_in_threadgroup.x;
    uint tok = threadgroup_position_in_grid.y;
    uint sg = e / 32, lane = e % 32;
    threadgroup float ps[{E}], lgs[{E}], red[8], tot[2];
    float lg = logits[tok * {E1} + e];
    lgs[e] = lg;
    float m = simd_max(lg);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {{ float mm = red[0]; for (uint i = 1; i < 8; ++i) mm = metal::max(mm, red[i]); tot[0] = mm; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p = metal::exp(lg - tot[0]);
    float sm = simd_sum(p);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {{ float a = 0.0f; for (uint i = 0; i < 8; ++i) a += red[i]; tot[1] = a; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p = p / tot[1];
    ps[e] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0;
    for (uint j = 0; j < {E}; ++j) {{
        float pj = ps[j];
        bool better = (pj > p) || (pj == p && (p == 0.0f ? (lgs[j] > lg || (lgs[j] == lg && j < e)) : (j < e)));
        rank += better ? 1u : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rank < {k}) {{ ps[rank] = p; ids[tok * {k} + rank] = e; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < {k}) {{
        float a = 0.0f;
        for (uint i = 0; i < {k}; ++i) a += ps[i];
        wts[tok * {k} + e] = ps[e] / a;
    }}
    if (e == 0) shg[tok] = sigm(logits[tok * {E1} + {E}]);
"""
    kern = _kernel(("route", E, k), ["logits"], ["ids", "wts", "shg"], src)
    return tuple(kern(inputs=[logits], grid=(E, NT, 1), threadgroup=(E, 1, 1), output_shapes=[(NT, k), (NT, k), (NT,)],
                      output_dtypes=[mx.uint32, _F32, _F32]))


def experts_gate_up(x: mx.array, ids: mx.array, gate: Q8M, up: Q8M, sh_gate: BF, sh_up: BF) -> mx.array:
    """h [NT, k + 1, F] = silu(gate_e @ x) * (up_e @ x) for each picked expert e, then the shared expert."""
    NT, D = x.shape
    kk = ids.shape[1]
    E, F, _ = gate.shape
    S = kk + 1
    assert D % 512 == 0 and sh_gate.kind == sh_up.kind
    if sh_gate.kind == "bf16":
        shared = f"""        const device ushort* gw = (const device ushort*)sg_w + i * {D};
        const device ushort* uw = (const device ushort*)su_w + i * {D};
        for (uint c = t * 4; c < {D}; c += 128) {{
            float4 xv = ld4(xk + c);
            g += dot(bf4(*(const device uint2*)(gw + c)), xv);
            u += dot(bf4(*(const device uint2*)(uw + c)), xv);
        }}"""
        sh_names, sh_arrays = ["sg_w", "su_w"], [sh_gate.w, sh_up.w]
    else:
        shared = f"""        const device uint* gw = sg_w + i * {D // 4};
        const device uint* uw = su_w + i * {D // 4};
        const device half* gs = sg_s + i * {D // 32};
        const device half* us = su_s + i * {D // 32};
        for (uint c = t * 16; c < {D}; c += 512) {{
            float4 x0 = ld4(xk + c), x1 = ld4(xk + c + 4), x2 = ld4(xk + c + 8), x3 = ld4(xk + c + 12);
            uint4 q = *(const device uint4*)(gw + c / 4);
            g += float(gs[c / 32]) * (dot(u8f(q.x), x0) + dot(u8f(q.y), x1) + dot(u8f(q.z), x2) + dot(u8f(q.w), x3));
            q = *(const device uint4*)(uw + c / 4);
            u += float(us[c / 32]) * (dot(u8f(q.x), x0) + dot(u8f(q.y), x1) + dot(u8f(q.z), x2) + dot(u8f(q.w), x3));
        }}"""
        sh_names, sh_arrays = ["sg_w", "sg_s", "su_w", "su_s"], [sh_gate.w, sh_gate.scales, sh_up.w, sh_up.scales]
    src = f"""
    uint t = thread_position_in_grid.x;
    uint i = thread_position_in_grid.y;
    uint z = thread_position_in_grid.z;
    uint tok = z / {S}, slot = z % {S};
    const device float* xk = x + tok * {D};
    float g = 0.0f, u = 0.0f;
    if (slot < {kk}) {{
        uint row = ids[tok * {kk} + slot] * {F} + i;
        const device uint* gw = wg + row * {D // 4};
        const device uint* uw = wu + row * {D // 4};
        const device half* gs = wgs + row * {D // 32};
        const device half* us = wus + row * {D // 32};
        for (uint c = t * 16; c < {D}; c += 512) {{
            float4 x0 = ld4(xk + c), x1 = ld4(xk + c + 4), x2 = ld4(xk + c + 8), x3 = ld4(xk + c + 12);
            uint4 q = *(const device uint4*)(gw + c / 4);
            g += float(gs[c / 32]) * (dot(u8f(q.x), x0) + dot(u8f(q.y), x1) + dot(u8f(q.z), x2) + dot(u8f(q.w), x3));
            q = *(const device uint4*)(uw + c / 4);
            u += float(us[c / 32]) * (dot(u8f(q.x), x0) + dot(u8f(q.y), x1) + dot(u8f(q.z), x2) + dot(u8f(q.w), x3));
        }}
    }} else {{
{shared}
    }}
    g = simd_sum(g);
    u = simd_sum(u);
    if (t == 0) h[z * {F} + i] = g / (1.0f + metal::exp(-g)) * u;
"""
    k = _kernel(("gateup", D, kk, F, sh_gate.kind), ["x", "ids", "wg", "wgs", "wu", "wus"] + sh_names, ["h"], src)
    return k(inputs=[x, ids, gate.w, gate.scales, up.w, up.scales] + sh_arrays, grid=(32, F, NT * S), threadgroup=(32, 2, 1),
             output_shapes=[(NT, S, F)], output_dtypes=[_F32])[0]


def experts_down_combine(h: mx.array, ids: mx.array, wts: mx.array, shg: mx.array, down: Q8M, sh_down: BF,
                         R: mx.array, lo: mx.array, rank: int) -> mx.array:
    """R + 2 sigmoid(inject) * (sum_e w_e down_e @ h_e + shg * sh_down @ h_shared)."""
    NT, S, F = h.shape
    kk = S - 1
    _, D, _ = down.shape
    HC = R.shape[1]
    ROWS = lo.shape[1]
    assert F == 512
    if sh_down.kind == "bf16":
        shared = f"""    const device ushort* sw = (const device ushort*)sd_w + d * {F} + t * 16;
    uint4 qa = *(const device uint4*)sw, qb = *(const device uint4*)(sw + 8);
    float sh = dot(bf4(qa.xy), ld4(hs)) + dot(bf4(qa.zw), ld4(hs + 4)) + dot(bf4(qb.xy), ld4(hs + 8)) + dot(bf4(qb.zw), ld4(hs + 12));"""
        sh_names, sh_arrays = ["sd_w"], [sh_down.w]
    else:
        shared = f"""    uint4 qs = *(const device uint4*)(sd_w + d * {F // 4} + t * 4);
    float sh = float(sd_s[d * {F // 32} + t / 2]) * (dot(u8f(qs.x), ld4(hs)) + dot(u8f(qs.y), ld4(hs + 4)) + dot(u8f(qs.z), ld4(hs + 8)) + dot(u8f(qs.w), ld4(hs + 12)));"""
        sh_names, sh_arrays = ["sd_w", "sd_s"], [sh_down.w, sh_down.scales]
    src = f"""
    uint t = thread_position_in_grid.x;
    uint d = thread_position_in_grid.y;
    uint k = thread_position_in_grid.z;
    float acc = 0.0f;
    for (uint slot = 0; slot < {kk}; ++slot) {{
        uint row = ids[k * {kk} + slot] * {D} + d;
        uint4 q = *(const device uint4*)(wd + row * {F // 4} + t * 4);
        const device float* hk = h + (k * {S} + slot) * {F} + t * 16;
        float part = dot(u8f(q.x), ld4(hk)) + dot(u8f(q.y), ld4(hk + 4)) + dot(u8f(q.z), ld4(hk + 8)) + dot(u8f(q.w), ld4(hk + 12));
        acc += wts[k * {kk} + slot] * float(wds[row * {F // 32} + t / 2]) * part;
    }}
    const device float* hs = h + (k * {S} + {kk}) * {F} + t * 16;
{shared}
    float y = simd_sum(acc) + shg[k] * simd_sum(sh);
    {_combine_epilogue(HC, D, ROWS, rank, "y")}
"""
    kern = _kernel(("down", NT, D, kk, F, HC, ROWS, sh_down.kind), ["h", "ids", "wts", "shg", "wd", "wds"] + sh_names + ["R", "lo"], ["Rn"], src)
    return kern(inputs=[h, ids, wts, shg, down.w, down.scales] + sh_arrays + [R, lo], grid=(32, D, NT), threadgroup=(32, 2, 1),
                output_shapes=[R.shape], output_dtypes=[_F32])[0]


ONCE_ROWS = range(3, 6)  # multi-lane gate_up_once (regresses at 6..8 due to ~88% unique experts across lanes)
ONCE_ROWS_SINGLE = range(3, 9)  # single-lane gate_up_once (3..8: consecutive drafts share ~30-45% experts, saves ~1.8-2.4 ms)
ONCE_DOWN_ROWS = range(3, 9)  # down_combine_once (3..8: L2 adjacency wins for both single- and multi-lane)


def experts_gate_up_once(x: mx.array, ids: mx.array, gate: Q8M, up: Q8M, sh_gate: BF, sh_up: BF) -> mx.array:
    """experts_gate_up, reading each picked expert's rows once for all the tokens that picked it.

    The threadgroup of a token's slot leads when no earlier token picked that expert; it then works the
    rows for every later token that did, and the others return at once. The shared expert is led by token 0.
    Each token's sums take the same steps in the same order as in experts_gate_up, so h is bit-identical.
    """
    NT, D = x.shape
    kk = ids.shape[1]
    E, F, _ = gate.shape
    S = kk + 1
    W = (NT * kk + 31) // 32
    assert D % 512 == 0 and sh_gate.kind == sh_up.kind and 32 % kk == 0
    if sh_gate.kind == "bf16":
        shared = f"""        const device ushort* gw = (const device ushort*)sg_w + i * {D};
        const device ushort* uw = (const device ushort*)su_w + i * {D};
        for (uint c = t * 4; c < {D}; c += 128) {{
            float4 gv = bf4(*(const device uint2*)(gw + c)), uv = bf4(*(const device uint2*)(uw + c));
            for (uint j = 0; j < NT; ++j) {{
                float4 xv = ld4(x + j * {D} + c);
                g[j] += dot(gv, xv);
                u[j] += dot(uv, xv);
            }}
        }}"""
        sh_names, sh_arrays = ["sg_w", "su_w"], [sh_gate.w, sh_up.w]
    else:
        shared = f"""        const device uint* gw = sg_w + i * {D // 4};
        const device uint* uw = su_w + i * {D // 4};
        const device half* gs = sg_s + i * {D // 32};
        const device half* us = su_s + i * {D // 32};
        for (uint c = t * 16; c < {D}; c += 512) {{
            uint4 qg = *(const device uint4*)(gw + c / 4), qu = *(const device uint4*)(uw + c / 4);
            float sg = float(gs[c / 32]), su = float(us[c / 32]);
            for (uint j = 0; j < NT; ++j) {{
                const device float* xk = x + j * {D};
                float4 x0 = ld4(xk + c), x1 = ld4(xk + c + 4), x2 = ld4(xk + c + 8), x3 = ld4(xk + c + 12);
                g[j] += sg * (dot(u8f(qg.x), x0) + dot(u8f(qg.y), x1) + dot(u8f(qg.z), x2) + dot(u8f(qg.w), x3));
                u[j] += su * (dot(u8f(qu.x), x0) + dot(u8f(qu.y), x1) + dot(u8f(qu.z), x2) + dot(u8f(qu.w), x3));
            }}
        }}"""
        sh_names, sh_arrays = ["sg_w", "sg_s", "su_w", "su_s"], [sh_gate.w, sh_gate.scales, sh_up.w, sh_up.scales]
    src = f"""
    uint t = thread_position_in_grid.x;
    uint i = thread_position_in_grid.y;
    uint z = thread_position_in_grid.z;
    uint tok = z / {S}, slot = z % {S};
    int at[NT];  // the slot of this expert in token j's picks, -1 if j did not pick it
    float g[NT], u[NT];
    for (uint j = 0; j < NT; ++j) {{ at[j] = -1; g[j] = 0.0f; u[j] = 0.0f; }}
    if (slot < {kk}) {{
        uint e = ids[tok * {kk} + slot];
        uint hit[{W}];  // bit j * {kk} + s: token j picked e in slot s; one vote of the 32 lanes a word
        for (uint w = 0; w < {W}; ++w) {{
            uint m = w * 32 + t;
            hit[w] = (uint)(uint64_t)simd_ballot(m < NT * {kk} && ids[m] == e);
        }}
        uint before = tok * {kk};  // a hit in an earlier token: its threadgroup leads
        for (uint w = 0; w < {W} && w * 32 < before; ++w) {{
            uint n = before - w * 32;
            if (hit[w] & (n >= 32 ? 0xffffffffu : (1u << n) - 1u)) return;
        }}
        for (uint j = tok; j < NT; ++j) {{
            uint b = j * {kk};
            uint bits = (hit[b / 32] >> (b % 32)) & {(1 << kk) - 1}u;
            if (bits) at[j] = ctz(bits);
        }}
        uint row = e * {F} + i;
        const device uint* gw = wg + row * {D // 4};
        const device uint* uw = wu + row * {D // 4};
        const device half* gs = wgs + row * {D // 32};
        const device half* us = wus + row * {D // 32};
        for (uint c = t * 16; c < {D}; c += 512) {{
            uint4 qg = *(const device uint4*)(gw + c / 4), qu = *(const device uint4*)(uw + c / 4);
            float sg = float(gs[c / 32]), su = float(us[c / 32]);
            for (uint j = tok; j < NT; ++j) {{
                if (at[j] < 0) continue;
                const device float* xk = x + j * {D};
                float4 x0 = ld4(xk + c), x1 = ld4(xk + c + 4), x2 = ld4(xk + c + 8), x3 = ld4(xk + c + 12);
                g[j] += sg * (dot(u8f(qg.x), x0) + dot(u8f(qg.y), x1) + dot(u8f(qg.z), x2) + dot(u8f(qg.w), x3));
                u[j] += su * (dot(u8f(qu.x), x0) + dot(u8f(qu.y), x1) + dot(u8f(qu.z), x2) + dot(u8f(qu.w), x3));
            }}
        }}
    }} else {{
        if (tok != 0) return;
        for (uint j = 0; j < NT; ++j) at[j] = {kk};
{shared}
    }}
    for (uint j = tok; j < NT; ++j) {{
        if (at[j] < 0) continue;
        float gj = simd_sum(g[j]), uj = simd_sum(u[j]);
        if (t == 0) h[(j * {S} + at[j]) * {F} + i] = gj / (1.0f + metal::exp(-gj)) * uj;
    }}
"""
    k = _kernel(("gateup1", NT, D, kk, F, sh_gate.kind), ["x", "ids", "wg", "wgs", "wu", "wus"] + sh_names, ["h"], src.replace("NT", str(NT)))
    return k(inputs=[x, ids, gate.w, gate.scales, up.w, up.scales] + sh_arrays, grid=(32, F, NT * S), threadgroup=(32, 2, 1),
             output_shapes=[(NT, S, F)], output_dtypes=[_F32])[0]


def experts_down_combine_once(h: mx.array, ids: mx.array, wts: mx.array, shg: mx.array, down: Q8M, sh_down: BF,
                              R: mx.array, lo: mx.array, rank: int) -> mx.array:
    """experts_down_combine with the tokens of one output row side by side in the grid.

    The same sums in the same order (bit-identical); a row's weights for an expert two tokens share are
    then read back to back, from cache the second time.
    """
    NT, S, F = h.shape
    kk = S - 1
    _, D, _ = down.shape
    HC = R.shape[1]
    ROWS = lo.shape[1]
    assert F == 512
    if sh_down.kind == "bf16":
        shared = f"""    const device ushort* sw = (const device ushort*)sd_w + d * {F} + t * 16;
    uint4 qa = *(const device uint4*)sw, qb = *(const device uint4*)(sw + 8);
    float sh = dot(bf4(qa.xy), ld4(hs)) + dot(bf4(qa.zw), ld4(hs + 4)) + dot(bf4(qb.xy), ld4(hs + 8)) + dot(bf4(qb.zw), ld4(hs + 12));"""
        sh_names, sh_arrays = ["sd_w"], [sh_down.w]
    else:
        shared = f"""    uint4 qs = *(const device uint4*)(sd_w + d * {F // 4} + t * 4);
    float sh = float(sd_s[d * {F // 32} + t / 2]) * (dot(u8f(qs.x), ld4(hs)) + dot(u8f(qs.y), ld4(hs + 4)) + dot(u8f(qs.z), ld4(hs + 8)) + dot(u8f(qs.w), ld4(hs + 12)));"""
        sh_names, sh_arrays = ["sd_w", "sd_s"], [sh_down.w, sh_down.scales]
    src = f"""
    uint t = thread_position_in_grid.x;
    uint k = thread_position_in_grid.y % {NT};
    uint d = thread_position_in_grid.y / {NT};
    float acc = 0.0f;
    for (uint slot = 0; slot < {kk}; ++slot) {{
        uint row = ids[k * {kk} + slot] * {D} + d;
        uint4 q = *(const device uint4*)(wd + row * {F // 4} + t * 4);
        const device float* hk = h + (k * {S} + slot) * {F} + t * 16;
        float part = dot(u8f(q.x), ld4(hk)) + dot(u8f(q.y), ld4(hk + 4)) + dot(u8f(q.z), ld4(hk + 8)) + dot(u8f(q.w), ld4(hk + 12));
        acc += wts[k * {kk} + slot] * float(wds[row * {F // 32} + t / 2]) * part;
    }}
    const device float* hs = h + (k * {S} + {kk}) * {F} + t * 16;
{shared}
    float y = simd_sum(acc) + shg[k] * simd_sum(sh);
    {_combine_epilogue(HC, D, ROWS, rank, "y")}
"""
    kern = _kernel(("down1", NT, D, kk, F, HC, ROWS, sh_down.kind), ["h", "ids", "wts", "shg", "wd", "wds"] + sh_names + ["R", "lo"], ["Rn"], src)
    return kern(inputs=[h, ids, wts, shg, down.w, down.scales] + sh_arrays + [R, lo], grid=(32, D * NT, 1), threadgroup=(32, 2, 1),
                output_shapes=[R.shape], output_dtypes=[_F32])[0]


# --------------------------------------------------------------------------- sparse attention


def attn_prep(proj: mx.array, tail: mx.array, pos: mx.array, shift: mx.array, inv_freq: mx.array, qn: mx.array, kn: mx.array, iqn: mx.array, ikn: mx.array,
              H: int, HKV: int, DH: int, IH: int, ID: int, KPOOL: int, kv_dtype, rope_off: int = 0) -> tuple:
    """Norms, RoPE and the cache rows of NT new tokens at positions pos[0] + (0..NT-1).

    proj [NT, H*2*DH (q|gate per head) + 2*HKV*DH (k, v) + IH*ID (indexer q) + ID (indexer k)].
    tail [KPOOL - 1, ID] float32: the raw indexer keys of the pos[0] % KPOOL tokens already in the
    unfinished block before pos[0] (rows past pos[0] % KPOOL are unused).
    Returns q [NT, H, DH], kv [NT, 2, HKV, kv_width] (kv_dtype; int8 is the 8-bit form of `kv8`), iq [NT, IH, ID],
    pooled [NB, ID] (the pooled, normed, rotated key of each block from pos[0] // KPOOL on that the new tokens
    touch; a block counts only once complete), and tail_out [NT, KPOOL - 1, ID] float32 (the unfinished block's
    raw indexer keys as they stand after each token, so partial `accept(a)` keeps `tail_out[a - 1]`).
    pos counts cache rows; a token's rotation is by its row + rope_off - shift[0] (the MTP layer's row r holds
    position r + 1; shift [1] uint32 is what the images before took off the count, `Cache.shift`). A block's key is
    rotated to its first member's position, so every block the new tokens touch must start after the last image.
    """
    NT, P = proj.shape
    KO = H * 2 * DH
    VO = KO + HKV * DH
    IQO = VO + HKV * DH
    IKO = IQO + IH * ID
    assert P == IKO + ID and DH % 32 == 0 and ID % 32 == 0 and KPOOL >= 2 and tail.shape == (KPOOL - 1, ID)
    NB = (NT + KPOOL - 2) // KPOOL + 1
    NV = H + 2 * HKV + IH  # vectors per token
    MD = DH // 32
    MI = ID // 32
    half_r = inv_freq.shape[0]
    assert half_r == 32
    VS = kv_width(DH, kv_dtype)

    def store(part: int) -> str:  # v[m] (element lane + 32 * m of the vector) into the new rows
        at = f"((k * 2 + {part}) * {HKV} + g) * {VS}"
        if kv_dtype == mx.int8:
            return f"""device char* dst = (device char*)kv + {at};
            for (uint m = 0; m < {MD}; ++m) {{
                half hs = half(metal::min(simd_max(metal::abs(v[m])) / 127.0f, 65504.0f));
                float s = float(hs);
                float inv = s > 0.0f ? 1.0f / s : 0.0f;
                dst[lane + 32 * m] = char(metal::clamp(int(metal::rint(v[m] * inv)), -127, 127));
                if (lane == 0) *((device half*)(dst + {DH} + 2 * m)) = hs;
            }}"""
        if kv_dtype == mx.uint8:
            HD = DH // 2
            MS = 2 * MD
            return f"""device uchar* dst = (device uchar*)kv + {at};
            for (uint m = 0; m < {MD}; ++m) {{
                float lo = simd_min(v[m]);
                float hi = simd_max(v[m]);
                half hm = half(metal::clamp(lo, -65504.0f, 65504.0f));
                half hs = half(metal::min(metal::max(hi - lo, 0.0f) / 15.0f, 65504.0f));
                float mf = float(hm), sf = float(hs);
                float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
                uint q4 = uint(metal::clamp(int(metal::rint((v[m] - mf) * inv)), 0, 15));
                uint hi4 = simd_shuffle_down(q4, 16);
                if (lane < 16) dst[16 * m + lane] = uchar(q4 | (hi4 << 4));
                if (lane == 0) {{
                    *((device half*)(dst + {HD} + 2 * m)) = hs;
                    *((device half*)(dst + {HD + MS} + 2 * m)) = hm;
                }}
            }}"""
        return f"for (uint m = 0; m < {MD}; ++m) kv[{at} + lane + 32 * m] = v[m];"
    src = f"""
    uint lane = thread_position_in_grid.x;
    uint vi = thread_position_in_grid.y;
    uint k = thread_position_in_grid.z;
    uint p0 = pos[0];
    uint b0p = (p0 / {KPOOL}) * {KPOOL};
    // rope on elements lane (m = 0) and lane + 32 (m = 1) of the first 64 dims
    if (vi < {NV}) {{
        uint ptok = p0 + k + {rope_off} - shift[0];
        const device float* pk = proj + k * {P};
        float ang = float(ptok) * inv_freq[lane];
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        if (vi < {H} || vi >= {H + 2 * HKV}) {{
            // query vectors (attention or indexer): rms norm, rope
            bool idx = vi >= {H};
            uint n = idx ? {MI} : {MD};
            uint dim = idx ? {ID} : {DH};
            const device float* src = idx ? pk + {IQO} + (vi - {H + 2 * HKV}) * {ID} : pk + vi * {2 * DH};
            const device float* w = idx ? iqn : qn;
            float v[{max(MD, MI)}];
            float ss = 0.0f;
            for (uint m = 0; m < n; ++m) {{ v[m] = src[lane + 32 * m]; ss += v[m] * v[m]; }}
            float f = metal::rsqrt(simd_sum(ss) / float(dim) + {EPS});
            for (uint m = 0; m < n; ++m) v[m] = v[m] * f * w[lane + 32 * m];
            float a = v[0], b = v[1];
            v[0] = a * cs - b * sn; v[1] = b * cs + a * sn;
            device float* dst = idx ? iq + (k * {IH} + (vi - {H + 2 * HKV})) * {ID} : q + (k * {H} + vi) * {DH};
            for (uint m = 0; m < n; ++m) dst[lane + 32 * m] = v[m];
        }} else if (vi < {H + HKV}) {{
            uint g = vi - {H};
            float v[{MD}];
            float ss = 0.0f;
            for (uint m = 0; m < {MD}; ++m) {{ v[m] = pk[{KO} + g * {DH} + lane + 32 * m]; ss += v[m] * v[m]; }}
            float f = metal::rsqrt(simd_sum(ss) / {DH}.0f + {EPS});
            for (uint m = 0; m < {MD}; ++m) v[m] = v[m] * f * kn[lane + 32 * m];
            float a = v[0], b = v[1];
            v[0] = a * cs - b * sn; v[1] = b * cs + a * sn;
            {store(0)}
        }} else if (vi < {H + 2 * HKV}) {{
            uint g = vi - {H + HKV};
            float v[{MD}];
            for (uint m = 0; m < {MD}; ++m) v[m] = pk[{VO} + g * {DH} + lane + 32 * m];
            {store(1)}
        }}
    }} else if (vi < {NV + NB}) {{
        if (k == 0) {{
            // pooled key of block b
            uint b = p0 / {KPOOL} + (vi - {NV});
            float v[{MI}];
            for (uint m = 0; m < {MI}; ++m) v[m] = 0.0f;
            for (uint j = 0; j < {KPOOL}; ++j) {{
                uint pj = b * {KPOOL} + j;
                if (pj < p0 + {NT}) {{
                    if (pj < p0) {{
                        for (uint m = 0; m < {MI}; ++m) v[m] += tail[(pj - b0p) * {ID} + lane + 32 * m];
                    }} else {{
                        for (uint m = 0; m < {MI}; ++m) v[m] += proj[(pj - p0) * {P} + {IKO} + lane + 32 * m];
                    }}
                }}
            }}
            float ss = 0.0f;
            for (uint m = 0; m < {MI}; ++m) {{ v[m] = v[m] / {KPOOL}.0f; ss += v[m] * v[m]; }}
            float f = metal::rsqrt(simd_sum(ss) / {ID}.0f + {EPS});
            for (uint m = 0; m < {MI}; ++m) v[m] = v[m] * f * ikn[lane + 32 * m];
            float ang = float(b * {KPOOL} + {rope_off} - shift[0]) * inv_freq[lane];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            float a = v[0], c = v[1];
            v[0] = a * cs - c * sn; v[1] = c * cs + a * sn;
            for (uint m = 0; m < {MI}; ++m) pooled[(vi - {NV}) * {ID} + lane + 32 * m] = v[m];
        }}
    }} else {{
        // updated unfinished-block raw indexer keys after accepting k + 1 tokens
        uint p1 = p0 + k + 1;
        uint rem = p1 % {KPOOL};
        uint base = p1 - rem;
        for (uint j = 0; j < {KPOOL - 1}; ++j) {{
            uint dst = (k * {KPOOL - 1} + j) * {ID} + lane;
            if (j < rem) {{
                uint pj = base + j;
                if (pj < p0) {{
                    for (uint m = 0; m < {MI}; ++m) tail_out[dst + 32 * m] = tail[(pj - b0p) * {ID} + lane + 32 * m];
                }} else {{
                    for (uint m = 0; m < {MI}; ++m) tail_out[dst + 32 * m] = proj[(pj - p0) * {P} + {IKO} + lane + 32 * m];
                }}
            }} else {{
                for (uint m = 0; m < {MI}; ++m) tail_out[dst + 32 * m] = 0.0f;
            }}
        }}
    }}
"""
    kern = _kernel(("aprep", NT, H, HKV, DH, IH, ID, KPOOL, str(kv_dtype).split(".")[-1], rope_off),
                   ["proj", "tail", "pos", "shift", "inv_freq", "qn", "kn", "iqn", "ikn"], ["q", "kv", "iq", "pooled", "tail_out"], src)
    return tuple(kern(inputs=[proj, tail, pos, shift, inv_freq, qn, kn, iqn, ikn], grid=(32, NV + NB + 1, NT), threadgroup=(32, 1, 1),
                      output_shapes=[(NT, H, DH), (NT, 2, HKV, VS), (NT, IH, ID), (NB, ID), (NT, KPOOL - 1, ID)],
                      output_dtypes=[_F32, kv_dtype, _F32, _F32, _F32]))


ATTN_CHUNK = 64  # keys per threadgroup in the first attention pass


def attn(q: mx.array, kv: mx.array, pos: mx.array, proj: mx.array, sel: mx.array | None, H: int, HKV: int, DH: int, KPOOL: int,
         n_sel: int, pref_kv: mx.array | None = None, pref_n: mx.array | None = None) -> mx.array:
    """Attention of NT new tokens over the cache, times sigmoid(gate): o [NT, H*DH].

    kv [cap, 2, HKV, kv_width] holds every token so far including the new ones (floats, or the 8-bit form, read
    as it lies: codes times their block's scale). When `pref_kv` and `pref_n` are given, rows `< pref_n[0]` are
    read from `pref_kv` and rows `>= pref_n[0]` from `kv[row - pref_n[0]]`. Without sel, token at rank r
    attends to cache rows 0..r (at most n_sel*KPOOL + KPOOL - 1 of them). With sel [NT, n_sel] (block
    indices), it attends to those blocks that are complete by r, and to the (r + 1) % KPOOL tokens of
    its own unfinished block.
    """
    NT = q.shape[0]
    CHK = ATTN_CHUNK
    BPC = CHK // KPOOL
    NCH = (n_sel * KPOOL + CHK - 1) // CHK + 1
    G = H // HKV
    MD = DH // 32
    scale = DH**-0.5
    sparse = sel is not None
    two_seg = pref_kv is not None
    if two_seg:
        assert pref_n is not None and pref_kv.dtype == kv.dtype
    kv_t, kv_decl, kv_k, kv_v = _kv_rows(kv, HKV, DH, two_seg)
    pn_decl = "    uint pn = pref_n[0];\n" if two_seg else ""
    if sparse:
        keys = f"""
        uint r = p0 + k;
        uint nvis = (r + 1) / {KPOOL};
        // key j of this chunk: a row of the chunk's selected blocks, or (last chunk) of the token's
        // unfinished block: its (r + 1) % KPOOL tokens, none once r completes it (it is then a candidate)
        bool tail = c == {NCH - 1};
        uint tail0 = r + 1 - (r + 1) % {KPOOL};
        uint nkeys = tail ? (r + 1 - tail0) : {CHK};
"""
        rowof = f"""
            uint row;
            if (tail) row = tail0 + j;
            else {{
                uint b = sel[k * {n_sel} + c * {BPC} + j / {KPOOL}];
                if (b >= nvis) continue;
                row = b * {KPOOL} + j % {KPOOL};
            }}
"""
    else:
        keys = f"""
        uint r = p0 + k;
        uint first = c * {CHK};
        uint nkeys = (r + 1 > first) ? metal::min(uint({CHK}), r + 1 - first) : 0u;
"""
        rowof = "            uint row = first + j;\n"
    src = f"""
    uint lane = thread_index_in_simdgroup;
    uint hq = simdgroup_index_in_threadgroup;       // query head within the group
    uint c = threadgroup_position_in_grid.x;        // chunk
    uint g = threadgroup_position_in_grid.y;        // kv head
    uint k = threadgroup_position_in_grid.z;        // token
    uint head = g * {G} + hq;
    uint p0 = pos[0];
{pn_decl}{keys}
    float qv[{MD}], o[{MD}];
    for (uint m = 0; m < {MD}; ++m) {{ qv[m] = q[(k * {H} + head) * {DH} + lane + 32 * m] * {scale}; o[m] = 0.0f; }}
    float mx = -INFINITY, l = 0.0f;
    for (uint j = 0; j < nkeys; ++j) {{
{rowof}
        {kv_decl}
        float sc = 0.0f;
        for (uint m = 0; m < {MD}; ++m) sc += qv[m] * ({kv_k});
        sc = simd_sum(sc);
        float mn = metal::max(mx, sc);
        float corr = metal::exp(mx - mn), e = metal::exp(sc - mn);
        l = l * corr + e;
        for (uint m = 0; m < {MD}; ++m) o[m] = o[m] * corr + e * ({kv_v});
        mx = mn;
    }}
    uint pi = (k * {H} + head) * {NCH} + c;
    for (uint m = 0; m < {MD}; ++m) part[pi * {DH} + lane + 32 * m] = o[m];
    if (lane == 0) {{ ml[pi * 2] = mx; ml[pi * 2 + 1] = l; }}
"""
    names = ["q", "kv", "pos"] + (["sel"] if sparse else []) + (["pref_kv", "pref_n"] if two_seg else [])
    inputs = [q, kv, pos] + ([sel] if sparse else []) + ([pref_kv, pref_n] if two_seg else [])
    k1 = _kernel(("attn1", NT, H, HKV, DH, KPOOL, n_sel, sparse, kv_t, two_seg), names, ["part", "ml"], src)
    part, ml = k1(inputs=inputs, grid=(NCH * 32 * G, HKV, NT), threadgroup=(32 * G, 1, 1),
                  output_shapes=[(NT * H * NCH, DH), (NT * H * NCH, 2)], output_dtypes=[_F32, _F32])
    src2 = f"""
    uint lane = thread_position_in_grid.x;
    uint head = thread_position_in_grid.y;
    uint k = thread_position_in_grid.z;
    uint base = (k * {H} + head) * {NCH};
    float m = -INFINITY;
    for (uint c = 0; c < {NCH}; ++c) m = metal::max(m, ml[(base + c) * 2]);
    float o[{MD}];
    for (uint i = 0; i < {MD}; ++i) o[i] = 0.0f;
    float l = 0.0f;
    for (uint c = 0; c < {NCH}; ++c) {{
        float mc = ml[(base + c) * 2];
        if (mc == -INFINITY) continue;
        float w = metal::exp(mc - m);
        l += w * ml[(base + c) * 2 + 1];
        for (uint i = 0; i < {MD}; ++i) o[i] += w * part[(base + c) * {DH} + lane + 32 * i];
    }}
    const device float* gate = proj + k * {proj.shape[1]} + head * {2 * DH} + {DH};
    for (uint i = 0; i < {MD}; ++i) {{
        uint e = lane + 32 * i;
        out[(k * {H} + head) * {DH} + e] = o[i] / l * sigm(gate[e]);
    }}
"""
    k2 = _kernel(("attn2", NT, H, DH, NCH, proj.shape[1]), ["part", "ml", "proj"], ["out"], src2)
    return k2(inputs=[part, ml, proj], grid=(32, H, NT), threadgroup=(32, 1, 1), output_shapes=[(NT, H * DH)], output_dtypes=[_F32])[0]


def attn_many(q: mx.array, kv: mx.array, pos: mx.array, gate_src: mx.array, sel: mx.array | None, H: int, HKV: int, DH: int, KPOOL: int,
              n_sel: int, pref_kv: mx.array | None = None, pref_n: mx.array | None = None, fast: bool = False) -> mx.array:
    """`attn` for many tokens (a prompt chunk): one pass per (token, head), no partial results to merge.

    gate_src [NT, P]: the gate of head h at columns h*2*DH + DH .. (the q|gate projection, or `proj`).
    The selection, visibility, and optional two-segment prefix rules are `attn`'s.
    With `fast=True` (for `--fast-read` on non-f32 KV with G=8, DH=256), runs a 4-simdgroup `simdgroup_half8x8`
    tiled FlashAttention kernel (~14.5 KB SRAM, ~2.9x baseline, rel ~4e-4). Otherwise uses cooperative
    threadgroup-SRAM float32 tiling (~1.46x, bit-identical) when G >= 2 and SRAM <= 24 KB, else the baseline loop.
    """
    NT = q.shape[0]
    P = gate_src.shape[1]
    CHK = ATTN_CHUNK
    BPC = CHK // KPOOL
    NCH = (n_sel * KPOOL + CHK - 1) // CHK + 1
    G = H // HKV
    MD = DH // 32
    scale = DH**-0.5
    sparse = sel is not None
    two_seg = pref_kv is not None
    if two_seg:
        assert pref_n is not None and pref_kv.dtype == kv.dtype
    kv_t, kv_decl, kv_k, kv_v = _kv_rows(kv, HKV, DH, two_seg)
    pn_decl = "    uint pn = pref_n[0];\n" if two_seg else ""
    names = ["q", "kv", "pos", "gate_src"] + (["sel"] if sparse else []) + (["pref_kv", "pref_n"] if two_seg else [])
    inputs = [q, kv, pos, gate_src] + ([sel] if sparse else []) + ([pref_kv, pref_n] if two_seg else [])

    # Fast tier: 4-simdgroup simdgroup_half8x8 tiled FlashAttention (~14.5 KB SRAM, 2.89x faster)
    if fast and kv.dtype != mx.float32 and G == 8 and DH == 256:
        if sparse:
            setup = f"""
    uint nvis = (r + 1) / {KPOOL};
    uint tail0 = r + 1 - (r + 1) % {KPOOL};
    uint ntail = r + 1 - tail0;
    uint total = {n_sel * KPOOL} + ntail;
"""
            cand_row = f"""
        if (lane < 16u) {{
            uint idx = base + lane;
            if (idx < {n_sel * KPOOL}u) {{
                uint b = sel[k * {n_sel}u + idx / {KPOOL}u];
                if (b < nvis) {{ row_j = b * {KPOOL}u + (idx % {KPOOL}u); ok_j = true; }}
            }} else if (idx < total) {{
                row_j = tail0 + (idx - {n_sel * KPOOL}u);
                ok_j = true;
            }}
        }}"""
        else:
            setup = """
    uint total = r + 1;
"""
            cand_row = """
        if (lane < 16u) {
            uint idx = base + lane;
            if (idx < total) { row_j = idx; ok_j = true; }
        }"""
        src = f"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = sg * 32 + lane;
    uint g = threadgroup_position_in_grid.y;
    uint k = threadgroup_position_in_grid.z;
    uint r = pos[0] + k;
{pn_decl}{setup}
    threadgroup half sq[8][256];
    threadgroup half skv[16][256];
    threadgroup float stmp[4][8][8];
    threadgroup float sscores[8][16];
    threadgroup float sscores2[8][16];
    threadgroup half sp[8][16];
    threadgroup float sm_prev[8];
    threadgroup float sl_acc[8];
    threadgroup float scorr[8];

    for (uint i = tid; i < 8u * 256u; i += 128u) {{
        uint hq = i >> 8;
        uint d = i & 255u;
        float qval = q[(k * {H} + g * 8 + hq) * 256 + d] * {scale}f;
        sq[hq][d] = half(metal::clamp(qval, -65504.0f, 65504.0f));
    }}
    if (tid < 8u) {{ sm_prev[tid] = -INFINITY; sl_acc[tid] = 0.0f; }}

    uint my_hq = lane >> 2;
    uint my_c2 = (lane & 3u) << 1;
    float o[16];
    for (uint i = 0; i < 16u; ++i) o[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0; base < total; base += 16u) {{
        bool ok_j = false;
        uint row_j = 0u;
{cand_row}
        uint mask_valid = uint(uint64_t(simd_ballot(lane < 16u && ok_j)));
        if (mask_valid == 0u) continue;

        for (uint tr = 0; tr < 4u; ++tr) {{
            uint row_slot = sg * 4u + tr;
            uint row = simd_shuffle(row_j, row_slot);
            if (((mask_valid >> row_slot) & 1u) != 0u) {{
                {kv_decl}
                for (uint m = 0; m < 8u; ++m) {{
                    uint e = lane + 32u * m;
                    skv[row_slot][e] = half(metal::clamp({kv_k}, -65504.0f, 65504.0f));
                }}
            }} else {{
                for (uint m = 0; m < 8u; ++m) skv[row_slot][lane + 32u * m] = half(0.0h);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c0 = (sg & 1u) * 8u;
        uint d_start = (sg >> 1) * 128u;
        simdgroup_float8x8 s = simdgroup_float8x8(0.0f);
        for (uint d = d_start; d < d_start + 128u; d += 8u) {{
            simdgroup_half8x8 mq, mk;
            simdgroup_load(mq, &sq[0][d], 256);
            simdgroup_load(mk, &skv[c0][d], 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s, mq, mk, s);
        }}
        if (sg < 2u) simdgroup_store(s, &sscores[0][c0], 16);
        else simdgroup_store(s, &sscores2[0][c0], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel 4-SG online softmax (2 heads per SG) + V load into skv (disjoint SRAM!)
        for (uint hh = 0; hh < 2u; ++hh) {{
            uint hq = sg * 2u + hh;
            bool vld = (lane < 16u) && (((mask_valid >> lane) & 1u) != 0u);
            float val = vld ? (sscores[hq][lane] + sscores2[hq][lane]) : -INFINITY;
            float tile_max = simd_max(val);
            float m_old = sm_prev[hq];
            float m_new = metal::max(m_old, tile_max);
            float corr = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
            float p = vld ? metal::exp(val - m_new) : 0.0f;
            float p_sum = simd_sum(p);
            if (lane < 16u) sp[hq][lane] = half(p);
            if (lane == 0u) {{
                sm_prev[hq] = m_new;
                sl_acc[hq] = sl_acc[hq] * corr + p_sum;
                scorr[hq] = corr;
            }}
        }}
        for (uint tr = 0; tr < 4u; ++tr) {{
            uint row_slot = sg * 4u + tr;
            uint row = simd_shuffle(row_j, row_slot);
            if (((mask_valid >> row_slot) & 1u) != 0u) {{
                {kv_decl}
                for (uint m = 0; m < 8u; ++m) {{
                    uint e = lane + 32u * m;
                    skv[row_slot][e] = half(metal::clamp({kv_v}, -65504.0f, 65504.0f));
                }}
            }} else {{
                for (uint m = 0; m < 8u; ++m) skv[row_slot][lane + 32u * m] = half(0.0h);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float c = scorr[my_hq];
        simdgroup_half8x8 mp0, mp1;
        simdgroup_load(mp0, &sp[0][0], 16);
        simdgroup_load(mp1, &sp[0][8], 16);
        for (uint j = 0; j < 8u; ++j) {{
            uint d0 = sg * 64u + j * 8u;
            simdgroup_float8x8 pv = simdgroup_float8x8(0.0f);
            simdgroup_half8x8 mv0, mv1;
            simdgroup_load(mv0, &skv[0][d0], 256);
            simdgroup_load(mv1, &skv[8][d0], 256);
            simdgroup_multiply_accumulate(pv, mp0, mv0, pv);
            simdgroup_multiply_accumulate(pv, mp1, mv1, pv);
            simdgroup_store(pv, &stmp[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            o[2u * j]      = o[2u * j]      * c + stmp[sg][my_hq][my_c2];
            o[2u * j + 1u] = o[2u * j + 1u] * c + stmp[sg][my_hq][my_c2 + 1u];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    float l_val = sl_acc[my_hq];
    float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
    const device float* gate = gate_src + k * {P} + (g * 8 + my_hq) * {2 * DH} + {DH};
    for (uint j = 0; j < 8u; ++j) {{
        uint e0 = sg * 64u + j * 8u + my_c2;
        out[(k * {H} + g * 8 + my_hq) * 256 + e0]      = o[2u * j]      * inv_l * sigm(gate[e0]);
        out[(k * {H} + g * 8 + my_hq) * 256 + e0 + 1u] = o[2u * j + 1u] * inv_l * sigm(gate[e0 + 1u]);
    }}
"""
        kern = _kernel(("attnmany_sg", H, HKV, DH, KPOOL, n_sel, sparse, kv_t, P, two_seg), names, ["out"], src, header=_SG_HEADER)
        return kern(inputs=inputs, grid=(128, HKV, NT), threadgroup=(128, 1, 1), output_shapes=[(NT, H * DH)], output_dtypes=[_F32])[0]

    # Exact cooperative SRAM float32 tier: G simdgroups cooperatively load G K/V rows (1.46x, bit-identical)
    if G >= 2 and 2 * G * DH * 4 <= 24576:
        if sparse:
            setup = f"""
    uint nvis = (r + 1) / {KPOOL};
    uint tail0 = r + 1 - (r + 1) % {KPOOL};
    uint ntail = r + 1 - tail0;
    uint total = {n_sel * KPOOL} + ntail;
"""
            resolve_row = f"""
        if (idx < {n_sel * KPOOL}u) {{
            uint b = sel[k * {n_sel}u + idx / {KPOOL}u];
            if (b < nvis) {{ row = b * {KPOOL}u + (idx % {KPOOL}u); ok = true; }}
        }} else if (idx < total) {{
            row = tail0 + (idx - {n_sel * KPOOL}u);
            ok = true;
        }}"""
        else:
            setup = """
    uint total = r + 1;
"""
            resolve_row = """
        if (idx < total) { row = idx; ok = true; }"""
        src = f"""
    uint lane = thread_index_in_simdgroup;
    uint hq = simdgroup_index_in_threadgroup;
    uint g = threadgroup_position_in_grid.y;
    uint k = threadgroup_position_in_grid.z;
    uint head = g * {G} + hq;
    uint r = pos[0] + k;
{pn_decl}{setup}
    threadgroup float sk[{G}][{DH}];
    threadgroup float sv[{G}][{DH}];
    threadgroup uint svalid[{G}];

    float qv[{MD}], o[{MD}];
    for (uint m = 0; m < {MD}; ++m) {{ qv[m] = q[(k * {H} + head) * {DH} + lane + 32 * m] * {scale}; o[m] = 0.0f; }}
    float mx = -INFINITY, l = 0.0f;

    for (uint base = 0; base < total; base += {G}u) {{
        uint idx = base + hq;
        bool ok = false;
        uint row = 0u;
{resolve_row}
        if (lane == 0u) svalid[hq] = ok ? 1u : 0u;
        if (ok) {{
            {kv_decl}
            for (uint m = 0; m < {MD}; ++m) {{
                uint e = lane + 32u * m;
                sk[hq][e] = ({kv_k});
                sv[hq][e] = ({kv_v});
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < {G}u; ++t) {{
            if (!svalid[t]) continue;
            float sc = 0.0f;
            for (uint m = 0; m < {MD}; ++m) sc += qv[m] * sk[t][lane + 32u * m];
            sc = simd_sum(sc);
            float mn = metal::max(mx, sc);
            float corr = metal::exp(mx - mn), e = metal::exp(sc - mn);
            l = l * corr + e;
            for (uint m = 0; m < {MD}; ++m) o[m] = o[m] * corr + e * sv[t][lane + 32u * m];
            mx = mn;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    const device float* gate = gate_src + k * {P} + head * {2 * DH} + {DH};
    for (uint m = 0; m < {MD}; ++m) {{
        uint e = lane + 32 * m;
        out[(k * {H} + head) * {DH} + e] = o[m] / l * sigm(gate[e]);
    }}
"""
        kern = _kernel(("attnmany_coop", H, HKV, DH, KPOOL, n_sel, sparse, kv_t, P, two_seg), names, ["out"], src)
        return kern(inputs=inputs, grid=(32 * G, HKV, NT), threadgroup=(32 * G, 1, 1), output_shapes=[(NT, H * DH)], output_dtypes=[_F32])[0]

    # Generic fallback (G == 1 or SRAM > 24 KB)
    if sparse:
        setup = f"""
    uint nvis = (r + 1) / {KPOOL};
    uint tail0 = r + 1 - (r + 1) % {KPOOL};
"""
        loop = f"""
    for (uint c = 0; c < {NCH}; ++c) {{
        bool tail = c == {NCH - 1};
        uint nkeys = tail ? (r + 1 - tail0) : {CHK};
        for (uint j = 0; j < nkeys; ++j) {{
            uint row;
            if (tail) row = tail0 + j;
            else {{
                uint b = sel[k * {n_sel}u + c * {BPC}u + j / {KPOOL}u];
                if (b >= nvis) continue;
                row = b * {KPOOL} + j % {KPOOL};
            }}
            BODY
        }}
    }}
"""
    else:
        setup = ""
        loop = """
    for (uint row = 0; row <= r; ++row) {
        BODY
    }
"""
    body = f"""{kv_decl}
            float sc = 0.0f;
            for (uint m = 0; m < {MD}; ++m) sc += qv[m] * ({kv_k});
            sc = simd_sum(sc);
            float mn = metal::max(mx, sc);
            float corr = metal::exp(mx - mn), e = metal::exp(sc - mn);
            l = l * corr + e;
            for (uint m = 0; m < {MD}; ++m) o[m] = o[m] * corr + e * ({kv_v});
            mx = mn;"""
    src = f"""
    uint lane = thread_index_in_simdgroup;
    uint hq = simdgroup_index_in_threadgroup;
    uint g = threadgroup_position_in_grid.y;
    uint k = threadgroup_position_in_grid.z;
    uint head = g * {G} + hq;
    uint r = pos[0] + k;
{pn_decl}{setup}
    float qv[{MD}], o[{MD}];
    for (uint m = 0; m < {MD}; ++m) {{ qv[m] = q[(k * {H} + head) * {DH} + lane + 32 * m] * {scale}; o[m] = 0.0f; }}
    float mx = -INFINITY, l = 0.0f;
{loop.replace("BODY", body)}
    const device float* gate = gate_src + k * {P} + head * {2 * DH} + {DH};
    for (uint m = 0; m < {MD}; ++m) {{
        uint e = lane + 32 * m;
        out[(k * {H} + head) * {DH} + e] = o[m] / l * sigm(gate[e]);
    }}
"""
    kern = _kernel(("attnmany", H, HKV, DH, KPOOL, n_sel, sparse, kv_t, P, two_seg), names, ["out"], src)
    return kern(inputs=inputs, grid=(32 * G, HKV, NT), threadgroup=(32 * G, 1, 1), output_shapes=[(NT, H * DH)], output_dtypes=[_F32])[0]


ISCORE_REGS = 48  # floats of queries a lane keeps in registers (64 spill: 2-3x slower)


def index_scores(iq: mx.array, pooled: mx.array, pos: mx.array, KPOOL: int,
                 pref_pooled: mx.array | None = None, pref_n: mx.array | None = None) -> mx.array:
    """Indexer scores [NT, nb_cap]: sum over heads of relu(q_h . K_b) / sqrt(ID), -inf for blocks not yet visible.

    A SIMD group takes a block at a time and scores it for all NT rows, so the pooled keys (61 MB a layer at 400k)
    are read once, not once a row; the groups stride over the blocks, which lets a few rows' queries stay in
    registers. The capacity is read at run time (`pooled_shape`): a growing buffer needs no new kernel.
    When `pref_pooled` and `pref_n` are given, blocks `< pref_n[0] // KPOOL` are read from `pref_pooled` and
    subsequent blocks from `pooled[b - pref_nb]`."""
    NT, IH, ID = iq.shape
    two_seg = pref_pooled is not None
    if two_seg:
        assert pref_n is not None
    NBC = (pref_pooled.shape[0] + pooled.shape[0]) if two_seg else pooled.shape[0]
    MI = ID // 32
    regs = NT * IH * MI <= ISCORE_REGS
    if regs:
        qdecl = f"""float qv[{NT * IH * MI}];
    for (uint i = 0; i < {NT * IH}; ++i) for (uint m = 0; m < {MI}; ++m) qv[i * {MI} + m] = iq[i * {ID} + lane + 32 * m];"""
        qref = f"qv[(k * {IH} + h) * {MI} + m]"
    else:
        qdecl, qref = "", f"iq[(k * {IH} + h) * {ID} + lane + 32 * m]"
    if two_seg:
        hdr = f"""uint pref_nb = pref_n[0] / {KPOOL};
    uint nbc = pref_pooled_shape[0] + pooled_shape[0], p0 = pos[0];
    uint nany = metal::min((p0 + {NT}) / {KPOOL}, pref_nb + uint(pooled_shape[0]));  // blocks the last row sees"""
        load_kb = f"""const device float* psrc = (b < pref_nb) ? (pref_pooled + size_t(b) * {ID}) : (pooled + size_t(b - pref_nb) * {ID});
        for (uint m = 0; m < {MI}; ++m) kb[m] = psrc[lane + 32 * m];"""
    else:
        hdr = f"""uint nbc = pooled_shape[0], p0 = pos[0];
    uint nany = (p0 + {NT}) / {KPOOL};  // blocks the last row sees"""
        load_kb = f"for (uint m = 0; m < {MI}; ++m) kb[m] = pooled[size_t(b) * {ID} + lane + 32 * m];"
    src = f"""
    uint lane = thread_index_in_simdgroup;
    {hdr}
    {qdecl}
    for (uint b = thread_position_in_grid.y; b < nbc; b += threads_per_grid.y) {{
        if (b >= nany) {{ for (uint k = lane; k < {NT}; k += 32) out[k * nbc + b] = -INFINITY; continue; }}
        float kb[{MI}];
        {load_kb}
        for (uint k = 0; k < {NT}; ++k) {{
            if (b >= (p0 + k + 1) / {KPOOL}) {{ if (lane == 0) out[k * nbc + b] = -INFINITY; continue; }}
            float tot = 0.0f;
            for (uint h = 0; h < {IH}; ++h) {{
                float d = 0.0f;
                for (uint m = 0; m < {MI}; ++m) d += {qref} * kb[m];
                tot += metal::max(simd_sum(d), 0.0f);
            }}
            if (lane == 0) out[k * nbc + b] = tot / {math.sqrt(ID)}f;
        }}
    }}
"""
    names = ["iq", "pooled", "pos"] + (["pref_pooled", "pref_n"] if two_seg else [])
    inputs = [iq, pooled, pos] + ([pref_pooled, pref_n] if two_seg else [])
    kern = _kernel(("iscore", NT, IH, ID, KPOOL, two_seg), names, ["out"], src)
    ng = -(-min(NBC, max(2048, NBC // 8)) // 8) * 8  # ~8 blocks a group, enough groups for a short cache
    return kern(inputs=inputs, grid=(32, ng, 1), threadgroup=(32, 8, 1), output_shapes=[(NT, NBC)], output_dtypes=[_F32])[0]


def head_scores(d: mx.array, IH: int, div: float) -> mx.array:
    """Indexer scores of a prompt chunk from its dot products: d [NT * IH, nb] (token-major) -> [NT, nb], the sum
    over a token's heads of relu(d), over `div`. One pass over d (as MLX ops it is three, and takes twice the
    matmul that made d)."""
    NT, nb = d.shape[0] // IH, d.shape[1]
    src = f"""
    uint b = thread_position_in_grid.x, t = thread_position_in_grid.y;
    size_t nb = dims[0];
    if (b >= nb) return;
    size_t base = (size_t)t * {IH} * nb + b;
    float tot = 0.0f;
    for (uint h = 0; h < {IH}; ++h) tot += metal::max(d[base + h * nb], 0.0f);
    out[(size_t)t * nb + b] = tot / {div!r}f;
"""
    kern = _kernel(("headscores", IH, div), ["d", "dims"], ["out"], src)
    grid = ((nb + 255) // 256 * 256, NT, 1)
    return kern(inputs=[d, mx.array([nb], dtype=mx.uint32)], grid=grid, threadgroup=(256, 1, 1), output_shapes=[(NT, nb)], output_dtypes=[_F32])[0]


def _index_scores_nax(
    iq: mx.array,
    pooled: mx.array,
    nb: int,
    pos0: int,
    KPOOL: int,
    pref_pooled: mx.array | None,
    pb: int,
    two_seg: bool,
    fast: bool,
) -> mx.array:
    """Metal 4 MPP matmul2d (M5 NAX) fused indexer scoring: [T, IH, ID] x [nb, ID] -> [T, nb] float32.

    fast=True uses BM=64, BN=64, 8 simdgroups with a 16 KB threadgroup half K tile (zero pooled f16 copy,
    zero two-seg concat). fast=False uses BM=64, BN=64, 4 simdgroups directly on device float (0 B SRAM,
    IEEE f32 accuracy; requires pb % 64 == 0 when two_seg)."""
    T, IH, ID = iq.shape
    div = math.sqrt(ID)
    nsg = 8 if fast else 4
    nt = nsg * 32
    ty = "half" if fast else "float"
    if KPOOL > 0:
        causal_skip = f"""
    uint max_nvis = (pos0 + t_end) / {KPOOL}u;
    if (b0 >= max_nvis) {{
        uint nb_tile = metal::min(64u, nb - b0);
        for (uint i = tid; i < (t_end - t0) * nb_tile; i += {nt}u) {{
            uint r = i / nb_tile, c = i % nb_tile;
            out[(size_t)(t0 + r) * nb + (b0 + c)] = 0.0f;
        }}
        return;
    }}"""
        k_vis = "gb < nb && gb < max_nvis"
        full_cond = f"b0 + 64u <= nb && b0 + 64u <= ((pos0 + t0 + 1u) / {KPOOL}u) && t0 + 64u <= T"
        nvis_expr = f"(pos0 + gt + 1u) / {KPOOL}u"
    else:
        causal_skip = ""
        k_vis = "gb < nb"
        full_cond = "b0 + 64u <= nb && t0 + 64u <= T"
        nvis_expr = "nb"

    if fast:
        if two_seg:
            load_k = f"""
            float4 v = (gb < pb)
                ? ((const device float4*)pref_pooled)[(size_t)gb * {ID // 4}u + c4]
                : ((const device float4*)pooled)[(size_t)(gb - pb) * {ID // 4}u + c4];"""
        else:
            load_k = f"float4 v = ((const device float4*)pooled)[(size_t)gb * {ID // 4}u + c4];"
        k_setup = f"""
    threadgroup half sk[64 * {ID}];
    for (uint i = tid; i < 64u * {ID // 4}u; i += {nt}u) {{
        uint r = i / {ID // 4}u, c4 = i % {ID // 4}u;
        uint gb = b0 + r;
        threadgroup half4* dst = (threadgroup half4*)(&sk[r * {ID}u + c4 * 4u]);
        if ({k_vis}) {{
            {load_k}
            *dst = half4(metal::clamp(v, float4(-65504.0f), float4(65504.0f)));
        }} else {{
            *dst = half4(0.0h);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tK = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(sk, dextents<int, 2>({ID}, 64));"""
    else:
        if two_seg:
            k_setup = f"""
    device float* k_base = (b0 < pb) ? const_cast<device float*>(pref_pooled) : const_cast<device float*>(pooled);
    int k_rows = (b0 < pb) ? (int)pb : (int)(nb - pb);
    int k_off = (b0 < pb) ? (int)b0 : (int)(b0 - pb);
    auto tKfull = tensor<device float, dextents<int, 2>, tensor_inline>(k_base, dextents<int, 2>({ID}, k_rows));
    auto tK = tKfull.slice<dynamic_extent, dynamic_extent>(0, k_off);"""
        else:
            k_setup = f"""
    auto tKfull = tensor<device float, dextents<int, 2>, tensor_inline>(
        const_cast<device float*>(pooled), dextents<int, 2>({ID}, (int)nb));
    auto tK = tKfull.slice<dynamic_extent, dynamic_extent>(0, (int)b0);"""

    src = f"""
    uint T = dims[0], nb = dims[1], pos0 = dims[2], pb = dims[3];
    uint tx = threadgroup_position_in_grid.x, by = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint t0 = tx * 64u, b0 = by * 64u;
    uint t_end = metal::min(t0 + 64u, T);
    {causal_skip}
    {k_setup}

    constexpr auto desc = matmul2d_descriptor(64, 64, {ID}, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<{nsg}>> mm;
    device {ty}* iq_ptr = const_cast<device {ty}*>(iq_t);
    auto tQ0 = tensor<device {ty}, dextents<int, 2>, tensor_inline>(iq_ptr, dextents<int, 2>({ID}, (int)T));
    auto tot = mm.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
    auto c = mm.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < tot.get_capacity(); ++i) {{
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }}

    for (uint h = 0; h < {IH}u; ++h) {{
        auto tQh = tensor<device {ty}, dextents<int, 2>, tensor_inline>(
            iq_ptr + (size_t)h * T * {ID}u, dextents<int, 2>({ID}, (int)T));
        auto sQ = tQh.slice<dynamic_extent, dynamic_extent>(0, (int)t0);
        mm.run(sQ, tK, c);
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < c.get_capacity(); ++i) {{
            if (c.is_valid_element(i)) tot[i] += metal::max(c[i], 0.0f);
        }}
    }}

    if ({full_cond}) {{
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < tot.get_capacity(); ++i) {{
            if (tot.is_valid_element(i)) tot[i] /= {div!r}f;
        }}
        auto tOut = tensor<device float, dextents<int, 2>, tensor_inline>(out, dextents<int, 2>((int)nb, (int)T));
        auto sOut = tOut.slice<64, 64>((int)b0, (int)t0);
        tot.store(sOut);
    }} else {{
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < tot.get_capacity(); ++i) {{
            if (tot.is_valid_element(i)) {{
                auto idx = tot.get_multidimensional_index(i);
                uint gb = b0 + (uint)idx[0];
                uint gt = t0 + (uint)idx[1];
                if (gt < T && gb < nb) {{
                    uint nvis = {nvis_expr};
                    out[(size_t)gt * nb + gb] = (gb < nvis) ? (tot[i] / {div!r}f) : 0.0f;
                }}
            }}
        }}
    }}
"""
    iq_t = (mx.clip(iq, -65504.0, 65504.0).astype(mx.float16) if fast else iq).transpose(1, 0, 2)
    names = ["iq_t", "pooled", "dims"] + (["pref_pooled"] if two_seg else [])
    dims = mx.array([T, nb, pos0, pb], dtype=mx.uint32)
    inputs = [iq_t, pooled, dims] + ([pref_pooled] if two_seg else [])
    kern = _kernel(("iscore_nax", IH, ID, KPOOL, two_seg, fast), names, ["out"], src, header=_NAX_HEADER)
    grid = (((T + 63) // 64) * nt, (nb + 63) // 64, 1)
    return kern(inputs=inputs, grid=grid, threadgroup=(nt, 1, 1), output_shapes=[(T, nb)], output_dtypes=[_F32])[0]


def index_scores_many(
    iq: mx.array,
    pooled: mx.array,
    nb: int,
    pos0: int = 0,
    KPOOL: int = 0,
    pref_pooled: mx.array | None = None,
    pb: int = 0,
    fast: bool = False,
) -> mx.array:
    """Fused multi-token indexer scores: iq [T, IH, ID], pooled [cap, ID] -> [T, nb] float32.

    Computes sum_h max(dot(iq[t, h], K[b]), 0) / sqrt(ID) directly in tiled matrix registers without
    materializing the [T * IH, nb] dot-product intermediate or concatenating two-segment prefix/suffix pooled keys.
    When KPOOL > 0, blocks with b >= (pos0 + t + 1) // KPOOL are skipped/zeroed.
    Uses Metal 4 MPP matmul2d (NAX) on M5+ GPUs when buffer sizes exceed Metal's 4 KB inline constant limit,
    and falls back to tiled simdgroup_matrix on M1-M4 or tiny inputs."""
    T, IH, ID = iq.shape
    if T == 0 or nb == 0:
        return mx.zeros((T, nb), dtype=_F32)
    two_seg = False
    if pref_pooled is not None:
        if pb <= 0:
            pref_pooled, pb = None, 0
        elif pb >= nb:
            pooled, pref_pooled, pb = pref_pooled, None, 0
        else:
            two_seg = True
    div = math.sqrt(ID)
    # Metal 4 MPP NAX fast path (M5+): requires float32 inputs >4 KB (device buffers) and (for f32 two-seg) 64-block aligned pb.
    nax_q_bytes = T * IH * ID * (2 if fast else 4)
    nax_ok = (
        _has_nax()
        and iq.dtype == _F32
        and pooled.dtype == _F32
        and (not two_seg or pref_pooled.dtype == _F32)
        and ID > 0
        and ID % 32 == 0
        and nax_q_bytes > 4096
        and pooled.nbytes > 4096
        and (not two_seg or (pref_pooled.nbytes > 4096 and (fast or pb % 64 == 0)))
        and (not fast or 64 * ID * 2 <= 28672)
    )
    if nax_ok:
        try:
            return _index_scores_nax(iq, pooled, nb, pos0, KPOOL, pref_pooled, pb, two_seg, fast)
        except RuntimeError:
            global _NAX_OK
            _NAX_OK = False
    elem_b = 2 if fast else 4
    sk_stride = ID + (8 if fast else 4)
    sq_stride = 32 + (8 if fast else 4)
    sram_bytes = (32 * sk_stride + 64 * sq_stride) * elem_b + 4 * 8 * 8 * 4
    if ID > 0 and ID % 32 == 0 and sram_bytes <= 28672:
        t_ty = "half" if fast else "float"
        sg_t = "simdgroup_half8x8" if fast else "simdgroup_float8x8"
        zero = "half(0.0h)" if fast else "0.0f"
        def _store4(dst: str) -> str:
            if fast:
                return (
                    f"{dst}[c4 * 4u + 0u] = half(metal::clamp(v.x, -65504.0f, 65504.0f)); "
                    f"{dst}[c4 * 4u + 1u] = half(metal::clamp(v.y, -65504.0f, 65504.0f)); "
                    f"{dst}[c4 * 4u + 2u] = half(metal::clamp(v.z, -65504.0f, 65504.0f)); "
                    f"{dst}[c4 * 4u + 3u] = half(metal::clamp(v.w, -65504.0f, 65504.0f));"
                )
            return (
                f"{dst}[c4 * 4u + 0u] = v.x; {dst}[c4 * 4u + 1u] = v.y; "
                f"{dst}[c4 * 4u + 2u] = v.z; {dst}[c4 * 4u + 3u] = v.w;"
            )
        if two_seg:
            load_k_vec = f"""
                float4 v;
                if (gb < pb) {{
                    size_t kb = (size_t)gb * {ID}u + c4 * 4u;
                    v = float4(pref_pooled[kb], pref_pooled[kb + 1u], pref_pooled[kb + 2u], pref_pooled[kb + 3u]);
                }} else {{
                    size_t kb = (size_t)(gb - pb) * {ID}u + c4 * 4u;
                    v = float4(pooled[kb], pooled[kb + 1u], pooled[kb + 2u], pooled[kb + 3u]);
                }}"""
        else:
            load_k_vec = f"""
                size_t kb = (size_t)gb * {ID}u + c4 * 4u;
                float4 v = float4(pooled[kb], pooled[kb + 1u], pooled[kb + 2u], pooled[kb + 3u]);"""
        if KPOOL > 0:
            causal_skip = f"""
    uint max_nvis = (pos0 + t_end) / {KPOOL}u;
    if (b0 >= max_nvis) {{
        uint nb_tile = metal::min(32u, nb - b0);
        for (uint r = sg; r < (t_end - t0); r += 4u) {{
            if (lane < nb_tile) out[(size_t)(t0 + r) * nb + (b0 + lane)] = 0.0f;
        }}
        return;
    }}"""
            k_cond = "gb < nb && gb < max_nvis"
            nvis_expr = f"(pos0 + gt + 1u) / {KPOOL}u"
        else:
            causal_skip = ""
            k_cond = "gb < nb"
            nvis_expr = "nb"
        src = f"""
    uint T = dims[0], nb = dims[1], pos0 = dims[2], pb = dims[3];
    uint tx = threadgroup_position_in_grid.x, by = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint t0 = tx * 64u, b0 = by * 32u;
    uint t_end = metal::min(t0 + 64u, T);
    {causal_skip}

    threadgroup {t_ty} sk[32][{sk_stride}];
    threadgroup {t_ty} sq[64][{sq_stride}];
    threadgroup float stmp[4][8][8];

    for (uint r = sg; r < 32u; r += 4u) {{
        uint gb = b0 + r;
        if ({k_cond}) {{
            for (uint c4 = lane; c4 < {ID // 4}u; c4 += 32u) {{
                {load_k_vec}
                {_store4("sk[r]")}
            }}
        }} else {{
            for (uint c4 = lane; c4 < {ID // 4}u; c4 += 32u) {{
                sk[r][c4 * 4u + 0u] = {zero}; sk[r][c4 * 4u + 1u] = {zero};
                sk[r][c4 * 4u + 2u] = {zero}; sk[r][c4 * 4u + 3u] = {zero};
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_r = (sg >> 1u) * 32u, sg_c = (sg & 1u) * 16u;
    uint my_r = lane >> 2u, my_c2 = (lane & 3u) << 1u;
    float tot[4][2][2];
    for (uint ri = 0; ri < 4u; ++ri)
        for (uint cj = 0; cj < 2u; ++cj) {{ tot[ri][cj][0] = 0.0f; tot[ri][cj][1] = 0.0f; }}

    for (uint h = 0; h < {IH}u; ++h) {{
        simdgroup_float8x8 acc[4][2];
        for (uint ri = 0; ri < 4u; ++ri)
            for (uint cj = 0; cj < 2u; ++cj) acc[ri][cj] = simdgroup_float8x8(0.0f);
        for (uint d0 = 0; d0 < {ID}u; d0 += 32u) {{
            for (uint i = tid; i < 512u; i += 128u) {{
                uint r = i >> 3u, c4 = i & 7u;
                uint gt = t0 + r;
                if (gt < T) {{
                    size_t qb = ((size_t)gt * {IH}u + h) * {ID}u + d0 + c4 * 4u;
                    float4 v = float4(iq[qb], iq[qb + 1u], iq[qb + 2u], iq[qb + 3u]);
                    {_store4("sq[r]")}
                }} else {{
                    sq[r][c4 * 4u + 0u] = {zero}; sq[r][c4 * 4u + 1u] = {zero};
                    sq[r][c4 * 4u + 2u] = {zero}; sq[r][c4 * 4u + 3u] = {zero};
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 32u; kk += 8u) {{
                {sg_t} mk0, mk1;
                simdgroup_load(mk0, &sk[sg_c][d0 + kk], {sk_stride}, ulong2(0, 0), true);
                simdgroup_load(mk1, &sk[sg_c + 8u][d0 + kk], {sk_stride}, ulong2(0, 0), true);
                for (uint ri = 0; ri < 4u; ++ri) {{
                    {sg_t} mq;
                    simdgroup_load(mq, &sq[sg_r + ri * 8u][kk], {sq_stride});
                    simdgroup_multiply_accumulate(acc[ri][0], mq, mk0, acc[ri][0]);
                    simdgroup_multiply_accumulate(acc[ri][1], mq, mk1, acc[ri][1]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        for (uint ri = 0; ri < 4u; ++ri) {{
            for (uint cj = 0; cj < 2u; ++cj) {{
                simdgroup_store(acc[ri][cj], &stmp[sg][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                tot[ri][cj][0] += metal::max(stmp[sg][my_r][my_c2], 0.0f);
                tot[ri][cj][1] += metal::max(stmp[sg][my_r][my_c2 + 1u], 0.0f);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}

    for (uint ri = 0; ri < 4u; ++ri) {{
        uint gt = t0 + sg_r + ri * 8u + my_r;
        if (gt >= T) continue;
        uint nvis = {nvis_expr};
        for (uint cj = 0; cj < 2u; ++cj) {{
            uint gb0 = b0 + sg_c + cj * 8u + my_c2;
            if (gb0 < nb) out[(size_t)gt * nb + gb0] = (gb0 < nvis) ? (tot[ri][cj][0] / {div!r}f) : 0.0f;
            if (gb0 + 1u < nb) out[(size_t)gt * nb + gb0 + 1u] = (gb0 + 1u < nvis) ? (tot[ri][cj][1] / {div!r}f) : 0.0f;
        }}
    }}
"""
        names = ["iq", "pooled", "dims"] + (["pref_pooled"] if two_seg else [])
        dims = mx.array([T, nb, pos0, pb], dtype=mx.uint32)
        inputs = [iq, pooled, dims] + ([pref_pooled] if two_seg else [])
        kern = _kernel(("iscore_many", IH, ID, KPOOL, two_seg, fast), names, ["out"], src, header=_SG_HEADER)
        grid = (((T + 63) // 64) * 128, (nb + 31) // 32, 1)
        return kern(inputs=inputs, grid=grid, threadgroup=(128, 1, 1), output_shapes=[(T, nb)], output_dtypes=[_F32])[0]

    # Generic fallback for arbitrary ID not supported by the tiled simdgroup kernel.
    keys = mx.concatenate([pref_pooled[:pb], pooled[: nb - pb]], axis=0) if two_seg else pooled[:nb]
    sc = head_scores(iq.reshape(-1, ID) @ keys.T, IH, div)
    if KPOOL > 0:
        nvis = (mx.arange(T, dtype=mx.uint32) + pos0 + 1) // KPOOL
        vis = mx.arange(nb, dtype=mx.uint32)[None, :] < nvis[:, None]
        sc = mx.where(vis, sc, mx.array(0.0, dtype=_F32))
    return sc


TOP_SAMPLE = 4096  # scores of a long row sampled for its bound


def top_blocks(sc: mx.array, pos0: int, KPOOL: int, n_sel: int) -> mx.array:
    """The n_sel best-scoring blocks each token can see, in ascending order: sc [NT, nb] float32 (>= 0), token i at
    row pos0 + i, which sees the blocks before (pos0 + i + 1) // KPOOL. -> [NT, n_sel] uint32.

    What `sort(argpartition(-sc)[:, :n_sel])` gives (with the blocks a token cannot see at -inf); MLX's
    argpartition sorts each whole row. Here a SIMD group per token finds its n_sel-th largest score by its float
    bits (three histograms: 12, 12 and 7 bits), then writes the blocks above it in order, each lane a contiguous
    part of the row. Equal scores at the cut go to the earlier blocks. A token that sees no more than n_sel blocks
    gets 0..n_sel-1 (the attention skips those it cannot see).

    Over whole rows that is four passes by 32 threads a token, too few for the GPU: 0.55 s of a 2,048-token
    chunk's ~2.1 s at 500k (its eleven layers). So for long rows (32 n_sel blocks and more) two kernels go before:
    a bound for each token from ~TOP_SAMPLE of its scores, evenly spaced (the value where the sample's count from
    the top reaches twice its share of n_sel), then one pass over all the scores, a thread per 32 blocks, that
    sets a bit for each block at or above its token's bound (~2 n_sel of a row). The histograms and the writing
    then read the marked blocks alone. Where a bound came out too high (fewer than n_sel blocks reach it) that row
    is done whole: the picks are the same either way."""
    NT, nb = sc.shape
    nw = (nb + 31) // 32
    step = nb // TOP_SAMPLE  # the bound's sample: every step-th score (run time, like nb: no kernel per length)
    dims = mx.array([pos0, nb, nw, step, -(-2 * n_sel // max(step, 1))], dtype=mx.uint32)
    head = f"""
    uint lane = thread_index_in_simdgroup;
    uint k = thread_position_in_grid.y;
    uint nb = dims[1];
    uint nvis = metal::min((dims[0] + k + 1) / {KPOOL}, nb);
    const device float* s = sc + (size_t)k * nb;
    threadgroup atomic_uint hist[4096];
    uint seg = (nvis + 31) / 32;
    uint b0 = metal::min(lane * seg, nvis), b1 = metal::min(b0 + seg, nvis);
"""
    value = "uint v = as_type<uint>(metal::max(s[b], 0.0f));"

    def level(over: str, end: str, shift: int, bits: int) -> str:
        nbin = 1 << bits
        per = nbin // 32
        return f"""
    for (uint j = lane; j < {nbin}; j += 32) atomic_store_explicit(&hist[j], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {over}
        if ((v >> {shift + bits}) == (thr >> {shift + bits}))
            atomic_fetch_add_explicit(&hist[(v >> {shift}) & {nbin - 1}], 1, memory_order_relaxed);
    {end}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {{  // lane l owns bins [(31 - l) * {per}, +{per}): the lanes before it own the bins above
        uint base = (31 - lane) * {per}, own = 0;
        for (uint j = 0; j < {per}; ++j) own += atomic_load_explicit(&hist[base + j], memory_order_relaxed);
        uint above = simd_prefix_exclusive_sum(own);
        uint bin = 0, gt = 0;
        if (above < need && need <= above + own) {{
            uint acc = above;
            for (int j = {per - 1}; j >= 0; --j) {{
                uint h = atomic_load_explicit(&hist[base + j], memory_order_relaxed);
                if (acc + h >= need) {{ bin = base + j; gt = acc; break; }}
                acc += h;
            }}
        }}
        thr |= simd_max(bin) << {shift};
        need -= simd_max(gt);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

    def pick(over: str, end: str) -> str:
        return f"""
    uint thr = 0, need = {n_sel};  // need: how many to take of those whose bits match thr's so far
{level(over, end, 19, 12)}{level(over, end, 7, 12)}{level(over, end, 0, 7)}
    uint ngt = 0, neq = 0;
    {over}
        ngt += v > thr; neq += v == thr;
    {end}
    uint eq_before = metal::min(simd_prefix_exclusive_sum(neq), need);
    uint at = simd_prefix_exclusive_sum(ngt) + eq_before;
    uint eq_left = need - eq_before;
    {over}
        if (v > thr) o[at++] = b;
        else if (v == thr && eq_left > 0) {{ o[at++] = b; --eq_left; }}
    {end}
"""

    few = f"""
    device uint* o = out + k * {n_sel};
    if (nvis <= {n_sel}) {{
        for (uint j = lane; j < {n_sel}; j += 32) o[j] = j;
        return;
    }}
"""
    whole = f"for (uint b = b0; b < b1; ++b) {{ {value}"
    if nb < 32 * n_sel:
        kern = _kernel(("topblocks", KPOOL, n_sel), ["sc", "dims"], ["out"], head + few + pick(whole, "}"))
        return kern(inputs=[sc, dims], grid=(32, NT, 1), threadgroup=(32, 1, 1), output_shapes=[(NT, n_sel)], output_dtypes=[mx.uint32])[0]

    # the bounds (0 for a row too short to sample: every block it sees is marked)
    src = f"""{head}
    if (nvis < {16 * n_sel}) {{ if (lane == 0) lo[k] = 0; return; }}
    uint thr = 0, need = dims[4], step = dims[3];
{level(f"for (uint b = b0; b < b1; b += step) {{ {value}", "}", 19, 12)}{level(f"for (uint b = b0; b < b1; b += step) {{ {value}", "}", 7, 12)}
    if (lane == 0) lo[k] = thr;
"""
    kern = _kernel(("topbound", KPOOL, n_sel), ["sc", "dims"], ["lo"], src)
    lo = kern(inputs=[sc, dims], grid=(32, NT, 1), threadgroup=(32, 1, 1), output_shapes=[(NT,)], output_dtypes=[mx.uint32])[0]

    # the marks
    src = f"""
    uint w = thread_position_in_grid.x, k = thread_position_in_grid.y;
    uint nb = dims[1], nw = dims[2];
    if (w >= nw) return;
    uint nvis = metal::min((dims[0] + k + 1) / {KPOOL}, nb);
    const device float* s = sc + (size_t)k * nb;
    uint bound = lo[k], m = 0;
    for (uint i = 0; i < 32; ++i) {{
        uint b = w * 32 + i;
        if (b >= nvis) break;
        {value}
        if (v >= bound) m |= 1u << i;
    }}
    marks[(size_t)k * nw + w] = m;
"""
    kern = _kernel(("topmarks", KPOOL), ["sc", "lo", "dims"], ["marks"], src)
    marks = kern(inputs=[sc, lo, dims], grid=((nw + 63) // 64 * 64, NT, 1), threadgroup=(64, 1, 1), output_shapes=[(NT, nw)], output_dtypes=[mx.uint32])[0]

    # the picks, from the marked blocks
    marked = f"for (uint w = w0; w < w1; ++w) {{ for (uint m = mk[w]; m != 0; m &= m - 1) {{ uint b = w * 32 + metal::ctz(m); {value}"
    src = f"""{head}{few}
    uint nw = dims[2];
    const device uint* mk = marks + (size_t)k * nw;
    uint wseg = (nw + 31) / 32;
    uint w0 = metal::min(lane * wseg, nw), w1 = metal::min(w0 + wseg, nw);
    uint n = 0;
    for (uint w = w0; w < w1; ++w) n += metal::popcount(mk[w]);
    if (simd_sum(n) >= {n_sel}) {{
{pick(marked, "} }")}
    }} else {{
{pick(whole, "}")}
    }}
"""
    kern = _kernel(("topmarked", KPOOL, n_sel), ["sc", "marks", "dims"], ["out"], src)
    return kern(inputs=[sc, marks, dims], grid=(32, NT, 1), threadgroup=(32, 1, 1), output_shapes=[(NT, n_sel)], output_dtypes=[mx.uint32])[0]


# --------------------------------------------------------------------------- the n-gram block


def ple_apply(R: mx.array, kv: mx.array, nk: mx.array, nq: mx.array, nc: mx.array, conv_w: mx.array, hist: mx.array,
              dil: int) -> tuple[mx.array, mx.array]:
    """The n-gram block after its two projections. R [NT, HC, D]; kv [NT, HC*D + D] (key | value);
    nk, nq, nc [HC*D] norm weights; conv_w [HC*D, K] float32; hist [(K-1)*dil, HC*D] oldest first.

    One threadgroup of D/2 threads per stream; each thread owns two channels. Returns the new R and the
    history [NT, (K-1)*dil, HC*D] as it is after each token.
    """
    NT, HC, D = R.shape
    K = conv_w.shape[1]
    HL = (K - 1) * dil
    C = HC * D
    TPG = D // 2
    NSG = TPG // 32
    assert hist.shape == (HL, C) and K == 4 and NSG <= 32
    src = f"""
    uint tid = thread_position_in_threadgroup.x;
    uint s = threadgroup_position_in_grid.y;
    uint sg = tid / 32, lane = tid % 32;
    threadgroup float red[3][32];
    float ring[2][{HL}];
    float4 cw[2];
    for (uint e = 0; e < 2; ++e) {{
        uint ch = s * {D} + tid + e * {TPG};
        for (uint i = 0; i < {HL}; ++i) ring[e][i] = hist[i * {C} + ch];
        cw[e] = ld4(conv_w + ch * 4);
    }}
    for (uint k = 0; k < NT; ++k) {{
        float key[2], rq[2], val[2];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint e = 0; e < 2; ++e) {{
            uint d = tid + e * {TPG};
            uint ch = s * {D} + d;
            key[e] = kv[k * {C + D} + ch];
            rq[e] = R[(k * {HC} + s) * {D} + d];
            val[e] = kv[k * {C + D} + {C} + d];
            a0 += key[e] * key[e];
            a1 += rq[e] * rq[e];
            a2 += key[e] * nk[ch] * rq[e] * nq[ch];
        }}
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
        if (lane == 0) {{ red[0][sg] = a0; red[1][sg] = a1; red[2][sg] = a2; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (uint i = 0; i < {NSG}; ++i) {{ t0 += red[0][i]; t1 += red[1][i]; t2 += red[2][i]; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = t2 * metal::rsqrt(t0 / {D}.0f + {EPS}) * metal::rsqrt(t1 / {D}.0f + {EPS}) / {math.sqrt(D)}f;
        float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        float gate = sigm(sgn * metal::sqrt(metal::max(metal::abs(sc), 1e-6f)));
        float gated[2];
        float b0 = 0.0f;
        for (uint e = 0; e < 2; ++e) {{ gated[e] = gate * val[e]; b0 += gated[e] * gated[e]; }}
        b0 = simd_sum(b0);
        if (lane == 0) red[0][sg] = b0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u0 = 0.0f;
        for (uint i = 0; i < {NSG}; ++i) u0 += red[0][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float f = metal::rsqrt(u0 / {D}.0f + {EPS});
        for (uint e = 0; e < 2; ++e) {{
            uint d = tid + e * {TPG};
            uint ch = s * {D} + d;
            float cn = gated[e] * f * nc[ch];
            float y = cw[e].x * ring[e][0] + cw[e].y * ring[e][{dil}] + cw[e].z * ring[e][{2 * dil}] + cw[e].w * cn;
            for (uint i = 0; i + 1 < {HL}; ++i) ring[e][i] = ring[e][i + 1];
            ring[e][{HL - 1}] = cn;
            uint o = (k * {HC} + s) * {D} + d;
            Rn[o] = rq[e] + gated[e] + y / (1.0f + metal::exp(-y));
            for (uint i = 0; i < {HL}; ++i) hist_out[(k * {HL} + i) * {C} + ch] = ring[e][i];
        }}
    }}
"""
    kern = _kernel(("ple", NT, HC, D, dil), ["R", "kv", "nk", "nq", "nc", "conv_w", "hist"], ["Rn", "hist_out"], src.replace("NT", str(NT)))
    return tuple(kern(inputs=[R, kv, nk, nq, nc, conv_w, hist], grid=(TPG, HC, 1), threadgroup=(TPG, 1, 1),
                      output_shapes=[R.shape, (NT, *hist.shape)], output_dtypes=[_F32, _F32]))


# --------------------------------------------------------------------------- MoE prefill fusion


def invert_perm(order: mx.array) -> mx.array:
    """Inverse of a 1-D permutation `order` [M] uint32: `inv[order[i]] = i` (replaces a second argsort)."""
    order = order.astype(mx.uint32)
    M = order.shape[0]
    dims = mx.array([M], dtype=mx.uint32)
    src = """
    uint i = thread_position_in_grid.x;
    if (i < dims[0]) inv[order[i]] = i;
"""
    kern = _kernel(("invert_perm",), ["order", "dims"], ["inv"], src)
    return kern(inputs=[order, dims], grid=((M + 255) // 256 * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(M,)], output_dtypes=[mx.uint32])[0]


def moe_gather_x(x: mx.array, order: mx.array, k: int) -> mx.array:
    """Vectorized gather `x[order // k][:, None, :]` into `[M, 1, D]` for expert-sorted gather_qmm."""
    T, D = x.shape
    M = order.shape[0]
    assert D % 4 == 0 and x.dtype in (mx.float16, _F32)
    tag, vec = ("f16", "half4") if x.dtype == mx.float16 else ("f32", "float4")
    dims = mx.array([M, D, k], dtype=mx.uint32)
    n4 = M * (D // 4)
    src = f"""
    uint tid = thread_position_in_grid.x;
    uint M = dims[0], D4 = dims[1] >> 2, k_top = dims[2];
    if (tid >= M * D4) return;
    uint row = tid / D4;
    uint c4 = tid % D4;
    uint tok = order[row] / k_top;
    ((device {vec}*)xe)[tid] = ((const device {vec}*)x)[(size_t)tok * D4 + c4];
"""
    kern = _kernel(("moe_gather_x", tag), ["x", "order", "dims"], ["xe"], src)
    return kern(inputs=[x, order.astype(mx.uint32), dims], grid=((n4 + 255) // 256 * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(M, 1, D)], output_dtypes=[x.dtype])[0]


def moe_unperm_out(y: mx.array, inv: mx.array, w: mx.array, sh: mx.array, sh_g: mx.array) -> mx.array:
    """Fused un-permute + weighted expert sum + gated shared expert:
    `sum_s y[inv[t*k+s]] * w[t, s] + sh[t] * sigmoid(sh_g[t])` -> `[T, D]` float32 without materializing `y[inv]`."""
    T, k = w.shape
    D = sh.shape[1]
    M = T * k
    assert D % 4 == 0 and y.dtype in (mx.float16, _F32) and sh.dtype in (mx.float16, _F32)
    yt, yv = ("f16", "half4") if y.dtype == mx.float16 else ("f32", "float4")
    st, sv = ("f16", "half4") if sh.dtype == mx.float16 else ("f32", "float4")
    dims = mx.array([T, D, k], dtype=mx.uint32)
    n4 = T * (D // 4)
    src = f"""
    #pragma clang fp contract(off)
    uint tid = thread_position_in_grid.x;
    uint T = dims[0], D4 = dims[1] >> 2, k_top = dims[2];
    if (tid >= T * D4) return;
    uint tok = tid / D4;
    uint c4 = tid % D4;
    uint base = tok * k_top;
    const device {yv}* y4 = (const device {yv}*)y;
    float4 acc = float4(y4[(size_t)inv[base] * D4 + c4]) * w[base];
    for (uint s = 1; s < k_top; ++s) {{
        uint row = inv[base + s];
        float4 prod = float4(y4[(size_t)row * D4 + c4]) * w[base + s];
        acc = acc + prod;
    }}
    float sg = sh_sig[tok];
    float4 sh_p = float4(((const device {sv}*)sh)[(size_t)tok * D4 + c4]) * sg;
    ((device float4*)out)[tid] = acc + sh_p;
"""
    kern = _kernel(("moe_unperm_out", yt, st), ["y", "inv", "w", "sh", "sh_sig", "dims"], ["out"], src)
    return kern(
        inputs=[y.reshape(M, D), inv.astype(mx.uint32), w.reshape(M).astype(_F32), sh, mx.sigmoid(sh_g.astype(_F32)), dims],
        grid=((n4 + 255) // 256 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, D)],
        output_dtypes=[_F32],
    )[0]
