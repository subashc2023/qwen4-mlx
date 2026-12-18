"""Metal kernels for Qwen4."""

from __future__ import annotations

import mlx.core as mx

from . import init_mlx

init_mlx()

# Gated delta rule, one (value column j, value head h) per simdgroup; lane l keeps S[4l:4l+4, j].
# The state is stored value-major, [HV, DV (j), DK (i)], so a column is contiguous.
# Per token: S *= exp(g); delta = (v - S^T k) * beta; S += k delta^T; out = S^T q / sqrt(Dk).
# Value head h reads key head h % HK (the GGUF layout tiles the key heads).
_GDN_SRC = """
    uint lane = thread_position_in_grid.x;
    uint j    = thread_position_in_grid.y;
    uint h    = thread_position_in_grid.z;
    uint kh   = h % HK;
    int  T    = n_tok[0];

    float s[4];
    for (int n = 0; n < 4; ++n) s[n] = state_in[(h*DV + j)*DK + lane*4 + n];

    for (int t = 0; t < T; ++t) {
        const float gv = metal::exp(g[t*HV + h]);
        const float b  = beta[t*HV + h];
        const device float * kp = k + (t*HK + kh)*DK + lane*4;
        const device float * qp = q + (t*HK + kh)*DK + lane*4;
        float kv = 0.0f;
        for (int n = 0; n < 4; ++n) { s[n] *= gv; kv += s[n]*kp[n]; }
        kv = simd_sum(kv);
        const float delta = (v[(t*HV + h)*DV + j] - kv) * b;
        float o = 0.0f;
        for (int n = 0; n < 4; ++n) { s[n] += kp[n]*delta; o += s[n]*qp[n]; }
        o = simd_sum(o);
        if (lane == 0) out[(t*HV + h)*DV + j] = o * metal::rsqrt(float(DK));
    }
    for (int n = 0; n < 4; ++n) state_out[(h*DV + j)*DK + lane*4 + n] = s[n];
"""

_gdn = mx.fast.metal_kernel(
    name="qwen4_gated_delta",
    input_names=["q", "k", "v", "g", "beta", "state_in", "n_tok"],
    output_names=["out", "state_out"],
    source=_GDN_SRC,
)


def gated_delta(q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array, state: mx.array) -> tuple[mx.array, mx.array]:
    """q, k [T, HK, 128] (l2-normed), v [T, HV, 128], g, beta [T, HV], state [HV, 128 (value), 128 (key)] float32.

    Returns out [T, HV, 128] and the new state.
    """
    T, HK, DK = q.shape
    HV, DV = v.shape[1], v.shape[2]
    assert DK == 128 and DV == 128
    out, st = _gdn(
        inputs=[q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), g.astype(mx.float32), beta.astype(mx.float32), state, mx.array([T], dtype=mx.int32)],
        template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
        grid=(32, DV, HV),
        threadgroup=(32, 4, 1),
        output_shapes=[(T, HV, DV), (HV, DV, DK)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return out, st


def gated_delta_ref(q, k, v, g, beta, state):
    """The same recurrence in plain MLX ops, one token at a time. For tests."""
    T, HK, _ = q.shape
    HV = v.shape[1]
    idx = mx.arange(HV) % HK
    S = state
    outs = []
    for t in range(T):
        kt, qt = k[t][idx], q[t][idx]  # [HV, 128]
        S = S * mx.exp(g[t])[:, None, None]
        kv = mx.einsum("hji,hi->hj", S, kt)
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + delta[:, :, None] * kt[:, None, :]
        outs.append(mx.einsum("hji,hi->hj", S, qt) * (q.shape[-1] ** -0.5))
    return mx.stack(outs), S
