"""The long-context indexer's block scores (`K.index_scores`, a SIMD group per block over every row since
2026-12-17) are bit for bit those of c9efdad's kernel (a SIMD group per block and row, below), and a growing
cache needs no new kernel. Random queries and pooled keys at the model's shapes; no model needed.

    python tests/qwen4_iscore_same.py
"""
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen4 import kernels_step as K  # noqa: E402

IH, ID, KP = 4, 128, 4  # the model's indexer heads, key length, block size


def index_scores_c9efdad(iq, pooled, pos):
    NT, NBC, MI = iq.shape[0], pooled.shape[0], ID // 32
    src = f"""
    uint lane = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    uint k = thread_position_in_grid.z;
    uint r = pos[0] + k;
    if (b >= (r + 1) / {KP}) {{ if (lane == 0) out[k * {NBC} + b] = -INFINITY; return; }}
    float kb[{MI}];
    for (uint m = 0; m < {MI}; ++m) kb[m] = pooled[b * {ID} + lane + 32 * m];
    float tot = 0.0f;
    for (uint h = 0; h < {IH}; ++h) {{
        float d = 0.0f;
        for (uint m = 0; m < {MI}; ++m) d += iq[(k * {IH} + h) * {ID} + lane + 32 * m] * kb[m];
        tot += metal::max(simd_sum(d), 0.0f);
    }}
    if (lane == 0) out[k * {NBC} + b] = tot / {math.sqrt(ID)}f;
"""
    kern = K._kernel(("iscore_c9efdad", NT, NBC), ["iq", "pooled", "pos"], ["out"], src)
    return kern(inputs=[iq, pooled, pos], grid=(32, NBC, NT), threadgroup=(32, 2, 1), output_shapes=[(NT, NBC)], output_dtypes=[mx.float32])[0]


def main():
    mx.random.seed(0)
    fails = n = 0
    # context, capacity in blocks: none visible, a few, odd sizes off the block size, the cache full, 400k
    for ctx, nbc in [(0, 7), (3, 7), (2051, 1281), (4093, 1281), (4099, 1281), (16383, 5120), (100_003, 30_001),
                     (200_000, 60_160), (400_002, 100_001), (400_000, 120_320)]:
        pooled = mx.random.normal((nbc, ID)) * 2
        pos = mx.array([ctx], dtype=mx.uint32)
        for NT in (1, 2, 3, 4, 5, 8, 13, 64):
            if ctx + NT > nbc * KP:
                continue
            iq = mx.random.normal((NT, IH, ID))
            if NT == 2:  # products of exactly 0: relu's edge
                iq = mx.where(mx.random.uniform(shape=iq.shape) < 0.5, 0.0, iq)
            got, ref = np.array(K.index_scores(iq, pooled, pos, KP)), np.array(index_scores_c9efdad(iq, pooled, pos))
            n += 1
            if not np.array_equal(got.view(np.uint32), ref.view(np.uint32)):
                fails += 1
                print(f"FAIL index_scores @{ctx} cap {nbc} NT={NT}: {int((got.view(np.uint32) != ref.view(np.uint32)).sum())} differ")
    # a growing cache: one kernel for every capacity
    before = len([k for k in K._KERNELS if k[0] == "iscore"])
    iq = mx.random.normal((2, IH, ID))
    for nbc in (30_208, 37_888, 47_360):
        mx.eval(K.index_scores(iq, mx.random.normal((nbc, ID)), mx.array([100_000], dtype=mx.uint32), KP))
    grew = len([k for k in K._KERNELS if k[0] == "iscore"]) - before
    if grew > 1:
        fails += 1
        print(f"FAIL index_scores made {grew} kernels for three capacities")
    print(f"{n} shapes bit for bit, kernels for three capacities: {grew}; {'FAILED ' + str(fails) if fails else 'all passed'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
