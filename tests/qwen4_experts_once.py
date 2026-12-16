"""The read-once expert kernels give the plain ones' bytes (qwen4/kernels_step.py); no model needed.

`experts_gate_up_once` reads an expert's rows once for every row of the pass that picked it, and
`experts_down_combine_once` orders its grid differently; each row's sums must take the same steps in the
same order, so h and the new residual must be bit-identical to `experts_gate_up` / `experts_down_combine`.
Checked on random weights at the model's shapes, 1 to 12 rows, with no experts shared, half shared, all
shared (in other slots) and shared as in real answers. The shared expert is checked as BF16 and as Q8_0.

    python tests/qwen4_experts_once.py
"""

import mlx.core as mx
import numpy as np

from qwen4 import kernels_step as K

E, F, D, KK, HC, ROWS, RANK = 256, 512, 2048, 8, 4, 24, 16
rng = np.random.default_rng(0)


def q8(*shape):
    w = mx.random.randint(0, 2**31, (*shape[:-1], shape[-1] // 4)).astype(mx.uint32)
    return K.Q8M(w, (mx.random.uniform(shape=(*shape[:-1], shape[-1] // 32)) * 0.01).astype(mx.float16))


def bf(*shape):
    return K.BF((mx.random.normal(shape) * 0.02).astype(mx.bfloat16).view(mx.uint16))


def picks(nt, share):
    ids = rng.choice(E, KK * nt, replace=False).reshape(nt, KK)
    for j in range(1, nt):
        if share == "all":
            ids[j] = rng.permutation(ids[0])
        elif share == "half":
            ids[j, : KK // 2] = rng.choice(ids[0], KK // 2, replace=False)
            ids[j] = rng.permutation(ids[j])
        elif share == "real":  # each pick one of the earlier rows' with chance 0.45: ~71% different at 3 rows
            pool, row = list(set(ids[:j].ravel())), []
            while len(row) < KK:
                e = int(rng.choice(pool)) if rng.random() < 0.45 else int(rng.integers(E))
                if e not in row:
                    row.append(e)
            ids[j] = row
    return mx.array(ids.astype(np.uint32))


def main():
    gate, up, down = q8(E, F, D), q8(E, F, D), q8(E, D, F)
    shared = {"bf16": (bf(F, D), bf(F, D), bf(D, F)), "q8": (q8(F, D), q8(F, D), q8(D, F))}
    fails = 0
    for kind, (sg, su, sd) in shared.items():
        for nt in (1, 2, 3, 4, 5, 8, 9, 12):
            for share in ("own", "half", "all", "real"):
                ids = picks(nt, share)
                x = mx.random.normal((nt, D))
                wts, shg = mx.random.uniform(shape=(nt, KK)), mx.random.uniform(shape=(nt,))
                R, lo = mx.random.normal((nt, HC, D)), mx.random.normal((nt, ROWS))
                h0 = K.experts_gate_up(x, ids, gate, up, sg, su)
                h1 = K.experts_gate_up_once(x, ids, gate, up, sg, su)
                r0 = K.experts_down_combine(h0, ids, wts, shg, down, sd, R, lo, RANK)
                r1 = K.experts_down_combine_once(h0, ids, wts, shg, down, sd, R, lo, RANK)
                ok = mx.array_equal(h0, h1).item() and mx.array_equal(r0, r1).item()
                if not ok:
                    fails += 1
                    print(f"  BAD shared {kind}, {nt} rows, {share}")
    print("all ok" if not fails else f"{fails} FAILED")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
