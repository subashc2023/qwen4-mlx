"""Latency of each decode-step kernel as the step sees it: a compiled chain in which every call waits for
the one before (`mx.depends`) and walks through the layers' own weights, so nothing stays in cache.

    python tests/qwen4_kernel_times.py <...-00001-of-00002.gguf> [--reps 3]

Prints microseconds per call, the bandwidth that implies, and the share of a step (calls per token x time).
"""

import argparse
import time

import mlx.core as mx

import qwen4.model as M
from qwen4 import kernels_step as K
from qwen4.step import Session, Stepper


def nbytes(*mats):
    return sum(a.nbytes for m in mats for a in (m.arrays() if hasattr(m, "arrays") else [m]))


def chain_time(calls, reps):
    """calls: list of functions dep -> output array; each gets the previous output as `dep`."""

    def run(x0):
        dep = x0
        for f in calls:
            dep = f(dep)
        return dep

    fn = mx.compile(run)
    x0 = mx.zeros((1,))
    mx.eval(fn(x0))
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn(x0))
        best = min(best, time.perf_counter() - t0)
    return best / len(calls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--nt", type=int, default=1)
    args = ap.parse_args()
    model = M.Qwen4.from_gguf(args.gguf)
    st = Stepper(model)
    c = model.cfg
    NT = args.nt
    sess = Session(st)
    sess.prefill([(i * 7919) % 150000 + 1000 for i in range(300)])
    sess.step([1000] * NT)
    state = sess._take()
    lin_state, att_state = state[1], state[2]

    def D(a, dep):
        return mx.depends(a, dep)

    y = mx.random.normal((NT, c.d))
    R = mx.random.normal((NT, c.hc, c.d))
    lin = [L for i, L in enumerate(st.sw.layers) if c.recurrent[i]]
    att = [L for i, L in enumerate(st.sw.layers) if not c.recurrent[i]]
    lo, fac = K.hc_pre(R, *st.sw.layers[0]["hc_attn"][:1], st.sw.layers[0]["hc_attn"][2])
    proj_l = K.matvec(lin[0]["proj"], y)
    proj_a = K.matvec(att[0]["proj"], y)
    o_l = mx.random.normal((NT, 4096))
    lg = K.matvec(st.sw.layers[0]["router"], y)
    eid, wts, shg = K.route(lg, 8)
    h = K.experts_gate_up(y, eid, st.sw.layers[0]["gate"], st.sw.layers[0]["up"], st.sw.layers[0]["sh_gate"], st.sw.layers[0]["sh_up"])
    pos = mx.array([300 + NT], dtype=mx.uint32)
    mx.eval(y, R, lo, fac, proj_l, proj_a, o_l, lg, eid, wts, shg, h)
    ebytes = 8 * 512 * 2048 * 34 // 32

    rows = []

    def add(name, per_token, calls, nb=None):
        t = chain_time(calls, args.reps)
        rows.append((name, per_token, t, nb))

    hcs = [L[f"hc_{p}"] for L in st.sw.layers for p in ("attn", "ffn")]
    add("hc_pre", 80, [lambda d, P=P: K.hc_pre(D(R, d), P[0], P[2])[0] for P in hcs], nbytes(hcs[0][2]))
    add("hc_post", 80, [lambda d, P=P: K.hc_post(D(R, d), P[1], fac, lo, P[3], c.hc_rank) for P in hcs], nbytes(hcs[0][3]))
    add("proj (linear layers)", 30, [lambda d, L=L: K.matvec(L["proj"], D(y, d)) for L in lin], nbytes(*lin[0]["proj"]))
    add("gdn", 30, [lambda d, L=L, s=s: K.gdn(D(proj_l, d), s[0], L["conv_w"], L["dt"], L["A"], L["ssm_norm"], s[1], c.lin_k_heads, c.lin_v_heads)[0]
                    for L, s in zip(lin, lin_state)], 2 * nbytes(lin_state[0][1]))
    add("out_combine (linear)", 30, [lambda d, L=L: K.out_combine(L["out"], D(o_l, d), R, lo, c.hc_rank) for L in lin], nbytes(lin[0]["out"]))
    add("proj (attention layers)", 10, [lambda d, L=L: K.matvec(L["proj"], D(y, d)) for L in att], nbytes(*att[0]["proj"]))
    add("out_combine (attention)", 10, [lambda d, L=L: K.out_combine(L["out"], D(o_l, d), R, lo, c.hc_rank) for L in att], nbytes(att[0]["out"]))

    def attn_layer(d, L, s):
        kv, kidx, pooled = s
        proj = D(proj_a, d)
        kidx = mx.slice_update(kidx, proj[:, st.iko:], pos, axes=(0,))
        q, kvn, iq, pn = K.attn_prep(proj, kidx, pos, mx.array([0], dtype=mx.uint32), st.inv_freq, *L["norms"], c.n_head, c.n_kv_head, c.head_dim, c.idx_heads, c.idx_dim, c.kpool, st.kv_dtype)
        kv = mx.slice_update(kv, kvn, pos, axes=(0,))
        pooled = mx.slice_update(pooled, pn, pos // c.kpool, axes=(0,))
        return K.attn(q, kv, pos, proj, None, c.n_head, c.n_kv_head, c.head_dim, c.kpool, st.n_sel) + 0 * pooled[0, 0]

    add("attention core (dense, 300 ctx)", 10, [lambda d, L=L, s=s: attn_layer(d, L, s) for L, s in zip(att, att_state)])
    add("router", 40, [lambda d, L=L: K.matvec(L["router"], D(y, d)) for L in st.sw.layers], nbytes(*st.sw.layers[0]["router"]))
    add("route", 40, [lambda d: K.route(D(lg, d), 8)[1] for _ in range(40)])
    add("experts gate/up", 40, [lambda d, L=L: K.experts_gate_up(D(y, d), eid, L["gate"], L["up"], L["sh_gate"], L["sh_up"]) for L in st.sw.layers],
        2 * ebytes + nbytes(st.sw.layers[0]["sh_gate"], st.sw.layers[0]["sh_up"]))
    add("experts down + residual", 40, [lambda d, L=L: K.experts_down_combine(D(h, d), eid, wts, shg, L["down"], L["sh_down"], R, lo, c.hc_rank)
                                        for L in st.sw.layers], ebytes + nbytes(st.sw.layers[0]["sh_down"]))
    add("output head", 1, [lambda d: K.matvec([st.sw.output], D(y, d)) for _ in range(4)], nbytes(st.sw.output))
    add("trivial (dispatch floor)", 0, [lambda d: K.route(D(lg, d), 8)[2][:1] * 1.0 for _ in range(40)])

    total = 0
    print(f"{'kernel':34s} {'us/call':>8s} {'GB/s':>6s} {'x/token':>8s} {'ms/token':>9s}")
    for name, n, t, nb in rows:
        total += n * t
        bw = f"{nb / t / 1e9:6.0f}" if nb else "      "
        print(f"{name:34s} {t * 1e6:8.1f} {bw} {n:8d} {n * t * 1e3:9.2f}")
    print(f"{'sum':34s} {'':8s} {'':6s} {'':8s} {total * 1e3:9.2f}")

    # the real step, for comparison
    tok = 1000
    for _ in range(3):
        sess.step([tok] * NT)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        sess.step([tok] * NT)
        ts.append(time.perf_counter() - t0)
    print(f"real step ({NT} token{'s' if NT > 1 else ''}): median {sorted(ts)[10] * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
