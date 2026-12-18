"""Each decode-step kernel (qwen4/kernels_step.py) against plain MLX ops, on random inputs at the model's shapes.

    python tests/qwen4_kernels.py [--nt 1,3]
"""

import argparse
import math

import mlx.core as mx
import numpy as np

import qwen4  # noqa: F401  (TF32 off)
from qwen4 import kernels_step as K
from qwen4.kernels import gated_delta
from qwen4.model import Q8, _q8, _visible, rope

EPS = 1e-6
FAILS = []


def check(name, got, ref, tol=2e-5):
    got, ref = np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32))
    scale = max(np.abs(ref).max(), 1e-6)
    err = np.abs(got - ref).max() / scale
    ok = err < tol and np.isfinite(got).all()
    print(f"  {'ok ' if ok else 'BAD'} {name:28s} rel err {err:.2e}")
    if not ok:
        FAILS.append(name)


def check_same(name, got, ref):
    got, ref = np.array(got), np.asarray(ref)
    ok = got.shape == ref.shape and np.array_equal(got, ref)
    print(f"  {'ok ' if ok else 'BAD'} {name:28s} {'identical' if ok else f'{int((got != ref).sum())} differ'}")
    if not ok:
        FAILS.append(name)


def rand_q8(*shape, scale=0.02):
    """A random Q8_0 matrix in GGUF block form, then as model.Q8 and as a float32 reference."""
    rows = int(np.prod(shape[:-1]))
    nb = shape[-1] // 32
    d = (np.random.rand(rows, nb).astype(np.float16) * scale / 64 + 1e-4).astype(np.float16)
    q = np.random.randint(-128, 128, size=(rows, nb, 32)).astype(np.int8)
    raw = np.concatenate([d.view(np.uint8).reshape(rows, nb, 2), q.view(np.uint8)], axis=-1).reshape(*shape[:-1], nb, 34)
    m = _q8(raw)
    ref = (q.astype(np.float32) * d.astype(np.float32)[..., None]).reshape(shape)
    return m, mx.array(ref)


def rand_bf(*shape, scale=0.02):
    w = (mx.random.normal(shape) * scale).astype(mx.bfloat16)
    return K.BF(w.view(mx.uint16)), w.astype(mx.float32)


def rms(x, w=None):
    return mx.fast.rms_norm(x, w, EPS)


def silu(x):
    return x * mx.sigmoid(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nt", default="1,3")
    args = ap.parse_args()
    np.random.seed(0)
    mx.random.seed(0)
    HC, D, RANK = 4, 2048, 256
    for NT in [int(n) for n in args.nt.split(",")]:
        print(f"NT = {NT}")
        R = mx.random.normal((NT, HC, D)) * 3
        norm = mx.random.normal((HC, D)) * 0.2 + 1
        down, down_ref = rand_q8(RANK + HC, HC * D)
        up_bf, up_ref = rand_bf(HC * D, RANK)

        # matvec over stacked BF16 + Q8
        a, a_ref = rand_bf(300, D)
        b, b_ref = rand_q8(64, D)
        x = mx.random.normal((NT, D))
        check("matvec bf16+q8", K.matvec([a, K.as_kernel_weight(b)], x), x @ mx.concatenate([a_ref, b_ref]).T)
        f = mx.random.normal((257, D)) * 0.02
        check("matvec f32", K.matvec([K.F32M(f)], x), x @ f.T)

        # hyper-connection mixer
        lo, fac = K.hc_pre(R, norm, K.as_kernel_weight(down))
        xn = (rms(R) * norm).reshape(NT, HC * D)
        lo_ref = (xn @ down_ref.T) / HC
        check("hc_pre lo", lo, lo_ref)
        check("hc_pre fac", fac, mx.rsqrt((R * R).mean(-1) + EPS))
        y = K.hc_post(R, norm.reshape(-1), fac, lo, up_bf, RANK)
        gate = silu(lo_ref[:, :RANK]) @ up_ref.T
        y_ref = (xn * mx.sigmoid(gate)).reshape(NT, HC, D).mean(axis=1)
        check("hc_post (bf16 up)", y, y_ref)
        up_q, upq_ref = rand_q8(HC * D, RANK)
        y = K.hc_post(R, norm.reshape(-1), fac, lo, K.as_kernel_weight(up_q), RANK)
        check("hc_post (q8 up)", y, (xn * mx.sigmoid(silu(lo_ref[:, :RANK]) @ upq_ref.T)).reshape(NT, HC, D).mean(axis=1))

        # output projection + residual
        w_o, w_o_ref = rand_bf(D, 4096)
        xo = mx.random.normal((NT, 4096))
        Rn = K.out_combine(w_o, xo, R, lo, RANK)
        inj = lo_ref[:, RANK:]
        check("out_combine", Rn, R + (2 * mx.sigmoid(inj))[:, :, None] * (xo @ w_o_ref.T)[:, None, :])

        # linear attention core
        HK, HV, DK = 16, 32, 128
        CH = 2 * HK * DK + HV * DK
        proj = mx.random.normal((NT, CH + HV * DK + 2 * HV))
        hist = mx.random.normal((3, CH))
        conv_w = mx.random.normal((CH, 4)) * 0.5
        dt = mx.random.normal((HV,))
        A = -mx.exp(mx.random.normal((HV,)))
        nw = mx.random.normal((DK,)) * 0.1 + 1
        S = mx.random.normal((HV, DK, DK)) * 0.1
        o, S2, h2 = K.gdn(proj, hist, conv_w, dt, A, nw, S, HK, HV)
        qkv, z = proj[:, :CH], proj[:, CH : CH + HV * DK]
        beta, alpha = mx.sigmoid(proj[:, CH + HV * DK : CH + HV * DK + HV]), proj[:, CH + HV * DK + HV :]
        g = mx.logaddexp(alpha + dt, 0.0) * A
        xx = mx.concatenate([hist, qkv])
        conv = sum(xx[k : k + NT] * conv_w[:, k] for k in range(4))
        conv = silu(conv)
        q = conv[:, : HK * DK].reshape(NT, HK, DK)
        k = conv[:, HK * DK : 2 * HK * DK].reshape(NT, HK, DK)
        v = conv[:, 2 * HK * DK :].reshape(NT, HV, DK)
        q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + EPS)
        k = k * mx.rsqrt((k * k).sum(-1, keepdims=True) + EPS)
        o_ref, S_ref = gated_delta(q, k, v, g, beta, S)
        o_ref = rms(o_ref, nw) * mx.sigmoid(z.reshape(NT, HV, DK))
        check("gdn out", o, o_ref.reshape(NT, -1))
        check("gdn state", S2[-1], S_ref)
        check("gdn conv history", h2[-1], xx[-3:])
        if NT > 1:
            _, S_1 = gated_delta(q[:1], k[:1], v[:1], g[:1], beta[:1], S)
            check("gdn state after token 1", S2[0], S_1)
            check("gdn conv history after token 1", h2[0], xx[1:4])

        # MoE
        E, F, kk = 256, 512, 8
        logits = mx.random.normal((NT, E + 1)) * 2
        ids, wts, shg = K.route(logits, kk)
        p = mx.softmax(logits[:, :E], axis=-1)
        top = mx.argsort(-p, axis=-1)[:, :kk]
        ref_ids = np.sort(np.array(top), axis=-1)
        got_ids = np.sort(np.array(ids), axis=-1)
        print(f"  {'ok ' if (ref_ids == got_ids).all() else 'BAD'} route ids")
        if not (ref_ids == got_ids).all():
            FAILS.append("route ids")
        pw = mx.take_along_axis(p, ids.astype(mx.int32), axis=-1)
        check("route weights", wts, pw / pw.sum(-1, keepdims=True))
        check("route shared gate", shg, mx.sigmoid(logits[:, E]))

        gq, gq_ref = rand_q8(E, F, D)
        uq, uq_ref = rand_q8(E, F, D)
        dq, dq_ref = rand_q8(E, D, F)
        sg_, sg_ref = rand_bf(F, D)
        su_, su_ref = rand_bf(F, D)
        sd_, sd_ref = rand_bf(D, F)
        xm = mx.random.normal((NT, D))
        h = K.experts_gate_up(xm, ids, K.as_kernel_weight(gq), K.as_kernel_weight(uq), sg_, su_)
        idn = np.array(ids)
        h_ref = []
        for t in range(NT):
            rows = [silu(gq_ref[e] @ xm[t]) * (uq_ref[e] @ xm[t]) for e in idn[t]]
            rows.append(silu(sg_ref @ xm[t]) * (su_ref @ xm[t]))
            h_ref.append(mx.stack(rows))
        h_ref = mx.stack(h_ref)
        check("experts gate/up", h, h_ref)
        Rn = K.experts_down_combine(h, ids, wts, shg, K.as_kernel_weight(dq), sd_, R, lo, RANK)
        ys = []
        for t in range(NT):
            yt = sum(wts[t, j] * (dq_ref[e] @ h_ref[t, j]) for j, e in enumerate(idn[t]))
            ys.append(yt + shg[t] * (sd_ref @ h_ref[t, kk]))
        ym = mx.stack(ys)
        check("experts down + residual", Rn, R + (2 * mx.sigmoid(inj))[:, :, None] * ym[:, None, :])
        # the shared expert at Q8 (--q8): the same kernels on quantized copies
        from qwen4.model import quantize_q8

        sgq, suq, sdq = (quantize_q8(m.w.view(mx.bfloat16)) for m in (sg_, su_, sd_))
        deq = lambda m: (mx.dequantize(m.w, m.scales.astype(mx.float32), m.biases.astype(mx.float32), group_size=32, bits=8))
        h8 = K.experts_gate_up(xm, ids, K.as_kernel_weight(gq), K.as_kernel_weight(uq), K.as_kernel_weight(sgq), K.as_kernel_weight(suq))
        hs_ref = silu(xm @ deq(sgq).T) * (xm @ deq(suq).T)
        check("experts gate/up, shared q8", h8[:, kk], hs_ref)
        check("experts gate/up, routed with q8 shared", h8[:, :kk], h_ref[:, :kk])
        Rn8 = K.experts_down_combine(h8, ids, wts, shg, K.as_kernel_weight(dq), K.as_kernel_weight(sdq), R, lo, RANK)
        ys = []
        for t in range(NT):
            yt = sum(wts[t, j] * (dq_ref[e] @ h8[t, j]) for j, e in enumerate(idn[t]))
            ys.append(yt + shg[t] * (deq(sdq) @ h8[t, kk]))
        check("experts down, shared q8", Rn8, R + (2 * mx.sigmoid(inj))[:, :, None] * mx.stack(ys)[:, None, :])
        wq = quantize_q8(w_o_ref.astype(mx.bfloat16))
        check("quantize_q8 round trip", deq(wq), w_o_ref, 1e-2)

        # sparse attention
        H, HKV, DH, IH, ID, KP = 16, 2, 256, 4, 128, 4
        inv = 1e7 ** (-mx.arange(0, 32, dtype=mx.float32) * 2 / 64)
        for p0, cap in ((37, 64), (3000, 3072)):
            P = H * 2 * DH + 2 * HKV * DH + IH * ID + ID
            projA = mx.random.normal((NT, P))
            kidx = mx.random.normal((cap, ID))
            IQO = H * 2 * DH + 2 * HKV * DH
            kidx[p0 : p0 + NT] = projA[:, IQO + IH * ID :]
            b0 = p0 // KP
            rem0 = p0 % KP
            tail_in = mx.concatenate([kidx[b0 * KP : p0], mx.zeros((KP - 1 - rem0, ID))], axis=0) if rem0 else mx.zeros((KP - 1, ID))
            pos = mx.array([p0], dtype=mx.uint32)
            qn, kn, iqn, ikn = (mx.random.normal((n,)) * 0.1 + 1 for n in (DH, DH, ID, ID))
            for kvdt in (mx.float32, mx.float16, mx.int8):
                q_, kvn, iq, pooled, tail_out = K.attn_prep(projA, tail_in, pos, mx.array([0], dtype=mx.uint32), inv, qn, kn, iqn, ikn, H, HKV, DH, IH, ID, KP, kvdt)
                if kvdt == mx.int8:  # the 8-bit form: codes and scales, read back as the attention kernels read them
                    assert kvn.shape == (NT, 2, HKV, K.kv_width(DH, kvdt)) and kvn.dtype == mx.int8, (kvn.shape, kvn.dtype)
                    raw = kvn
                    kvn = K.kv8_floats(raw, DH)
                tpos = mx.arange(p0, p0 + NT)
                qg = projA[:, : H * 2 * DH].reshape(NT, H, 2 * DH)
                q_ref = rope(rms(qg[..., :DH], qn), tpos, 64, 1e7)
                kr = projA[:, H * 2 * DH : H * 2 * DH + HKV * DH].reshape(NT, HKV, DH)
                k_ref = rope(rms(kr, kn), tpos, 64, 1e7)
                v_ref = projA[:, H * 2 * DH + HKV * DH : H * 2 * DH + 2 * HKV * DH].reshape(NT, HKV, DH)
                iq_ref = rope(rms(projA[:, IQO : IQO + IH * ID].reshape(NT, IH, ID), iqn), tpos, 64, 1e7)
                tol = 2e-5 if kvdt == mx.float32 else 1e-3 if kvdt == mx.float16 else 4.5e-3  # half a step of 1/127
                check(f"attn_prep q @{p0}", q_, q_ref)
                check(f"attn_prep k @{p0} {kvdt}", kvn[:, 0], k_ref, tol)
                check(f"attn_prep v @{p0} {kvdt}", kvn[:, 1], v_ref, tol)
                check(f"attn_prep iq @{p0}", iq, iq_ref)
                if kvdt == mx.int8:
                    # the prompt pass writes the same form with MLX ops: equal to the kernel's but for a code at a
                    # rounding edge (the two compute the floats a few ulps apart)
                    mine = K.kv8(mx.stack([k_ref, v_ref], axis=1))
                    off = np.abs(np.array(mine[..., :DH]).astype(np.int32) - np.array(raw[..., :DH]).astype(np.int32))
                    ok = off.max() <= 1 and (off != 0).mean() < 0.02
                    print(f"  {'ok ' if ok else 'BAD'} {'kv8 = attn_prep codes':28s} {(off != 0).mean():.2%} differ, by at most {off.max()}")
                    if not ok:
                        FAILS.append("kv8 codes")
                    check(f"kv8 scales @{p0}", mx.contiguous(mine[..., DH:]).view(mx.float16), mx.contiguous(raw[..., DH:]).view(mx.float16), 1e-3)
                    zero = K.kv8(mx.zeros((2, DH)))
                    check_same("kv8 of zeros", K.kv8_floats(zero, DH), np.zeros((2, DH), dtype=np.float32))
                for i in range(pooled.shape[0]):
                    b = b0 + i
                    if (b + 1) * KP <= p0 + NT:
                        blk = kidx[b * KP : (b + 1) * KP].mean(0)
                        ref = rope(rms(blk, ikn)[None, None], mx.array([b * KP]), 64, 1e7)[0, 0]
                        check(f"attn_prep pooled blk {b}", pooled[i], ref)
                for tk in range(NT):
                    p1 = p0 + tk + 1
                    rem1 = p1 % KP
                    ref_tail = mx.concatenate([kidx[p1 - rem1 : p1], mx.zeros((KP - 1 - rem1, ID))], axis=0) if rem1 else mx.zeros((KP - 1, ID))
                    check_same(f"attn_prep tail @{p0} +{tk + 1}", tail_out[tk], ref_tail)

            # attention over a cache, dense and sparse; a float16 cache and an 8-bit one
            for kvdt in (mx.float16, mx.int8):
                n = p0 + NT
                kv = mx.random.normal((cap, 2, HKV, DH))
                kv = K.kv8(kv * (1 + mx.arange(DH) % 5)) if kvdt == mx.int8 else kv.astype(kvdt)  # blocks of unlike scale
                qa = mx.random.normal((NT, H, DH))
                projA = mx.random.normal((NT, P))
                gate = projA[:, : H * 2 * DH].reshape(NT, H, 2 * DH)[..., DH:]
                n_sel = 512
                sparse = n > n_sel * KP + KP - 1
                sel = None
                keep = np.zeros((NT, cap), dtype=bool)
                for t in range(NT):
                    r = p0 + t
                    keep[t, : r + 1] = True
                if sparse:
                    scores = mx.random.normal((NT, cap // KP))
                    vis = mx.arange(cap // KP)[None] < (mx.arange(p0, p0 + NT)[:, None] + 1) // KP
                    scores = mx.where(vis, scores, -mx.inf)
                    sel = mx.argpartition(-scores, n_sel - 1, axis=-1)[:, :n_sel].astype(mx.uint32)
                    keep[:] = False
                    for t in range(NT):
                        r = p0 + t
                        for b in np.array(sel[t]):
                            if b < (r + 1) // KP:
                                keep[t, b * KP : (b + 1) * KP] = True
                        keep[t, r + 1 - (r + 1) % KP : r + 1] = True
                o = K.attn(qa, kv, mx.array([p0], dtype=mx.uint32), projA, sel, H, HKV, DH, KP, n_sel)
                kf = K.kv8_floats(kv, DH) if kvdt == mx.int8 else kv.astype(mx.float32)
                tag = "q8 " if kvdt == mx.int8 else ""
                outs = []
                for t in range(NT):
                    idx = mx.array(np.nonzero(keep[t])[0])
                    kk_ = kf[idx, 0]
                    vv_ = kf[idx, 1]
                    rep = H // HKV
                    kh = mx.repeat(kk_, rep, axis=1).transpose(1, 0, 2)
                    vh = mx.repeat(vv_, rep, axis=1).transpose(1, 0, 2)
                    s = (qa[t][:, None, :] * kh).sum(-1) / math.sqrt(DH)
                    pr = mx.softmax(s, axis=-1)
                    outs.append((pr[:, :, None] * vh).sum(1) * mx.sigmoid(gate[t]))
                check(f"attn {tag}{'sparse' if sparse else 'dense'} @{p0}", o, mx.stack(outs).reshape(NT, -1), 1e-4)
                o2 = K.attn_many(qa, kv, mx.array([p0], dtype=mx.uint32), projA, sel, H, HKV, DH, KP, n_sel)
                check(f"attn_many {tag}{'sparse' if sparse else 'dense'} @{p0}", o2, mx.stack(outs).reshape(NT, -1), 1e-4)
                if sparse:
                    # the prompt pass's form: MLX attention through a mask of the selected keys (model._visible)
                    vm = _visible(sel, p0, n, KP)
                    check_same(f"_visible = attn_many's keys @{p0}", vm, keep[:, :n])
                    o3 = mx.fast.scaled_dot_product_attention(qa.transpose(1, 0, 2)[None], kf[:n, 0].transpose(1, 0, 2)[None],
                                                              kf[:n, 1].transpose(1, 0, 2)[None], scale=DH**-0.5, mask=vm[None, None])
                    check(f"masked sdpa @{p0}", o3[0].transpose(1, 0, 2) * mx.sigmoid(gate), o2.reshape(NT, H, DH), 1e-4)

            if sparse:
                pooledb = mx.random.normal((cap // KP, ID))
                iqa = mx.random.normal((NT, IH, ID))
                sc = K.index_scores(iqa, pooledb, mx.array([p0], dtype=mx.uint32), KP)
                ref = mx.maximum(mx.einsum("thd,bd->thb", iqa, pooledb), 0).sum(1) / math.sqrt(ID)
                vis = mx.arange(cap // KP)[None] < (mx.arange(p0, p0 + NT)[:, None] + 1) // KP
                check("index_scores", mx.where(vis, sc, 0), mx.where(vis, ref, 0))

        # n-gram block
        e = mx.random.normal((NT, D))
        kvp = mx.random.normal((NT, HC * D + D))
        nk, nq, nc = (mx.random.normal((HC * D,)) * 0.1 + 1 for _ in range(3))
        cw = mx.random.normal((HC * D, 4)) * 0.5
        hist = mx.random.normal((9, HC * D))
        Rn, h2 = K.ple_apply(R, kvp, nk, nq, nc, cw, hist, 3)
        key = rms(kvp[:, : HC * D].reshape(NT, HC, D)) * nk.reshape(HC, D)
        query = rms(R) * nq.reshape(HC, D)
        s = (key * query).sum(-1) / math.sqrt(D)
        gt = mx.sigmoid(mx.sign(s) * mx.sqrt(mx.maximum(mx.abs(s), 1e-6)))
        gated = gt[:, :, None] * kvp[:, HC * D :][:, None, :]
        cn = (rms(gated) * nc.reshape(HC, D)).reshape(NT, HC * D)
        xx = mx.concatenate([hist, cn])
        conv = sum(xx[9 - (3 - k) * 3 : 9 - (3 - k) * 3 + NT] * cw[:, k] for k in range(4))
        check("ple R", Rn, R + gated + silu(conv).reshape(NT, HC, D))
        check("ple history", h2[-1], xx[-9:])
        if NT > 1:
            check("ple history after token 1", h2[0], xx[1:10])

    # _visible where some tokens of a chunk see fewer blocks than the budget (a chunk starting before 2,048, so
    # their picks include blocks they cannot see yet), and a context that ends inside a block
    KP, n_sel = 4, 512
    for p0, T in ((1000, 1100), (5001, 70)):
        n = p0 + T
        nb = n // KP
        r = mx.arange(p0, n)[:, None]
        scores = mx.where(mx.arange(nb)[None] < (r + 1) // KP, mx.random.normal((T, nb)), -mx.inf)
        sel = mx.sort(mx.argpartition(-scores, n_sel - 1, axis=-1)[:, :n_sel].astype(mx.uint32), axis=-1)
        keep = np.zeros((T, n), dtype=bool)
        for t, picks in enumerate(np.array(sel)):
            q = p0 + t
            for b in picks[picks < (q + 1) // KP]:
                keep[t, b * KP : (b + 1) * KP] = True
            keep[t, q + 1 - (q + 1) % KP : q + 1] = True
        check_same(f"_visible @{p0} T={T}", _visible(sel, p0, n, KP), keep)

    # the prompt pass's block selection: head_scores against MLX ops (the same sums in the same order: identical),
    # top_blocks against a stable sort (equal scores at the cut go to the earlier blocks), at the blocks a token
    # can see (where it sees no more than the budget, the rest of its picks are skipped by the attention)
    IH, ID = 4, 128
    # (from 32 * n_sel blocks on, the picks are made from the blocks at or above a bound taken from a sample of the
    # row: "misled" puts a row's few high scores where the sample looks, so that too few reach the
    # bound and the row is done whole; "short" has rows too short to sample beside sampled ones)
    cases = ((1000, 1100, ""), (5001, 70, ""), (159_000, 70, ""), (159_001, 70, "ties"), (2500, 300, "ties"), (400_000, 40, ""), (400_003, 40, "ties"),
             (400_000, 3, "misled"), (32 * n_sel * KP - 200, 400, ""), (400_000, 40, "short"))
    for p0, T, kind in cases:
        nb = (p0 + T) // KP
        d = mx.random.normal((T * IH, nb)) * 3
        if kind == "ties":  # many equal scores, and many zeros (so the cut falls among equals)
            d = mx.floor(d - 2)
        sc = K.head_scores(d, IH, math.sqrt(ID))
        check_same(f"head_scores @{p0} {kind}", sc, mx.maximum(d.reshape(T, IH, nb), 0).sum(axis=1) / math.sqrt(ID))
        if kind == "misled":
            scn = np.array(sc) * 1e-3
            step = nb // K.TOP_SAMPLE
            for t in range(T):
                nvis = (p0 + t + 1) // KP
                seg = (nvis + 31) // 32
                for lane in range(32):
                    scn[t, lane * seg : min(lane * seg + seg, nvis) : step * 16] += 5.0  # ~256 blocks: fewer than n_sel
            sc = mx.array(scn)
        if kind == "short":
            p0 = 16 * n_sel * KP - 20  # the rows of the tokens before 16 * n_sel blocks are not sampled
        got = np.array(K.top_blocks(sc, p0, KP, n_sel))
        scn = np.array(sc)
        ref = np.zeros_like(got)
        vis = np.zeros(got.shape, dtype=bool)
        for t in range(T):
            nvis = (p0 + t + 1) // KP
            picks = np.sort(np.argsort(-scn[t, :nvis], kind="stable")[:n_sel])
            ref[t, : len(picks)] = picks
            vis[t, : len(picks)] = True
        seen = got < ((np.arange(p0, p0 + T) + 1) // KP)[:, None]
        ok = np.array_equal(seen[:, : vis.shape[1]] | ~vis, np.ones_like(vis)) and (seen.sum(1) == vis.sum(1)).all() and (np.diff(got.astype(np.int64), axis=1) > 0).all()
        check_same(f"top_blocks @{p0} T={T} {kind}", np.where(vis, got, 0) if ok else got * 0 - 1, ref)

    print("FAILED: " + ", ".join(FAILS) if FAILS else "all ok")


if __name__ == "__main__":
    main()
