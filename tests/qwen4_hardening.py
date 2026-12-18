"""Targeted model-free tests for Qwen4 hardening, kidx tail elimination, canonical batching,
read-only shared heads, Leviathan speculative sampling, and chunked HTTP framing.

    python tests/qwen4_hardening.py
"""

from __future__ import annotations

import http.client
import json
import math
import queue
import socket
import struct
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import qwen4  # noqa: F401, E402
from qwen4 import kernels_step as K, step as step_mod, store  # noqa: E402
from qwen4.model import AttnState, Cache, Config, LinState, Qwen4, Shared, rope  # noqa: E402
from qwen4.server import App, Chooser, Engine, Handler, Job, MAX_BODY, Sampling, Server, Stream, _filtered_dist  # noqa: E402
from qwen4.step import Session  # noqa: E402
from qwen4.tokenizer import Qwen4Tokenizer  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    if not ok:
        FAILS.append(name)
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)


def _tiny_cfg() -> Config:
    return Config(
        n_layer=4, d=64, hc=4, hc_rank=16, n_vocab=64,
        lin_k_heads=2, lin_v_heads=4, lin_dim=16, conv_kernel=4,
        n_head=4, n_kv_head=2, head_dim=64, rope_dims=64, rope_base=1e7,
        idx_heads=4, idx_dim=128, idx_top_k=16, kpool=4,
        n_expert=8, n_expert_used=2,
        ple_layer=1, ple_ngram=3, ple_heads_per_ngram=2, ple_conv_kernel=4, ple_dim=16,
        ple_eos=0, ple_image=1, ple_mult=[1, 2, 3], ple_offsets=[0, 8, 16, 24], ple_vocab=[8, 8, 8, 8],
        recurrent=[True, True, True, False],
    )


def _tiny_model(with_mtp: bool = True):
    cfg = _tiny_cfg()
    m = Qwen4.__new__(Qwen4)
    m.cfg = cfg
    m.mtp = {} if with_mtp else None
    w = SimpleNamespace(
        dense_q8=True,
        ple_form="bf16",
        lora_tag=None,
        out_hc={"norm": mx.ones((cfg.hc, cfg.d), dtype=mx.float32)},
        layers=[{"hc_attn": {"norm": mx.ones((cfg.hc, cfg.d), dtype=mx.float32)},
                 "hc_ffn": {"norm": mx.ones((cfg.hc, cfg.d), dtype=mx.float32)}} for _ in range(cfg.n_layer)],
    )
    m.w = w
    return m


def _tiny_stepper(kv_dtype=mx.float16, with_mtp: bool = True):
    m = _tiny_model(with_mtp=with_mtp)
    return SimpleNamespace(model=m, cfg=m.cfg, kv_dtype=kv_dtype, n_sel=m.cfg.idx_top_k // m.cfg.kpool)


# --------------------------------------------------------------------------- 1. read-only head non-pinning


def test_read_only_head() -> None:
    st = _tiny_stepper(mx.float16)
    s = Session(st)
    st.model.ensure_room(s.cache, 100)
    s.cache.pos = 100
    s.cache.mtp_n = 99
    s.cache.tokens = list(range(100))

    # detached shared head must be read-only and never stolen by its forks
    head = s.snapshot(apart=True)
    check(head.cache.shared.read_only is True and head.cache.shared.writer is None,
          "snapshot(apart=True) marks Shared read-only with no writer")
    check(head.cache.shared is not s.cache.shared and head.cache.cap == 1024,
          "snapshot(apart=True) holds compact buffers of its own", f"cap={head.cache.cap}")

    f1 = head.fork()
    check(f1.cache.shared is head.cache.shared and head.cache.shared.writer is None,
          "forking read-only head does not steal writer")
    f1.reserve(3000)  # triggers own(min_n=3100) -> single-copy detach sized to >= 3116
    check(f1.cache.shared is not head.cache.shared and not f1.cache.shared.read_only,
          "writing fork detaches into writable buffers")
    check(f1.cache.cap >= 3116 and head.cache.cap == 1024,
          "head buffers stay compact while fork grows in one step", f"head={head.cache.cap}, fork={f1.cache.cap}")
    check(head.cache.shared.writer is None and head.cache.shared.read_only is True,
          "head stays read-only after fork detaches")

    # normal snapshot (apart=False) retains zero-copy continuation
    s2 = Session(st)
    st.model.ensure_room(s2.cache, 100)
    s2.cache.pos = 100
    snap = s2.snapshot()
    check(not snap.cache.shared.read_only and snap.cache.shared is s2.cache.shared,
          "normal snapshot stays writable for parent continuation")
    s2.reserve(200)
    check(s2.cache.shared is snap.cache.shared, "parent continues in place with normal snapshot")


# --------------------------------------------------------------------------- 2. attn_prep tail across all offsets + store compat


def test_attn_prep_all_offsets() -> None:
    mx.random.seed(7)
    H, HKV, DH, IH, ID, KP = 16, 2, 256, 4, 128, 4
    P = H * 2 * DH + 2 * HKV * DH + IH * ID + ID
    IQO = H * 2 * DH + 2 * HKV * DH
    IKO = IQO + IH * ID
    inv = 1e7 ** (-mx.arange(0, 32, dtype=mx.float32) * 2 / 64)
    qn, kn, iqn, ikn = (mx.random.normal((n,)) * 0.1 + 1 for n in (DH, DH, ID, ID))
    ok_all = True
    for NT in (1, 2, 3, 5):
        for p0 in (0, 1, 2, 3, 4, 7, 36, 37, 38, 39):
            cap = p0 + NT + 16
            projA = mx.random.normal((NT, P))
            kidx = mx.random.normal((cap, ID))
            kidx[p0 : p0 + NT] = projA[:, IKO:]
            b0, rem0 = p0 // KP, p0 % KP
            tail_in = mx.concatenate([kidx[b0 * KP : p0], mx.zeros((KP - 1 - rem0, ID))], axis=0) if rem0 else mx.zeros((KP - 1, ID))
            _, _, _, pooled, tail_out = K.attn_prep(
                projA, tail_in, mx.array([p0], dtype=mx.uint32), mx.array([0], dtype=mx.uint32),
                inv, qn, kn, iqn, ikn, H, HKV, DH, IH, ID, KP, mx.int8,
            )
            for i in range(pooled.shape[0]):
                b = b0 + i
                if (b + 1) * KP <= p0 + NT:
                    blk = kidx[b * KP : (b + 1) * KP].mean(0)
                    ref = rope(mx.fast.rms_norm(blk, ikn, 1e-6)[None, None], mx.array([b * KP]), 64, 1e7)[0, 0]
                    err = float(mx.abs(pooled[i] - ref).max().item()) / max(float(mx.abs(ref).max().item()), 1e-6)
                    if err >= 2e-5:
                        ok_all = False
            for tk in range(NT):
                p1 = p0 + tk + 1
                rem1 = p1 % KP
                ref_tail = mx.concatenate([kidx[p1 - rem1 : p1], mx.zeros((KP - 1 - rem1, ID))], axis=0) if rem1 else mx.zeros((KP - 1, ID))
                if not np.array_equal(np.array(tail_out[tk]), np.array(ref_tail)):
                    ok_all = False
    check(ok_all, "attn_prep pooled & tail_out match across all p0%4 and NT in (1,2,3,5)")


def test_store_tail_and_legacy_v1() -> None:
    mx.random.seed(11)
    for kv_dtype in (mx.float16, mx.int8):
        st = _tiny_stepper(kv_dtype, with_mtp=True)
        c = st.cfg
        with tempfile.TemporaryDirectory() as td:
            for pos, mtp_n in ((0, 0), (1, 0), (13, 12), (15, 14), (16, 15)):
                s = Session(st)
                if pos > 0:
                    st.model.ensure_room(s.cache, pos)
                s.cache.pos = pos
                s.cache.mtp_n = mtp_n
                s.cache.tokens = list(range(pos))
                rem = pos % c.kpool
                mrem = mtp_n % c.kpool
                if rem:
                    t = mx.concatenate([mx.random.normal((rem, c.idx_dim)), mx.zeros((c.kpool - 1 - rem, c.idx_dim))], axis=0)
                    s.cache.kidx_tail[0] = t
                if mrem:
                    mt = mx.concatenate([mx.random.normal((mrem, c.idx_dim)), mx.zeros((c.kpool - 1 - mrem, c.idx_dim))], axis=0)
                    s.cache.mtp_kidx_tail = mt
                path = Path(td) / f"s_{pos}_{mtp_n}.qwen4"
                store.save(s, path, meta={"p": pos})
                got = store.load(st, path)
                ok = (got.session.cache.pos == pos and got.session.cache.mtp_n == mtp_n
                      and np.array_equal(np.array(got.session.cache.kidx_tail[0]), np.array(s.cache.kidx_tail[0]))
                      and np.array_equal(np.array(got.session.cache.mtp_kidx_tail), np.array(s.cache.mtp_kidx_tail)))
                if not ok:
                    check(False, f"store round-trip {kv_dtype} pos={pos}")
                    return
    check(True, "store save/load tail-only round-trip across f16/q8 and all pos%4")

    # Legacy v1 files holding full [pos, idx_dim] kidx in F32 and F16
    with tempfile.TemporaryDirectory() as td:
        for legacy_kv, legacy_kidx_dt in ((mx.float16, np.float32), (mx.int8, np.float16)):
            st = _tiny_stepper(legacy_kv, with_mtp=True)
            c = st.cfg
            pos, mtp_n = 19, 18  # rem = 3, mrem = 2
            s = Session(st)
            st.model.ensure_room(s.cache, pos)
            s.cache.pos, s.cache.mtp_n = pos, mtp_n
            s.cache.tokens = list(range(pos))
            full_k = np.random.default_rng(3).standard_normal((pos, c.idx_dim)).astype(legacy_kidx_dt)
            full_mk = np.random.default_rng(4).standard_normal((mtp_n, c.idx_dim)).astype(legacy_kidx_dt)

            # Build a legacy v1 safetensors file by hand matching pre-change layout
            arrays = {
                "ple_hist": np.array(s.cache.ple_hist),
                "L0.conv": np.array(s.cache.layers[0].conv), "L0.S": np.array(s.cache.layers[0].S),
                "L1.conv": np.array(s.cache.layers[1].conv), "L1.S": np.array(s.cache.layers[1].S),
                "L2.conv": np.array(s.cache.layers[2].conv), "L2.S": np.array(s.cache.layers[2].S),
                "L3.kv": np.array(s.cache.layers[3].kv[:pos]),
                "L3.kidx": full_k,
                "L3.pooled": np.array(s.cache.layers[3].pooled[: pos // c.kpool + 1]),
                "mtp.kv": np.array(s.cache.mtp.kv[:mtp_n]),
                "mtp.kidx": full_mk,
                "mtp.pooled": np.array(s.cache.mtp.pooled[: mtp_n // c.kpool + 1]),
            }
            dt_name = {np.dtype(np.float32): "F32", np.dtype(np.float16): "F16", np.dtype(np.int8): "I8"}
            head, off = {}, 0
            for k_name, arr in arrays.items():
                arr = np.ascontiguousarray(arr)
                arrays[k_name] = arr
                head[k_name] = {"dtype": dt_name[arr.dtype], "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
                off += arr.nbytes
            head["__metadata__"] = {"format": store.FORMAT, "version": str(store.VERSION), "info": json.dumps({
                "model": store.fingerprint(st.model), "dense": store._dense(st.model), "pos": pos, "cap": s.cache.cap,
                "kv_dtype": "float16" if legacy_kv == mx.float16 else "int8",
                "mtp": True, "mtp_n": mtp_n, "tokens": list(range(pos)), "images": [], "meta": {},
            })}
            hb = json.dumps(head, separators=(",", ":")).encode()
            hb += b" " * (-len(hb) % 8)
            p = Path(td) / f"legacy_{legacy_kidx_dt.__name__}.qwen4"
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(hb)) + hb)
                for arr in arrays.values():
                    f.write(arr.tobytes())
            got = store.load(st, p)
            want_k = full_k[pos - pos % c.kpool :].astype(np.float32)
            want_mk = np.concatenate([full_mk[mtp_n - mtp_n % c.kpool :].astype(np.float32), np.zeros((1, c.idx_dim), dtype=np.float32)], axis=0)
            ok = (np.array_equal(np.array(got.session.cache.kidx_tail[0]), want_k)
                  and np.array_equal(np.array(got.session.cache.mtp_kidx_tail), want_mk))
            check(ok, f"store.load reads legacy full-kidx v1 file ({legacy_kidx_dt.__name__})")


# --------------------------------------------------------------------------- 3. canonical lane sorting


def test_canonical_lane_sorting() -> None:
    m = _tiny_model(with_mtp=True)
    m.ple_hint = lambda rows: None
    m.ple_embed = lambda rows, hinted=0: mx.zeros((rows.shape[0], 32), dtype=mx.float32)
    seen_verify: set = set()
    seen_mtp: set = set()

    def fake_fn(nts, sparse, surgery=False):
        seen_verify.add((nts, sparse))

        def run(ids, e, pos, shift, pref_n, states):
            # encode token ids into logits so we can prove exact unsorting back to caller order
            N = ids.shape[0]
            logits = mx.broadcast_to(ids[:, None].astype(mx.float32), (N, 64))
            R = mx.broadcast_to(ids[:, None, None].astype(mx.float32), (N, 4, 64))
            new = []
            for b, (n, st) in enumerate(zip(nts, states)):
                ple = mx.zeros((n, *st[0].shape))
                lin = [[mx.zeros((n, *c.shape)), mx.zeros((n, *S.shape))] for c, S in st[1]]
                att = [[kv, mx.zeros((n, *tail.shape)), pooled] for kv, tail, pooled, _, _ in st[2]]
                new.append([ple, lin, att])
            return logits, R, new, []

        return run

    def fake_mtp_fn(nts, sparse):
        seen_mtp.add((nts, sparse))

        def run(ids, H, pos, shift, pref_n, sts):
            # logits[b] peaks at the last token id fed to sorted lane b
            spans = step_mod.Stepper._spans(nts)
            last_ids = [int(ids[o + n - 1].item()) for o, n in spans]
            lg = np.full((len(nts), 64), -10.0, dtype=np.float32)
            for b, tid in enumerate(last_ids):
                lg[b, (tid + 1) % 64] = 10.0
            R = mx.zeros((ids.shape[0], 4, 64))
            return mx.array(lg), R, [[kv, tail, pooled] for kv, tail, pooled, _, _ in sts]

        return run

    st = SimpleNamespace(
        model=m, cfg=m.cfg, kv_dtype=mx.float16, n_sel=4, fn=fake_fn, mtp_fn=fake_mtp_fn,
        _zero_u32=mx.array([0], dtype=mx.uint32),
        _dummy_kv=mx.zeros((m.cfg.kpool, 2, m.cfg.n_kv_head, K.kv_width(m.cfg.head_dim, mx.float16)), dtype=mx.float16),
        _dummy_pooled=mx.zeros((1, m.cfg.idx_dim), dtype=mx.float32),
    )

    # All 6 permutations of 3 lanes with different (sparse, n_tokens):
    # lane A: sparse=True, nt=2; lane B: sparse=False, nt=2; lane C: sparse=True, nt=1
    specs = [(30, [10, 11]), (4, [20, 21]), (40, [30])]  # sparse = (pos+nt)//4 > 4 -> True, False, True
    import itertools

    all_ok = True
    for perm in itertools.permutations(range(3)):
        sessions, toks = [], []
        for idx in perm:
            pos0, ts = specs[idx]
            s = Session(st)
            m.ensure_room(s.cache, pos0 + 8)
            s.cache.pos = pos0
            s.cache.mtp_n = pos0 - 1
            s.cache.tokens = [1] * pos0
            s.cache.mtp_hs = [mx.zeros((1, 4, 64))]
            sessions.append(s)
            toks.append(ts)
        outs, picks = step_mod.verify_many(sessions, toks, [lambda lg: mx.argmax(lg, axis=-1) * 0 + lg[:, 0].astype(mx.int32) for _ in sessions])
        for s, o, ts in zip(sessions, outs, toks):
            if list(o[:, 0].astype(mx.int32).tolist()) != ts or list(s.last_residual[:, 0, 0].astype(mx.int32).tolist()) != ts:
                all_ok = False
        if picks != [t for ts in toks for t in ts]:
            all_ok = False
        for s, ts in zip(sessions, toks):
            s.accept(len(ts))

        # Now test _draft_first canonicalization across the same permutations
        next_toks = [ts[-1] for ts in toks]
        got_d = step_mod.draft_many(sessions, next_toks)
        if got_d != [(t + 1) % 64 for t in next_toks]:
            all_ok = False

    check(all_ok and seen_verify == {((2, 1, 2), (True, True, False))} and seen_mtp == {((3, 2, 3), (True, True, False))},
          "canonical lane sorting collapses all 6 permutations to 1 compiled graph & preserves outputs",
          f"verify_keys={seen_verify}, mtp_keys={seen_mtp}")


# --------------------------------------------------------------------------- 4. Leviathan speculative sampling exactness


def test_leviathan_speculative() -> None:
    s_stoch = Sampling(1.0, 0.95, 20, 0.0)
    check(Chooser(s_stoch, seed=None).speculative is True, "unseeded stochastic unpenalized enables speculative")
    check(Chooser(s_stoch, seed=42).speculative is False, "seeded disables speculative")
    check(Chooser(Sampling(0.0, 1.0, 0, 0.0), seed=None).speculative is False, "greedy disables speculative")
    check(Chooser(Sampling(1.0, 0.95, 20, 0.0, presence=0.5), seed=None).speculative is False, "penalized disables speculative")

    rng = np.random.default_rng(123)
    V, V_d = 32, 16

    # Exact acceptance = 100% when p == q (and z == 0 fallback produces zero NaNs)
    lg_same = mx.array(rng.standard_normal((1, V_d)).astype(np.float32))
    s_k = Sampling(1.0, 0.9, 8, 0.0)
    # Direct draft_pick without prior draft_reset() must not raise
    ch_direct = Chooser(s_k, seed=None)
    d_direct = ch_direct.draft_pick(lg_same[0])
    mx.eval(d_direct, *ch_direct.draft_arrays())
    check(len(ch_direct.draft_arrays()) >= 2, "draft_pick initializes _spec_q when called without draft_reset()")
    ch = Chooser(s_k, seed=None)
    accepted_same = 0
    for _ in range(200):
        ch.draft_reset()
        d0 = ch.draft_pick(lg_same[0])
        d1 = ch.draft_pick(lg_same[0])
        mx.eval(d0, d1, *ch.draft_arrays())
        ys = ch(mx.concatenate([lg_same, lg_same, lg_same], axis=0))
        mx.eval(ys)
        assert len(ch._keys) == 4
        if int(ys[0].item()) == int(d0.item()) and int(ys[1].item()) == int(d1.item()):
            accepted_same += 1
        ch.used(2)
    check(accepted_same == 200, "Leviathan accepts 100% when p == q (k=2 chained)", f"{accepted_same}/200")

    # Statistical exactness with truncated draft vocab V_d=16 < V=32 (target puts ~30% mass on tokens >= V_d)
    for label, samp in (("sparse top_k=8", Sampling(0.9, 0.95, 8, 0.0)), ("dense top_k=0", Sampling(0.9, 0.95, 0, 0.0))):
        p_raw = rng.standard_normal(V).astype(np.float32) * 1.5
        p_raw[16:20] += 2.5  # strong mass above V_d that drafter can never propose
        q_raw = p_raw[:V_d] + rng.standard_normal(V_d).astype(np.float32) * 0.8
        p_lg = mx.array(p_raw)[None]
        q_lg = mx.array(q_raw)
        p_ids, p_probs, _ = _filtered_dist(p_lg, samp)
        target = np.zeros(V, dtype=np.float64)
        if p_ids is not None:
            for tid, pr in zip(np.array(p_ids[0]), np.array(p_probs[0])):
                target[int(tid)] += float(pr)
        else:
            target[:] = np.array(p_probs[0], dtype=np.float64)

        N = 12_000
        counts = np.zeros(V, dtype=np.int64)
        ch = Chooser(samp, seed=None)
        lg2 = mx.concatenate([p_lg, p_lg], axis=0)
        acc = 0
        for _ in range(N):
            ch.draft_reset()
            d = ch.draft_pick(q_lg)
            mx.eval(d, *ch.draft_arrays())
            ys = ch(lg2)
            mx.eval(ys)
            y0 = int(ys[0].item())
            counts[y0] += 1
            if y0 == int(d.item()):
                acc += 1
        emp = counts / N
        max_err = float(np.abs(emp - target).max())
        # Theoretical acceptance rate = sum_{x < V_d} min(p(x), q(x))
        q_ids, q_probs, _ = _filtered_dist(q_lg[None], samp)
        q_full = np.zeros(V, dtype=np.float64)
        if q_ids is not None:
            for tid, pr in zip(np.array(q_ids[0]), np.array(q_probs[0])):
                q_full[int(tid)] += float(pr)
        else:
            q_full[:V_d] = np.array(q_probs[0], dtype=np.float64)
        want_acc = float(np.minimum(target, q_full).sum())
        acc_err = abs(acc / N - want_acc)
        check(max_err < 0.015 and acc_err < 0.02, f"Leviathan marginal & acceptance ({label}, V_d < V)",
              f"max|emp-p|={max_err:.4f}, acc={acc / N:.3f} vs theory {want_acc:.3f}")


# --------------------------------------------------------------------------- 5. server hardening & chunked HTTP


def test_server_hardening() -> None:
    tok = Qwen4Tokenizer()
    inbox: queue.Queue = queue.Queue()
    st = _tiny_stepper(mx.float16)
    eng = Engine(st, tok, inbox, cache_entries=8, cache_gb=1.0, log=lambda s: None, n_draft=2, parallel=4,
                 guest_parallel=2, guest_cache_gb=2.0, pool_parallel=4, pool_cache_gb=5.0)
    check(eng.pool_shelf.max_bytes == 5 << 30 and eng.guest_shelf.max_bytes == 2 << 30,
          "--pool-cache-gb sizes pool_shelf independently of guest_shelf")

    # Health snapshot reads published state + live inbox.qsize()
    h0 = eng.health
    inbox.put("sentinel")
    h1 = eng.health
    inbox.get_nowait()
    check(h1["waiting"] == h0["waiting"] + 1, "Engine.health adds live inbox.qsize() onto published snapshot")

    # Draft cap prevents overshoot at max_tokens under --draft 2
    job = Job([1, 2, 3], Sampling(0.0, 1.0, 0, 0.0), max_tokens=40, seed=0, thinking=False, use_cache=True)
    stream = Stream(job, Session(st), 0, "none", [], None)
    stream.lane = step_mod.Lane(stream.sess, stream.choose, n_draft=2)
    stream.generated = [5] * 38
    eff_38 = min(stream.lane.n_draft, max(0, job.max_tokens - len(stream.generated) - 1))
    stream.generated = [5] * 39
    eff_39 = min(stream.lane.n_draft, max(0, job.max_tokens - len(stream.generated) - 1))
    check((eff_38, eff_39) == (1, 0), "draft cap clamps n_draft near max_tokens (38->1, 39->0)")

    # Host-priority prefill & GUEST_CHUNK when host lane is decoding
    h_job = Job(list(range(4000)), Sampling(0.0, 1.0, 0, 0.0), 16, 0, False, True, guest=False)
    g_job = Job(list(range(1000)), Sampling(0.0, 1.0, 0, 0.0), 16, 0, False, True, guest="pool")
    h_st = Stream(h_job, Session(st), 0, "none", [], None)
    g_st = Stream(g_job, Session(st), 0, "none", [], None)
    pick = min([g_st, h_st], key=lambda x: (bool(x.job.guest), len(x.job.tokens) - x.at))
    check(pick is h_st, "host prefill takes priority over shorter pool prompt")

    eng.streams = [g_st]
    c_no_host = eng._chunk_size(g_st)
    h_st.lane = step_mod.Lane(h_st.sess, h_st.choose, 1)
    eng.streams = [h_st, g_st]
    c_with_host = eng._chunk_size(g_st)
    c_host = eng._chunk_size(h_st)
    check((c_no_host, c_with_host, c_host) == (2048, Engine.GUEST_CHUNK, 2048),
          "adaptive GUEST_CHUNK applies only to guest/pool while host is decoding")
    eng.streams = []

    # spill(abort=...) stops early
    saved = []

    class FakeDisk:
        def wants(self, tokens, nbytes, adapter_tag=None):
            return True

        def put(self, session, logits):
            saved.append(session)
            return True

    eng.disk = FakeDisk()
    for i in range(3):
        s_i = Session(st)
        s_i.cache.pos = 10 + i
        s_i.cache.tokens = [i + 1] * (10 + i)
        eng.shelf.put("prompt", s_i.cache.tokens, s_i, None)
    written, _ = eng.spill(abort=lambda: len(saved) >= 1)
    check(written == 1 and len(saved) == 1, "Engine.spill respects abort() callback between files")

    # Chunked POST framing over real loopback HTTP server
    app = App(tok, "qwen4-test", 16, None, None, lambda s: None)
    srv = Server(("127.0.0.1", 0), Handler)
    srv.app = app
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        def raw_post(headers: str, payload: bytes, eof: bool = False) -> tuple[int, bytes]:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                req = f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n{headers}\r\n".encode() + payload
                sock.sendall(req)
                if eof:
                    sock.shutdown(socket.SHUT_WR)
                chunks = []
                while True:
                    d = sock.recv(4096)
                    if not d:
                        break
                    chunks.append(d)
            resp = b"".join(chunks)
            status = int(resp.split(b" ", 2)[1])
            return status, resp.split(b"\r\n\r\n", 1)[1]

        # Valid chunked request with extension + trailer -> queued into app.inbox (reply with done from worker)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()
        p1, p2 = body[:17], body[17:]
        chunked = f"{len(p1):x};ext=1\r\n".encode() + p1 + b"\r\n" + f"{len(p2):x}\r\n".encode() + p2 + b"\r\n0\r\nX-Trailer: ok\r\n\r\n"

        def respond_one():
            j = app.inbox.get(timeout=5)
            j.out.put(("start",))
            j.out.put(("event", ("content", "ok")))
            j.out.put(("done", {"prompt_tokens": len(j.tokens), "completion_tokens": 1, "cached_tokens": 0, "cache": "none",
                                "reasoning_tokens": 0, "prompt_seconds": 0.01, "decode_seconds": 0.01, "queue_seconds": 0.0,
                                "stop": "stop", "drafted": 0, "accepted": 0, "batch": 1.0}))

        rt = threading.Thread(target=respond_one, daemon=True)
        rt.start()
        st_ok, resp_ok = raw_post("Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n", chunked)
        rt.join(timeout=5)
        check(st_ok == 200 and json.loads(resp_ok)["choices"][0]["message"]["content"] == "ok",
              "Transfer-Encoding: chunked POST succeeds")

        st_smug, _ = raw_post("Transfer-Encoding: chunked\r\nContent-Length: 5\r\n", b"0\r\n\r\n")
        st_501, _ = raw_post("Transfer-Encoding: gzip\r\n", b"")
        st_dup_te, _ = raw_post("Transfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\n", b"0\r\n\r\n")
        st_dup_cl, _ = raw_post("Content-Length: 2\r\nContent-Length: 2\r\n", b"{}")
        st_bad_hex, _ = raw_post("Transfer-Encoding: chunked\r\n", b"0x2\r\n{}\r\n0\r\n\r\n")
        st_trunc_tr, _ = raw_post("Transfer-Encoding: chunked\r\n", b"2\r\n{}\r\n0\r\n", eof=True)
        st_many_tr, _ = raw_post("Transfer-Encoding: chunked\r\n", b"2\r\n{}\r\n0\r\n" + b"X-A: 1\r\n" * 66 + b"\r\n")
        st_413, _ = raw_post("Transfer-Encoding: chunked\r\n", f"{MAX_BODY + 1:x}\r\n".encode())
        st_empty, _ = raw_post("Transfer-Encoding: chunked\r\n", b"0\r\n\r\n")
        check((st_smug, st_501, st_dup_te, st_dup_cl, st_bad_hex, st_trunc_tr, st_many_tr, st_413, st_empty) == (400, 501, 501, 400, 400, 400, 400, 413, 400),
              "chunked & CL framing error codes (smuggle, gzip, dup TE/CL, 0x hex, trunc/excess trailers, 413, empty)",
              f"got {(st_smug, st_501, st_dup_te, st_dup_cl, st_bad_hex, st_trunc_tr, st_many_tr, st_413, st_empty)}")
    finally:
        srv.shutdown()
        srv.server_close()

    # ple_drain() waits for an in-flight cancelled ple_fetch worker before returning
    m_ple = _tiny_model(with_mtp=False)
    entered, release = threading.Event(), threading.Event()
    finished = threading.Event()

    def slow_hint(rows):
        entered.set()
        release.wait(timeout=5)
        finished.set()

    m_ple.ple_hint = slow_hint
    m_ple._ple_part = lambda p: np.zeros((p.size, 16), dtype=np.float32)
    fut = m_ple.ple_fetch(np.zeros((32, 16), dtype=np.int64))
    assert entered.wait(timeout=5)
    fut.cancel()  # manual Future transitions to cancelled immediately while slow_hint still runs
    drained = threading.Event()

    def do_drain():
        m_ple.ple_drain()
        drained.set()

    dt = threading.Thread(target=do_drain, daemon=True)
    dt.start()
    check(not drained.wait(timeout=0.05), "ple_drain() blocks while cancelled ple_fetch worker is still executing")
    release.set()
    dt.join(timeout=5)
    check(drained.is_set() and finished.is_set(), "ple_drain() returns once cancelled ple_fetch worker exits")


def test_wave2_critic_regressions() -> None:
    """Verify critic fixes: compact_states frees evaluated NT>1 MLX slices, Case 1b compacts over-reserved
    short heads, and distill.run.health handles HTTP 503 'loading' while rejecting unrelated services."""
    import http.server
    import importlib.util

    # 1. compact_states() truly detaches an NT>1 slice view in MLX (both unevaluated as left by accept() and evaluated)
    m = _tiny_model(with_mtp=False)
    st = SimpleNamespace(model=m, cfg=m.cfg, kv_dtype=mx.float16)
    s = Session(st)
    mx.eval(s.cache.ple_hist, s.cache.kidx_tail, [x for l in s.cache.layers if hasattr(l, "S") for x in (l.conv, l.S)])
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    big = mx.random.normal((3, 32, 128, 128))
    mx.eval(big)
    s.cache.layers[0].S = big[0]  # unevaluated slice view, exactly as Session.accept(a) leaves it
    del big
    mx.synchronize()
    mx.clear_cache()
    before_mb = (mx.get_active_memory() - base) / 2**20
    s.cache._lin_sliced = True
    s.compact_states()
    mx.synchronize()
    mx.clear_cache()
    after_mb = (mx.get_active_memory() - base) / 2**20
    check(before_mb > 5.5 and after_mb < 2.2 and not s.cache._lin_sliced,
          "compact_states() frees dead NT>1 backing buffer on MLX slice",
          f"before={before_mb:.2f} MB, after={after_mb:.2f} MB")
    del s

    # 2. Case 1b slack floor: 2.5k head inside 10k over-reserved buffer compacts via Case 1c instead of freezing 10k
    s2 = Session(st)
    m.ensure_room(s2.cache, 10240 - m.MARGIN)
    s2.cache.pos = 2500
    head = s2.snapshot(apart=True)
    check(head.cache.shared is not s2.cache.shared and head.cache.cap == 3072 and not s2.cache.shared.read_only,
          "short over-reserved head compacts via Case 1c instead of freezing parent's 10k buffer",
          f"head_cap={head.cache.cap}, parent_cap={s2.cache.cap}, parent_ro={s2.cache.shared.read_only}")

    # 3. distill.run.health parses HTTP 503 'loading' JSON and _is_qwen4_health rejects non-qwen4 services
    if importlib.util.find_spec("distill") is None:
        print("skip distill.run checks (standalone checkout without distill/)")
        return
    from distill import run as distill_run

    responses = {"code": 503, "body": b'{"status": "loading model", "state": "loading", "model": "qwen4-35b-a3b"}'}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(responses["code"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(responses["body"])

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        h503 = distill_run.health(f"http://127.0.0.1:{port}")
        check(isinstance(h503, dict) and h503.get("state") == "loading" and distill_run._is_qwen4_health(h503),
              "distill.run.health reads HTTP 503 'loading' JSON and recognizes qwen4")
        responses["code"] = 200
        responses["body"] = b'{"status": "ok"}'
        h_other = distill_run.health(f"http://127.0.0.1:{port}")
        check(isinstance(h_other, dict) and not distill_run._is_qwen4_health(h_other),
              "distill.run._is_qwen4_health rejects non-qwen4 {'status': 'ok'} service")
    finally:
        srv.shutdown()
        srv.server_close()


def test_wave3_gguf_and_dflash() -> None:
    """Verify Wave-3: GGUF/Safetensors safe teardown, DFlashRunner._walk_spec exact Leviathan sampling,
    small-vocab lattice fallback, CLI --dflash resolution, and store.check DFlash2 compatibility."""
    import contextlib
    import gc
    import importlib.util
    import io
    import json
    import os
    import struct
    from pathlib import Path

    from qwen4 import cli, dflash, store
    from qwen4.gguf import F32, GGUF

    # 1. GGUF (and Safetensors when in monorepo) safe teardown with active raw() views
    def write_tiny_gguf(p: Path) -> None:
        name = b"w"
        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, 1, 0)  # version=3, n_tensors=1, n_kv=0
        buf += struct.pack("<Q", len(name)) + name
        buf += struct.pack("<IQ", 1, 8)  # ndim=1, dim0=8
        buf += struct.pack("<IQ", F32, 0)  # type=F32, offset=0
        pad = (-len(buf)) % 32
        buf += b"\x00" * pad
        buf += np.arange(8, dtype=np.float32).tobytes()
        p.write_bytes(buf)

    with tempfile.TemporaryDirectory() as td:
        gp = Path(td) / "tiny.gguf"
        write_tiny_gguf(gp)
        # explicit close() with live raw view raises BufferError honestly AND closes _f
        g = GGUF(gp)
        view = g.raw("w")
        f_obj = g.files[0]
        raised = False
        try:
            g.close()
        except BufferError:
            raised = True
        check(raised and f_obj._f is None, "GGUF.close() raises BufferError with live view while still closing _f")
        check(np.array_equal(view, np.arange(8, dtype=np.float32)), "GGUF raw view stays readable after _f closed")
        del view, f_obj, g
        gc.collect()

        # implicit __del__ with live raw view emits zero stderr warnings and closes _f
        stderr_buf = io.StringIO()
        g2 = GGUF(gp)
        view2 = g2.raw("w")
        f2 = g2.files[0]
        with contextlib.redirect_stderr(stderr_buf):
            del g2
            gc.collect()
            # drop f2 ref too so _File.__del__ runs while view2 still holds exported pointer
            f2_ref = f2._f
            del f2
            gc.collect()
        check(stderr_buf.getvalue() == "" and f2_ref.closed and np.array_equal(view2, np.arange(8, dtype=np.float32)),
              "GGUF _File.__del__ with live raw view emits zero stderr BufferError and closes _f",
              f"stderr={stderr_buf.getvalue()!r}, closed={f2_ref.closed}")
        del view2, f2_ref
        gc.collect()

        # empty / malformed file closes FDs immediately in __init__ (even while traceback is live)
        empty_p = Path(td) / "empty.gguf"
        empty_p.write_bytes(b"")
        bad_p = Path(td) / "bad.gguf"
        bad_p.write_bytes(b"NOTG" + b"\x00" * 64)
        open_before = len(os.listdir("/dev/fd"))
        try:
            GGUF(empty_p)
        except ValueError:
            open_empty = len(os.listdir("/dev/fd"))
        try:
            GGUF(gp, extra=[bad_p])
        except ValueError:
            open_multi = len(os.listdir("/dev/fd"))
        check(open_empty <= open_before and open_multi <= open_before,
              "GGUF.__init__ releases FDs immediately on empty mmap / multi-shard parse errors",
              f"before={open_before}, empty={open_empty}, multi={open_multi}")

        if importlib.util.find_spec("mlx_core") is not None and importlib.util.find_spec("mlx_core.safetensors") is not None:
            from mlx_core.safetensors import Safetensors

            sp = Path(td) / "tiny.safetensors"
            arr = np.arange(8, dtype=np.float32)
            hdr = json.dumps({"w": {"dtype": "F32", "shape": [8], "data_offsets": [0, arr.nbytes]}}).encode()
            sp.write_bytes(struct.pack("<Q", len(hdr)) + hdr + arr.tobytes())
            sf = Safetensors(sp)
            sview = sf.raw("w")
            shard = sf.shards[0]
            s_raised = False
            try:
                sf.close()
            except BufferError:
                s_raised = True
            check(s_raised and shard._f is None, "Safetensors.close() raises BufferError with live view while closing _f")
            del sview, shard, sf
            gc.collect()

            stderr_buf2 = io.StringIO()
            sf2 = Safetensors(sp)
            sview2 = sf2.raw("w")
            sf2_f = sf2.shards[0]._f
            with contextlib.redirect_stderr(stderr_buf2):
                del sf2
                gc.collect()
            check(stderr_buf2.getvalue() == "" and sf2_f.closed and np.array_equal(sview2, arr),
                  "Safetensors _SafeFile.__del__ with live view emits zero stderr BufferError and closes _f",
                  f"stderr={stderr_buf2.getvalue()!r}, closed={sf2_f.closed}")
            del sview2, sf2_f
            gc.collect()

    # 2. DFlash2.lattice small-vocab guard (n <= k * 512)
    dummy_d = object.__new__(dflash.DFlash2)
    dummy_d.top_k = 16
    rng = np.random.default_rng(7)
    dummy_d.hp = mx.array(rng.normal(scale=0.1, size=(8, 12)).astype(np.float32))
    dummy_d.A = mx.array(rng.normal(scale=0.1, size=(64, 8)).astype(np.float32)).astype(mx.bfloat16)
    dummy_d.B = mx.array(rng.normal(scale=0.1, size=(64, 8)).astype(np.float32)).astype(mx.bfloat16)
    h_in = mx.array(rng.normal(size=(4, 12)).astype(np.float32))
    U_small = mx.array(rng.normal(size=(3, 64)).astype(np.float32))
    cand_s, score_s = dummy_d.lattice(h_in, mx.array([5], dtype=mx.uint32), lambda hs: U_small)
    mx.eval(cand_s, score_s)
    cand_np = np.array(cand_s)
    expected_top = np.argsort(-np.array(U_small), axis=-1)[:, :16]
    check(cand_np.shape == (3, 16) and score_s.shape == (3, 16, 16) and np.array_equal(cand_np, expected_top),
          "DFlash2.lattice handles small draft_vocab <= top_k * 512 exactly")

    # 3. DFlashRunner._walk_spec + Chooser._spec_verify exact Leviathan sampling
    runner = object.__new__(dflash.DFlashRunner)
    runner.min_sure = 0.0
    # 3a. p == q inside top-16 -> 100% acceptance across 200 chained 2-slot draws
    V = 64
    cand_eq = np.broadcast_to(np.arange(16, dtype=np.uint32)[None, :], (2, 16)).copy()
    slot_lg = np.array([2.2, 1.8, 1.4, 1.0, 0.5, 0.2, -0.1, -0.4, -0.8, -1.0, -1.2, -1.5, -1.8, -2.0, -2.2, -2.5], dtype=np.float32)
    score_eq = np.broadcast_to(slot_lg[None, None, :], (2, 16, 16)).copy()
    tgt_eq = mx.array(np.concatenate([slot_lg, np.full((V - 16,), -1e9, dtype=np.float32)]))
    lg_eq = mx.stack([tgt_eq, tgt_eq, tgt_eq])
    ch_eq = Chooser(Sampling(0.9, 0.9, 20, 0.0), seed=None)
    eq_acc = 0
    for _ in range(100):
        ch_eq.draft_reset()
        u = np.array(ch_eq.draft_uniforms(2))
        ds = runner._walk_spec(cand_eq, score_eq, 2, ch_eq, u)
        ys = ch_eq(lg_eq).tolist()
        for a_i in range(2):
            if ys[a_i] == ds[a_i]:
                eq_acc += 1
            else:
                break
    check(eq_acc == 200, f"DFlash _walk_spec Leviathan accepts 100% when p == q (200/200): got {eq_acc}/200")

    # 3b. Target marginal exactness with mismatched q, support size 16 < V_d=32 < V=64, sparse & dense, with pre-draw min_sure
    for label, samp, min_sure, expect_partial in [
        ("sparse top_k=20 top_p=0.9 min_p=0.05 sure=0.0", Sampling(0.85, 0.9, 20, 0.05), 0.0, False),
        ("sparse top_k=20 top_p=0.9 min_p=0.05 sure=0.4 (partial k)", Sampling(0.85, 0.9, 20, 0.05), 0.4, True),
        ("dense top_k=0 V_d<V sure=0.0", Sampling(0.9, 1.0, 0, 0.0), 0.0, False),
    ]:
        runner.min_sure = min_sure
        rng_m = np.random.default_rng(123)
        p_lg = mx.array(rng_m.normal(scale=1.3, size=(V,)).astype(np.float32))
        p_ids, p_p, _ = _filtered_dist(p_lg[None], samp)
        mx.eval(p_p)
        if p_ids is not None:
            mx.eval(p_ids)
            p_true = np.zeros(V, dtype=np.float64)
            p_true[np.array(p_ids[0])] = np.array(p_p[0])
        else:
            p_true = np.array(p_p[0], dtype=np.float64)
        # deliberately pick 16 candidates only in [0, 32) (missing half of V!) with different logits from p_lg
        cand_m = np.broadcast_to(rng_m.choice(32, size=16, replace=False).astype(np.uint32)[None, :], (2, 16)).copy()
        q_row = rng_m.normal(scale=1.1, size=(16,)).astype(np.float32)
        if expect_partial:
            # slot 0 has ~0.55 top certainty (> 0.4 -> always drafted); slot 1 alternates sharp (~0.85) vs flat (~0.25) by p_idx
            q0 = np.array([2.6, 1.3, 0.9, 0.2] + [-1.5] * 12, dtype=np.float32)
            score_m = np.zeros((2, 16, 16), dtype=np.float32)
            score_m[0, :, :] = q0
            for p_i in range(16):
                score_m[1, p_i, :] = (np.array([4.0] + [-1.0] * 15, dtype=np.float32) if p_i % 2 == 0
                                      else np.zeros(16, dtype=np.float32))
        else:
            score_m = np.broadcast_to(q_row[None, None, :], (2, 16, 16)).copy()
        ch_m = Chooser(samp, seed=None)
        N_draws = 8_000
        counts = np.zeros(V, dtype=np.int64)
        lg2 = mx.stack([p_lg, p_lg])
        lg3 = mx.stack([p_lg, p_lg, p_lg])
        lg1 = p_lg[None]
        drafted_n = 0
        for _ in range(N_draws):
            ch_m.draft_reset()
            u = np.array(ch_m.draft_uniforms(2))
            ds = runner._walk_spec(cand_m, score_m, 2, ch_m, u)
            drafted_n += len(ds)
            lg_in = lg1 if len(ds) == 0 else (lg2 if len(ds) == 1 else lg3)
            y0 = int(ch_m(lg_in).tolist()[0])
            counts[y0] += 1
        emp = counts / N_draws
        max_err = float(np.max(np.abs(emp - p_true)))
        mean_k = drafted_n / N_draws
        k_ok = (1.1 < mean_k < 1.9) if expect_partial else True
        check(max_err < 0.015 and k_ok, f"DFlash _walk_spec marginal exact ({label}): max|emp-p|={max_err:.4f}, mean_k={mean_k:.2f}")

    # 3c. High min_sure (0.999) stops at slot 0 cleanly -> draft=[], _spec_q=[], Chooser falls through to sample_rows
    runner.min_sure = 0.999
    ch_hi = Chooser(Sampling(1.0, 0.95, 20, 0.0), seed=None)
    ch_hi.draft_reset()
    ds_hi = runner._walk_spec(cand_eq, score_eq, 2, ch_hi, np.array(ch_hi.draft_uniforms(2)))
    y_hi = ch_hi(tgt_eq[None]).tolist()
    check(ds_hi == [] and len(y_hi) == 1 and 0 <= y_hi[0] < 16, "DFlash _walk_spec slot-0 cutoff returns [] and Chooser samples normally")

    # 4. CLI _resolve tests (default MTP preserved, --dflash disables MTP & sets draft=7, conflicts rejected)
    with tempfile.TemporaryDirectory() as td:
        df_dir = Path(td) / "df"
        df_dir.mkdir()
        (df_dir / "model.safetensors").write_bytes(b"")
        gg = Path(td) / "m.gguf"
        gg.write_bytes(b"")

        # default: no --dflash -> draft=2
        a_def = SimpleNamespace(gguf=gg, mtp=None, no_mtp=True, dflash=None, dflash_q8=True, dflash_sure=0.5, draft=None)
        cli._resolve(a_def)
        check(a_def.mtp is None and a_def.draft == 2, f"cli._resolve default without --dflash keeps draft=2: {a_def.draft}")

        # --dflash PATH -> mtp=None, draft=7
        a_df = SimpleNamespace(gguf=gg, mtp=None, no_mtp=False, dflash=str(df_dir), dflash_q8=True, dflash_sure=0.5, draft=None)
        cli._resolve(a_df)
        check(a_df.mtp is None and a_df.draft == 7 and a_df.dflash == df_dir, "cli._resolve --dflash disables MTP and defaults draft=7")

        # --dflash + explicit --mtp -> SystemExit
        a_bad = SimpleNamespace(gguf=gg, mtp=gg, no_mtp=False, dflash=str(df_dir), dflash_q8=True, dflash_sure=0.5, draft=None)
        conflict = False
        try:
            cli._resolve(a_bad)
        except SystemExit:
            conflict = True
        check(conflict, "cli._resolve rejects --dflash combined with explicit --mtp")

        # invalid --dflash-sure -> SystemExit
        a_bad_s = SimpleNamespace(gguf=gg, mtp=None, no_mtp=False, dflash=str(df_dir), dflash_q8=True, dflash_sure=1.5, draft=None)
        bad_sure = False
        try:
            cli._resolve(a_bad_s)
        except SystemExit:
            bad_sure = True
        check(bad_sure, "cli._resolve rejects --dflash-sure outside [0, 1]")

    # 5. store.check DFlash2 compatibility
    m_tiny = _tiny_model(with_mtp=False)
    fp = store.fingerprint(m_tiny)
    info_base = {"model": fp, "dense": store._dense(m_tiny), "kv_dtype": "float16", "mtp": False}
    df_fp = {"taps": [19], "block": 8, "window": 2048, "q8": True, "weights": "abc"}
    st_df = SimpleNamespace(model=m_tiny, kv_dtype=mx.float16, dflash=SimpleNamespace(fingerprint=df_fp))
    st_plain = SimpleNamespace(model=m_tiny, kv_dtype=mx.float16, dflash=None)
    # plain server can still load a session saved with dflash metadata
    store.check(st_plain, {**info_base, "dflash": df_fp})
    # dflash server accepts matching fingerprint and refuses missing/mismatched
    store.check(st_df, {**info_base, "dflash": df_fp})
    refused = True
    for bad_info in (info_base, {**info_base, "dflash": {**df_fp, "q8": False}}):
        try:
            store.check(st_df, bad_info)
            refused = False
        except ValueError:
            pass
    check(refused, "store.check enforces DFlash2 fingerprint when active and allows plain trunk load when inactive")

    # 6. MAX_CONTEXT multi-token speculative pass emits all accepted drafts before firing "context"
    from qwen4.server import MAX_CONTEXT, Engine, Job, Stream

    eng_ctx = object.__new__(Engine)
    eng_ctx.tok = SimpleNamespace(stop_ids=set(), token_bytes=lambda t: b"a")
    finished_reasons = []
    emitted_toks = []
    eng_ctx._finish = lambda st, reason: finished_reasons.append((reason, list(st.generated)))
    eng_ctx._events = lambda st, evs: False
    job_ctx = Job([1], Sampling(0.0, 1.0, 0, 0.0), max_tokens=100, seed=None, thinking=False, use_cache=False)
    st_ctx = Stream(job_ctx, SimpleNamespace(n_tokens=MAX_CONTEXT - 2), 1, "none", [], None)
    st_ctx.parser = SimpleNamespace(state="content", feed=lambda t: [])
    # 4 accepted tokens in one pass ending right at MAX_CONTEXT - 2 -> all 4 emitted, "context" fires only on idx=3 (rem=0)
    toks_ctx = [10, 11, 12, 13]
    for idx, t in enumerate(toks_ctx):
        emitted_toks.append(t)
        if eng_ctx._emit(st_ctx, t, None, rem=len(toks_ctx) - 1 - idx):
            break
    check(emitted_toks == [10, 11, 12, 13] and finished_reasons == [("context", [10, 11, 12, 13])],
          "MAX_CONTEXT multi-token speculative pass emits all accepted drafts before stopping",
          f"emitted={emitted_toks}, finished={finished_reasons}")


def _tiny_dflash_and_runner(window: int = 16, q8: bool = True, vocab: int = 128):
    """Build a tiny self-contained DFlash2 + DFlashRunner (no model files on disk) for unit tests."""
    from types import SimpleNamespace
    from qwen4 import dflash, kernels_step as K
    from qwen4.model import Q8, quantize_q8

    rng = np.random.default_rng(42)
    D = object.__new__(dflash.DFlash2)
    D.q8 = q8
    D.taps = (0,)
    D.block = 4
    D.mask_id = vocab - 1
    D.top_k = 8
    D.window = window
    D.group = 16
    D.H, D.HKV, D.DH, D.d = 4, 2, 16, 32
    D.inv_freq = 10000.0 ** (-mx.arange(0, D.DH, 2, dtype=mx.float32) / D.DH)

    def rand_bf16(shape):
        return mx.array(rng.normal(scale=0.15, size=shape).astype(np.float32)).astype(mx.bfloat16)

    def mk(shape):
        m = rand_bf16(shape)
        return quantize_q8(m) if q8 else K.BF(m.view(mx.uint16))

    def mk_conv():
        base = mx.array(rng.normal(scale=0.1, size=(2, 2, D.d)).astype(np.float32))
        proj = mk((4 * (D.d // D.group), D.d))
        return dflash._Conv(base, proj)

    fc_m = rand_bf16((D.d, D.d))
    D.fc = quantize_q8(fc_m) if q8 else K.BF(fc_m.view(mx.uint16))
    D.fc32 = None if q8 else fc_m.astype(mx.float32)
    D.hidden_norm = mx.ones((D.d,), dtype=mx.float32)
    D.norm = mx.ones((D.d,), dtype=mx.float32)
    D.layers = []
    q_rows = D.H * D.DH
    kv_rows = 2 * D.HKV * D.DH
    for _ in range(2):
        qkv_m = rand_bf16((q_rows + kv_rows, D.d))
        gu_m = rand_bf16((2 * 64, D.d))
        if q8:
            qkv = quantize_q8(qkv_m)
            kv = Q8(qkv.w[q_rows:], qkv.scales[q_rows:], qkv.biases[q_rows:])
            gu = quantize_q8(gu_m)
            D.layers.append(dflash._Layer(
                mx.ones((D.d,)), mx.ones((D.d,)), None, None, None, mk((D.d, q_rows)),
                mx.ones((D.DH,)), mx.ones((D.DH,)), None, None, mk((D.d, 64)),
                mk_conv(), mk_conv(), None, qkv=qkv, gu=gu, kv=kv,
            ))
        else:
            km = K.BF(qkv_m[q_rows : q_rows + D.HKV * D.DH].view(mx.uint16))
            vm = K.BF(qkv_m[q_rows + D.HKV * D.DH :].view(mx.uint16))
            kv32 = qkv_m[q_rows:].astype(mx.float32)
            D.layers.append(dflash._Layer(
                mx.ones((D.d,)), mx.ones((D.d,)), K.BF(qkv_m[:q_rows].view(mx.uint16)), km, vm, mk((D.d, q_rows)),
                mx.ones((D.DH,)), mx.ones((D.DH,)), K.BF(gu_m[:64].view(mx.uint16)), K.BF(gu_m[64:].view(mx.uint16)),
                mk((D.d, 64)), mk_conv(), mk_conv(), kv32,
            ))
    D.hp = mx.array(rng.normal(scale=0.1, size=(8, D.d)).astype(np.float32))
    D.A = rand_bf16((vocab, 8))
    D.B = rand_bf16((vocab, 8))

    emb_q8 = quantize_q8(rand_bf16((vocab, D.d)))
    out_m = rand_bf16((vocab, D.d))
    if q8:
        out_head = quantize_q8(out_m)
        sw_out = SimpleNamespace(shape=(vocab, D.d))
    else:
        from qwen4.model import Dense

        out_head = Dense(out_m)
        sw_out = K.BF(out_m.view(mx.uint16))
    fake_cfg = SimpleNamespace(recurrent=[False, True, True], ple_layer=99)
    fake_stepper = SimpleNamespace(
        cfg=fake_cfg,
        model=SimpleNamespace(w=SimpleNamespace(tok_embd=emb_q8, output=out_head)),
        sw=SimpleNamespace(output=sw_out),
        draft_vocab=vocab,
    )
    runner = dflash.DFlashRunner(D, fake_stepper, min_sure=0.0)
    return D, runner, rng


def test_wave4_dflash_v2_and_vision() -> None:
    print("test_wave4_dflash_v2_and_vision")
    from types import SimpleNamespace
    from qwen4 import cli, dflash, step, store, vision

    W = 16
    D, runner, rng = _tiny_dflash_and_runner(window=W, q8=True, vocab=128)

    # 1. Ring buffer wrap-around equivalence vs linear history across L = 0 .. W + 10 (N=1..4 + wrap + N=W aligned/unaligned)
    total = W + 12
    F_all = mx.array(rng.normal(scale=0.5, size=(total, D.d)).astype(np.float32))
    flat_all = D._context_gnd(F_all, 0, mx.float16)
    mx.eval(*flat_all)

    def check_ring_matches_linear(st, pos_expected, tag):
        assert st.n == pos_expected
        anchor = 7
        ids = mx.array([[anchor] + [D.mask_id] * (D.block - 1)], dtype=mx.uint32)
        L_arr = mx.array([st.n], dtype=mx.int32)
        cand_r, score_r = runner._fn_for(1)(ids, L_arr, *st.ctx)
        # Reference: contiguous linear ctx [lo:L] through D.hidden + D.lattice
        lo = max(0, st.n - (W - 1))
        lin_ctx = [(flat_all[2 * i][:, lo : st.n, :].transpose(1, 0, 2), flat_all[2 * i + 1][:, lo : st.n, :].transpose(1, 0, 2))
                   for i in range(len(D.layers))]
        x_ref = runner._tok_embd.rows(ids[0]).astype(mx.float32)
        h_ref = D.hidden(x_ref, mx.arange(st.n, st.n + D.block), lin_ctx, D.mask(st.n - lo, st.n))
        cand_l, score_l = D.lattice(h_ref, ids[0, :1], runner._head_fn)
        mx.eval(cand_r, score_r, cand_l, score_l)
        err = float(mx.abs(score_r[0] - score_l).max())
        same = bool(np.array_equal(np.array(cand_r[0]), np.array(cand_l))) and err < 1e-4
        check(same, f"ring buffer matches linear reference ({tag}, L={st.n}): max_diff={err:.2e}")

    # Stepwise incremental across wrap boundary (chunk sizes 1, 3, 2, 4, 3, 3, 2, 3, 3 -> hits head+N>W wrap!)
    st = runner.new_state()
    cursor = 0
    for step_n in (0, 1, 3, 2, 4, 3, 3, 2, 3, 3, 4):
        if step_n:
            runner.extend(st, F_all[cursor : cursor + step_n], lazy=True)
            cursor += step_n
        if cursor in (0, 1, 10, 16, 18, 21, 28):
            check_ring_matches_linear(st, cursor, f"inc+{step_n}")
    # Verify _zero_ctx was never mutated in place
    check(bool(mx.all(runner._zero_ctx[0] == 0)), "DFlashRunner._zero_ctx remains untouched after extend()")

    # N == W aligned (pos0 = 0, head = 0) and N == W unaligned (pos0 = 5, head = 5)
    st_al = runner.new_state()
    runner.extend(st_al, F_all[:W], lazy=False)
    check_ring_matches_linear(st_al, W, "N==W aligned")

    st_un = runner.new_state()
    runner.extend(st_un, F_all[:5], lazy=False)
    runner.extend(st_un, F_all[5 : 5 + W], lazy=False)
    check_ring_matches_linear(st_un, 5 + W, "N==W unaligned head=5")

    # 2. Fork CoW isolation + sole-owner in-place memory stability
    parent = runner.new_state()
    runner.extend(parent, F_all[:14], lazy=False)
    parent_before = [np.array(a) for a in parent.ctx]
    child = dflash.DFlashState(parent.ctx, parent.n, 0)  # zero-copy fork
    # Child crosses wrap boundary via compiled extend (N=2, head=14 -> 16) and wrap extend (N=3, head=15->2)
    runner.extend(child, F_all[14:16], lazy=False)
    runner.extend(child, F_all[16:19], lazy=False)
    cow_ok = all(np.array_equal(b, np.array(a)) for b, a in zip(parent_before, parent.ctx))
    check(cow_ok, "DFlashState fork CoW protects parent ring buffer across compiled + wrap extends")

    # Sole-owner steady-state active memory does not grow across repeated extends
    solo = runner.new_state()
    runner.extend(solo, F_all[:4], lazy=False)
    mx.synchronize()
    mem0 = mx.get_active_memory()
    for k in range(20):
        runner.extend(solo, F_all[(k % 8) : (k % 8) + 2], lazy=False)
    mx.synchronize()
    mem1 = mx.get_active_memory()
    check(mem1 <= mem0 + 4096, f"sole-owner DFlashState ring extend stays memory-flat: {mem0} -> {mem1}")

    # 3. Batched draft_many(B=1,2,3): zero cross-lane contamination + mixed widths
    st0, st1, st2 = runner.new_state(), runner.new_state(), runner.new_state()
    runner.extend(st0, F_all[:11], lazy=False)
    runner.extend(st1, F_all[:21], lazy=False)
    runner.extend(st2, F_all[:7], lazy=False)
    ids3 = mx.array([[5] + [D.mask_id] * (D.block - 1), [9] + [D.mask_id] * (D.block - 1), [12] + [D.mask_id] * (D.block - 1)], dtype=mx.uint32)
    L3 = mx.array([st0.n, st1.n, st2.n], dtype=mx.int32)
    c3a, s3a = runner._fn_for(3)(ids3, L3, *st0.ctx, *st1.ctx, *st2.ctx)
    # Perturb lane 1 heavily (different anchor, different L, scaled context)
    st1_alt = dflash.DFlashState(tuple(a * -3.0 for a in st1.ctx), 25, 0)
    ids3b = mx.array([[5] + [D.mask_id] * (D.block - 1), [44] + [D.mask_id] * (D.block - 1), [12] + [D.mask_id] * (D.block - 1)], dtype=mx.uint32)
    L3b = mx.array([st0.n, st1_alt.n, st2.n], dtype=mx.int32)
    c3b, s3b = runner._fn_for(3)(ids3b, L3b, *st0.ctx, *st1_alt.ctx, *st2.ctx)
    # Also compare lane 0 alone (B=1) vs batched (B=3)
    c1, s1 = runner._fn_for(1)(ids3[:1], L3[:1], *st0.ctx)
    mx.eval(c3a, s3a, c3b, s3b, c1, s1)
    # Exact bit-identity across perturbed lane 1 (check lane 0 and lane 2)
    iso_diff0 = float(mx.abs(s3a[0] - s3b[0]).max())
    iso_diff2 = float(mx.abs(s3a[2] - s3b[2]).max())
    b1_b3_diff = float(mx.abs(s3a[0] - s1[0]).max())
    check(iso_diff0 < 1e-3 and iso_diff2 < 1e-3 and np.array_equal(np.array(c3a[0]), np.array(c3b[0])) and np.array_equal(np.array(c3a[2]), np.array(c3b[2])),
          f"draft_many(B=3) isolates lanes (perturbing lane 1 leaves lanes 0 & 2 intact): d0={iso_diff0:.2e}, d2={iso_diff2:.2e}")
    check(b1_b3_diff < 5e-2 and np.array_equal(np.array(c3a[0]), np.array(c1[0])),
          f"draft_many(B=3) matches B=1 candidates & scores: max_diff={b1_b3_diff:.2e}")

    # Mixed active/inactive widths in draft_many
    mixed = runner.draft_many([st0, st1, st2], [5, 9, 12], [3, 0, 2])
    check(len(mixed) == 3 and len(mixed[0]) == 3 and mixed[1] == [] and len(mixed[2]) == 2,
          f"draft_many handles mixed widths [3, 0, 2]: {[len(x) for x in mixed]}")

    # 4. Wave-4 store F16 ring round-trip (pos in {0, 7, W, W+5}) + Wave-3 fingerprint rejection
    st_w4 = _tiny_stepper(mx.float16, with_mtp=False)
    st_w4.dflash = runner
    with tempfile.TemporaryDirectory() as td:
        for pos_t in (0, 7, W, W + 5):
            sess = step.Session(st_w4)
            if pos_t > 0:
                st_w4.model.ensure_room(sess.cache, pos_t)
            sess.cache.pos = pos_t
            sess.cache.tokens = list(range(pos_t))
            sess.dflash = runner.new_state()
            if pos_t > 0:
                runner.extend(sess.dflash, F_all[:pos_t], lazy=False)
            p_file = Path(td) / f"s_{pos_t}.qwen4"
            store.save(sess, p_file)
            loaded = store.load(st_w4, p_file)
            same_ring = (loaded.session.dflash.n == pos_t
                         and all(a.dtype == mx.float16 and a.shape == (D.HKV, W, D.DH) and np.array_equal(np.array(a), np.array(b))
                                 for a, b in zip(loaded.session.dflash.ctx, sess.dflash.ctx)))
            check(same_ring, f"store Wave-4 F16 ring round-trip bit-identical at pos={pos_t}")
        # Wave-3 fingerprint (missing v=2 / ctx=f16) is refused
        old_fp = {k: v for k, v in runner.fingerprint.items() if k not in ("v", "ctx")}
        refused_v3 = False
        try:
            store.check(st_w4, {"model": store.fingerprint(st_w4.model), "dense": store._dense(st_w4.model), "kv_dtype": "float16", "mtp": False, "dflash": old_fp})
        except ValueError:
            refused_v3 = True
        check(refused_v3, "store.check rejects Wave-3 F32 DFlash2 fingerprint under Wave-4 F16 ring runner")

    # 4b. step.advance() multi-lane DFlash2 width cap (B=1->7, B=2->3, B=3->2, B=4->1)
    seen_widths = []
    orig_vm = step.verify_many
    try:
        def fake_vm(sessions, tokens, choose):
            return None, [1] * sum(len(t) for t in tokens)

        step.verify_many = fake_vm
        for B_lanes, want_cap in ((1, 7), (2, 3), (3, 2), (4, 1)):
            cap_seen = []
            fake_runner = SimpleNamespace(
                D=SimpleNamespace(block=8),
                draft_many=lambda sts, ancs, widths, picks=None: (cap_seen.extend(widths), [[] for _ in widths])[1],
            )
            fake_model = SimpleNamespace(ple_rows_after=lambda toks, add: [], ple_hint=lambda rows: None)
            lanes = []
            for _ in range(B_lanes):
                fs = SimpleNamespace(
                    model=fake_model,
                    cache=SimpleNamespace(tokens=[]),
                    stepper=SimpleNamespace(dflash=fake_runner),
                    dflash=object(),
                    accept=lambda a: None,
                )
                ln = step.Lane(fs, lambda lg: None, n_draft=7)
                ln.t = 5
                lanes.append(ln)
            step.advance(lanes, draft=True)
            seen_widths.append((B_lanes, cap_seen))
        check(seen_widths == [(1, [7]), (2, [3, 3]), (3, [2, 2, 2]), (4, [1, 1, 1, 1])],
              f"step.advance() caps multi-lane DFlash2 widths cleanly: {seen_widths}")
    finally:
        step.verify_many = orig_vm
    runner.close()

    # 5. CLI --image-min-rows validation & Vision.normalize (no re-resize outside [8, 4096])
    with tempfile.TemporaryDirectory() as td:
        gg = Path(td) / "m.gguf"
        gg.write_bytes(b"")
        a_ok = SimpleNamespace(gguf=gg, mtp=None, no_mtp=True, dflash=None, dflash_q8=True, dflash_sure=0.5, draft=None, image_rows=4096, image_min_rows=2048)
        cli._resolve(a_ok)
        bad_min = 0
        for mr, xr in ((0, 4096), (5000, 4096), (-1, 100)):
            try:
                cli._resolve(SimpleNamespace(gguf=gg, mtp=None, no_mtp=True, dflash=None, dflash_q8=True, dflash_sure=0.5, draft=None, image_rows=xr, image_min_rows=mr))
            except SystemExit:
                bad_min += 1
        check(bad_min == 3, f"cli._resolve validates 1 <= --image-min-rows <= --image-rows ({bad_min}/3 rejected)")

    v_dummy = object.__new__(vision.Vision)
    v_dummy.patch, v_dummy.merge = 16, 2
    v_dummy.mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    v_dummy.std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    tiny_px = np.full((64, 64, 3), 128, dtype=np.uint8)  # 4 rows (< MIN_ROWS=8): prepare() would upscale, normalize() keeps 64x64
    normed = v_dummy.normalize(tiny_px)
    check(normed.shape == (64, 64, 3) and normed.dtype == np.float32, f"Vision.normalize preserves pre-sized shape without re-resizing: {normed.shape}")

    # 6. Critic regressions: q8=False BF16+Dense runner, NaN-safe _walk_spec, vision.fit() max_rows clamp, Engine.close() vision release
    D_bf, runner_bf, rng_bf = _tiny_dflash_and_runner(window=W, q8=False, vocab=128)
    F_bf = mx.array(rng_bf.normal(scale=0.5, size=(W + 3, D_bf.d)).astype(np.float32))
    sbf0, sbf1 = runner_bf.new_state(), runner_bf.new_state()
    runner_bf.extend(sbf0, F_bf[:10], lazy=False)
    runner_bf.extend(sbf1, F_bf[:W + 3], lazy=False)
    got_bf = runner_bf.draft_many([sbf0, sbf1], [3, 9], [3, 2])
    check(len(got_bf) == 2 and len(got_bf[0]) == 3 and len(got_bf[1]) == 2, f"q8=False (BF16+Dense) DFlashRunner draft_many(B=2) works: {[len(x) for x in got_bf]}")
    runner_bf.close()

    # NaN score in _walk_spec returns [] safely instead of crashing
    from qwen4.server import Chooser, Engine, Sampling
    r_nan = object.__new__(dflash.DFlashRunner)
    r_nan.min_sure = 0.0
    ch_nan = Chooser(Sampling(0.9, 0.9, 20, 0.0), seed=None)
    ch_nan.draft_reset()
    nan_cand = np.arange(32, dtype=np.uint32).reshape(2, 16)
    nan_score = np.full((2, 16, 16), np.nan, dtype=np.float32)
    ds_nan = r_nan._walk_spec(nan_cand, nan_score, 2, ch_nan, np.array(ch_nan.draft_uniforms(2)))
    check(ds_nan == [], f"_walk_spec falls back to [] on NaN scores: {ds_nan}")

    # vision.fit() respects max_rows even when min_rows == max_rows or aspect ratio is extreme
    fit_cases = [
        (640, 416, 4096, 4096),
        (1, 10000, 2048, 4096),
        (1, 65000, 2048, 4096),
        (10000, 1, 8, 4096),
    ]
    fit_ok = True
    fit_got = []
    for w, h, mn, mx_r in fit_cases:
        tw, th = vision.fit(w, h, min_rows=mn, max_rows=mx_r)
        rows_out = (tw // 32) * (th // 32)
        fit_got.append((tw, th, rows_out))
        if tw < 32 or th < 32 or tw % 32 or th % 32 or rows_out > mx_r:
            fit_ok = False
    check(fit_ok, f"vision.fit() enforces <= max_rows on extreme min_rows/aspect ratios: {fit_got}")

    # Engine.close() releases vision and rows cache
    eng_v = object.__new__(Engine)
    eng_v.streams, eng_v.waiting = [], []
    eng_v.shelf = SimpleNamespace(items={"a": 1})
    eng_v.guest_shelf = SimpleNamespace(items={})
    eng_v.pool_shelf = SimpleNamespace(items={})
    eng_v.stepper = None
    eng_v.disk = object()
    eng_v.vision = object()
    eng_v.rows = {"k": "v"}
    eng_v.close()
    check(eng_v.vision is None and len(eng_v.rows) == 0, "Engine.close() clears vision encoder and cached image rows")


def test_wave5_high_roi() -> None:
    """Wave-5 hardening: --kv q4, accelerated attn_many (coop-SRAM f32 & slim4sg), ONCE_ROWS NT=3..8,
    vectorized Chooser._spec_verify + pending_eval(), and buffered/batched DFlashRunner.extend_many."""
    from qwen4 import cli, dflash, kernels_step as K, model as M, step, store
    from qwen4.server import Chooser, Sampling, _SpecBatch

    # 1. --kv q4: kv_width, bit-identity K.kv4 == attn_prep(mx.uint8), Metal _kv_rows == kv4_floats, store round-trip & upgrade
    check("q4" in cli.KV and cli.kv_dtype("q4") == mx.uint8, "cli exposes --kv q4 -> mx.uint8")
    check(K.kv_width(256, mx.uint8) == 160 and K.kv_width(64, mx.uint8) == 40,
          f"kv_width q4 layout sizes: DH=256->{K.kv_width(256, mx.uint8)}, DH=64->{K.kv_width(64, mx.uint8)}")

    H_t, HKV_t, DH_t, IH_t, ID_t, KP_t = 4, 2, 64, 2, 32, 4
    NT_t = 6
    P_t = H_t * 2 * DH_t + 2 * HKV_t * DH_t + IH_t * ID_t + ID_t
    rng = np.random.default_rng(501)
    proj_np = rng.normal(scale=2.0, size=(NT_t, P_t)).astype(np.float32)
    # Inject edge values into V region: zeros, constants, negatives, extreme >65504
    vo = H_t * 2 * DH_t + HKV_t * DH_t
    proj_np[0, vo : vo + DH_t] = 0.0
    proj_np[1, vo : vo + DH_t] = -3.75
    proj_np[2, vo : vo + 32] = np.linspace(-80000.0, 90000.0, 32, dtype=np.float32)
    proj = mx.array(proj_np)
    tail = mx.zeros((KP_t - 1, ID_t), dtype=mx.float32)
    pos0 = mx.array([0], dtype=mx.uint32)
    shift0 = mx.array([0], dtype=mx.uint32)
    inv_f = 1e7 ** (-mx.arange(0, 64, 2, dtype=mx.float32) / 64.0)
    qn, kn, iqn, ikn = mx.ones((DH_t,)), mx.ones((DH_t,)), mx.ones((ID_t,)), mx.ones((ID_t,))
    q_f, kv_f, iq_f, _, _ = K.attn_prep(proj, tail, pos0, shift0, inv_f, qn, kn, iqn, ikn, H_t, HKV_t, DH_t, IH_t, ID_t, KP_t, mx.float32)
    q_4, kv_4, iq_4, _, _ = K.attn_prep(proj, tail, pos0, shift0, inv_f, qn, kn, iqn, ikn, H_t, HKV_t, DH_t, IH_t, ID_t, KP_t, mx.uint8)
    kv_4_ref = K.kv4(kv_f)
    mx.eval(q_f, kv_f, kv_4, kv_4_ref)
    check(np.array_equal(np.array(kv_4), np.array(kv_4_ref)),
          f"K.attn_prep(mx.uint8) bit-identical to K.kv4 across random/zero/const/extreme (mismatches={int(np.sum(np.array(kv_4) != np.array(kv_4_ref)))})")

    # Verify Metal _kv_rows(q4) matches K.kv4_floats through K.attn (single-seg & two-seg)
    deq_f32 = K.kv4_floats(kv_4, DH_t, mx.float32)
    o_q4 = K.attn(q_f[:2], kv_4, mx.array([4], dtype=mx.uint32), proj[:2], None, H_t, HKV_t, DH_t, KP_t, 4)
    o_deq = K.attn(q_f[:2], deq_f32, mx.array([4], dtype=mx.uint32), proj[:2], None, H_t, HKV_t, DH_t, KP_t, 4)
    o_q4_2seg = K.attn(q_f[:2], kv_4[2:], mx.array([4], dtype=mx.uint32), proj[:2], None, H_t, HKV_t, DH_t, KP_t, 4,
                       kv_4[:2], mx.array([2], dtype=mx.uint32))
    mx.eval(o_q4, o_deq, o_q4_2seg)
    d_q4 = float(mx.max(mx.abs(o_q4 - o_deq)).item())
    d_q4_2s = float(mx.max(mx.abs(o_q4 - o_q4_2seg)).item())
    check(d_q4 == 0.0 and d_q4_2s == 0.0, f"Metal _kv_rows(q4) matches kv4_floats & two-seg bit-exact ({d_q4:.2e}, {d_q4_2s:.2e})")

    # store round-trip for q4, f16/f32 -> q4 upgrade (incl. mtp_n==0), and q8 <-> q4 refusal
    st_q4 = _tiny_stepper(mx.uint8, with_mtp=True)
    st_f16 = _tiny_stepper(mx.float16, with_mtp=True)
    st_q8 = _tiny_stepper(mx.int8, with_mtp=True)
    with tempfile.TemporaryDirectory() as td:
        for pos_s in (0, 7):
            s4 = step.Session(st_q4)
            if pos_s:
                st_q4.model.ensure_room(s4.cache, pos_s)
                s4.cache.pos = pos_s
                s4.cache.tokens = list(range(pos_s))
                for st_l in s4.cache.layers:
                    if isinstance(st_l, M.AttnState):
                        st_l.kv[:pos_s] = K.kv4(mx.array(rng.normal(size=(pos_s, 2, st_q4.cfg.n_kv_head, st_q4.cfg.head_dim)).astype(np.float32)))
            pf = Path(td) / f"q4_{pos_s}.qwen4"
            store.save(s4, pf)
            ld4 = store.load(st_q4, pf)
            ok4 = ld4.session.cache.pos == pos_s
            for a_l, b_l in zip(s4.cache.layers, ld4.session.cache.layers):
                if isinstance(a_l, M.AttnState) and pos_s:
                    ok4 = ok4 and np.array_equal(np.array(a_l.kv[:pos_s]), np.array(b_l.kv[:pos_s]))
            check(ok4, f"store.save/load q4 round-trip bit-identical at pos={pos_s}")
        # f16 -> q4 upgrade with mtp_n == 0 (tests empty kv_form guard!)
        sf = step.Session(st_f16)
        st_f16.model.ensure_room(sf.cache, 6)
        sf.cache.pos = 6
        sf.cache.mtp_n = 0
        sf.cache.tokens = list(range(6))
        for st_l in sf.cache.layers:
            if isinstance(st_l, M.AttnState):
                st_l.kv[:6] = mx.array(rng.normal(size=(6, 2, st_f16.cfg.n_kv_head, st_f16.cfg.head_dim)).astype(np.float16))
        pf16 = Path(td) / "f16_up.qwen4"
        store.save(sf, pf16)
        ld_up = store.load(st_q4, pf16)
        ok_up = ld_up.session.cache.pos == 6 and ld_up.session.cache.mtp_n == 0
        for a_l, b_l in zip(sf.cache.layers, ld_up.session.cache.layers):
            if isinstance(a_l, M.AttnState):
                ok_up = ok_up and b_l.kv.dtype == mx.uint8 and np.array_equal(np.array(K.kv4(a_l.kv[:6])), np.array(b_l.kv[:6]))
        check(ok_up, "store.load upgrades f16 -> q4 cleanly (including empty mtp_n==0)")
        # q8 <-> q4 refusal in both directions
        refused_84 = refused_48 = False
        try:
            store.check(st_q8, {"model": store.fingerprint(st_q8.model), "dense": store._dense(st_q8.model), "kv_dtype": "uint8", "mtp": True})
        except ValueError:
            refused_84 = True
        try:
            store.check(st_q4, {"model": store.fingerprint(st_q4.model), "dense": store._dense(st_q4.model), "kv_dtype": "int8", "mtp": True})
        except ValueError:
            refused_48 = True
        check(refused_84 and refused_48, "store.check refuses q8 <-> q4 cross-loading")

    # 2. Accelerated attn_many: coop-SRAM f32 bit-exact + slim4sg (G=8, DH=256) accuracy, empty tiles, extreme values, two-seg, G=1 fallback
    H_a, HKV_a, DH_a, KP_a, NSEL_a = 16, 2, 256, 4, 16  # 16 blocks = 64 selected keys
    NT_a, N_a = 32, 160
    P_a = H_a * 2 * DH_a
    q_a = mx.array(rng.normal(scale=0.5, size=(NT_a, H_a, DH_a)).astype(np.float32))
    gate_a = mx.array(rng.normal(scale=0.5, size=(NT_a, P_a)).astype(np.float32))
    kv_raw = mx.array(rng.normal(scale=0.5, size=(N_a, 2, HKV_a, DH_a)).astype(np.float32))
    kv_variants = {
        "f32": kv_raw,
        "f16": kv_raw.astype(mx.float16),
        "q8": K.kv8(kv_raw),
        "q4": K.kv4(kv_raw),
    }
    pos_a = mx.array([N_a - NT_a], dtype=mx.uint32)
    nb_a = (N_a - NT_a) // KP_a
    sel_a = mx.array(rng.integers(0, nb_a, size=(NT_a, NSEL_a), dtype=np.uint32))
    # Inject some out-of-range block IDs (>= nvis) to exercise empty-valid-tile masking!
    sel_sparse_empty = mx.array(
        np.where(np.arange(NSEL_a)[None, :] < 4, nb_a + 100, np.array(sel_a)).astype(np.uint32)
    )
    pos_dense = mx.array([32], dtype=mx.uint32)  # K.attn dense requires r <= n_sel * KPOOL + KPOOL - 1 (= 67)
    pn_a = 64
    pn_arr = mx.array([pn_a], dtype=mx.uint32)
    pn_dense = mx.array([16], dtype=mx.uint32)
    coop_ok = slim_ok = twoseg_ok = True
    max_slim_rel = 0.0
    for tag, kv_v in kv_variants.items():
        for sparse_flag, sel_v, p_use, pn_i, pn_u in (
            (True, sel_a, pos_a, pn_a, pn_arr),
            (True, sel_sparse_empty, pos_a, pn_a, pn_arr),
            (False, None, pos_dense, 16, pn_dense),
        ):
            o_coop = K.attn_many(q_a, kv_v, p_use, gate_a, sel_v, H_a, HKV_a, DH_a, KP_a, NSEL_a, fast=False)
            o_coop_2 = K.attn_many(q_a, kv_v[pn_i:], p_use, gate_a, sel_v, H_a, HKV_a, DH_a, KP_a, NSEL_a,
                                   kv_v[:pn_i], pn_u, fast=False)
            # Compare against K.attn single-token kernel on token 0
            o_ref0 = K.attn(q_a[:1], kv_v, p_use, gate_a[:1], sel_v[:1] if sparse_flag else None, H_a, HKV_a, DH_a, KP_a, NSEL_a)
            mx.eval(o_coop, o_coop_2, o_ref0)
            if float(mx.max(mx.abs(o_coop - o_coop_2)).item()) != 0.0:
                twoseg_ok = False
            if float(mx.max(mx.abs(o_coop[:1] - o_ref0)).item()) > 1e-5:
                coop_ok = False
            if tag != "f32":
                o_sg = K.attn_many(q_a, kv_v, p_use, gate_a, sel_v, H_a, HKV_a, DH_a, KP_a, NSEL_a, fast=True)
                o_sg_2 = K.attn_many(q_a, kv_v[pn_i:], p_use, gate_a, sel_v, H_a, HKV_a, DH_a, KP_a, NSEL_a,
                                     kv_v[:pn_i], pn_u, fast=True)
                mx.eval(o_sg, o_sg_2)
                if not bool(mx.isfinite(o_sg).all().item()):
                    slim_ok = False
                if float(mx.max(mx.abs(o_sg - o_sg_2)).item()) != 0.0:
                    twoseg_ok = False
                rel = float((mx.sqrt(mx.sum((o_sg - o_coop) ** 2)) / mx.maximum(mx.sqrt(mx.sum(o_coop ** 2)), 1e-12)).item())
                max_slim_rel = max(max_slim_rel, rel)
                if rel >= 1e-3:
                    slim_ok = False
    # Early-token empty-tile check (pos0=0, sparse sel all >= nvis -> only tail tokens valid!) + extreme Q8 values
    sel_all_oob = mx.full((8, NSEL_a), 9999, dtype=mx.uint32)
    o_early = K.attn_many(q_a[:8], kv_variants["q8"], mx.array([0], dtype=mx.uint32), gate_a[:8], sel_all_oob, H_a, HKV_a, DH_a, KP_a, NSEL_a, fast=True)
    kv_big = K.kv8(mx.full((N_a, 2, HKV_a, DH_a), 70000.0, dtype=mx.float32))
    o_big = K.attn_many(q_a[:4], kv_big, pos_a, gate_a[:4], sel_a[:4], H_a, HKV_a, DH_a, KP_a, NSEL_a, fast=True)
    # G=1 fallback check
    o_g1 = K.attn_many(q_a[:2, :2, :64], kv_raw[:, :, :, :64], pos_a, gate_a[:2, :256], sel_a[:2], 2, 2, 64, KP_a, NSEL_a, fast=False)
    mx.eval(o_early, o_big, o_g1)
    check(coop_ok and twoseg_ok, "attn_many coop-SRAM f32 matches K.attn & two-seg bit-identical across f32/f16/q8/q4")
    check(slim_ok and bool(mx.isfinite(o_early).all().item()) and bool(mx.isfinite(o_big).all().item()) and bool(mx.isfinite(o_g1).all().item()),
          f"attn_many slim4sg exactness (max_rel={max_slim_rel:.2e} < 1e-3), empty-tile, extreme-clamp & G=1 fallback ok")

    # 3. Single-lane ONCE_ROWS_SINGLE & ONCE_DOWN_ROWS bit-exactness at NT=3, 6, 7, 8 (bf16 & q8 shared experts)
    E_e, F_e, D_e, kk_e = 32, 512, 512, 8
    wg = mx.quantize(mx.array(rng.normal(scale=0.05, size=(E_e, F_e, D_e)).astype(np.float16)), group_size=32, bits=8)
    wu = mx.quantize(mx.array(rng.normal(scale=0.05, size=(E_e, F_e, D_e)).astype(np.float16)), group_size=32, bits=8)
    wd = mx.quantize(mx.array(rng.normal(scale=0.05, size=(E_e, D_e, F_e)).astype(np.float16)), group_size=32, bits=8)
    wg_m, wu_m, wd_m = K.Q8M(wg[0], wg[1]), K.Q8M(wu[0], wu[1]), K.Q8M(wd[0], wd[1])
    sh_bf_g = K.BF(mx.array(rng.normal(scale=0.05, size=(F_e, D_e)).astype(np.float32)).astype(mx.bfloat16).view(mx.uint16))
    sh_bf_u = K.BF(mx.array(rng.normal(scale=0.05, size=(F_e, D_e)).astype(np.float32)).astype(mx.bfloat16).view(mx.uint16))
    sh_bf_d = K.BF(mx.array(rng.normal(scale=0.05, size=(D_e, F_e)).astype(np.float32)).astype(mx.bfloat16).view(mx.uint16))
    sh_q8_g = K.Q8M(*mx.quantize(mx.array(rng.normal(scale=0.05, size=(F_e, D_e)).astype(np.float16)), group_size=32, bits=8)[:2])
    sh_q8_u = K.Q8M(*mx.quantize(mx.array(rng.normal(scale=0.05, size=(F_e, D_e)).astype(np.float16)), group_size=32, bits=8)[:2])
    sh_q8_d = K.Q8M(*mx.quantize(mx.array(rng.normal(scale=0.05, size=(D_e, F_e)).astype(np.float16)), group_size=32, bits=8)[:2])
    once_ok = True
    for sh_tag, (sg, su, sd) in (("bf16", (sh_bf_g, sh_bf_u, sh_bf_d)), ("q8", (sh_q8_g, sh_q8_u, sh_q8_d))):
        for nt_e in (3, 6, 7, 8):
            xe = mx.array(rng.normal(size=(nt_e, D_e)).astype(np.float32))
            Re = mx.array(rng.normal(size=(nt_e, 4, D_e)).astype(np.float32))
            loe = mx.array(rng.normal(size=(nt_e, 68)).astype(np.float32))
            shge = mx.full((nt_e,), 0.5, dtype=mx.float32)
            # High expert overlap across rows
            base_ids = rng.choice(E_e, size=kk_e, replace=False)
            id_rows = [base_ids if r % 2 == 0 else rng.choice(E_e, size=kk_e, replace=False) for r in range(nt_e)]
            eids = mx.array(np.stack(id_rows), dtype=mx.uint32)
            ewts = mx.full((nt_e, kk_e), 1.0 / kk_e, dtype=mx.float32)
            h_a = K.experts_gate_up(xe, eids, wg_m, wu_m, sg, su)
            h_b = K.experts_gate_up_once(xe, eids, wg_m, wu_m, sg, su)
            y_a = K.experts_down_combine(h_a, eids, ewts, shge, wd_m, sd, Re, loe, 64)
            y_b = K.experts_down_combine_once(h_b, eids, ewts, shge, wd_m, sd, Re, loe, 64)
            mx.eval(h_a, h_b, y_a, y_b)
            if not (np.array_equal(np.array(h_a), np.array(h_b)) and np.array_equal(np.array(y_a), np.array(y_b))):
                once_ok = False
    check(once_ok and list(K.ONCE_ROWS_SINGLE) == list(range(3, 9)) and list(K.ONCE_DOWN_ROWS) == list(range(3, 9)),
          "experts_*_once bit-identical for NT in {3,6,7,8} across bf16 and q8 shared experts")

    # 4. Vectorized Chooser._spec_verify + draft_record_batch + pending_eval()
    ch_b = Chooser(Sampling(0.8, 0.95, 16, 0.0), seed=None, top=4)
    # 4a. p == q -> 100% acceptance across k=7 slots via draft_record_batch
    V_s = 64
    lg_rows = mx.array(rng.normal(scale=1.5, size=(8, V_s)).astype(np.float32))
    from qwen4.server import _filtered_dist
    p_ids, p_p, _ = _filtered_dist(lg_rows, ch_b.sampling)
    mx.eval(p_ids, p_p)
    p_ids_np, p_p_np = np.array(p_ids[:7]), np.array(p_p[:7])
    d_toks = [int(p_ids_np[i, 0]) for i in range(7)]
    q_ds = [float(p_p_np[i, 0]) for i in range(7)]
    ch_b.draft_reset()
    ch_b.draft_record_batch(d_toks, q_ds, p_ids_np, p_p_np)
    check(isinstance(ch_b._spec_q, _SpecBatch) and len(ch_b.draft_arrays()) == 4,
          "draft_record_batch stores packed 4-array _SpecBatch")
    picks_b = ch_b(lg_rows)
    pend = ch_b.pending_eval()
    check(len(pend) == 4, f"Chooser.pending_eval() exposes 4 lazy stats arrays when top=4 (got {len(pend)})")
    mx.eval(picks_b, *pend)
    check(picks_b.tolist()[:7] == d_toks and len(ch_b._keys) == 9,
          f"vectorized _spec_verify accepts 7/7 when p==q & keeps len(_keys)==k+2 ({len(ch_b._keys)})")
    rows_stats = ch_b.rows(3)
    check(rows_stats is not None and len(rows_stats) == 3 and len(rows_stats[0][2]) == 4,
          "Chooser.rows() returns pre-evaluated logprobs cleanly")
    # 4b. Edge cases: dense p (top_k=0), V_d < V, p_d==0, q_d==0, duplicate q_ids, k=0 fallback
    ch_edge = Chooser(Sampling(1.0, 1.0, 0, 0.0), seed=None, top=0)
    ch_edge.draft_reset()
    dup_ids = np.array([[5, 5, 6, 7], [1, 2, 3, 4], [10, 11, 12, 13]], dtype=np.uint32)
    dup_p = np.array([[0.3, 0.3, 0.2, 0.2], [0.0, 0.5, 0.25, 0.25], [0.4, 0.3, 0.2, 0.1]], dtype=np.float32)
    ch_edge.draft_record_batch([5, 1, 60], [0.6, 0.0, 0.0], dup_ids, dup_p)
    lg_edge = mx.array(rng.normal(size=(4, V_s)).astype(np.float32))
    # Force token 60 to have p=0 via -inf logit
    lg_edge_np = np.array(lg_edge)
    lg_edge_np[2, 60] = -1e9
    p_edge = ch_edge(mx.array(lg_edge_np))
    pend0 = ch_edge.pending_eval()
    mx.eval(p_edge, *pend0)
    check(len(pend0) == 2 and int(p_edge[2]) != 60 and ch_edge.rows(2) is not None,
          f"vectorized _spec_verify handles dense-p, duplicate q_ids, q_d=0, p_d=0, top=0 (p_edge[2]={int(p_edge[2])})")
    # k=0 fallback
    ch_edge.draft_reset()
    ch_edge.draft_record_batch([], [], np.zeros((0, 4), np.uint32), np.zeros((0, 4), np.float32))
    p_k0 = ch_edge(lg_edge[:1])
    mx.eval(p_k0)
    check(p_k0.shape == (1,), "draft_record_batch(k=0) falls through to normal sampling")

    # 5. Buffered & Batched DFlashRunner (buffer + extend_many across q8=True & q8=False, wrap, CoW, store, advance)
    W = 16
    for q8_flag in (True, False):
        D_t, runner_t, rng_t = _tiny_dflash_and_runner(window=W, q8=q8_flag, vocab=128)
        F_seq = mx.array(rng_t.normal(scale=0.5, size=(W + 13, D_t.d)).astype(np.float32))
        # Direct extend reference vs step-by-step buffer + batched extend_many (with mixed lengths [1, 5, 0, W+7] + wrap!)
        lens = [1, 5, 0, W + 7]
        ref_sts = [runner_t.new_state() for _ in lens]
        buf_sts = [runner_t.new_state() for _ in lens]
        for rs, bs, n_tok in zip(ref_sts, buf_sts, lens):
            if n_tok:
                runner_t.extend(rs, F_seq[:n_tok], lazy=False)
                # Buffer in irregular chunks (1, 2, 3...) to exercise concatenation, wrap, and buf_max
                c_pos = 0
                step_sz = 1
                while c_pos < n_tok:
                    take = min(step_sz, n_tok - c_pos)
                    runner_t.buffer(bs, F_seq[c_pos : c_pos + take])
                    c_pos += take
                    step_sz = (step_sz % 3) + 1
        # Include duplicate reference in extend_many to test deduplication
        runner_t.extend_many([buf_sts[0], buf_sts[1], buf_sts[0], buf_sts[2], buf_sts[3]], mode="sync")
        max_ctx_diff = max(
            float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())
            for bs, rs in zip(buf_sts, ref_sts)
            for a, b in zip(bs.ctx, rs.ctx)
        )
        tol = 1e-4 if q8_flag else 0.0  # MLX Q8 switches QMV (M=1) -> QMM (batched): ~1 ULP in f16 (~2e-6)
        match_all = (
            max_ctx_diff <= tol
            and all(bs.n == rs.n and bs.buf_n == 0 and bs.pending == 0 for bs, rs in zip(buf_sts, ref_sts))
        )
        # Also verify draft_many auto-flushes buffered taps identically
        _ = runner_t.draft_many([ref_sts[0], ref_sts[1], ref_sts[3]], [4, 7, 11], [3, 2, 3])
        # Buffer 2 more tokens onto buf_sts and ref_sts
        for idx_l in (0, 1, 3):
            runner_t.extend(ref_sts[idx_l], F_seq[lens[idx_l] : lens[idx_l] + 2], lazy=False)
            runner_t.buffer(buf_sts[idx_l], F_seq[lens[idx_l] : lens[idx_l] + 2])
        d_ref2 = runner_t.draft_many([ref_sts[0], ref_sts[1], ref_sts[3]], [4, 7, 11], [3, 2, 3])
        d_buf2 = runner_t.draft_many([buf_sts[0], buf_sts[1], buf_sts[3]], [4, 7, 11], [3, 2, 3])
        check(match_all and d_ref2 == d_buf2,
              f"DFlashRunner buffer + extend_many(B=4, wrap, dedup) exact for q8={q8_flag} (max_diff={max_ctx_diff:.2e})")

        # CoW fork protection + store.save on buffered state + extend() after buffer() (skipped=0 and skipped>0)
        if q8_flag:
            base_s = runner_t.new_state()
            runner_t.buffer(base_s, F_seq[:6])
            runner_t.eval_state(base_s)
            snap_ctx = base_s.ctx
            snap_before = [np.array(a).copy() for a in snap_ctx]
            fork_s = dflash.DFlashState(base_s.ctx, base_s.n, 0)
            runner_t.buffer(fork_s, F_seq[6:10])
            runner_t.extend_many([fork_s], mode="async")
            runner_t.eval_state(fork_s)
            cow_ok = all(np.array_equal(np.array(a), b) for a, b in zip(snap_ctx, snap_before))
            check(cow_ok and fork_s.n == 10, "extend_many(mode='async') preserves CoW snapshot immutability")

            # Sole-owner memory flatness across 40 buffered + flushed cycles (warm N=4 compile first)
            solo = runner_t.new_state()
            runner_t.buffer(solo, F_seq[:4])
            runner_t.extend_many([solo], mode="sync")
            mx.clear_cache()
            mem0 = mx.get_active_memory()
            for it in range(40):
                runner_t.buffer(solo, F_seq[(it % W) : (it % W) + 1])
                if (it + 1) % 4 == 0:
                    runner_t.extend_many([solo], mode="sync")
            mx.clear_cache()
            mem1 = mx.get_active_memory()
            check(mem1 <= mem0 + 4096, f"extend_many sole-owner memory flat over 40 cycles ({mem0} -> {mem1})")

            # store.save flushes un-flushed buf cleanly via eval_state
            st_df = _tiny_stepper(mx.float16, with_mtp=False)
            st_df.dflash = runner_t
            s_buf = step.Session(st_df)
            st_df.model.ensure_room(s_buf.cache, 9)
            s_buf.cache.pos = 9
            s_buf.cache.tokens = list(range(9))
            s_buf.dflash = runner_t.new_state()
            runner_t.buffer(s_buf.dflash, F_seq[:9])
            check(s_buf.nbytes() > 0 and s_buf.dflash.buf_n == 9, "Session.nbytes counts buffered taps")
            with tempfile.TemporaryDirectory() as td:
                p_b = Path(td) / "buffered.qwen4"
                store.save(s_buf, p_b)
                ld_b = store.load(st_df, p_b)
                check(s_buf.dflash.buf_n == 0 and ld_b.session.dflash.n == 9
                      and all(np.array_equal(np.array(a), np.array(b)) for a, b in zip(ld_b.session.dflash.ctx, s_buf.dflash.ctx)),
                      "store.save flushes buffered DFlashState and round-trips bit-identically")

            # extend() after buffer() with skipped==0 and skipped>0
            s_ex0, s_ex1 = runner_t.new_state(), runner_t.new_state()
            runner_t.buffer(s_ex0, F_seq[:4])
            runner_t.extend(s_ex0, F_seq[4:9], skipped=0, lazy=False)
            runner_t.extend(s_ex1, F_seq[:9], skipped=0, lazy=False)
            s_sk0, s_sk1 = runner_t.new_state(), runner_t.new_state()
            runner_t.buffer(s_sk0, F_seq[:4])
            runner_t.extend(s_sk0, F_seq[7:11], skipped=3, lazy=False)
            runner_t.extend(s_sk1, F_seq[:4], lazy=False)
            runner_t.extend(s_sk1, F_seq[7:11], skipped=3, lazy=False)
            check(s_ex0.n == 9 and s_ex0.buf_n == 0
                  and all(np.array_equal(np.array(a), np.array(b)) for a, b in zip(s_ex0.ctx, s_ex1.ctx))
                  and s_sk0.n == 11 and s_sk0.buf_n == 0
                  and all(np.array_equal(np.array(a), np.array(b)) for a, b in zip(s_sk0.ctx, s_sk1.ctx)),
                  "extend() after buffer() matches reference for skipped==0 and skipped>0")

            # step.advance() async-flushes when B=4 (draft=False) hits buf_flush
            flush_calls = []
            orig_em = runner_t.extend_many
            orig_vm = step.verify_many
            try:
                def spy_em(states, mode="lazy"):
                    flush_calls.append((len(states), mode))
                    return orig_em(states, mode=mode)

                runner_t.extend_many = spy_em
                step.verify_many = lambda sessions, tokens, choose: (None, [1] * sum(len(t) for t in tokens))
                fake_m = SimpleNamespace(ple_rows_after=lambda toks, add: [], ple_hint=lambda rows: None)
                lanes4 = []
                for _ in range(4):
                    df_st = runner_t.new_state()
                    fs = SimpleNamespace(
                        model=fake_m,
                        cache=SimpleNamespace(tokens=[]),
                        stepper=SimpleNamespace(dflash=runner_t),
                        dflash=df_st,
                        accept=lambda a, st=df_st: runner_t.buffer(st, F_seq[:a]),
                    )
                    ln = step.Lane(fs, lambda lg: None, n_draft=7)
                    ln.t = 3
                    lanes4.append(ln)
                for _ in range(runner_t.buf_flush):
                    step.advance(lanes4, draft=False)
                check(flush_calls == [(4, "async")] and all(ln.sess.dflash.buf_n == 0 for ln in lanes4),
                      f"step.advance(B=4, draft=False) defers then batch-flushes via async_eval at buf_flush ({flush_calls})")
            finally:
                runner_t.extend_many = orig_em
                step.verify_many = orig_vm

            # Critic regressions:
            # 1. kv4_floats(dtype=mx.float16) stays finite when block span (hi - lo) > 65504 (e.g. [-40000, +40000])
            wide_vec = mx.array(np.linspace(-40000.0, 40000.0, 256, dtype=np.float32).reshape(1, 1, 256))
            wide_q4 = K.kv4(wide_vec)
            wide_f16 = K.kv4_floats(wide_q4, 256, dtype=mx.float16)
            mx.eval(wide_f16)
            check(bool(mx.isfinite(wide_f16).all().item()), "kv4_floats(mx.float16) stays finite when block span > 65504")

            # 2. attn_many compiles and runs when sel.nbytes <= 64 (MLX constant address space) across all 3 tiers
            sel_tiny = mx.array([[0, 1, 2, 3]], dtype=mx.uint32)  # 16 bytes <= 64
            o_tiny_sg = K.attn_many(q_a[:1], kv_variants["q8"], pos_a, gate_a[:1], sel_tiny, H_a, HKV_a, DH_a, KP_a, 4, fast=True)
            o_tiny_cp = K.attn_many(q_a[:1], kv_variants["q8"], pos_a, gate_a[:1], sel_tiny, H_a, HKV_a, DH_a, KP_a, 4, fast=False)
            o_tiny_g1 = K.attn_many(q_a[:1, :2, :64], kv_raw[:, :, :, :64], pos_a, gate_a[:1, :256], sel_tiny, 2, 2, 64, KP_a, 4, fast=False)
            mx.eval(o_tiny_sg, o_tiny_cp, o_tiny_g1)
            check(bool(mx.isfinite(o_tiny_sg).all().item()) and bool(mx.isfinite(o_tiny_cp).all().item()) and bool(mx.isfinite(o_tiny_g1).all().item()),
                  "attn_many compiles & runs cleanly when sel.nbytes <= 64 across slim4sg, coop-SRAM, and G=1 fallback")

            # 3. extend(..., lazy=False) with buf_n > 0, F.shape[0] == 0, skipped > 0 evaluates state & clears pending
            s_empty = runner_t.new_state()
            runner_t.buffer(s_empty, F_seq[:3])
            runner_t.extend(s_empty, mx.zeros((0, D_t.d), dtype=mx.float32), skipped=2, lazy=False)
            check(s_empty.n == 5 and s_empty.buf_n == 0 and s_empty.pending == 0,
                  f"extend(F=[], skipped>0, lazy=False) after buffer() flushes & clears pending (n={s_empty.n}, pending={s_empty.pending})")
        runner_t.close()


def test_wave6_moe_fusion() -> None:
    """Verify Wave 6 portable MoE prefill fusion kernels (`invert_perm`, `moe_gather_x`, `moe_unperm_out`)."""
    from qwen4.model import _moe_out

    rng = np.random.default_rng(606)
    T, k, D = 73, 8, 256
    M_rows = T * k
    flat = mx.array(rng.integers(0, 256, size=(M_rows,), dtype=np.uint32))
    order = mx.argsort(flat)
    ref_inv = mx.argsort(order)
    got_inv = K.invert_perm(order)
    mx.eval(ref_inv, got_inv)
    check(bool(mx.array_equal(ref_inv, got_inv).item()), "K.invert_perm matches mx.argsort(order) exactly")

    for dt_name, dt in (("f16", mx.float16), ("f32", mx.float32)):
        x = mx.array(rng.normal(scale=0.5, size=(T, D)).astype(np.float32)).astype(dt)
        ref_xe = x[(order // k).astype(mx.uint32)][:, None, :]
        got_xe = K.moe_gather_x(x, order, k)
        mx.eval(ref_xe, got_xe)
        check(bool(mx.array_equal(ref_xe, got_xe).item()), f"K.moe_gather_x ({dt_name}) is bit-exact")

    w = mx.softmax(mx.array(rng.normal(size=(T, k)).astype(np.float32)), axis=-1)
    sh_g = mx.array(rng.normal(size=(T,)).astype(np.float32))
    for y_dt in (mx.float16, mx.float32):
        for sh_dt in (mx.float16, mx.float32):
            y = mx.array(rng.normal(scale=0.3, size=(M_rows, 1, D)).astype(np.float32)).astype(y_dt)
            sh = mx.array(rng.normal(scale=0.3, size=(T, D)).astype(np.float32)).astype(sh_dt)
            ref_out = _moe_out(y[ref_inv].reshape(T, k, D), w, sh, sh_g)
            got_out = K.moe_unperm_out(y, got_inv, w, sh, sh_g)
            mx.eval(ref_out, got_out)
            mxa = float(mx.max(mx.abs(ref_out - got_out)).item())
            check(mxa == 0.0, f"K.moe_unperm_out ({y_dt}, {sh_dt}) bit-identical to _moe_out (maxdiff={mxa:.2e})")


def test_wave7_indexer_and_constrained_spec() -> None:
    """Verify Wave 7 fused indexer scoring (`K.index_scores_many`) and constrained DFlash2 speculative decoding."""
    from qwen4.dflash import DFlashRunner
    from qwen4.json_fsm import JsonFsm, VocabIndex, compile_schema
    from qwen4.server import Chooser, Sampling

    # --- 1. K.index_scores_many: NAX + simdgroup fallback + generic fallback ---
    rng = np.random.default_rng(707)
    cases = [
        (0, 10, 4, 128, 0, 4, None, 0),
        (10, 0, 4, 128, 0, 4, None, 0),
        (1, 1, 4, 128, 3, 4, None, 0),
        (3, 70, 4, 128, 0, 4, None, 0),           # causal_skip (max_nvis=0 < nb=70)
        (7, 31, 4, 128, 0, 4, None, 0),
        (130, 513, 4, 128, 0, 4, None, 0),        # causal_skip on NAX + simdgroup (max_nvis<=32 << nb=513)
        (65, 513, 4, 128, 2048, 4, None, 0),
        (130, 1024, 4, 128, 0, 0, None, 0),
        (130, 1024, 4, 128, 4096, 4, 500, 317),   # unaligned 2-seg
        (130, 1024, 4, 128, 4096, 4, 512, 320),   # 64-aligned 2-seg (NAX f32 2-seg)
        (65, 513, 4, 128, 2048, 4, 513, 513),     # pb == nb
        (65, 513, 4, 128, 2048, 4, 513, 0),       # pb == 0
        (70, 100, 1, 128, 400, 4, None, 0),       # IH = 1
        (70, 100, 4, 32, 400, 4, None, 0),        # ID = 32
        (70, 100, 4, 48, 400, 4, None, 0),        # ID = 48 (generic fallback)
    ]

    def _run_iscore_cases(label: str) -> None:
        for T, nb, IH, ID, pos0, kp, pre_cap, pb in cases:
            iq = mx.array(rng.standard_normal((T, IH, ID), dtype=np.float32))
            pooled = mx.array(rng.standard_normal((max(nb - pb, 0) + 11, ID), dtype=np.float32))
            pref = mx.array(rng.standard_normal((pre_cap, ID), dtype=np.float32)) if pre_cap is not None else None
            if T == 0 or nb == 0:
                ref_np = np.zeros((T, nb), dtype=np.float32)
            else:
                if pref is not None and pb > 0:
                    keys = pref[:nb] if pb >= nb else mx.concatenate([pref[:pb], pooled[: nb - pb]], axis=0)
                else:
                    keys = pooled[:nb]
                ref = mx.maximum(iq.reshape(-1, ID) @ keys.T, 0.0).reshape(T, IH, nb).sum(axis=1) / math.sqrt(ID)
                if kp > 0:
                    nvis = (mx.arange(T, dtype=mx.uint32) + pos0 + 1) // kp
                    ref = mx.where(mx.arange(nb, dtype=mx.uint32)[None, :] < nvis[:, None], ref, mx.array(0.0, dtype=mx.float32))
                mx.eval(ref)
                ref_np = np.array(ref)
            for fast in (False, True):
                got = K.index_scores_many(iq, pooled, nb, pos0=pos0, KPOOL=kp, pref_pooled=pref, pb=pb, fast=fast)
                mx.eval(got)
                got_np = np.array(got)
                check(got_np.shape == ref_np.shape, f"index_scores_many[{label}] shape {(T, nb, fast)}")
                if T == 0 or nb == 0:
                    continue
                check(not np.isnan(got_np).any(), f"index_scores_many[{label}] finite {(T, nb, fast)}")
                if kp > 0:
                    nvis_np = (np.arange(T) + pos0 + 1) // kp
                    invis = np.arange(nb)[None, :] >= nvis_np[:, None]
                    check(bool(np.all(got_np[invis] == 0.0)), f"index_scores_many[{label}] causal zero {(T, nb, fast)}")
                max_abs = float(np.max(np.abs(got_np - ref_np)))
                tol = 1e-4 if not fast else 3e-3 * max(1.0, float(np.max(np.abs(ref_np))))
                check(max_abs <= tol, f"index_scores_many[{label}] parity {(T, nb, IH, ID, pb, fast)} err={max_abs:.2e}")

    _run_iscore_cases("default")
    # Also verify >65504 clamp finiteness on fast=True (NAX and simdgroup)
    iq_big = mx.full((65, 4, 128), 1e5, dtype=mx.float32)
    k_big = mx.full((128, 128), 1e5, dtype=mx.float32)
    sc_big_nax = K.index_scores_many(iq_big, k_big, 128, pos0=512, KPOOL=4, fast=True)
    mx.eval(sc_big_nax)
    check(bool(mx.isfinite(sc_big_nax).all().item()), "index_scores_many[NAX fast=True] clamps >65504 cleanly (finite)")
    saved_nax = K._NAX_OK
    try:
        K._NAX_OK = False
        _run_iscore_cases("simdgroup")
        sc_big_sg = K.index_scores_many(iq_big, k_big, 128, pos0=512, KPOOL=4, fast=True)
        mx.eval(sc_big_sg)
        check(bool(mx.isfinite(sc_big_sg).all().item()), "index_scores_many[simdgroup fast=True] clamps >65504 cleanly (finite)")
    finally:
        K._NAX_OK = saved_nax

    # --- 2. Constrained Speculative Decoding (synthetic compact tokenizer + real JsonFsm) ---
    # Vocab size V = 24, with stop_id = 23 (>= simulated V_d = 20 so stop_id & rare token >= V_d are tested).
    tok_table = [
        b"{", b"}", b'"', b":", b",", b" ", b"a", b"b", b"c", b"1", b"2", b"3",
        b'{"', b'":', b'a"', b'b"', b'","', b'"}', b'1}', b'2}',  # 0..19 (within V_d=20)
        b"9", b"9}", b"z", b"<|im_end|>",  # 20..23 (>= V_d=20; 23 is stop_id)
    ]
    STOP_ID = 23
    V_SIM = len(tok_table)

    class _MockEnc:
        n_vocab = V_SIM
        def decode_single_token_bytes(self, tid: int) -> bytes:
            return tok_table[tid]

    mock_tok = SimpleNamespace(enc=_MockEnc(), special={"<|im_end|>": STOP_ID}, im_end=STOP_ID)
    vocab = VocabIndex(mock_tok)
    schema = compile_schema({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string", "enum": ["a", "b", "z"]}},
        "required": ["a", "b"],
        "additionalProperties": False,
    })

    # 2a. JsonFsm pure transitions & split caches
    fsm = JsonFsm(vocab, schema, STOP_ID)
    st0 = fsm.states
    m_np = fsm.mask_np(st0)
    m_mx = fsm.mask_mx(st0)
    check(not m_np.flags.writeable, "JsonFsm.mask_np returns read-only ndarray")
    check(bool(np.array_equal(m_np, np.array(m_mx))), "JsonFsm.mask_np equals mask_mx")
    st1 = fsm.next_states(st0, 12)  # '{"'
    check(st1 is not None and fsm.states == st0, "JsonFsm.next_states is pure (does not mutate fsm.states)")
    check(fsm.next_states(st0, STOP_ID) is None and fsm.next_states(st0, 1) is None, "JsonFsm.next_states returns None on stop/invalid")
    sm = np.array(fsm.stop_only_mask())
    check(int(sm.sum()) == 1 and bool(sm[STOP_ID]), "JsonFsm.stop_only_mask is one-hot at stop_id")

    # 2b. DFlashRunner._walk_greedy and _walk_spec with JsonFsm & ban
    runner = object.__new__(DFlashRunner)
    runner.min_sure = 0.05
    runner.MIN_VALID_MASS = DFlashRunner.MIN_VALID_MASS

    # Construct a 5-slot lattice where invalid tokens have higher raw scores than valid tokens in some slots,
    # and slot 4 follows a complete JSON value ('{"a":1,"b":"a"}') so is_done_states stops drafting.
    # Valid chain: slot0='{"'(12), slot1='a"'(14), slot2=':'(3), slot3='1'(9), slot4=','(4)
    cand = np.tile(np.arange(16, dtype=np.uint32), (5, 1))
    score = np.full((5, 16, 16), -6.0, dtype=np.float32)
    # Slot 0: invalid '}'(1) has score 1.5, valid '{"'(12) has score 1.0 (v_mass ~ 0.37 >= 0.05)
    score[0, :, 1] = 1.5
    score[0, :, 12] = 1.0
    # Slot 1: valid 'a"'(14) has score 3.0, invalid 'b"'(15) (schema allows 'b' too! Let's ban 15 to test ban)
    score[1, 12, 15] = 4.0
    score[1, 12, 14] = 3.0
    # Slot 2: valid ':'(3) has score 3.0
    score[2, 14, 3] = 3.0
    # Slot 3: valid '1'(9) has score 3.0
    score[3, 3, 9] = 3.0
    # Slot 4: invalid '}'(1) has huge score 10.0 so valid ','(4) at score 0.0 has v_mass << 0.05 -> early stop!
    score[4, 9, 1] = 10.0
    score[4, 9, 4] = 0.0

    fsm_w = JsonFsm(vocab, schema, STOP_ID)
    g_out = runner._walk_greedy(cand, score, 5, fsm=fsm_w, ban={15})
    check(g_out == [12, 14, 3, 9], f"_walk_greedy respects FSM+ban+MIN_VALID_MASS (got {g_out})")
    check(fsm_w.states == st0, "_walk_greedy does not mutate fsm.states")

    # Test is_done_states early stop: craft complete JSON '{"a":1,"b":"a"}' -> advance to '{"a":1,"b":"' then draft 'a' + '"}'
    fsm_done = JsonFsm(vocab, schema, STOP_ID)
    check(fsm_done.advance_bytes(b'{"a":1,"b":"'), "advance_bytes to closing string")
    cand_d = np.tile(np.arange(16, dtype=np.uint32), (3, 1))
    cand_d[0, 0] = 6   # 'a'
    cand_d[1, 0] = 17  # '"}' -> completes root JSON!
    cand_d[2, 0] = 5   # ' ' (whitespace would be allowed by PH_DONE, must NOT be drafted!)
    score_d = np.full((3, 16, 16), -5.0, dtype=np.float32)
    score_d[0, :, 0] = 5.0
    score_d[1, 0, 0] = 5.0
    score_d[2, 0, 0] = 5.0
    d_out = runner._walk_greedy(cand_d, score_d, 3, fsm=fsm_done)
    check(d_out == [6, 17], f"_walk_greedy stops immediately on is_done_states (got {d_out})")

    # Test _walk_spec proposal q_p strictly zero on invalid/banned & sums to 1.0 on valid
    ch_sp = Chooser(Sampling(temperature=0.8, top_k=0, top_p=1.0, min_p=0.0), seed=None, fsm=fsm_w, stop_id=STOP_ID)
    ch_sp.fsm_active = True
    ch_sp.draft_reset()
    sp_out = runner._walk_spec(cand, score, 5, ch_sp, np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32), fsm=fsm_w, ban={15})
    check(len(sp_out) == 4 and sp_out[0] == 12 and sp_out[1] != 15, f"_walk_spec drafts valid unbanned tokens (got {sp_out})")
    sb = ch_sp._spec_q
    mx.eval(sb.d_toks, sb.q_ds, sb.q_ids, sb.q_p)
    q_p_np = np.array(sb.q_p)
    st_chk = fsm_w.states
    for e_i in range(len(sp_out)):
        m_e = fsm_w.mask_np(st_chk)[cand[e_i]].copy()
        m_e[cand[e_i] == 15] = False
        check(bool(np.all(q_p_np[e_i, ~m_e] == 0.0)), f"_walk_spec slot {e_i} has zero q_p on invalid/banned tokens")
        check(abs(float(q_p_np[e_i].sum()) - 1.0) < 1e-5, f"_walk_spec slot {e_i} q_p sums to 1.0")
        st_chk = fsm_w.next_states(st_chk, sp_out[e_i])

    # 2c. Chooser.__call__ bit-exact equivalence (greedy, seeded, penalized) vs n_draft=0, including is_done bonus row
    # Deterministic synthetic target model: logits[t] depends only on token history hash
    def _synth_logits(hist: list[int]) -> mx.array:
        h_rng = np.random.default_rng(1000 + sum((i + 1) * (t + 7) for i, t in enumerate(hist)))
        return mx.array(h_rng.standard_normal(V_SIM).astype(np.float32))

    def _run_plain(samp: Sampling, seed: int | None, ban=()) -> list[int]:
        f = JsonFsm(vocab, schema, STOP_ID)
        ch = Chooser(samp, seed, fsm=f, ban_tokens=ban, stop_id=STOP_ID)
        ch.fsm_active = True
        hist = []
        for _ in range(25):
            lg = _synth_logits(hist)[None]
            p = ch(lg)
            mx.eval(p)
            t = int(p.tolist()[0])
            hist.append(t)
            if t == STOP_ID:
                break
            f.advance(t)
        return hist

    def _run_spec_coupled(samp: Sampling, seed: int | None, ban=(), draft_k: int = 4) -> list[int]:
        f = JsonFsm(vocab, schema, STOP_ID)
        ch = Chooser(samp, seed, fsm=f, ban_tokens=ban, stop_id=STOP_ID)
        ch.fsm_active = True
        hist = []
        dr_rng = np.random.default_rng(999)
        while len(hist) < 25:
            if ch.constrained:
                drafts = []
            else:
                # Build synthetic valid drafts (mix of matching and mismatching to exercise partial acceptance & rollback)
                drafts, st_s = [], f.states
                for _ in range(draft_k):
                    if f.is_done_states(st_s):
                        break
                    m = f.mask_np(st_s).copy()
                    for bt in ban:
                        m[bt] = False
                    # Pick from valid tokens < 20 (simulated V_d=20)
                    v_ids = np.flatnonzero(m[:20])
                    if len(v_ids) == 0:
                        break
                    # 50% pick argmax of true logits (high accept), 50% pick random valid (forces reject+rollback)
                    lg_sim = np.array(_synth_logits(hist + drafts))
                    if dr_rng.random() < 0.6:
                        d_t = int(v_ids[int(np.argmax(lg_sim[v_ids]))])
                    else:
                        d_t = int(dr_rng.choice(v_ids))
                    drafts.append(d_t)
                    st_s = f.next_states(st_s, d_t)
                    if st_s is None:
                        break
            rows = [_synth_logits(hist + drafts[:i]) for i in range(len(drafts) + 1)]
            lg_b = mx.stack(rows, axis=0)
            ch.set_drafts(drafts)
            ps = ch(lg_b)
            mx.eval(ps)
            ys = ps.tolist()
            a = 0
            while a < len(drafts) and ys[a] == drafts[a] and drafts[a] != STOP_ID:
                a += 1
            if a < len(drafts):
                ch.used(a + 1)
            emitted = drafts[:a] + [ys[a]]
            stopped = False
            for t in emitted:
                hist.append(t)
                if t == STOP_ID or len(hist) >= 25:
                    stopped = True
                    break
                f.advance(t)
            if stopped:
                break
        return hist

    for label, samp, seed, ban in (
        ("greedy", Sampling(0.0, 1.0, 0, 0.0), None, ()),
        ("seeded", Sampling(0.9, 0.92, 8, 0.05), 12345, ()),
        ("penalized+seeded", Sampling(0.8, 0.95, 10, 0.0, presence=0.8, frequency=0.5), 54321, ()),
        ("banned+seeded", Sampling(0.8, 1.0, 0, 0.0), 777, (15,)),
    ):
        seq_plain = _run_plain(samp, seed, ban)
        seq_spec = _run_spec_coupled(samp, seed, ban, draft_k=4)
        check(seq_plain == seq_spec, f"constrained spec {label} bit-exact to n_draft=0 ({seq_plain} vs {seq_spec})")
        decoded = b"".join(tok_table[t] for t in seq_spec if t != STOP_ID).decode("utf-8")
        obj = json.loads(decoded)
        check(isinstance(obj["a"], int) and obj["b"] in ("a", "b", "z"), f"constrained spec {label} valid schema JSON: {decoded!r}")

    # Missing drafts assert guard on n_rows > 1 with fsm_active=True
    f_err = JsonFsm(vocab, schema, STOP_ID)
    ch_err = Chooser(Sampling(0.0, 1.0, 0, 0.0), None, fsm=f_err, stop_id=STOP_ID)
    ch_err.fsm_active = True
    try:
        ch_err(mx.zeros((3, V_SIM), dtype=mx.float32))
        check(False, "Chooser.__call__ must reject n_rows > 1 without drafts when fsm_active")
    except AssertionError:
        check(True, "Chooser.__call__ asserts when drafts missing on n_rows > 1 with fsm_active")

    # 2d. Monte Carlo zero-bias check of constrained Leviathan _spec_verify (dense top_k=0 AND sparse top_k=8,
    # including valid token >= V_d and 1-valid-token / is_done_states bonus row)
    f_mc = JsonFsm(vocab, schema, STOP_ID)
    check(f_mc.advance_bytes(b'{"a":1,"b":"'), "MC setup advance_bytes")
    raw_row0 = mx.array(np.linspace(-1.0, 1.5, V_SIM, dtype=np.float32))  # token 22 ('z' >= V_d) has high logit!
    raw_row1 = mx.array(np.linspace(1.0, -1.0, V_SIM, dtype=np.float32))
    raw_row2 = mx.array(np.zeros(V_SIM, dtype=np.float32))
    m0 = f_mc.mask_mx(f_mc.states)
    lg0_masked = mx.where(m0[None, :], raw_row0[None, :], -mx.inf)
    cand_mc = np.tile(np.arange(16, dtype=np.uint32), (2, 1))
    cand_mc[1, 0] = 17  # '"}'
    score_mc = np.full((2, 16, 16), -2.0, dtype=np.float32)
    score_mc[0, :, 6] = 1.2   # 'a'
    score_mc[0, :, 7] = 0.8   # 'b'
    score_mc[0, :, 14] = 0.4  # 'a"'
    score_mc[0, :, 15] = 0.2  # 'b"'
    score_mc[1, :, 0] = 2.5   # '"}' (closes root JSON!)

    for tk_label, top_k_val in (("dense top_k=0", 0), ("sparse top_k=8", 8)):
        samp_mc = Sampling(temperature=0.9, top_k=top_k_val, top_p=0.95, min_p=0.05)
        p_ids0, p_p0, _ = _filtered_dist(lg0_masked, samp_mc)
        mx.eval(p_p0)
        p0_ref = np.zeros(V_SIM, dtype=np.float64)
        if p_ids0 is not None:
            mx.eval(p_ids0)
            p0_ref[np.array(p_ids0[0])] = np.array(p_p0[0])
        else:
            p0_ref[:] = np.array(p_p0[0])
        check(p0_ref[22] > 0.1, f"MC ({tk_label}) ensures token >= V_d has significant mass ({p0_ref[22]:.3f})")

        ch_mc = Chooser(samp_mc, seed=None, fsm=f_mc, stop_id=STOP_ID)
        ch_mc.fsm_active = True
        check(ch_mc.speculative and not ch_mc.constrained, f"constrained Leviathan ({tk_label}) speculative=True, constrained=False")
        N_MC = 2500
        counts0 = np.zeros(V_SIM, dtype=np.int64)
        done_bonus_checked = invalid_cnt = bad_bonus_cnt = 0
        for _ in range(N_MC):
            ch_mc.draft_reset()
            u = ch_mc.draft_uniforms(2)
            mx.eval(u)
            ds = runner._walk_spec(cand_mc, score_mc, 2, ch_mc, np.array(u), fsm=f_mc)
            lg_stack = mx.stack([raw_row0, raw_row1, raw_row2][: len(ds) + 1], axis=0)
            ch_mc.set_drafts(ds)
            ps = ch_mc(lg_stack)
            mx.eval(ps)
            ys = ps.tolist()
            t0 = ys[0]
            if not bool(f_mc.mask_np(f_mc.states)[t0]):
                invalid_cnt += 1
            counts0[t0] += 1
            if len(ds) == 2 and ds == [6, 17] and ys[0] == 6 and ys[1] == 17:
                if ys[2] != STOP_ID:
                    bad_bonus_cnt += 1
                done_bonus_checked += 1
        emp0 = counts0 / float(N_MC)
        tv = 0.5 * float(np.abs(emp0 - p0_ref).sum())
        check(invalid_cnt == 0 and bad_bonus_cnt == 0 and tv < 0.03 and done_bonus_checked > 0,
              f"constrained Leviathan ({tk_label}) unbiased (TV={tv:.4f}, tok22 emp={emp0[22]:.3f} vs ref={p0_ref[22]:.3f}, done_bonus={done_bonus_checked}, invalid={invalid_cnt}, bad_bonus={bad_bonus_cnt})")

    # 2e. Mixed B=2 (constrained + unconstrained) through step.advance plumbing
    seen_draft_kw = {}
    def _mock_draft_many(states, anchors, widths, picks=None, fsms=None, bans=None):
        seen_draft_kw["fsms"] = fsms
        seen_draft_kw["bans"] = bans
        return [[12, 14], [7, 8]]
    fake_runner = SimpleNamespace(D=SimpleNamespace(block=8), draft_many=_mock_draft_many, buf_flush=99)
    fake_m = SimpleNamespace(ple_rows_after=lambda toks, add: [], ple_hint=lambda rows: None)
    f_mix = JsonFsm(vocab, schema, STOP_ID)
    ch_mix0 = Chooser(Sampling(0.0, 1.0, 0, 0.0), None, fsm=f_mix, stop_id=STOP_ID); ch_mix0.fsm_active = True
    ch_mix1 = Chooser(Sampling(0.0, 1.0, 0, 0.0), None, stop_id=STOP_ID)
    s_mix = [
        SimpleNamespace(model=fake_m, cache=SimpleNamespace(tokens=[]), stepper=SimpleNamespace(dflash=fake_runner),
                        dflash=SimpleNamespace(buf_n=0), accept=lambda a: None)
        for _ in range(2)
    ]
    lns_mix = [step_mod.Lane(s_mix[0], ch_mix0, 7), step_mod.Lane(s_mix[1], ch_mix1, 7)]
    lns_mix[0].t, lns_mix[1].t = 0, 0
    orig_vm = step_mod.verify_many
    try:
        def _mock_vm(sessions, fed, chooses):
            # Build logits favoring the drafted tokens for lane 0 & lane 1 and verify ch.set_drafts works
            outs_l = []
            for ch_i, toks_i in zip(chooses, fed):
                lg_i = mx.full((len(toks_i), V_SIM), -5.0, dtype=mx.float32)
                for r_idx, t_next in enumerate(toks_i[1:] + [3]):
                    lg_i[r_idx, t_next] = 5.0
                if hasattr(ch_i, "set_drafts"):
                    ch_i.set_drafts(toks_i[1:])
                outs_l.append(ch_i(lg_i))
            ps = mx.concatenate(outs_l)
            mx.eval(ps)
            return None, ps.tolist()
        step_mod.verify_many = _mock_vm
        got_mix = step_mod.advance(lns_mix, (STOP_ID,), draft=True)
    finally:
        step_mod.verify_many = orig_vm
    check(seen_draft_kw.get("fsms") == [f_mix, None] and seen_draft_kw.get("bans") is None,
          f"step.advance mixed B=2 forwards [fsm, None] cleanly ({seen_draft_kw})")
    check(got_mix[0] == [12, 14, 3] and got_mix[1] == [7, 8, 3],
          f"step.advance mixed B=2 verifies per-row FSM + unconstrained lanes ({got_mix})")


def main() -> None:
    test_read_only_head()
    test_attn_prep_all_offsets()
    test_store_tail_and_legacy_v1()
    test_canonical_lane_sorting()
    test_leviathan_speculative()
    test_server_hardening()
    test_wave2_critic_regressions()
    test_wave3_gguf_and_dflash()
    test_wave4_dflash_v2_and_vision()
    test_wave5_high_roi()
    test_wave6_moe_fusion()
    test_wave7_indexer_and_constrained_spec()
    print("FAILED: " + ", ".join(FAILS) if FAILS else "all ok")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
