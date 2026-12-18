"""Two-segment read-only prefix KV: zero-copy sharing across concurrent forks/workers, bit-identical to
single-segment caches.

    python tests/qwen4_prefix_kv.py [--gguf ...] [--ctx 65536] [--kv f16|q8]

Checks:
  1. Bit-exactness across pos % 4 in {0, 1, 2, 3} (both with MTP where mtp_n = pos - 1 and without MTP where
     pos == prefix_n): forks of a frozen read-only head and forks of a live parent writer that decoded past
     prefix_n, prefill chunks appended after prefix_n (with and without fast_read), partial accept(1) on
     verify([t0, t1, t2]), chained draft(tok, 2), simultaneous verify_many([parent, fork1, fork2]), nested forks
     of a two-segment session, and Surgery(blocks=...) all match single-segment references bit for bit.
  2. Six concurrent workers forked from one shared `--ctx` head prefill and decode together with one physical
     copy of the prefix (not 7x), Shelf.nbytes() deduplicates the prefix both with and without the head kept,
     and dropping all references with gc disabled releases the memory cleanly.
  3. store.save() streams a two-segment session to v1 .qwen4 format with no concatenation RAM spike, and
     store.load() restores a session bit-identical over subsequent verify/accept/draft rounds.
"""

import argparse
import gc
import random
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4 import step, store
from qwen4.cli import find_gguf, find_mtp, kv_dtype
from qwen4.model import Qwen4
from qwen4.server import Shelf
from qwen4.step import Session, Stepper
from qwen4.surgery import Surgery
from qwen4.tokenizer import Qwen4Tokenizer

GB = 2**30
MB = 2**20
FAILS = 0


def check(ok: bool, msg: str, detail: str = "") -> None:
    global FAILS
    tag = "ok  " if ok else "FAIL"
    print(f"{tag} {msg}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILS += 1


def step_sequence(s: Session, toks: list[int], rounds: list[tuple[list[int], int, int]]) -> tuple[list[mx.array], list[list[int]]]:
    """Run verify/accept/draft(k=2) rounds and return (logits_list, drafts_list)."""
    lgs, drs = [], []
    if toks:
        lgs.append(s.prefill(toks))
    for feed, keep, nxt in rounds:
        lg = s.verify(feed)
        lgs.append(lg)
        s.accept(keep)
        if s.cache.mtp is not None:
            drs.append(s.draft(nxt, 2))
    return lgs, drs


def test_bit_exact(model: Qwen4, tok: Qwen4Tokenizer, dtype) -> None:
    st = Stepper(model, kv_dtype=dtype)
    base_text = " ".join(f"Record {i}: vault {i % 19} stores {i * 37 % 997} units of grain." for i in range(260))
    base_ids = tok.encode(base_text)
    assert len(base_ids) > 2200, len(base_ids)
    extra_a = tok.encode("\nSummarize the largest vault number in one sentence:")
    extra_b = tok.encode("\nList three vault numbers above ten:")
    extra_c = tok.encode("\nWhich vault stores the fewest units?")
    rng = random.Random(7)
    rounds = [
        ([rng.randrange(1000, 50000) for _ in range(3)], 1, rng.randrange(1000, 50000)),
        ([rng.randrange(1000, 50000) for _ in range(2)], 2, rng.randrange(1000, 50000)),
        ([rng.randrange(1000, 50000) for _ in range(3)], 3, rng.randrange(1000, 50000)),
        ([rng.randrange(1000, 50000) for _ in range(1)], 1, rng.randrange(1000, 50000)),
    ]

    # 1. All pos % 4 in {0, 1, 2, 3} past PREFIX_MIN (2048) and sparse threshold (2051)
    all_mod_ok = True
    for rem in range(4):
        plen = 2096 + rem  # 2096, 2097, 2098, 2099
        prompt = base_ids[:plen]

        # Single-segment reference
        ref = Session(st)
        ref.prefill(prompt)
        ref_lgs, ref_drs = step_sequence(ref, extra_a, rounds)

        # Two-segment fork from a read-only head
        src = Session(st)
        src.prefill(prompt)
        head = src.snapshot(apart=True)
        fork_a = head.fork()
        got_lgs, got_drs = step_sequence(fork_a, extra_a, rounds)

        same = (fork_a.cache.prefix_n > 0 and fork_a.cache.prefix_n % model.cfg.kpool == 0
                and fork_a.cache.shared.prefix_shared is head.cache.shared
                and got_drs == ref_drs
                and all(mx.array_equal(a, b).item() for a, b in zip(got_lgs, ref_lgs)))
        if not same:
            all_mod_ok = False
            print(f"  mismatch at rem={rem} (prefix_n={fork_a.cache.prefix_n})", flush=True)
    check(all_mod_ok, f"two-segment fork from read-only head bit-identical across pos%4 in 0..3 ({dtype})")

    # 2. Exact boundary pos == prefix_n (with MTP disabled -> prefix_n == pos == 2100)
    prompt = base_ids[:2100]
    ref_nomtp = Session(st)
    ref_nomtp.cache.mtp = None
    ref_nomtp.prefill(prompt)
    ref_lg = ref_nomtp.verify(rounds[0][0])
    ref_nomtp.accept(1)
    ref_lg2 = ref_nomtp.verify(rounds[1][0])
    ref_nomtp.accept(2)

    src_nomtp = Session(st)
    src_nomtp.cache.mtp = None
    src_nomtp.prefill(prompt)
    head_nomtp = src_nomtp.snapshot(apart=True)
    f_nomtp = head_nomtp.fork()
    g_lg = f_nomtp.verify(rounds[0][0])
    f_nomtp.accept(1)
    g_lg2 = f_nomtp.verify(rounds[1][0])
    f_nomtp.accept(2)
    check(f_nomtp.cache.prefix_n == 2100 and mx.array_equal(g_lg, ref_lg).item() and mx.array_equal(g_lg2, ref_lg2).item(),
          f"exact pos == prefix_n boundary verify/partial-accept bit-identical ({dtype})",
          f"prefix_n={f_nomtp.cache.prefix_n}")

    # 3. Live parent writer decodes past prefix_n, then parent + 2 forks run verify_many in ONE batch
    #    plus nested fork of a two-segment session
    prompt = base_ids[:2101]
    parent = Session(st)
    parent.prefill(prompt)
    snap = parent.snapshot()
    # Parent decodes 5 tokens ahead on the shared buffers
    p_ahead = [1200, 1201, 1202, 1203, 1204]
    for t in p_ahead:
        parent.step([t])
    f1, f2 = snap.fork(), snap.fork()
    # Reference standalone sessions for parent, f1, f2
    ref_p, ref_1, ref_2 = Session(st), Session(st), Session(st)
    ref_p.prefill(prompt)
    for t in p_ahead:
        ref_p.step([t])
    ref_1.prefill(prompt)
    ref_2.prefill(prompt)

    batch_toks = [[2001, 2002], [3001, 3002], [4001]]
    got_batch = step.verify_many([parent, f1, f2], batch_toks)
    ref_batch = [ref_p.verify(batch_toks[0]), ref_1.verify(batch_toks[1]), ref_2.verify(batch_toks[2])]
    for s_i, r_i, toks in zip((parent, f1, f2), (ref_p, ref_1, ref_2), batch_toks):
        s_i.accept(len(toks))
        r_i.accept(len(toks))
    batch_ok = (parent.cache.prefix_n > 0 and f1.cache.prefix_n > 0 and f2.cache.prefix_n > 0
                and parent.cache.shared.prefix_shared is f1.cache.shared.prefix_shared is f2.cache.shared.prefix_shared
                and all(mx.array_equal(a, b).item() for a, b in zip(got_batch, ref_batch)))
    check(batch_ok, f"simultaneous verify_many([live_parent, fork1, fork2]) splits cleanly & matches refs ({dtype})",
          f"prefix_ns={(parent.cache.prefix_n, f1.cache.prefix_n, f2.cache.prefix_n)}")

    # Nested fork: fork f1 (which is already two-segment) and diverge both
    f1_sub = f1.fork()
    f1_sub_ref = Session(st)
    f1_sub_ref.prefill(prompt)
    f1_sub_ref.step(batch_toks[1])
    lg_sub = f1_sub.prefill(extra_b)
    lg_f1 = f1.prefill(extra_c)
    lg_sub_ref = f1_sub_ref.prefill(extra_b)
    lg_f1_ref = ref_1.prefill(extra_c)
    check(f1_sub.cache.prefix_n == f1.cache.prefix_n
          and f1_sub.cache.shared.prefix_shared is f1.cache.shared.prefix_shared
          and f1_sub.cache.shared is not f1.cache.shared
          and mx.array_equal(lg_sub, lg_sub_ref).item()
          and mx.array_equal(lg_f1, lg_f1_ref).item(),
          f"nested fork of two-segment session stays 2-segment & bit-identical ({dtype})")

    # 4. Surgery(blocks=...) on two-segment vs single-segment
    blocks = np.zeros(600, dtype=np.float32)
    blocks[10:20] = -1e9
    blocks[50:60] = 3.0
    surg = Surgery(blocks=blocks)
    f1.surgery = surg
    ref_1.surgery = surg
    s_got = f1.verify([5001, 5002])
    s_ref = ref_1.verify([5001, 5002])
    f1.accept(2)
    ref_1.accept(2)
    check(mx.array_equal(s_got, s_ref).item(), f"Surgery(blocks=...) bit-identical on two-segment session ({dtype})")
    f1.surgery = None

    # 5. Fast-read prefill chunk appended on two-segment session (both masked-f16 and attn_many)
    st_fast = Stepper(model, kv_dtype=dtype, fast_read=True)
    ref_fr = Session(st_fast)
    ref_fr.prefill(base_ids[:2100])
    ref_fr_lg = ref_fr.prefill(extra_a * 4)
    src_fr = Session(st_fast)
    src_fr.prefill(base_ids[:2100])
    head_fr = src_fr.snapshot(apart=True)
    fork_fr = head_fr.fork()
    fork_fr_lg = fork_fr.prefill(extra_a * 4)
    check(fork_fr.cache.prefix_n > 0 and mx.array_equal(fork_fr_lg, ref_fr_lg).item(),
          f"fast_read prefill after two-segment fork bit-identical ({dtype})")


def test_store_roundtrip(model: Qwen4, tok: Qwen4Tokenizer, dtype) -> None:
    st = Stepper(model, kv_dtype=dtype)
    prompt = tok.encode(" ".join(f"Entry {i}: code {i * 17 % 101} status ok." for i in range(300)))[:2205]
    extra = tok.encode(" Summarize all entries concisely.")
    src = Session(st)
    src.prefill(prompt)
    head = src.snapshot(apart=True)
    fork = head.fork()
    lg = fork.prefill(extra)
    assert fork.cache.prefix_n > 0

    # Also test a two-segment session right at pos == mtp_n == prefix_n (with MTP)
    src0 = Session(st)
    src0.prefill(prompt[:2200])
    src0.draft(1234, 1)  # advances mtp_n from 2199 to 2200 == pos
    head0 = src0.snapshot(apart=True)
    fork0 = head0.fork()
    model.own(fork0.cache)
    assert fork0.cache.prefix_n == 2200 and fork0.cache.pos == 2200 and fork0.cache.mtp_n == 2200

    rng = random.Random(11)
    with tempfile.TemporaryDirectory(prefix="qwen4-prefix-store-") as d:
        for label, s_orig, lg_orig in [("pos>pn", fork, lg), ("pos==pn", fork0, None)]:
            p = Path(d) / f"{label}.qwen4"
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            a0 = mx.get_active_memory()
            info = store.save(s_orig, p, meta={"case": label}, logits=lg_orig)
            peak_extra = max(0, mx.get_peak_memory() - a0)
            got = store.load(st, p)
            b = got.session
            ok = (got.tokens == s_orig.cache.tokens and b.cache.cap == s_orig.cache.cap
                  and b.cache.pos == s_orig.cache.pos and b.cache.mtp_n == s_orig.cache.mtp_n
                  and b.cache.prefix_n == 0)
            if lg_orig is not None:
                ok = ok and mx.array_equal(got.logits, lg_orig.astype(mx.float32)).item()
            for _ in range(6):
                feed = [rng.randrange(1000, 100000) for _ in range(rng.choice([1, 2]))]
                la, lb = s_orig.verify(feed), b.verify(feed)
                ok = ok and mx.array_equal(la, lb).item()
                keep = rng.randrange(1, len(feed) + 1)
                s_orig.accept(keep)
                b.accept(keep)
                if s_orig.cache.mtp is not None:
                    nxt = rng.randrange(1000, 100000)
                    ok = ok and (s_orig.draft(nxt, 1) == b.draft(nxt, 1))
            check(ok and peak_extra < 64 * MB,
                  f"store.save/load on two-segment session ({label}, {dtype}) bit-identical & streaming",
                  f"file={info['bytes'] / MB:.1f} MB, save_peak_extra={peak_extra / MB:.1f} MB")


def test_six_workers_memory(model: Qwen4, tok: Qwen4Tokenizer, ctx: int, dtype) -> None:
    st = Stepper(model, kv_dtype=dtype)
    choose = lambda x: mx.argmax(x, axis=-1)  # noqa: E731
    prompt = tok.encode(Path(__file__).read_text())[:1024]

    # Warm up compiled graphs first so compile temporaries don't skew active memory
    w0 = Session(st)
    w0.prefill(prompt[:64])
    del w0

    gc.collect()
    gc.disable()
    try:
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()

        # Build one shared `--ctx` head (padded to ctx like tests/qwen4_shared.py)
        s = Session(st)
        lg = s.prefill(prompt)
        c = s.cache
        d = ctx - c.pos
        model.ensure_room(c, ctx)
        c.pos += d
        c.mtp_n += d
        c.tokens = [prompt[0]] * d + c.tokens
        head = s.snapshot(apart=True)
        del s, c
        mx.synchronize()
        mx.clear_cache()
        head_mem = mx.get_active_memory() - base
        prefix_bytes = head.attn_nbytes()

        # Spawn 6 concurrent workers from the frozen head, prefill unique questions, decode 8 batched passes
        workers, lanes = [], []
        for i in range(6):
            w = head.fork()
            q = tok.encode(f"\nWorker {i} question: count occurrences of keyword_{i} and explain.") * 8
            w.reserve(len(q) + 64)
            w_lg = w.prefill(q)
            ln = step.Lane(w, choose, 1)
            ln.start(w_lg)
            workers.append((w, w_lg))
            lanes.append(ln)
        del w, w_lg, ln
        for _ in range(8):
            step.advance(lanes)
        del lanes

        # Put head + all 6 workers on a Shelf (which also compacts NT>1 sliced LinStates before keeping)
        shelf = Shelf(max_entries=16, max_bytes=64 * GB)
        shelf.put("head", list(head.cache.tokens), head, lg)
        for i, (w, w_lg) in enumerate(workers):
            shelf.put("prompt", list(w.cache.tokens), w, w_lg)
        del w, w_lg

        mx.synchronize()
        mx.clear_cache()
        total_mem = mx.get_active_memory() - base
        extra_6 = total_mem - head_mem
        all_shared_prefix = all(w.cache.prefix_n > 0 and w.cache.shared.prefix_shared is head.cache.shared for w, _ in workers)
        # 6 workers must NOT allocate 6x prefix: extra memory is only 6 * (small states + 1024-row suffix)
        check(all_shared_prefix and extra_6 < max(prefix_bytes * 0.6, 0.8 * GB),
              f"6 concurrent workers at {ctx:,} ctx share 1 prefix copy ({dtype})",
              f"head={head_mem / GB:.2f} GB, +6 workers={extra_6 / GB:.2f} GB (prefix={prefix_bytes / GB:.2f} GB)")

        # Shelf.nbytes() deduplication: with head + 6 workers, and after evicting head
        counted_with_head = shelf.nbytes()
        # Evict head while 6 workers remain on the shelf
        shelf.items.pop((None, tuple(head.cache.tokens)))
        del head, lg
        counted_without_head = shelf.nbytes()
        expected_max = prefix_bytes + sum(w.nbytes() - w.prefix_attn_nbytes() for w, _ in workers) + 64 * MB
        check(abs(counted_with_head - total_mem) < 128 * MB
              and counted_with_head <= expected_max
              and abs(counted_without_head - counted_with_head) < 128 * MB,
              f"Shelf.nbytes() deduplicates shared prefix with and without head ({dtype})",
              f"actual={total_mem / GB:.2f} GB, shelf_with_head={counted_with_head / GB:.2f} GB, shelf_no_head={counted_without_head / GB:.2f} GB")

        shelf.items.clear()
        workers.clear()
        del shelf, workers
        mx.synchronize()
        mx.clear_cache()
        left = mx.get_active_memory() - base
        check(left < 64 * MB, f"GC-disabled cleanup frees prefix and all 6 workers ({dtype})", f"left={left / MB:+.1f} MB")
    finally:
        gc.enable()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--kv", default="f16,q8", help="comma-separated kv dtypes to test (default: f16,q8)")
    args = ap.parse_args()

    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    tok = Qwen4Tokenizer()
    for name in args.kv.split(","):
        dt = kv_dtype(name.strip())
        test_bit_exact(model, tok, dt)
        test_store_roundtrip(model, tok, dt)
        test_six_workers_memory(model, tok, args.ctx, dt)
    print(f"\n{'FAILED: ' + str(FAILS) + ' check(s)' if FAILS else 'all ok'}")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
