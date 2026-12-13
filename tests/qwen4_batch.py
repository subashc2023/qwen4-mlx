"""Several sessions stepped together: the same logits as alone, bit for bit, and how fast.

    python tests/qwen4_batch.py [--gguf ...] [--mtp ...] [--rounds 12] [--gen 128] [--lanes 1,2,3,4] [--skip-speed] [--q8] [--kv f16|f32|q8]

1. Exactness: sessions of different lengths (one past the 2,051 tokens where the sparse attention starts
   choosing, so with other buffer sizes too) feed 1 or 2 tokens a round and keep a random number of them;
   their logits in one `verify_many` must equal, bit for bit, those of the same session verified alone, and
   `draft_many`'s guesses those of `Session.draft`.
2. Greedy decoding of several prompts together (`advance`, drafting on) gives each one the tokens it gets alone.
3. Speed: tokens per second for 1..4 lanes decoding together, drafting on and off.
"""

import argparse
import random
import time

import mlx.core as mx

from qwen4.cli import find_gguf, find_mtp, kv_dtype
from qwen4.model import Qwen4
from qwen4.step import Decoder, Lane, Session, Stepper, advance, draft_many, verify_many
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

PROMPTS = [
    "Write a Python function that parses an ISO 8601 date string into a datetime without using dateutil. Include tests.",
    "Explain to a new engineer how a hash map handles collisions, in three short paragraphs.",
    "List ten countries in Africa with their capitals, as a markdown table.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
]


def greedy(lg):
    return mx.argmax(lg, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--lanes", default="1,2,3,4")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--q8", action="store_true", help="dense matrices at Q8_0 (the server's default)")
    ap.add_argument("--kv", default="f16", choices=["f16", "f32", "q8"], help="the key/value cache's form")
    args = ap.parse_args()
    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(args.mtp or find_mtp()), dense_q8=args.q8)
    st = Stepper(model, kv_dtype=kv_dtype(args.kv))
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    rng = random.Random(0)
    failures = 0

    # 1. exactness of verify_many / draft_many against the same sessions alone
    filler = " ".join(f"item {i}: the quick brown fox jumps over the lazy dog." for i in range(260))
    bases = []
    for text in [PROMPTS[0], filler + " Summarise the list.", PROMPTS[1] + " " + filler[:3000]]:
        s = Session(st)
        ids = enc.encode([{"role": "user", "content": text}], reasoning_effort="off")
        s.prefill(ids)
        bases.append(s)
    print("contexts", [s.n_tokens for s in bases], "capacities", [s.cache.cap for s in bases], flush=True)
    alone = [s.fork() for s in bases]
    together = [s.fork() for s in bases]
    worst = 0.0
    for r in range(args.rounds):
        feeds = [[rng.randrange(1000, 200000) for _ in range(rng.choice([1, 2]))] for _ in bases]
        la = [a.verify(f) for a, f in zip(alone, feeds)]
        lt = verify_many(together, feeds)
        for b, (x, y) in enumerate(zip(la, lt)):
            if not mx.array_equal(x, y).item():
                failures += 1
                d = mx.abs(x - y).max().item()
                worst = max(worst, d)
                print(f"  round {r} session {b}: logits differ (max |d| {d:.3g})")
        for a, t, f in zip(alone, together, feeds):
            keep = rng.randrange(1, len(f) + 1)
            a.accept(keep)
            t.accept(keep)
        nxt = [rng.randrange(1000, 200000) for _ in bases]
        da = [a.draft(n, 1)[0] for a, n in zip(alone, nxt)]
        dt = draft_many(together, nxt)
        if da != dt:
            failures += 1
            print(f"  round {r}: drafts differ {da} vs {dt}")
    print(f"1. verify_many / draft_many vs alone over {args.rounds} rounds: {'bit-identical' if not failures else f'{failures} mismatches, worst {worst:.3g}'}"
          f"; contexts now {[s.n_tokens for s in together]}", flush=True)

    # 2. greedy decoding together = alone
    stop = tok.stop_ids
    starts = []
    for text in PROMPTS:
        s = Session(st)
        lg = s.prefill(enc.encode([{"role": "user", "content": text}], reasoning_effort="off"))
        starts.append((s, lg))
    ref = []
    for s, lg in starts:
        out = []
        for t in Decoder(s.fork(), greedy, 1, stop).tokens(lg):
            out.append(t)
            if len(out) >= args.gen or t in stop:
                break
        ref.append(out)
    lanes = []
    outs = [[] for _ in starts]
    for s, lg in starts:
        ln = Lane(s.fork(), greedy, 1)
        lanes.append(ln)
    for i, (ln, (_, lg)) in enumerate(zip(lanes, starts)):
        outs[i].append(ln.start(lg))
    live = [i for i in range(len(lanes)) if outs[i][-1] not in stop]
    while live:
        got = advance([lanes[i] for i in live], stop)
        for i, toks in zip(list(live), got):
            for t in toks:
                if len(outs[i]) < args.gen:
                    outs[i].append(t)
            if outs[i][-1] in stop or len(outs[i]) >= args.gen:
                live.remove(i)
    same = [o[: len(r)] == r for o, r in zip(outs, ref)]
    if not all(same):
        failures += 1
    print(f"2. greedy, {len(starts)} prompts together vs alone: {'identical' if all(same) else same} "
          f"({[len(o) for o in outs]} tokens; drafts kept {sum(ln.accepted for ln in lanes)}/{sum(ln.drafted for ln in lanes)})", flush=True)

    # 3. speed
    if not args.skip_speed:
        for n in [int(x) for x in args.lanes.split(",")]:
            for draft in (True, False):
                for rep in range(2):  # the first traces
                    lanes = [Lane(starts[i % len(starts)][0].fork(), greedy, 1) for i in range(n)]
                    for i, ln in enumerate(lanes):
                        ln.start(starts[i % len(starts)][1])
                    count = [1] * n
                    t0 = time.perf_counter()
                    live = list(range(n))
                    while live:
                        got = advance([lanes[i] for i in live], stop, draft=draft)
                        for i, toks in zip(list(live), got):
                            count[i] += len(toks)
                            if toks[-1] in stop or count[i] >= args.gen:
                                live.remove(i)
                    dt = time.perf_counter() - t0
                total = sum(count)
                kept = sum(ln.accepted for ln in lanes) / max(1, sum(ln.drafted for ln in lanes))
                print(f"3. {n} lane(s), drafting {'on ' if draft else 'off'}: {total / dt:6.1f} tok/s in all, {total / dt / n:6.1f} per lane"
                      f"{f'  (drafts kept {kept:.0%})' if draft else ''}", flush=True)
    print("FAILED" if failures else "all ok")


if __name__ == "__main__":
    main()
