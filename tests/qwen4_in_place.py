"""The cache buffers are updated in place: a decode pass or a prompt chunk does not copy them.

Until 2026-12-05 every decode pass copied the trunk's attention buffers (`verify_many` kept a reference to the last
session's old buffers in a loop variable, so MLX could not write over them): ~10 GB a pass at 400k, which made a
pass ~0.1 ms slower per 1k tokens of context (59 ms at 400k against 20 ms after the fix).

    python tests/qwen4_in_place.py [--gguf ...] [--ctx 131072]

Sessions are a short real prompt with their buffers grown to `--ctx` rows and their position moved there (the rows
between are empty: the time and memory of a pass do not depend on what they hold). Then, with MLX's peak memory
reset before each: decode passes of one lane with MTP drafting, of three lanes together, plain steps, and a prompt
chunk. A pass may add at most an eighth of the buffers' size to the peak (a copy would add all of it); a prompt
chunk, whose activations take a few GB, at most three quarters of the difference in the buffers' size from half the
context (its block scores grow with the context, 0.84-0.90 GB of that at 131k; a copy would add all of it on top).
"""

import argparse
import time

import mlx.core as mx

from qwen4 import step
from qwen4.cli import find_gguf, find_mtp
from qwen4.model import Qwen4
from qwen4.step import Session, Stepper
from qwen4.tokenizer import Qwen4Tokenizer

GB = 2**30


def padded(st: Stepper, prompt: list[int], n: int) -> tuple[Session, mx.array]:
    """A session of `prompt`, then moved to position n (the rows between empty)."""
    s = Session(st)
    lg = s.prefill(prompt)
    c = s.cache
    d = n - c.pos
    st.model.ensure_room(c, n + 4096)
    c.pos += d
    c.mtp_n += d
    c.tokens = [prompt[0]] * d + c.tokens
    return s, lg


def peak_added(fn, rounds: int) -> tuple[float, int]:
    """ms per call, and the most memory in use beyond what was before, over `rounds` calls (after a first)."""
    fn()  # once first: a retrace, a buffer that grows
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    a0 = mx.get_active_memory()
    t0 = time.perf_counter()
    for _ in range(rounds):
        fn()
    mx.synchronize()
    return (time.perf_counter() - t0) / rounds * 1e3, mx.get_peak_memory() - a0


def measured(what: str, fn, bufs: int, rounds: int) -> bool:
    ms, added = peak_added(fn, rounds)
    ok = added < bufs / 8
    print(f"{what:34s} {ms:7.1f} ms; peak memory added {added / GB:5.2f} GB of {bufs / GB:.2f} GB of buffers  {'ok' if ok else 'COPIED'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--ctx", type=int, default=131072)
    args = ap.parse_args()
    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    st = Stepper(model)
    tok = Qwen4Tokenizer()
    prompt = tok.encode(open(__file__).read() * 8)[:3000]
    choose = lambda x: mx.argmax(x, axis=-1)  # noqa: E731
    failures = 0

    s, lg = padded(st, prompt, args.ctx)
    bufs = s.nbytes()
    one = step.Lane(s, choose, 1)
    one.start(lg)
    failures += not measured("one lane, MTP drafting: a pass", lambda: step.advance([one]), bufs, 20)
    failures += not measured("plain step", lambda: mx.eval(s.step([prompt[1]])), bufs, 20)
    del one, s, lg

    # a prompt chunk's activations take 2-4 GB, growing a little with context: compare the chunk at half the context
    ms, added, b = [], [], []
    for n in (args.ctx // 2, args.ctx):
        s, lg = padded(st, prompt, n)
        b.append(s.nbytes())
        got = peak_added(lambda: mx.eval(s.prefill(prompt[:2048])), 2)
        ms.append(got[0])
        added.append(got[1])
        del s, lg
    ok = added[1] - added[0] < (b[1] - b[0]) * 3 / 4
    failures += not ok
    print(f"{'prompt chunk of 2,048 tokens':34s} {ms[1]:7.1f} ms; peak memory added {added[1] / GB:5.2f} GB, {(added[1] - added[0]) / GB:+.2f} GB "
          f"against half the context, whose buffers are {(b[1] - b[0]) / GB:.2f} GB smaller  {'ok' if ok else 'COPIED'}", flush=True)

    lanes, bufs = [], 0
    for n in (args.ctx, args.ctx // 2, args.ctx // 4):
        s, lg = padded(st, prompt, n)
        bufs = max(bufs, s.nbytes())  # a copy of the smallest would add a quarter of the largest: compare with that
        ln = step.Lane(s, choose, 1)
        ln.start(lg)
        lanes.append(ln)
    failures += not measured("three lanes: a pass", lambda: step.advance(lanes), bufs // 4, 20)
    print("FAILED" if failures else "all ok")


if __name__ == "__main__":
    main()
