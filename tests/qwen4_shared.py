"""Sessions forked from one another share their attention buffers, and still go their own ways.

A conversation only appends, so a kept copy of it (`Session.snapshot`) and a continuation of it (`Session.fork`)
stand on the same buffers: one session writes them, the others read their own rows, and one that cannot write them
gets a copy of its rows when it first writes (`Qwen4.own`). Until 2026-12-05 every fork's first write copied the
buffers whole: at 400k, ~13 GB at the first prompt chunk and again at the first decode pass of every request.

    python tests/qwen4_shared.py [--gguf ...] [--ctx 131072]

0. After a prompt, a session holds the memory it counts and no more (its small states were slices that kept a
   whole chunk's activations alive: ~2 GB a kept prompt snapshot that no limit counted).
1. Tokens: from one prompt, a reference session decodes alone; then, on shared buffers, a snapshot is kept, the
   session decodes (the same tokens), a fork of the snapshot decodes (the same), two forks of one kept turn go on
   with different text in one batched pass and each matches a session that did so alone, and the snapshot, forked
   last of all, still gives the reference's tokens.
2. Memory and time at `--ctx`: keeping a snapshot and decoding, then forking the kept turn, reading a chunk and
   decoding, adds no copy of the buffers; a fork that must go its own way copies its rows once.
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
choose = lambda x: mx.argmax(x, axis=-1)  # noqa: E731


def plain(s: Session, lg: mx.array, n: int) -> list[int]:
    """n tokens by plain steps: all fed to the session but the last."""
    out = [int(mx.argmax(lg).item())]
    while len(out) < n:
        out.append(int(mx.argmax(s.step([out[-1]])[-1]).item()))
    return out


def check(what: str, ok: bool) -> int:
    print(f"{what:86s} {'ok' if ok else 'DIFFERENT'}", flush=True)
    return 0 if ok else 1


def tokens_test(st: Stepper, tok: Qwen4Tokenizer) -> int:
    prompt = tok.encode(open(__file__).read())[:1500]
    more_a = tok.encode("\n\nNow the same again, in French:\n")
    more_b = tok.encode("\n\nA short poem about rain on a tin roof:\n")
    N = 48
    fails = 0

    Session(st).prefill(prompt[:64])  # whatever a first pass leaves behind
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    ref = Session(st)
    lg = ref.prefill((prompt * 3)[:4096])  # two whole chunks
    mx.synchronize()
    mx.clear_cache()
    held, counted = mx.get_active_memory() - base, ref.nbytes() + lg.nbytes
    fails += check(f"after a prompt a session holds what it counts ({counted / 2**20:.0f} MB; in use {held / 2**20:.0f} MB)", held < counted + 32 * 2**20)
    ref = Session(st)
    want = plain(ref, ref.prefill(prompt), N)

    def alone(more):  # the prompt, the first N - 1 tokens, `more`, then N tokens: in a session of its own
        s = Session(st)
        s.prefill(prompt + want[:-1])
        return plain(s, s.prefill(more), N)

    want_a, want_b = alone(more_a), alone(more_b)

    s = Session(st)
    lg = s.prefill(prompt)
    snap = s.snapshot()
    fails += check("a snapshot shares the buffers", snap.cache.shared is s.cache.shared and snap.cache.layers[-1] is s.cache.layers[-1])
    fails += check("the session decodes on, the snapshot kept", plain(s, lg, N) == want and s.cache.shared is snap.cache.shared)
    f = snap.fork()
    fails += check("a fork of the snapshot, with the session past it, decodes the same on rows of its own",
                   plain(f, lg, N) == want and f.cache.shared is not s.cache.shared)
    a, b = s.fork(), s.fork()  # s is a kept turn: two requests go on from it at once
    la, lb = a.prefill(more_a), b.prefill(more_b)
    fails += check("of two forks of a kept turn, one writes the buffers and the other its own", (a.cache.shared is s.cache.shared) != (b.cache.shared is s.cache.shared))
    lanes = [step.Lane(a, choose, 1), step.Lane(b, choose, 1)]
    outs = [[lanes[0].start(la)], [lanes[1].start(lb)]]
    while min(map(len, outs)) < N:
        for o, got in zip(outs, step.advance(lanes)):
            o += got
    fails += check("the two, decoded together, each as alone", outs[0][:N] == want_a and outs[1][:N] == want_b)
    c, d = s.fork(), s.fork()  # both forked before either writes, and written in one pass
    lanes = [step.Lane(c, choose, 1), step.Lane(d, choose, 1)]
    lgs = s.step([want[-1]])[-1]  # s itself goes on too (it copies its rows: c and d were forked from it)
    nxt = int(mx.argmax(lgs).item())
    outs = [[nxt], [nxt]]
    for ln in lanes:
        ln.t = want[-1]
    while min(map(len, outs)) < 8:
        for o, got in zip(outs, step.advance(lanes)):
            o += got
    more = plain(s, lgs, 8)
    fails += check("two forks and their parent, all going on with the same token, agree", outs[0][1:8] == outs[1][1:8] == more[:7] or (print(outs, more) or False))
    g = snap.fork()
    fails += check("the snapshot, forked last of all, still decodes the same", plain(g, lg, N) == want)
    del a, b, c, d, f, g, s, snap
    return fails


def padded(st: Stepper, prompt: list[int], n: int) -> tuple[Session, mx.array]:
    s = Session(st)
    lg = s.prefill(prompt)
    c = s.cache
    d = n - c.pos
    st.model.ensure_room(c, n + 8192)
    c.pos += d
    c.mtp_n += d
    c.tokens = [prompt[0]] * d + c.tokens
    return s, lg


def measured(what: str, fn, limit: int, bufs: int) -> int:
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    a0 = mx.get_active_memory()
    t0 = time.perf_counter()
    fn()
    mx.synchronize()
    ms, added = (time.perf_counter() - t0) * 1e3, mx.get_peak_memory() - a0
    ok = added < limit
    print(f"{what:58s} {ms:8.1f} ms; peak memory added {added / GB:5.2f} GB of {bufs / GB:.2f} GB of buffers  {'ok' if ok else 'COPIED'}", flush=True)
    return 0 if ok else 1


def memory_test(st: Stepper, tok: Qwen4Tokenizer, ctx: int) -> int:
    prompt = tok.encode(open(__file__).read() * 4)[:3000]
    s, lg = padded(st, prompt, ctx)
    w, _ = padded(st, prompt, 4096)  # warm the kernels at these shapes first
    ln = step.Lane(w, choose, 1)
    ln.start(lg)
    step.advance([ln])
    del w, ln
    bufs = s.attn_nbytes()
    fails = 0
    kept = {}

    def turn():  # as the server: keep the prompt's end, decode, keep the turn
        kept["prompt"] = s.snapshot()
        ln = step.Lane(s, choose, 1)
        ln.start(lg)
        for _ in range(8):
            step.advance([ln])

    fails += measured("a snapshot kept, then 8 decode passes", turn, bufs // 8, bufs)
    state = {}

    def next_request():  # the next request goes on from the kept turn: a prompt chunk, a snapshot, decode passes
        r = s.fork()
        lg2 = r.prefill(prompt[:256])
        kept["prompt2"] = r.snapshot()
        ln = step.Lane(r, choose, 1)
        ln.start(lg2)
        for _ in range(8):
            step.advance([ln])
        state["r"] = r

    fails += measured("a fork of the kept turn: 256 tokens read, 8 passes", next_request, bufs // 8 + GB, bufs)
    fails += check("all of them on one set of buffers", len({id(x.cache.shared) for x in (s, state["r"], *kept.values())}) == 1)

    def branch():  # an earlier snapshot goes another way: shares the frozen prefix zero-copy, allocates only a tiny suffix
        r = kept["prompt"].fork()
        ln = step.Lane(r, choose, 1)
        ln.start(lg)
        for _ in range(8):
            step.advance([ln])
        state["b"] = r

    mx.synchronize()
    mx.clear_cache()
    a0 = mx.get_active_memory()
    t0 = time.perf_counter()
    branch()
    mx.synchronize()
    grew = mx.get_active_memory() - a0
    ok = grew < bufs // 8 + 256 * 2**20 and state["b"].cache.shared is not s.cache.shared and state["b"].cache.prefix_n > 0
    fails += not ok
    print(f"{'a fork of the earlier snapshot: shared prefix, 8 passes':58s} {(time.perf_counter() - t0) * 1e3:8.1f} ms; memory in use grew {grew / GB:5.2f} GB  {'ok' if ok else 'WRONG'}", flush=True)
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--ctx", type=int, default=131072)
    args = ap.parse_args()
    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    st = Stepper(model)
    tok = Qwen4Tokenizer()
    fails = tokens_test(st, tok)
    fails += memory_test(st, tok, args.ctx)
    print("FAILED" if fails else "all ok")


if __name__ == "__main__":
    main()
