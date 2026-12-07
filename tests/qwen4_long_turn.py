"""Turns after long reads at long context, timed pass by pass, in one process run as the server is.

On 2026-12-04 a Pi conversation through the server (qwen4/README.md, "A long conversation through Pi") decoded slower as it
grew, and past 380k the answer after each ~25k-token read stalled (132 tokens at 3.4 tok/s at 386k). The cause found
with this: every decode pass copied the trunk's attention buffers (fixed 2026-12-05; tests/qwen4_in_place.py). From a
337k base, turns at 361k, 387k, 411k generated at 22, 14, 15 tok/s before the fix (passes 61-90 ms, the first ones
after a read 0.2-0.5 s, peak 76.5 GB) and at 97, 68, 71 after (passes 17 ms, one first pass of 0.2-0.4 s, peak 65 GB).
That first pass copied the buffers once (the prompt snapshot shared them); with forks standing on the same buffers
(tests/qwen4_shared.py) it is 0.03-0.35 s and the peak 55 GB.

    python tests/qwen4_long_turn.py [--at 384000] [--turns 2] [--variant ...] [--no-fast-read]

An Engine runs as the server's does (on the main thread, its shelf and memory guard as `qwen4 serve
--fast-read --cache-gb 16 --memory-gb 88`). The conversation so far comes from tests/qwen4_long_base.py (a conversation of source files saved
at 128k, 256k, 384k and 500k tokens: built once, loaded in seconds) and goes on the shelf as its kept turn. Then
`--turns` turns of two more files each (~26k tokens) follow, each answered in a few sentences, every one starting
from the one before; the read and each decode round are timed, with MLX's memory beside them. `--variant` tries the
server without its snapshot at the end of each prompt, or with MLX's buffer cache emptied before decoding.
"""

import argparse
import gc
import queue
import subprocess
import threading
import time

import mlx.core as mx

import qwen4_long_base as long_base
from qwen4.cli import find_gguf, find_mtp
from qwen4.model import Qwen4
from qwen4.server import Engine, Job, Sampling, Shelf
from qwen4.step import Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

GB = 2**30
ASK = "Describe in three or four sentences what each of the two files above implements."


def vm() -> dict:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    got = {}
    for ln in out.splitlines():
        k, _, v = ln.partition(":")
        if k.strip() in ("Pageins", "Pageouts", "Swapins", "Swapouts", "Pages occupied by compressor"):
            got[k.strip()] = int(v.strip().rstrip("."))
    return got


class Probe:
    """Times the engine's prompt chunks, starts and decode rounds (wrapped methods), with MLX's memory after each."""

    def __init__(self, engine: Engine):
        self.events = []
        for name in ("_read", "_start", "_round"):
            self._wrap(engine, name)

    def _wrap(self, engine, name):
        fn = getattr(engine, name)

        def timed(*a, **k):
            t0 = time.perf_counter()
            r = fn(*a, **k)
            self.events.append((name, t0, time.perf_counter() - t0, mx.get_active_memory(), mx.get_cache_memory()))
            return r

        setattr(engine, name, timed)

    def since(self, i: int):
        return self.events[i:]


def ask(inbox: queue.Queue, tokens: list[int], max_tokens: int) -> tuple[str, dict, list[float]]:
    job = Job(tokens, Sampling(0.0, 1.0, 0, 0.0), max_tokens=max_tokens, seed=0, thinking=False, use_cache=True)
    inbox.put(job)
    text, stamps = [], []
    while True:
        kind, *rest = job.out.get(timeout=3600)
        if kind == "event":
            stamps.append(time.perf_counter())
            if rest[0][0] == "content":
                text.append(rest[0][1])
        elif kind == "start":
            stamps.append(time.perf_counter())
        elif kind == "done":
            return "".join(text), rest[0], stamps
        elif kind == "error":
            raise RuntimeError(rest)


def report(name: str, info: dict, events: list, v0: dict, v1: dict) -> dict:
    reads = [e for e in events if e[0] == "_read"]
    rounds = [e for e in events if e[0] == "_round"]
    starts = [e for e in events if e[0] == "_start"]
    new = info["prompt_tokens"] - info["cached_tokens"]
    dec = info["decode_seconds"]
    print(f"{name}: prompt {info['prompt_tokens']} tok ({info['cached_tokens']} cached, {info['cache']}), read {new} in {info['prompt_seconds']:.1f}s "
          f"= {new / max(info['prompt_seconds'], 1e-9):.0f} tok/s; generated {info['completion_tokens']} in {dec:.1f}s = {info['completion_tokens'] / dec:.1f} tok/s", flush=True)
    if starts:
        s = starts[-1]
        print(f"   start (prompt snapshot, first token): {s[2] * 1e3:.0f} ms; active {s[3] / GB:.1f} GB, cache {s[4] / GB:.1f} GB", flush=True)
    for i, r in enumerate(rounds):
        if i < 6 or r[2] > 0.5 or i == len(rounds) - 1:
            print(f"   round {i:3d}: {r[2] * 1e3:8.0f} ms; active {r[3] / GB:5.1f} GB, cache {r[4] / GB:5.1f} GB", flush=True)
    if rounds:
        ms = sorted(r[2] for r in rounds)
        print(f"   rounds: {len(rounds)}, median {ms[len(ms) // 2] * 1e3:.0f} ms, max {ms[-1] * 1e3:.0f} ms, sum {sum(ms):.1f}s", flush=True)
    if reads:
        print(f"   prompt chunks: {len(reads)}, last {reads[-1][2]:.2f}s; active after the last {reads[-1][3] / GB:.1f} GB, cache {reads[-1][4] / GB:.1f} GB", flush=True)
    dv = {k: v1[k] - v0.get(k, 0) for k in v1}
    print(f"   vm_stat during: {dv}; peak {mx.get_peak_memory() / GB:.1f} GB", flush=True)
    return {"tps": info["completion_tokens"] / dec, "first": rounds[0][2] if rounds else None, "max_round": max((r[2] for r in rounds), default=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--at", type=int, default=384_000, help="tokens of conversation before the timed turns (a length tests/qwen4_long_base.py saved)")
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--fast-read", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--cache-gb", type=float, default=16)
    ap.add_argument("--memory-gb", type=float, default=88)
    ap.add_argument("--variant", default="as-is", choices=["as-is", "no-prompt-snapshot", "clear-cache"])
    args = ap.parse_args()

    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    stepper = Stepper(model, fast_read=args.fast_read)
    print(f"loaded: {mx.get_active_memory() / GB:.1f} GB", flush=True)
    inbox: queue.Queue = queue.Queue()
    engine = Engine(stepper, tok, inbox, cache_entries=32, cache_gb=args.cache_gb, log=print, parallel=4, memory_gb=args.memory_gb)
    engine.warm()
    if args.variant == "no-prompt-snapshot":
        put = Shelf.put
        Shelf.put = lambda self, kind, tokens, session, logits: None if kind == "prompt" else put(self, kind, tokens, session, logits)
    elif args.variant == "clear-cache":
        start = engine._start
        engine._start = lambda st: (mx.clear_cache(), start(st))[1]
    probe = Probe(engine)

    t0 = time.perf_counter()
    base = long_base.load(stepper, args.at)
    engine.shelf.put("turn", base.tokens, base.session, base.logits)
    print(f"the conversation so far: {len(base.tokens)} tok, loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    convo = list(base.messages)
    later = [long_base.user(base.spare, j, ASK) for j in range(0, 2 * args.turns, 2)]
    del base
    state: dict = {}

    def converse():
        try:
            gc.collect()
            mx.clear_cache()
            mx.reset_peak_memory()
            for t, msg in enumerate(later):
                convo.append(msg)
                tokens = enc.encode(convo, reasoning_effort="off")
                k, v0 = len(probe.events), vm()
                reply, info, stamps = ask(inbox, tokens, args.max_tokens)
                time.sleep(0.5)
                state.setdefault("results", []).append(report(f"turn {t}", info, probe.since(k), v0, vm()))
                convo.append({"role": "assistant", "content": reply})
        finally:
            engine.stop()

    threading.Thread(target=converse, daemon=True).start()
    engine.run()
    for r in state.get("results", []):
        print(r)


if __name__ == "__main__":
    main()
