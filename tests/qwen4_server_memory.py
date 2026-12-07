"""A finished request lets go of its session without Python's cycle collector.

A long-lived server seldom runs a full collection, so a session held in a reference cycle stays in memory.
On 2026-12-05 one did (each request's stream and its lane referred to each other; and the engine's loop kept
the last request's stream until the next one came): over a Pi conversation
growing to 256k tokens the server came to hold ~55 GB of finished requests' sessions beyond its kept ones,
went past MLX's memory limit, and decoded at 0.4 tok/s.

    python tests/qwen4_server_memory.py [--gguf ...] [--turns 6] [--words 2500] [--cache-gb 1]

An Engine runs (on the main thread, as in the server) with the cycle collector off. A conversation goes through it, each turn adding a
few thousand tokens, its sessions kept on a shelf of `--cache-gb` (so older ones are dropped). After each
request the memory in use beyond the start must stay within what the shelf holds plus a margin, and with the
shelf emptied at the end, within the margin alone. Every turn must start from the one before (the shelf keeps the
session just put even when it alone is over the limit, as the last turns' are here: until 2026-12-05 it did not,
and a conversation larger than the shelf was read again from its start every turn).
"""

import argparse
import gc
import queue
import threading
import time

import mlx.core as mx

from qwen4.cli import find_gguf, find_mtp
from qwen4.model import Qwen4
from qwen4.server import Engine, Job, Sampling
from qwen4.step import Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

MARGIN = 512 * 2**20  # while sessions are kept: transient arrays (up to ~0.3 GB seen right after a request)
EMPTY_MARGIN = 64 * 2**20  # with nothing kept


def ask(engine: Engine, inbox: queue.Queue, tokens: list[int]) -> tuple[str, dict]:
    job = Job(tokens, Sampling(0.0, 1.0, 0, 0.0), max_tokens=24, seed=0, thinking=False, use_cache=True)
    inbox.put(job)
    text = []
    while True:
        kind, *rest = job.out.get(timeout=600)
        if kind == "event" and rest[0][0] == "content":
            text.append(rest[0][1])
        elif kind == "done":
            return "".join(text), rest[0]
        elif kind == "error":
            raise RuntimeError(rest)


def settled(engine: Engine) -> None:
    """Wait until the engine has nothing in flight and has kept what it keeps after a request."""
    for _ in range(200):
        if not engine.streams and not engine.waiting and engine.inbox.empty():
            time.sleep(0.2)
            if not engine.streams:
                return
        time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--words", type=int, default=2500, help="words of new text a turn (~1.3 tokens each)")
    ap.add_argument("--cache-gb", type=float, default=1.0)
    args = ap.parse_args()

    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    stepper = Stepper(model)
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    inbox: queue.Queue = queue.Queue()
    engine = Engine(stepper, tok, inbox, cache_entries=8, cache_gb=args.cache_gb, log=lambda s: None, parallel=1)
    engine.warm()
    result = {}
    threading.Thread(target=converse, args=(engine, inbox, enc, args, result), daemon=True).start()
    engine.run()  # until the conversation stops it
    print("FAILED" if result.get("failures", 1) else "all ok")


def converse(engine: Engine, inbox: queue.Queue, enc: ChatEncoder, args, result: dict) -> None:
    try:
        result["failures"] = turns(engine, inbox, enc, args)
    finally:
        engine.stop()


def turns(engine: Engine, inbox: queue.Queue, enc: ChatEncoder, args) -> int:
    gc.collect()
    gc.disable()
    mx.clear_cache()
    base = mx.get_active_memory()
    messages, failures, worst, kept_to = [], 0, 0, 0
    for t in range(args.turns):
        filler = " ".join(f"Ledger {t}.{i}: crate {i * 7 % 113} weighs {i * 31 % 97} kg." for i in range(args.words // 7))
        messages.append({"role": "user", "content": filler + f" Which crate in ledger {t} weighs the most? Answer in one line."})
        tokens = enc.encode(messages, reasoning_effort="off")
        reply, info = ask(engine, inbox, tokens)
        messages.append({"role": "assistant", "content": reply})
        settled(engine)
        mx.clear_cache()
        extra = mx.get_active_memory() - base - engine.shelf.nbytes()
        worst = max(worst, extra)
        ok = extra <= MARGIN
        failures += not ok
        if info["cached_tokens"] < kept_to:
            failures += 1
            print(f"turn {t}: started from {info['cached_tokens']} tokens, not the {kept_to} of the turn before: NOT KEPT", flush=True)
        kept_to = len(tokens)
        print(f"turn {t}: prompt {len(tokens):6d} tok ({info['cached_tokens']:6d} cached), kept {len(engine.shelf.items)} "
              f"({engine.shelf.nbytes() / 2**30:.2f} GB); in use beyond the start and the kept: {extra / 2**30:+.2f} GB "
              f"{'ok' if ok else 'TOO MUCH (a finished request is still held)'}", flush=True)
    engine.shelf.items.clear()
    mx.clear_cache()
    left = mx.get_active_memory() - base
    ok = left <= EMPTY_MARGIN
    failures += not ok
    print(f"shelf emptied: {left / 2**30:+.2f} GB in use beyond the start {'ok' if ok else 'TOO MUCH'}")
    gc.enable()
    return failures


if __name__ == "__main__":
    main()
