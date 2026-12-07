"""qwen4/store.py: a saved and reloaded session steps exactly as the original.

    python tests/qwen4_store.py [--gguf ...] [--rounds 16]

Sessions of a short and a long context (past the 2,051 tokens where the sparse attention starts choosing),
each after some decoding with MTP drafts so the block's buffers and pending residuals are in use, are saved,
loaded, and then fed the same tokens as a fork of the original: logits and drafts must agree bit for bit.
Also: a file of another form (a float32 key/value cache, the other dense-matrix form) is refused.
"""

import argparse
import random
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from qwen4 import store
from qwen4.cli import find_gguf, find_mtp
from qwen4.model import Qwen4
from qwen4.step import Decoder, Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--rounds", type=int, default=16)
    args = ap.parse_args()
    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()))
    st = Stepper(model)
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    rng = random.Random(1)
    tmp = Path(tempfile.mkdtemp(prefix="qwen4-store-"))
    failures = 0
    filler = " ".join(f"Note {i}: shelf {i % 17} holds {i * 13 % 101} jars." for i in range(320))
    for name, text in [("short", "Write a limerick about a cat."), ("long", filler + " Which shelf holds the most jars?")]:
        s = Session(st)
        lg = s.prefill(enc.encode([{"role": "user", "content": text}], reasoning_effort="off"))
        dec = Decoder(s, lambda x: mx.argmax(x, axis=-1), 1, tok.stop_ids)
        for i, t in enumerate(dec.tokens(lg)):
            if i >= 20:
                break
        logits = s.step([t])[-1]
        path = tmp / f"{name}.qwen4"
        done = store.save(s, path, meta={"name": name}, logits=logits)
        t0 = time.perf_counter()
        got = store.load(st, path)
        load_s = time.perf_counter() - t0
        b = got.session
        same_logits = mx.array_equal(got.logits, logits.astype(mx.float32)).item()
        ok = same_logits and got.tokens == s.cache.tokens and got.meta == {"name": name} and b.cache.cap == s.cache.cap and b.cache.mtp_n == s.cache.mtp_n
        mism = 0
        for r in range(args.rounds):
            feed = [rng.randrange(1000, 200000) for _ in range(rng.choice([1, 2]))]
            la, lb = s.verify(feed), b.verify(feed)
            if not mx.array_equal(la, lb).item():
                mism += 1
            keep = rng.randrange(1, len(feed) + 1)
            s.accept(keep)
            b.accept(keep)
            nxt = rng.randrange(1000, 200000)
            if s.draft(nxt, 1) != b.draft(nxt, 1):
                mism += 1
        failures += (not ok) + mism
        print(f"{name:5s}: {s.cache.pos - args.rounds}-ish tokens, file {done['bytes'] / 1e6:.0f} MB written in {done['seconds']:.2f}s, read in {load_s:.2f}s "
              f"(in memory {store.state_bytes(b) / 1e6:.0f} MB); header and logits {'ok' if ok else 'WRONG'}; "
              f"{args.rounds} rounds after: {'bit-identical' if not mism else f'{mism} mismatches'}", flush=True)
    other = Stepper(model, kv_dtype=mx.float32)
    try:
        store.load(other, tmp / "short.qwen4")
        failures += 1
        print("a float32-cache step loaded a float16 file: WRONG")
    except ValueError as e:
        print(f"another form is refused: {e}")
    try:  # a file of the other dense-matrix form (BF16 / Q8_0), checked on its header alone
        info, _ = store.peek(path)
        store.check(st, {**info, "dense": "bf16" if info["dense"] == "q8" else "q8"})
        failures += 1
        print("a file of the other dense-matrix form was accepted: WRONG")
    except ValueError as e:
        print(f"another dense-matrix form is refused: {e}")
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    print("FAILED" if failures else "all ok")


if __name__ == "__main__":
    main()
