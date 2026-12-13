"""MTP drafting: the same tokens as plain decoding (greedy), how many drafts are kept, and how fast.

    python tests/qwen4_mtp.py <...-00001-of-00002.gguf> [--mtp <mtp...gguf>] [--gen 200] [--k 0,1,2,3] [--q8] [--kv f16|f32|q8]
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx

from qwen4.cli import kv_dtype
from qwen4.model import Qwen4
from qwen4.step import Decoder, Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

MTP_DEFAULT = next(iter(sorted((Path.home() / "models/qwen4/gguf/MTP").glob("*.gguf"))), None)

PROMPTS = {
    "code": "Write a Python function that parses an ISO 8601 date string into a datetime without using dateutil. Include tests.",
    "prose": "Explain to a new engineer how a hash map handles collisions, in three short paragraphs.",
}


def greedy(lg):
    return mx.argmax(lg, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--mtp", default=str(MTP_DEFAULT))
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--k", default="0,1,2,3")
    ap.add_argument("--q8", action="store_true", help="dense matrices at Q8_0 (the server's default)")
    ap.add_argument("--effort", default="off")
    ap.add_argument("--kv", default="f16", choices=["f16", "f32", "q8"], help="the key/value cache's form")
    args = ap.parse_args()
    model = Qwen4.from_gguf(args.gguf, mtp_path=args.mtp, dense_q8=args.q8)
    st = Stepper(model, kv_dtype=kv_dtype(args.kv))
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    for name, text in PROMPTS.items():
        ids = enc.encode([{"role": "user", "content": text}], reasoning_effort=args.effort)
        base = None
        for k in [int(x) for x in args.k.split(",")]:
            for rep in range(2):  # the first run traces the steps
                sess = Session(st)
                logits = sess.prefill(ids)
                dec = Decoder(sess, greedy, n_draft=k, stop_ids=tok.stop_ids)
                out = []
                t0 = time.perf_counter()
                for t in dec.tokens(logits):
                    out.append(t)
                    if len(out) >= args.gen or t in tok.stop_ids:
                        break
                dt = time.perf_counter() - t0
            if base is None:
                base = out
            same = out == base
            n = min(len(out), len(base))
            first_diff = next((i for i in range(n) if out[i] != base[i]), None)
            rate = dec.accepted / dec.drafted if dec.drafted else 0.0
            print(f"{name:6s} k={k}: {len(out)} tok in {dt:.2f} s = {len(out) / dt:6.1f} tok/s   kept {rate:5.1%} of drafts "
                  f"({len(out) / max(dec.passes, 1):.2f} tok/pass)   same as plain: {same}{'' if same else f' (first diff at {first_diff})'}", flush=True)
        print(f"   {tok.decode(base)[:300]!r}")


if __name__ == "__main__":
    main()
