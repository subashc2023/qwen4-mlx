"""`Session.verify` + `accept` against plain steps: verifying 3 tokens and keeping 1 or 2 must leave the session
exactly where stepping those tokens one by one would (float rounding aside).

    python tests/qwen4_verify.py <...-00001-of-00002.gguf> [f32|f16|q8]

The second argument is the key/value cache's form (float32 unless given).
"""

import sys

import mlx.core as mx
import numpy as np

from qwen4.cli import kv_dtype
from qwen4.model import Qwen4
from qwen4.step import Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer


def lp(x):
    x = x.astype(mx.float32)
    return np.array(x - mx.logsumexp(x, axis=-1, keepdims=True))


def main():
    model = Qwen4.from_gguf(sys.argv[1])
    st = Stepper(model, kv_dtype=kv_dtype(sys.argv[2] if len(sys.argv) > 2 else "f32"))
    tok = Qwen4Tokenizer()
    for ctx_len in (60, 2100):  # dense attention, and past the point where the indexer starts choosing
        text = " ".join(f"line {i}: the quick brown fox jumps over the lazy dog." for i in range(ctx_len // 12 + 1))
        prompt = ChatEncoder(tok).encode([{"role": "user", "content": text}])[: ctx_len]
        cont = tok.encode(" The answer is that foxes are quick and dogs are lazy, as always.")
        worst = 0.0
        for keep in (1, 2, 3):
            a, b = Session(st), Session(st)
            a.prefill(prompt)
            b.prefill(prompt)
            for i in range(0, 12, keep):
                drafts = cont[i : i + 3]
                if len(drafts) < 3:
                    break
                la = lp(a.verify(drafts))
                a.accept(keep)
                for j in range(keep):
                    lb = lp(b.step([drafts[j]]))
                    worst = max(worst, np.abs(la[j] - lb[0]).max())
            # after the dance, both continue identically
            la, lb = lp(a.step([cont[13]])), lp(b.step([cont[13]]))
            d = np.abs(la - lb).max()
            worst = max(worst, d)
            print(f"context {len(prompt):5d}  keep {keep} of 3: positions {a.n_tokens} vs {b.n_tokens}, max |dlogp| after: {d:.2e}")
            assert a.n_tokens == b.n_tokens and a.cache.tokens == b.cache.tokens
        print(f"context {len(prompt)}: worst |dlogp| {worst:.2e}")
        assert worst < 1e-3, worst


if __name__ == "__main__":
    main()
