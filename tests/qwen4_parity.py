"""Compare our logits with llama.cpp's, recorded by tests/qwen4_fixture.py.

Teacher-forces the reference continuation and reports, per prompt: how often our top token is
the reference's, and the mean |difference| of the log-probs of the reference's top-10.

    python tests/qwen4_parity.py <...-00001-of-00002.gguf> [--chunk N] [--only name]
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4.model import Qwen4

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_llamacpp.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--chunk", type=int, default=2048, help="prompt tokens per forward call")
    ap.add_argument("--only")
    ap.add_argument("--fixture", type=Path, default=FIXTURE)
    args = ap.parse_args()

    fx = json.loads(args.fixture.read_text())
    t0 = time.time()
    model = Qwen4.from_gguf(args.gguf, verbose=True, engram=None)  # the file's own n-gram table, as llama.cpp read it
    print(f"load {time.time() - t0:.1f} s")

    total_match = total_steps = 0
    for name, case in fx.items():
        if args.only and name != args.only:
            continue
        ids = case["prompt_ids"]
        steps = case["steps"]
        cache = model.new_cache()
        t1 = time.time()
        for s in range(0, len(ids) - 1, args.chunk):
            mx.eval(model(ids[s : min(s + args.chunk, len(ids) - 1)], cache, last_only=True))
        # the last prompt token, then each reference token: logits for every step
        feed = [ids[-1]] + [st["id"] for st in steps[:-1]]
        t2 = time.time()
        logits = model(feed, cache, last_only=False)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = np.array(lp.astype(mx.float32))
        t3 = time.time()
        match = 0
        diffs = []
        top_diffs = []
        misses = []
        for i, st in enumerate(steps):
            ours = int(lp[i].argmax())
            if ours == st["id"]:
                match += 1
            else:
                ref_top = st["top"][0][1]
                misses.append((i, st["id"], ours, round(ref_top - next((l for t, l in st["top"] if t == ours), float("nan")), 3)))
            # the reference's top token, and its other candidates that carry real probability (logp > -10);
            # far-tail entries (logp near -30) differ by ~1% of their size and would swamp the mean
            top_diffs.append(abs(lp[i][st["top"][0][0]] - st["top"][0][1]))
            diffs.extend(abs(lp[i][t] - l) for t, l in st["top"] if l > -10)
        total_match += match
        total_steps += len(steps)
        print(f"{name:14s} prompt {len(ids):5d}  top-1 {match}/{len(steps)}  |dlogp| top {np.mean(top_diffs):.4f}"
              f"  candidates {np.mean(diffs):.4f} (n={len(diffs)}, max {np.max(diffs):.4f})"
              f"  prefill {time.time() - t1 - (t3 - t2):.1f} s  misses {misses[:4]}")
    print(f"total top-1 {total_match}/{total_steps}")


if __name__ == "__main__":
    main()
