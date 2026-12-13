"""The compiled step (qwen4/step.py) against the reference forward pass (qwen4/model.py).

Both ingest the same prompt; then the reference continuation from the llama.cpp fixture is fed to
each, one token (or --nt tokens) at a time, and their log-probs are compared at every position.

    python tests/qwen4_step.py <...-00001-of-00002.gguf> [--only name] [--nt 1] [--no-compile] [--kv f16|f32|q8] [--q8]
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4.cli import kv_dtype
from qwen4.model import Qwen4
from qwen4.step import Session, Stepper

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_llamacpp.json"


def logp(x):
    x = x.astype(mx.float32)
    return np.array(x - mx.logsumexp(x, axis=-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--only")
    ap.add_argument("--nt", type=int, default=1)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--q8", action="store_true", help="dense matrices at Q8_0 (both paths)")
    args = ap.parse_args()

    fx = json.loads(FIXTURE.read_text())
    model = Qwen4.from_gguf(args.gguf, verbose=True, dense_q8=args.q8)
    stepper = Stepper(model, kv_dtype=kv_dtype(args.kv))
    stepper.compile = not args.no_compile
    worst = 0.0
    for name, case in fx.items():
        if args.only and name != args.only:
            continue
        ids = case["prompt_ids"]
        cont = [st["id"] for st in case["steps"]][: args.steps]
        sess = Session(stepper)
        sess.prefill(ids)
        ref = model.new_cache(kv_dtype=stepper.kv_dtype)
        for s in range(0, len(ids), 2048):
            mx.eval(model(ids[s : s + 2048], ref))
        diffs, tops, agree, n = [], [], 0, 0
        fx_top, fx_cand = {"step": [], "ref": []}, {"step": [], "ref": []}
        t_step = 0.0
        for s in range(0, len(cont) - args.nt + 1, args.nt):
            toks = cont[s : s + args.nt]
            t0 = time.perf_counter()
            a = logp(sess.step(toks))
            t_step += time.perf_counter() - t0
            b = logp(model(toks, ref, last_only=False))
            for i in range(len(toks)):
                fst = case["steps"][s + i + 1] if s + i + 1 < len(case["steps"]) else None
                if fst is not None:  # against llama.cpp: its top token, and its candidates with logp > -10
                    for which, lp in (("step", a[i]), ("ref", b[i])):
                        fx_top[which].append(abs(lp[fst["top"][0][0]] - fst["top"][0][1]))
                        fx_cand[which].extend(abs(lp[t] - l) for t, l in fst["top"] if l > -10)
                top = np.argsort(-b[i])[:10]
                diffs.append(np.abs(a[i][top] - b[i][top]).max())
                tops.append(abs(a[i][top[0]] - b[i][top[0]]))
                agree += int(a[i].argmax() == b[i].argmax())
                n += 1
        worst = max(worst, max(diffs))
        print(f"{name:14s} prompt {len(ids):5d}  steps {n}  top-1 agree {agree}/{n}  |dlogp| top token mean {np.mean(tops):.2e}"
              f"  top-10 max {max(diffs):.2e}  ({t_step / n * 1e3:.1f} ms/token incl. first trace)")
        print(f"{'':14s} vs llama.cpp: step top {np.mean(fx_top['step']):.4f} cand {np.mean(fx_cand['step']):.4f}"
              f"   reference top {np.mean(fx_top['ref']):.4f} cand {np.mean(fx_cand['ref']):.4f}")
    print(f"worst top-10 |dlogp| {worst:.2e}")


if __name__ == "__main__":
    main()
