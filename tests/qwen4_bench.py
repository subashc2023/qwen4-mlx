"""Decode and prefill speed of the Qwen4 engine.

    python tests/qwen4_bench.py <...-00001-of-00002.gguf> [--prompt N] [--gen N] [--path step|ref] [--kv f16|f32|q8] [--q8] [--bf16-act]

`--path step` (default) decodes through the compiled step (qwen4/step.py); `ref` through the reference pass.
"""

import argparse
import time

import mlx.core as mx

import qwen4.model as M
from qwen4.cli import kv_dtype
from qwen4.step import Session, Stepper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--path", default="step", choices=["step", "ref"])
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--q8", action="store_true", help="dense matrices at Q8_0")
    ap.add_argument("--bf16-act", action="store_true", help="reference path: round activations to BF16 before the BF16 matmuls")
    args = ap.parse_args()

    if args.bf16_act:
        M.Dense.__matmul__ = lambda self, x: (x.astype(mx.bfloat16) @ self.w.T).astype(mx.float32)
    model = M.Qwen4.from_gguf(args.gguf, dense_q8=args.q8)
    stepper = Stepper(model, kv_dtype=kv_dtype(args.kv))
    prompt = [(i * 7919) % 150000 + 1000 for i in range(args.prompt)]

    for rep in range(args.runs):
        sess = Session(stepper)
        t0 = time.perf_counter()
        logits = sess.prefill(prompt)
        tok = int(mx.argmax(logits).item())
        t1 = time.perf_counter()
        times = []
        for _ in range(args.gen):
            ts = time.perf_counter()
            if args.path == "step":
                logits = sess.step([tok])[-1]
            else:
                logits = model([tok], sess.cache)[-1]
            tok = int(mx.argmax(logits).item())
            times.append(time.perf_counter() - ts)
        t2 = time.perf_counter()
        steady = sorted(times[1:])[len(times) // 2] if len(times) > 2 else times[-1]
        print(f"run {rep}: prefill {args.prompt} tok {args.prompt / (t1 - t0):7.1f} tok/s   decode {args.gen / (t2 - t1):6.1f} tok/s"
              f"   (median step {steady * 1e3:.2f} ms = {1 / steady:.1f} tok/s, first {times[0] * 1e3:.0f} ms)"
              f"   peak {mx.get_peak_memory() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
