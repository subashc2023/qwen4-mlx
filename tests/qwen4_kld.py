"""How far a variant of the engine moves the next-token distribution: KL divergence over the whole vocabulary.

Teacher-forces each fixture prompt's llama.cpp continuation through the compiled step in several forms
sharing one set of weights, and reports KL(base || variant) per token (mean, 99th percentile, max) and
top-1 agreement. The base is BF16 matrices with a float32 key/value cache (equal to the reference pass) and the
BF16 n-gram table where its file is there (`model.find_engram`); the f16 cache is the noise floor every engine here
already has (llama.cpp keeps f16 too), and "n-gram table q8" is the base with the table the quant comes with.

    python tests/qwen4_kld.py <...-00001-of-00002.gguf> [--steps 39]
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4.model import Q8, Dense, Qwen4, quantize_q8
from qwen4.step import Session, Stepper

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_llamacpp.json"


def with_dense_q8(model: Qwen4) -> Qwen4:
    """A second model object whose BF16 matrices are Q8_0 copies; everything else is shared."""
    import copy

    w = copy.copy(model.w)

    def conv(v):
        if isinstance(v, Dense) and v.w.dtype == mx.bfloat16:
            q = quantize_q8(v.w)
            mx.eval(q.w, q.scales, q.biases)
            return q
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        return v

    w.layers = [conv(L) for L in model.w.layers]
    w.out_hc = conv(model.w.out_hc)
    w.dense_q8 = True
    return Qwen4(w)


def with_table_q8(model: Qwen4, gguf: str) -> Qwen4 | None:
    """A second model object reading the GGUF's own n-gram table where `model` reads the BF16 one (None if it does
    not: no BF16 engram file was found); everything else is shared."""
    import copy

    from qwen4.gguf import GGUF
    from qwen4.model import ENGRAM

    if model.w.ple_form != "bf16":
        return None
    w = copy.copy(model.w)
    w.engram = GGUF(gguf)
    w.ple_table, w.ple_form = w.engram.raw(ENGRAM), "q8"
    return Qwen4(w)


def run(stepper: Stepper, ids, cont):
    sess = Session(stepper)
    out = [sess.prefill(ids)]
    for t in cont[:-1]:
        out.append(sess.step([t])[0])
    lp = mx.stack(out).astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--steps", type=int, default=39)
    args = ap.parse_args()
    fx = json.loads(FIXTURE.read_text())
    model = Qwen4.from_gguf(args.gguf)
    model_q8 = with_dense_q8(model)
    forms = {
        "base (bf16, f32 kv)": Stepper(model, kv_dtype=mx.float32),
        "f16 kv": Stepper(model, kv_dtype=mx.float16),
        "dense q8, f32 kv": Stepper(model_q8, kv_dtype=mx.float32),
        "dense q8, f16 kv": Stepper(model_q8, kv_dtype=mx.float16),
    }
    model_t8 = with_table_q8(model, args.gguf)
    if model_t8 is not None:  # the base reads the BF16 n-gram table: what the quant's own Q8_0 table costs
        forms["n-gram table q8"] = Stepper(model_t8, kv_dtype=mx.float32)
    else:
        print("(no BF16 engram file: the base reads the GGUF's own n-gram table)")
    stats = {k: {"kl": [], "agree": 0, "n": 0} for k in forms if not k.startswith("base")}
    for name, case in fx.items():
        ids = case["prompt_ids"]
        cont = [st["id"] for st in case["steps"]][: args.steps]
        base = None
        for form, st in forms.items():
            lp = run(st, ids, cont)
            if base is None:
                base = lp
                continue
            kl = (mx.exp(base) * (base - lp)).sum(-1)
            s = stats[form]
            s["kl"].extend(np.array(kl).tolist())
            s["agree"] += int((mx.argmax(base, -1) == mx.argmax(lp, -1)).sum().item())
            s["n"] += lp.shape[0]
            print(f"{name:14s} {form:20s} KL mean {float(kl.mean()):.2e}  max {float(kl.max()):.2e}")
            del lp
        del base
    print()
    for form, s in stats.items():
        kl = np.array(s["kl"])
        print(f"{form:20s} KL mean {kl.mean():.2e}  p99 {np.percentile(kl, 99):.2e}  max {kl.max():.2e}   top-1 {s['agree']}/{s['n']}")


if __name__ == "__main__":
    main()
