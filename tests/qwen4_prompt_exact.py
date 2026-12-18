"""How far the prompt pass (model.py, batched MLX ops) moves what the model writes after a prompt, against the
decode step (step.py, our own kernels, float32 throughout) reading the same prompt a few tokens a pass.

The package keeps MLX's float32 matrix products exact (TF32 off, qwen4/__init__.py), so the forms differ in the
order of their sums, except where noted. The forms compared:

  lhs      the experts' input rows read through lhs_indices: a row-by-row kernel (the old form)
  rows     the rows copied into expert order first: MLX's tiled kernel, ~3x faster
  +tf32    the prompt pass with TF32 on (`Stepper.fast_read`, the server's --fast-read): float32 inputs of MLX's products cut to 10 mantissa bits, ~2x faster
           products (the package turns it off: it changed which experts the router picked)
  +f16     a chunk's attention in float16 through MLX's kernel, past 2,051 tokens through a mask of the selected
           keys up to 24k (model.PROMPT_ATTN_F16, MASKED_ATTN_MAX); without it: float32, and past 2,051 tokens
           attn_many (our kernel reading each token's selected keys). lhs is the old pass, rows the default.
  +x16     the 8-bit products (dense Q8_0 matrices, experts) on float16 inputs (`Stepper.read_x16`, model._x16): MLX
           runs them on the GPU's matrix units with or without TF32. "+tf32+x16" is --fast-read

For each prompt (the long fixture, and source files of this repo with a question about them), the step reads
it and writes a greedy answer (the reference); then each form's prompt pass reads it, the step is fed the same
answer, and the next-token distributions are compared at every answer position: KL(reference || form) over
the whole vocabulary, and top-1 agreement. Then each form's prompt speed.

Positions inside a prompt are not compared: in a user's message this model's next-token guesses are often
near-ties (before a number in the fixture's list it puts 0.6-0.9 on <|endoftext|>, as llama.cpp does), so the
smallest difference flips them, and they say nothing about what the model writes.

    python tests/qwen4_prompt_exact.py <...-00001-of-00002.gguf> [--forms lhs rows rows+f16 rows+f16+tf32] [--answer 96]
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import qwen4.model as M
from qwen4.cli import KV, kv_dtype
from qwen4.step import Session, Stepper
from qwen4.tokenizer import Qwen4Tokenizer

ROOT = Path(__file__).parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_llamacpp.json"


def chat(user: str) -> str:
    return f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def prompts(tok) -> dict[str, list[int]]:
    out = {"marbles": json.loads(FIXTURE.read_text())["long_context"]["prompt_ids"]}
    for name, path, q in (("step.py", "qwen4/step.py", "What does `advance` do, and how does it decide how many drafts each lane gets?"),
                          ("server.py", "qwen4/server.py", "Explain how the Engine decides which request reads its prompt next."),
                          ("README", "qwen4/README.md", "Summarise the speed figures in a short table.")):
        out[name] = tok.encode(chat(f"```\n{(ROOT / path).read_text()}\n```\n\n{q}"), special=True)
    return out


def logp(x):
    x = x.astype(mx.float32)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def answer_logp(sess, first, answer):
    """Log-probs at the prompt's end and after each answer token but the last, the answer fed through the step."""
    out = [logp(first.reshape(1, -1))[0]]
    for t in answer[:-1]:
        out.append(logp(sess.step([t]))[-1])
    p = mx.stack(out)
    mx.eval(p)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--forms", nargs="+", default=["lhs", "rows"])
    ap.add_argument("--kv", default="f16", choices=KV)
    ap.add_argument("--answer", type=int, default=96, help="tokens of each reference answer")
    ap.add_argument("--ref-nt", type=int, default=8, help="tokens a step while the reference reads a prompt")
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--q8", action="store_true", help="the dense matrices at Q8_0, as the server holds them by default")
    args = ap.parse_args()

    tok = Qwen4Tokenizer()
    cases = prompts(tok)
    model = M.Qwen4.from_gguf(args.gguf, dense_q8=args.q8)
    stepper = Stepper(model, kv_dtype=kv_dtype(args.kv))

    refs = {}
    for name, ids in cases.items():
        t0 = time.perf_counter()
        sess = Session(stepper)
        for s in range(0, len(ids), args.ref_nt):
            lg = sess.step(ids[s : s + args.ref_nt])[-1]
        answer, out = [], [logp(lg.reshape(1, -1))[0]]
        for _ in range(args.answer):
            answer.append(int(mx.argmax(out[-1]).item()))
            if answer[-1] in tok.stop_ids:
                break
            out.append(logp(sess.step([answer[-1]]))[-1])
        refs[name] = (answer, mx.stack(out[: len(answer)]))
        print(f"{name:10s} prompt {len(ids):6d} tok, answer {len(answer):3d} tok  ({time.perf_counter() - t0:.0f} s): "
              f"{tok.enc.decode(answer)[:70]!r}")
        del sess

    for form in args.forms:
        moe, *split = form.split("+")
        M.MOE_LHS, tf32 = moe == "lhs", int("tf32" in split)
        M.PROMPT_ATTN_F16 = "f16" in split
        stepper.read_x16 = "x16" in split  # with or without TF32 ("+tf32+x16" is --fast-read, "+tf32" what it was before)
        kls, agree, n, t_all, n_all = [], 0, 0, 0.0, 0
        stepper.fast_read = bool(tf32)  # Session.prefill sets TF32 by it, and float16 attention
        mx.eval(Session(stepper).prefill(cases["marbles"][:2048]))  # this form's shapes traced
        for name, ids in cases.items():
            answer, p_ref = refs[name]
            sess = Session(stepper)
            t0 = time.perf_counter()
            lg = sess.prefill(ids)
            mx.eval(lg)
            t_all += time.perf_counter() - t0
            n_all += len(ids)
            p = answer_logp(sess, lg, answer)
            kls.append(np.array((mx.exp(p_ref) * (p_ref - p)).sum(-1)))
            agree += int(np.array(p.argmax(-1) == p_ref.argmax(-1)).sum())
            n += len(answer)
            del sess
        d = np.concatenate(kls)
        speed = "" if args.no_speed else f"   prompts at {n_all / t_all:5.0f} tok/s"
        print(f"{form:20s} KL mean {d.mean():.2e} median {np.median(d):.2e} p99 {np.percentile(d, 99):.2e} max {d.max():.2e}"
              f"   top-1 {agree}/{n}{speed}")


if __name__ == "__main__":
    main()
