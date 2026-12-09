"""Prompt reading speed on real text (this repo's source files), forms of the prompt pass taking turns in one process.

    python tests/qwen4_prompt_speed.py <...-00001-of-00002.gguf> [--lengths 4096,16384,32768,65536] [--forms lhs,rows]

Forms as in tests/qwen4_prompt_exact.py: lhs (the experts' rows read through lhs_indices, the old pass), rows (the
default), +f16 (float16 masked attention), +tf32. The whole text is read once first, so the n-gram table's rows for
it are in the page cache for every form alike.
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx

import qwen4.model as M
from qwen4.step import Session, Stepper
from qwen4.tokenizer import Qwen4Tokenizer

ROOT = Path(__file__).parent.parent


def text_tokens(tok, n: int) -> list[int]:
    ids = []
    for path in sorted((ROOT / "qwen4").glob("*.py")) + sorted((ROOT / "inkling").glob("*.py")) + sorted((ROOT / "tests").glob("*.py")):
        ids += tok.encode(f"### {path.relative_to(ROOT)}\n```python\n{path.read_text()}\n```\n")
        if len(ids) >= n:
            return ids[:n]
    raise SystemExit(f"only {len(ids)} tokens of text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--lengths", default="4096,16384,32768,65536")
    ap.add_argument("--forms", default="lhs,rows")
    args = ap.parse_args()
    assert mx.config.get("MLX_ENABLE_TF32", -1) == 0, "qwen4/__init__.py did not run"
    lengths = [int(x) for x in args.lengths.split(",")]
    forms = args.forms.split(",")

    tok = Qwen4Tokenizer()
    ids = text_tokens(tok, max(lengths))
    stepper = Stepper(M.Qwen4.from_gguf(args.gguf), kv_dtype=mx.float16)

    def read(form: str, n: int) -> float:
        moe, *split = form.split("+")
        M.MOE_LHS, M.PROMPT_ATTN_F16 = moe == "lhs", "f16" in split
        sess = Session(stepper)
        with mx.config.scoped_update(MLX_ENABLE_TF32=int("tf32" in split)):
            t0 = time.perf_counter()
            mx.eval(sess.prefill(ids[:n]))
            dt = time.perf_counter() - t0
        del sess
        return dt

    t0 = time.perf_counter()
    read(forms[-1], max(lengths))  # page cache, and the shapes traced
    for f in forms[:-1]:
        read(f, 2048)
    print(f"warm-up {time.perf_counter() - t0:.0f} s")
    print(f"{'tokens':>8s} " + " ".join(f"{f:>18s}" for f in forms))
    for i, n in enumerate(lengths):
        order = forms if i % 2 == 0 else forms[::-1]
        got = {f: read(f, n) for f in order}
        print(f"{n:8d} " + " ".join(f"{n / got[f]:6.0f} tok/s {got[f]:4.1f}s" for f in forms), flush=True)


if __name__ == "__main__":
    main()
