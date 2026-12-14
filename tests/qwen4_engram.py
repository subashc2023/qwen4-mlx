"""The n-gram table (the "engram") read as BF16 from a file of its own, beside the Q8_0 table the quant comes with.

    python tests/qwen4_engram.py [--gguf ...-00001-of-00002.gguf] [--engram ...engram-BF16.gguf_file] [--tokens 4096]

The table is 20.5B values, a third of the checkpoint, and stays on disk: a token reads sixteen rows of 128. So BF16
costs disk (41 GB against 22) and nothing else, and `Qwen4.from_gguf` reads the BF16 file whenever `find_engram`
finds one (unsloth's `engram/Qwen4-35B-A3B-engram-BF16.gguf_file`). Checked:

- the model loads with the BF16 table by default, and kept sessions are named for it (`store._dense`);
- rows: the BF16 file's bits as float32 equal MLX's reading of them, and the Q8_0 table's rows are its rounding of
  them: the relative RMSE of a row, median over 3,000 random rows, is the 0.0053 unsloth's README gives;
- the same prompt read with both tables: how far the Q8_0 table moves the next-token distribution (KL over the
  answer's positions, top token), which is what the BF16 table buys;
- reading rows costs the same: a 2,048-token chunk's rows from each table, warm.
"""

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import qwen4.model as M
from qwen4 import store
from qwen4.cli import find_gguf, find_mtp
from qwen4.gguf import GGUF
from qwen4.step import Session, Stepper
from qwen4.tokenizer import Qwen4Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_read_f16 import logp, prompt_tokens  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--engram", default=None)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--answer", type=int, default=48, help="answer positions compared")
    args = ap.parse_args()
    gguf = args.gguf or find_gguf()
    engram = args.engram or M.find_engram(gguf)
    if engram is None:
        raise SystemExit(f"no BF16 engram file beside {Path(gguf).parent} (engram/*engram-BF16*.gguf*); pass --engram")
    ok = True

    def check(name: str, good: bool, text: str) -> None:
        nonlocal ok
        ok &= bool(good)
        print(f"{name}: {text}   {'ok' if good else 'FAIL'}", flush=True)

    # --- the default
    model = M.Qwen4.from_gguf(gguf, dense_q8=True, mtp_path=find_mtp())
    bf_table = model.w.ple_table
    check("default", model.w.ple_form == "bf16" and "+ngram-bf16" in store._dense(model) and bf_table.dtype == np.uint16,
          f"the table is read as {model.w.ple_form} from {Path(engram).name}, sessions are kept as '{store._dense(model)}'")

    # --- rows
    g = GGUF(gguf)
    q8_table = g.raw(M.ENGRAM)
    check("shape", bf_table.shape == (q8_table.shape[0], q8_table.shape[1] * 32) == (q8_table.shape[0], model.cfg.ple_dim),
          f"BF16 {bf_table.shape}, Q8_0 {q8_table.shape[0]} rows of {q8_table.shape[1]} blocks")
    rng = np.random.default_rng(0)
    rows = np.sort(rng.integers(0, bf_table.shape[0], 3000))

    def read(table, form):
        model.w.ple_table, model.w.ple_form = table, form
        try:
            return model._ple_part(rows)
        finally:
            model.w.ple_table, model.w.ple_form = bf_table, "bf16"

    a = read(bf_table, "bf16").reshape(len(rows), -1)
    b = read(q8_table, "q8").reshape(len(rows), -1)
    ref = np.array(mx.array(bf_table[rows]).view(mx.bfloat16).astype(mx.float32))
    rel = np.sqrt(((a - b) ** 2).mean(-1)) / np.maximum(np.sqrt((a**2).mean(-1)), 1e-30)
    check("rows", np.array_equal(a, ref) and 0.004 < float(np.median(rel)) < 0.0065,
          f"BF16 bits read as MLX reads them {np.array_equal(a, ref)}; the Q8_0 row is {float(np.median(rel)):.4f} of the BF16 row's size away "
          f"(median of {len(rows)} rows; unsloth gives 0.0053)")

    # --- what the table changes
    tok = Qwen4Tokenizer()
    ids = prompt_tokens(tok, args.tokens)
    st = Stepper(model, kv_dtype=mx.float16)

    def answer(table, form, forced=None):
        model.w.ple_table, model.w.ple_form = table, form
        try:
            sess = Session(st)
            lg = sess.prefill(ids)
            out, toks = [lg], []
            for i in range(args.answer - 1):
                t = forced[i] if forced is not None else int(mx.argmax(lg).item())
                toks.append(t)
                lg = sess.step([t])[-1]
                out.append(lg)
            mx.eval(out)
            return out, toks
        finally:
            model.w.ple_table, model.w.ple_form = bf_table, "bf16"

    A, toks = answer(bf_table, "bf16")
    B, _ = answer(q8_table, "q8", toks)  # the same tokens, so position by position
    kls, same = [], 0
    for x, y in zip(A, B):
        px, py = logp(x), logp(y)
        kls.append(float((mx.exp(px) * (px - py)).sum().item()))
        same += int(mx.argmax(x).item()) == int(mx.argmax(y).item())
    med = sorted(kls)[len(kls) // 2]
    check("answers", med < 1e-2 and same >= len(kls) - 3,
          f"{len(ids)} tokens read and {len(kls)} positions of the answer, Q8_0 table against BF16: KL median {med:.1e}, mean {sum(kls) / len(kls):.1e}, "
          f"max {max(kls):.1e}; top token the same at {same}/{len(kls)}")

    # --- the rows cost the same to read
    chunk = model.ple_rows_of(ids[:2048], 0, 2048)
    times = {}
    for name, table, form in (("BF16", bf_table, "bf16"), ("Q8_0", q8_table, "q8")) * 3:
        model.w.ple_table, model.w.ple_form = table, form
        t0 = time.perf_counter()
        e = model.ple_fetch(chunk).result()
        times.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
    model.w.ple_table, model.w.ple_form = bf_table, "bf16"
    check("speed", min(times["BF16"]) < 2 * min(times["Q8_0"]) + 5 and e.shape == (2048, chunk.shape[1] * model.cfg.ple_dim),
          f"a 2,048-token chunk's {chunk.size} rows, warm: BF16 {min(times['BF16']):.1f} ms, Q8_0 {min(times['Q8_0']):.1f} ms")
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
