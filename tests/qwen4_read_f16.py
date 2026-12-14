"""Fast reading's 8-bit products on float16 inputs (`Stepper.read_x16`, model._x16).

MLX runs an 8-bit product on the GPU's matrix units when its input is float16, whatever TF32 says: about 1.4x
faster than the TF32 float32 product fast reading used before, and half as far from the exact product. The prompt
pass keeps the results float16 up to the next fused stretch, so no pass over a chunk's tensors only changes a type.

    python tests/qwen4_read_f16.py [--gguf ...] [--tokens 12288] [--answer 32] [--no-q8]

Checks, on this repository's sources with a question about them as the prompt:
  - what the model writes after a prompt read with float16 products is close to what it writes after the same
    prompt read with float32 ones, with and without TF32: over the answer's first positions (the float32 read's
    greedy answer fed through the decode step to both), median KL under 5e-3 and the same top token at all but
    two. The mean is printed, not checked: at a position where the model is torn (here " a" against " one" after
    "processes them one at", copied from two places in the prompt) every form of the pass lands somewhere else,
    the exact one too (KL 0.6 from the decode step there, 2026-12-14), and one such position is the whole mean.
    tests/qwen4_prompt_exact.py measures the forms against the decode step over 340 positions;
  - no chunk left float16's range (`Stepper.x16_overflows` stays 0);
  - a chunk that does (forced here: a residual set to infinity) is read again with float32 products, and the
    session then equals, bit for bit, one read with float32 products from the start: the logits, every recurrent
    state, and the logits of the decode steps that follow;
  - and the speed of the two, taking turns.
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx

import qwen4.model as M
from qwen4.cli import find_gguf, find_mtp
from qwen4.step import Session, Stepper
from qwen4.tokenizer import Qwen4Tokenizer

ROOT = Path(__file__).parent.parent


def prompt_tokens(tok, n: int) -> list[int]:
    """A chat prompt of n tokens: sources of this repository, then a question about them."""
    head = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", special=True)
    tail = tok.encode("\n\nIn one paragraph: what does `Session.prefill` do with a prompt longer than one chunk?<|im_end|>\n<|im_start|>assistant\n", special=True)
    ids = []
    for path in [ROOT / "qwen4/step.py"] + sorted((ROOT / "qwen4").glob("*.py")) + sorted((ROOT / "tests").glob("qwen4_*.py")):
        ids += tok.encode(f"### {path.relative_to(ROOT)}\n```python\n{path.read_text()}\n```\n")
        if len(ids) >= n:
            return head + ids[: n - len(head) - len(tail)] + tail
    raise SystemExit(f"only {len(ids)} tokens of text")


def logp(x: mx.array) -> mx.array:
    x = x.astype(mx.float32)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--tokens", type=int, default=12288)
    ap.add_argument("--answer", type=int, default=32, help="answer positions compared")
    ap.add_argument("--no-q8", action="store_true", help="the dense matrices as the checkpoint's BF16 (then only the experts' products are 8-bit)")
    args = ap.parse_args()
    assert mx.config.get("MLX_ENABLE_TF32", -1) == 0, "qwen4/__init__.py did not run"
    gguf = args.gguf or find_gguf()
    tok = Qwen4Tokenizer()
    ids = prompt_tokens(tok, args.tokens)
    model = M.Qwen4.from_gguf(gguf, dense_q8=not args.no_q8, mtp_path=find_mtp())
    st = Stepper(model, kv_dtype=mx.float16, fast_read=True)
    assert st.read_x16, "fast reading does not turn the float16 products on"
    ok = True

    def read(tf32: bool, x16: bool, n: int = len(ids)):
        st.fast_read, st.read_x16 = tf32, x16
        sess = Session(st)
        t0 = time.perf_counter()
        lg = sess.prefill(ids[:n])
        mx.eval(lg)
        return sess, lg, n / (time.perf_counter() - t0)

    for tf32 in (True, False):
        for x16 in (False, True):
            read(tf32, x16, 4096)  # the shapes traced

    # --- close to the float32 products' answer, in range
    for tf32 in (True, False):
        sa, a, _ = read(tf32, False)
        sb, b, _ = read(tf32, True)
        kls, same = [], 0
        for _ in range(args.answer):
            pa, pb = logp(a), logp(b)
            kls.append(float((mx.exp(pa) * (pa - pb)).sum().item()))
            t = int(mx.argmax(a).item())
            same += t == int(mx.argmax(b).item())
            if t in tok.stop_ids:
                break
            a, b = sa.step([t])[-1], sb.step([t])[-1]
        med = sorted(kls)[len(kls) // 2]
        good = med < 5e-3 and same >= len(kls) - 2
        ok &= good
        print(f"{'TF32' if tf32 else 'exact'} read, {len(ids)} tokens: float16 products against float32 ones over {len(kls)} answer positions: "
              f"KL median {med:.1e} (mean {sum(kls) / len(kls):.1e}, max {max(kls):.1e}), top token the same at {same}/{len(kls)}   {'ok' if good else 'FAIL'}")
        del sa, sb
    good = st.x16_overflows == 0
    ok &= good
    print(f"chunks that left float16's range: {st.x16_overflows}   {'ok' if good else 'FAIL'}")

    # --- a chunk that leaves the range is read again in float32
    trunk, calls = model._trunk, []

    def poisoned(tokens, cache, *a, **k):
        R = trunk(tokens, cache, *a, **k)
        calls.append(M._x16)
        if M._x16 and sum(calls) == 2:  # the second chunk read with float16 products
            R = mx.concatenate([R[:-1], R[-1:] * mx.array(float("inf"))])
        return R

    model._trunk = poisoned
    try:
        got, lg_got, _ = read(True, True)
    finally:
        del model._trunk
    n_chunks = -(-len(ids) // got.prefill_chunk)
    redone = st.x16_overflows == 1 and len(calls) == n_chunks + 1 and calls.count(False) == 1
    st.x16_overflows = 0
    # the chunks before and after the bad one were read with float16 products, so compare against a session that
    # reads exactly those chunks that way: float16 for all but the second
    st.fast_read, st.read_x16 = True, True
    want = Session(st)
    for i in range(n_chunks):
        st.read_x16 = i != 1
        lg_want = want.prefill(ids[i * want.prefill_chunk : (i + 1) * want.prefill_chunk])
    mx.eval(lg_want)
    st.read_x16 = True
    same_logits = bool(mx.array_equal(lg_got, lg_want).item())
    lin = lambda s: [a for stt in s.cache.layers if not isinstance(stt, M.AttnState) for a in (stt.conv, stt.S)]
    same_states = all(bool(mx.array_equal(a, b).item()) for a, b in zip(lin(got), lin(want))) and bool(mx.array_equal(got.cache.ple_hist, want.cache.ple_hist).item())
    same_place = got.cache.pos == want.cache.pos == len(ids) and got.cache.tokens == want.cache.tokens and got.cache.mtp_n == want.cache.mtp_n
    t = int(mx.argmax(lg_got).item())
    same_steps = True
    for _ in range(8):
        a, b = got.step([t])[-1], want.step([t])[-1]
        same_steps &= bool(mx.array_equal(a, b).item())
        t = int(mx.argmax(a).item())
    good = redone and same_logits and same_states and same_place and same_steps
    ok &= good
    print(f"a chunk forced out of range: read again in float32 {redone}, then logits equal {same_logits}, states equal {same_states}, "
          f"position and tokens equal {same_place}, 8 decode steps equal {same_steps}   {'ok' if good else 'FAIL'}")
    del got, want

    # --- speed, taking turns
    rates = {False: [], True: []}
    for rnd in range(3):
        for x16 in ((False, True) if rnd % 2 == 0 else (True, False)):
            rates[x16].append(read(True, x16)[2])
    a, b = max(rates[False]), max(rates[True])
    print(f"fast read of {len(ids)} tokens: float32 products {a:.0f} tok/s, float16 products {b:.0f} tok/s ({b / a:.2f}x)")
    st.fast_read = st.read_x16 = True
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
