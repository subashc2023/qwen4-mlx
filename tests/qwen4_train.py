"""The pass an adapter is trained through (qwen4/train.py) against the engine's.

    python tests/qwen4_train.py [--only delta|model|fit] [--lora ~/models/qwen4/lora/spellbreaker] [--no-q8]

delta   the chunked gated delta rule against the Metal kernel (values and the state), its gradient against that of
        the rule written a token at a time, and an adapter's factors through `lora.save` and back.
model   the pass's logits against the prompt pass's (float32 cache) on the same text, a sequence at a time (two
        together round differently where the matrices are BF16, and from some layer on a few tokens get other
        experts: KL ~1e-3, as between any two forms of the pass); the gradient of a loss in the factors along a
        direction against the loss's difference; and the adapter's factors beside the matrices against the same
        pass over the model with the adapter merged in, each token's experts held.
fit     a few steps on one passage: the loss falls, and the adapter written out and merged by the engine gives it.
"""

import argparse
import gc
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from qwen4 import kernels_step as K
from qwen4 import lora as lora_mod
from qwen4 import model as M
from qwen4.cli import find_gguf
from qwen4.kernels import gated_delta, gated_delta_ref
from qwen4.lora import Lora
from qwen4.model import Qwen4
from qwen4.tokenizer import Qwen4Tokenizer
from qwen4.train import Forward, gated_delta_chunked, new_factors, sparse_block_gather_attn

REPO = Path(__file__).resolve().parent.parent


def rule_inputs(B, T, seed=0, HK=16, HV=32, D=128):
    mx.random.seed(seed)
    l2 = lambda x: x / mx.sqrt((x * x).sum(-1, keepdims=True))  # noqa: E731
    q, k = l2(mx.random.normal((B, T, HK, D))), l2(mx.random.normal((B, T, HK, D)))
    # keys that repeat, as a model's do: the triangular system is then far from the identity
    k = l2(k + 2.0 * k[:, :1])
    v = mx.random.normal((B, T, HV, D))
    g = -mx.exp(mx.random.normal((B, T, HV)) - 2.0)
    beta = mx.sigmoid(mx.random.normal((B, T, HV)) + 1.0)
    return q, k, v, g, beta


def check_delta(args):
    for T, C in ((200, 64), (64, 64), (37, 16)):
        q, k, v, g, beta = rule_inputs(2, T)
        S0 = mx.random.normal((2, 32, 128, 128)) * 0.1
        o, S = gated_delta_chunked(q, k, v, g, beta, S0, chunk=C)
        worst = 0.0
        for b in range(2):
            ok, Sk = gated_delta(q[b], k[b], v[b], g[b], beta[b], S0[b])
            worst = max(worst, float(mx.abs(o[b] - ok).max() / mx.abs(ok).max()), float(mx.abs(S[b] - Sk).max() / mx.abs(Sk).max()))
        print(f"delta: {T} tokens in chunks of {C} against the kernel, largest difference {worst:.1e} of the largest value")
        assert worst < 2e-4, worst

    q, k, v, g, beta = rule_inputs(1, 24, seed=1)
    wo = mx.random.normal((1, 24, 32, 128))

    def loss(fn, q, k, v, g, beta):
        o, S = fn(q, k, v, g, beta)
        return (o * wo).sum() + (S * S).sum()

    ref = lambda q, k, v, g, beta: tuple(x[None] for x in gated_delta_ref(q[0], k[0], v[0], g[0], beta[0], mx.zeros((32, 128, 128))))  # noqa: E731
    chunked = lambda q, k, v, g, beta: gated_delta_chunked(q, k, v, g, beta, chunk=8)  # noqa: E731
    ga = mx.grad(lambda *a: loss(chunked, *a), argnums=[0, 1, 2, 3, 4])(q, k, v, g, beta)
    gb = mx.grad(lambda *a: loss(ref, *a), argnums=[0, 1, 2, 3, 4])(q, k, v, g, beta)
    worst = max(float(mx.abs(a - b).max() / mx.abs(b).max()) for a, b in zip(ga, gb))
    print(f"  its gradient in q, k, v, g, beta against the token-at-a-time rule's: largest difference {worst:.1e}")
    assert worst < 1e-3, worst

    if (args.lora / "adapter_model.safetensors").is_file():
        a = Lora(args.lora)
        with tempfile.TemporaryDirectory() as d:
            lora_mod.save(d, {n: a.factors(n) for n in a.targets}, alpha=a.scale * 32)
            b = Lora(d)
            same = all(np.array_equal(x, y) for n in a.targets for x, y in zip(a.factors(n), b.factors(n)))
            print(f"  {len(a.targets)} tensors' factors written by lora.save and read back: the same {same}, scale {b.scale:g}, names the same {a.targets == b.targets}")
            assert same and b.scale == a.scale and a.targets == b.targets

    # Sparse >2k differentiable attention parity + gradient check (masked SDPA vs block-gather vs manual dense)
    mx.random.seed(7)
    B_s, H_s, Hkv_s, T_s, D_s, kp_s, bud_s = 2, 8, 2, 131, 64, 4, 12  # T_s // kp_s = 32 > bud_s = 12 (exercises full sparse + tail)
    qs = mx.random.normal((B_s, H_s, T_s, D_s)) * 0.2
    ks = mx.random.normal((B_s, Hkv_s, T_s, D_s)) * 0.2
    vs = mx.random.normal((B_s, Hkv_s, T_s, D_s)) * 0.2
    nb_s = T_s // kp_s
    # Build realistic top_blocks selections via K.top_blocks
    sels = mx.stack([K.top_blocks(mx.random.normal((T_s, nb_s)), 0, kp_s, bud_s) for _ in range(B_s)], axis=0)
    vis = mx.stack([M._visible(sels[b], 0, T_s, kp_s) for b in range(B_s)], axis=0)[:, None]
    add_mask = mx.where(vis, mx.array(0.0, dtype=mx.float32), mx.array(-mx.inf, dtype=mx.float32))
    wo_s = mx.random.normal((B_s, H_s, T_s, D_s))

    def attn_masked(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=D_s**-0.5, mask=add_mask)

    def attn_gather(q, k, v):
        return sparse_block_gather_attn(q, k, v, sels, kp_s, q_chunk=16)

    o_m = attn_masked(qs, ks, vs)
    o_g = attn_gather(qs, ks, vs)
    fwd_diff = float(mx.abs(o_m - o_g).max() / mx.abs(o_m).max())
    gm = mx.grad(lambda q, k, v: (attn_masked(q, k, v) * wo_s).sum(), argnums=[0, 1, 2])(qs, ks, vs)
    gg = mx.grad(lambda q, k, v: (attn_gather(q, k, v) * wo_s).sum(), argnums=[0, 1, 2])(qs, ks, vs)
    grad_diff = max(float(mx.abs(a - b).max() / mx.abs(a).max()) for a, b in zip(gm, gg))
    print(f"  sparse attention (>budget): masked SDPA vs block-gather fwd diff {fwd_diff:.1e}, grad diff {grad_diff:.1e}")
    assert fwd_diff < 1e-5 and grad_diff < 2e-4, (fwd_diff, grad_diff)


def texts(tok, T):
    prose = tok.encode((REPO / "qwen4" / "README.md").read_text().split("## Exactness")[1])[:T]
    code = tok.encode((REPO / "qwen4" / "store.py").read_text())[:T]
    return [prose, code]


def engine_logp(model, seqs):
    out = []
    for ids in seqs:
        lg = model(list(ids), model.new_cache(kv_dtype=mx.float32), last_only=False).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        mx.eval(lp)
        out.append(np.array(lp))
    return np.stack(out)


def logp(lg):
    lg = lg.astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def compare(what, a, b):
    kl = (np.exp(a) * (a - b)).sum(-1)
    top = int((a.argmax(-1) == b.argmax(-1)).sum())
    print(f"  {what}: largest difference in log-probability {np.abs(a - b).max():.2e}, KL per token mean {kl.mean():.2e} max {kl.max():.2e}, top token the same at {top} of {kl.size}")
    return float(kl.mean())


def ce(fwd, seqs, fac, scale=1.0, picks=None):
    lp = logp(fwd.logits([s[:-1] for s in seqs], fac, scale, picks))
    tgt = mx.array([s[1:] for s in seqs])
    return -mx.take_along_axis(lp, tgt[..., None], axis=-1).mean()


def check_model(args):
    tok = Qwen4Tokenizer()
    seqs = texts(tok, args.tokens)
    model = Qwen4.from_gguf(str(find_gguf()), dense_q8=args.q8)
    fwd = Forward(model)
    base = engine_logp(model, seqs)
    t0 = time.perf_counter()
    mine = np.array(logp(fwd.logits(seqs)))
    dt = time.perf_counter() - t0
    print(f"model: 2 x {args.tokens} tokens, {'Q8_0' if args.q8 else 'BF16'}; the pass without factors took {dt:.1f} s")
    one = np.concatenate([np.array(logp(fwd.logits([s]))) for s in seqs])
    assert abs(compare("against the prompt pass, a sequence at a time", base, one)) < 1e-4  # ~1e-8, or ~1e-5 with a token whose experts changed
    compare("against the prompt pass, the two together", base, mine)

    have = (args.lora / "adapter_model.safetensors").is_file()
    if have:
        a = Lora(args.lora)
        fac = {n: dict(zip("AB", map(mx.array, a.factors(n)))) for n in a.targets}
        kept = []
        with_fac = np.array(logp(fwd.logits(seqs, fac, a.scale, kept)))
        compare("the adapter's factors beside the matrices against the base model (what it changes)", base, with_fac)
    else:
        print("  no adapter at --lora: the merged comparison is skipped")

    # the gradient in the factors along a direction, against the loss's difference with each token's experts held
    # (one changing is a jump in the loss, ~1e-3 here, which a difference over a small step divides by the step)
    fac = new_factors(model, rank=8, seed=1)
    mx.random.seed(2)
    fac = {n: {"A": f["A"], "B": mx.random.normal(f["B"].shape) * 0.01} for n, f in fac.items()}
    short = [s[:128] for s in seqs]
    t0 = time.perf_counter()
    val, grad = mx.value_and_grad(lambda f: ce(fwd, short, f))(fac)
    mx.eval(val, grad)
    dt = time.perf_counter() - t0
    picks = []
    held = float(ce(fwd, short, fac, picks=picks))
    dirn = {n: {k: mx.random.normal(v.shape) * (0.01 if k == "B" else 0.02) for k, v in f.items()} for n, f in fac.items()}
    slope = sum(float((grad[n][k] * dirn[n][k]).sum()) for n in fac for k in "AB")
    eps = 2e-2
    plus = float(ce(fwd, short, {n: {k: fac[n][k] + eps * dirn[n][k] for k in "AB"} for n in fac}, picks=picks))
    minus = float(ce(fwd, short, {n: {k: fac[n][k] - eps * dirn[n][k] for k in "AB"} for n in fac}, picks=picks))
    fd = (plus - minus) / (2 * eps)
    zero = sum(1 for n in fac for k in "AB" if float(mx.abs(grad[n][k]).max()) == 0.0)
    print(f"  loss {float(val):.4f}; its gradient in {len(fac)} tensors' factors took {dt:.1f} s, peak memory {mx.get_peak_memory() / 2**30:.1f} GB; "
          f"along a direction {slope:.5f}, the loss's difference {fd:.5f}; factors with no gradient {zero}")
    assert zero == 0 and abs(held - float(val)) < 1e-5 and abs(slope - fd) < 0.05 * abs(fd) + 1e-4, (slope, fd, held)

    mx.reset_peak_memory()
    fwd_ckpt = Forward(model, checkpoint=True)
    t0 = time.perf_counter()
    cval, cgrad = mx.value_and_grad(lambda f: ce(fwd_ckpt, short, f))(fac)
    mx.eval(cval, cgrad)
    cdt = time.perf_counter() - t0
    gdiff = max(float(mx.abs(grad[n][k] - cgrad[n][k]).max()) for n in fac for k in "AB")
    gnorm = max(float(mx.abs(grad[n][k]).max()) for n in fac for k in "AB")
    print(f"  checkpointed: loss {float(cval):.4f}, |dgrad| max {gdiff:.2e} (rel {gdiff / max(gnorm, 1e-12):.2e}), "
          f"{cdt:.1f} s, peak memory {mx.get_peak_memory() / 2**30:.1f} GB")
    assert abs(float(cval) - float(val)) < 1e-5 and gdiff < 1e-4 * max(gnorm, 1.0), (float(cval), float(val), gdiff)

    if have:
        del model, fwd
        gc.collect()
        mx.clear_cache()
        model = Qwen4.from_gguf(str(find_gguf()), dense_q8=args.q8, lora=Lora(args.lora))
        merged = np.array(logp(Forward(model).logits(seqs, picks=kept)))
        kl = compare("the factors beside the matrices against the adapter merged in, the same experts", merged, with_fac)
        compare("the engine with the adapter merged in against the base model", base, engine_logp(model, seqs))
        assert abs(kl) < (2e-2 if args.q8 else 1e-4), kl  # the sum is rounded to BF16 (1.1e-5), and at Q8_0 rounded anew


def check_fit(args):
    tok = Qwen4Tokenizer()
    seqs = [texts(tok, args.tokens)[0]]
    model = Qwen4.from_gguf(str(find_gguf()), dense_q8=args.q8)
    fwd = Forward(model)
    fac = new_factors(model, rank=8)
    opt = optim.Adam(learning_rate=2e-4)
    step = mx.value_and_grad(lambda f: ce(fwd, seqs, f))
    losses = []
    t0 = time.perf_counter()
    for _ in range(args.steps):
        val, grad = step(fac)
        fac = opt.apply_gradients(grad, fac)
        mx.eval(val, fac, opt.state)
        losses.append(float(val))
    dt = time.perf_counter() - t0
    final = float(ce(fwd, seqs, fac))
    print(f"fit: {args.steps} steps on {args.tokens} tokens, rank 8: loss {losses[0]:.4f} -> {final:.4f} "
          f"({dt / args.steps:.2f} s a step, {args.tokens * args.steps / dt:.0f} tokens/s, peak memory {mx.get_peak_memory() / 2**30:.1f} GB)")
    assert final < losses[0] - 0.05
    with tempfile.TemporaryDirectory() as d:
        lora_mod.save(d, {n: (np.array(f["A"]), np.array(f["B"])) for n, f in fac.items()}, alpha=8)
        del model, fwd
        gc.collect()
        mx.clear_cache()
        merged = Qwen4.from_gguf(str(find_gguf()), dense_q8=args.q8, lora=Lora(d))
        lp = engine_logp(merged, [seqs[0][:-1]])[0]
        got = float(-lp[np.arange(len(lp)), seqs[0][1:]].mean())
    print(f"  written out and merged by the engine: loss {got:.4f}")
    assert abs(got - final) < 0.05, (got, final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["delta", "model", "fit"], default=None)
    ap.add_argument("--lora", type=Path, default=Path.home() / "models" / "qwen4" / "lora" / "spellbreaker")
    ap.add_argument("--q8", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()
    for name, fn in (("delta", check_delta), ("model", check_model), ("fit", check_fit)):
        if args.only in (None, name):
            fn(args)
    print("all ok")


if __name__ == "__main__":
    main()
