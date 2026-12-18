"""DFlash2 (`qwen4/dflash.py`) as a drafter for Qwen4: does it guess the main model's tokens, and is it faster?

    python tests/qwen4_dflash.py - check
    python tests/qwen4_dflash.py <...-00001-of-00002.gguf> taps [--gen 200]
    python tests/qwen4_dflash.py <...-00001-of-00002.gguf> speed [--gen 256] [--rounds 2]

check  Without the main model: the drafter's block pass (BF16 matrices through the engine's kernels) against
       the same maths written out plainly in float32 from the checkpoint's tensors, on random input.
taps   The main model writes each prompt's greedy answer; then the whole text goes through the prompt pass
       once with the residual streams kept, and the drafter is asked, anchor after anchor along that answer,
       for its seven guesses. Tokens a pass (1 + the guesses that match, as the real loop would accept them)
       for each way of making a tap out of the four streams: a wrong way guesses nothing.
speed  The real loop (`step.advance` with the drafter in place of the MTP block) beside MTP drafting, the two
       taking turns on each prompt: tokens a second, tokens a pass, milliseconds a pass.
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4 import dflash
from qwen4.model import Qwen4
from qwen4.step import Decoder, Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

MTP = next(iter(sorted((Path.home() / "models/qwen4/gguf/MTP").glob("mtp-*.gguf"))), None)

PROMPTS = [
    ("code", "off", "Write a Python function that parses an ISO 8601 date string into a datetime without using dateutil. Include tests."),
    ("prose", "off", "Explain to a new engineer how a hash map handles collisions, in three short paragraphs."),
    ("edit", "off", "Here is a function:\n\ndef mean(xs):\n    return sum(xs) / len(xs)\n\nRewrite it to return None for an empty list, add type hints and a docstring, and show the full file with three pytest tests."),
    ("math", "high", "A tank holds 240 litres. Pipe A fills it in 6 hours, pipe B in 4 hours, and a drain empties it in 12 hours. With all three open from empty, how long until it is full? Show the working."),
    ("plan", "high", "I have a Flask app with a 2 GB SQLite database that is getting slow under 50 concurrent users. List the steps you would take to diagnose it, in order, with the command or query for each."),
    ("json", "off", "Give me a JSON array of 12 objects describing fictional books, each with title, author, year, genres (array) and rating (0-5, one decimal). Output only the JSON."),
]


def greedy(lg):
    return mx.argmax(lg, axis=-1)


def answer(st: Stepper, tok, ids: list[int], gen: int) -> list[int]:
    sess = Session(st)
    dec = Decoder(sess, greedy, n_draft=2 if st.model.mtp is not None else 0, stop_ids=tok.stop_ids)
    out = []
    for t in dec.tokens(sess.prefill(ids)):
        if t in tok.stop_ids or len(out) >= gen:
            break
        out.append(t)
    return out


def streams(model: Qwen4, seq: list[int], layers) -> dict:
    """The residual streams after `layers` for every token of seq: {layer: [T, hc, d]}."""
    rec = dflash.Taps(layers)
    model.tap = rec
    try:
        cache = model.new_cache()
        for s in range(0, len(seq), 2048):
            mx.eval(model(seq[s : s + 2048], cache))
    finally:
        del model.tap
    return {i: mx.concatenate([p[i] for p in rec.passes]) for i in rec.passes[0]}


def simulate(model, D: dflash.DFlash2, F: mx.array, seq: list[int], L0: int) -> tuple[list[int], list[list[float]]]:
    """Along seq from position L0 (the first answer token, the first anchor): the drafts kept at each pass, and
    the selector's confidence in each draft. F [T, 5 * d]: every position's taps."""
    ctx_all = D.context(F, 0)
    mx.eval(ctx_all)
    kept, sure_all, L = [], [], L0
    while L + D.block <= len(seq):
        lo = max(0, L - D.window + 1)
        ctx = [(K[lo:L], V[lo:L]) for K, V in ctx_all]
        d, sure = D.draft(model, seq[L], L, ctx)
        n = 0
        while n < len(d) and d[n] == seq[L + 1 + n]:
            n += 1
        kept.append(n)
        sure_all.append(sure)
        L += n + 1
    return kept, sure_all


def taps(args, model, st, tok, enc, D):
    cands = [(h, int(o)) for h, o in (c.split(":") for c in args.cands.split(","))]
    need = sorted({k + o for k in D.taps for _, o in cands})
    total = {c: [0, 0] for c in cands}
    hist = np.zeros(D.block, dtype=np.int64)
    for name, effort, text in PROMPTS:
        ids = enc.encode([{"role": "user", "content": text}], reasoning_effort=effort)
        seq = ids + answer(st, tok, ids, args.gen)
        R = streams(model, seq, need)
        line = []
        for how, off in cands:
            parts = [dflash.tap_of(model, k + off, R[k + off], how) for k in D.taps]
            kept, _ = simulate(model, D, mx.concatenate(parts, axis=-1), seq, len(ids))
            total[(how, off)][0] += sum(kept) + len(kept)
            total[(how, off)][1] += len(kept)
            line.append(f"{how}{off:+d} {1 + np.mean(kept):.2f}")
            if (how, off) == (dflash.TAP, 0):
                hist += np.bincount(kept, minlength=D.block)
        print(f"{name:5s} ({len(seq) - len(ids)} tok): " + "  ".join(line), flush=True)
        del R
    print("\ntokens a pass, all prompts:")
    for (how, off), (toks, passes) in total.items():
        print(f"  {how:4s} after layer k{off:+d}: {toks / max(passes, 1):.2f}")
    tot = hist.sum()
    print(f"with '{dflash.TAP}': draft j kept in " + "/".join(f"{hist[j:].sum() / tot:.2f}" for j in range(1, D.block)) + " of passes")


def dflash_tokens(sess, dr, logits, choose, stop, width: int, min_sure: float, count: list):
    """`Decoder.tokens` with the drafter's guesses in place of MTP's: the main model checks [t, d1..dk] in one pass
    and the guesses are kept while they equal its own draws. k: up to `width` guesses, cut where the selector's
    running confidence (the product of its probabilities so far) falls under `min_sure`."""
    t = int(choose(logits[None]).tolist()[0])
    yield t
    while t not in stop:
        d, sure = dr.draft(t)
        k, p = 0, 1.0
        while k < width:
            p *= sure[k]
            if p < min_sure:
                break
            k += 1
        ys = choose(sess.verify([t] + d[:k])).tolist()
        a = 0
        while a < k and ys[a] == d[a] and d[a] not in stop:
            a += 1
        sess.accept(a + 1)
        dr.extend(sess.last_taps[: a + 1])
        count[0] += 1
        count[1] += k
        count[2] += a
        yield from d[:a]
        t = ys[a]
        yield t


def run(variant, st, st_df, D, tok, ids, gen, choose):
    """One answer under a variant ("mtp", depth) or ("df", width, min_sure): tokens, seconds, passes, drafted, kept, seconds drafting."""
    model = st.model
    if variant[0] == "mtp":
        sess = Session(st)
        dec = Decoder(sess, choose, n_draft=variant[1], stop_ids=tok.stop_ids)
        it, count, dr = dec.tokens(sess.prefill(ids)), None, None
    else:
        sess = Session(st_df)
        sess.cache.mtp = None  # this conversation drafts with DFlash2: the MTP block is not kept up
        rec = dflash.Taps(D.taps)
        model.tap = rec
        try:
            logits = sess.prefill(ids)
        finally:
            del model.tap
        dr = dflash.Drafting(D, st_df)
        for p in rec.passes:
            dr.extend(mx.concatenate([dflash.tap_of(model, k, p[k]) for k in D.taps], axis=-1))
        mx.eval(dr.ctx)
        count = [0, 0, 0]
        it = dflash_tokens(sess, dr, logits, choose, set(tok.stop_ids), variant[1], variant[2], count)
    out, t0 = [], time.perf_counter()
    for t in it:
        out.append(t)
        if len(out) >= gen or t in tok.stop_ids:
            break
    dt = time.perf_counter() - t0
    if count is None:
        count = [dec.passes, dec.drafted, dec.accepted]
    return out, dt, count, (dr.seconds if dr is not None else 0.0)


def speed(args, model, st, tok, enc, D):
    from qwen4.server import SAMPLING_DIRECT, SAMPLING_THINKING, Chooser

    st_df = Stepper(model)
    st_df.taps = D.taps
    variants = {"mtp 2": ("mtp", 2), "dflash 7": ("df", 7, 0.0), "dflash >0.3": ("df", 7, 0.3), "dflash >0.5": ("df", 7, 0.5), "dflash >0.7": ("df", 7, 0.7)}
    rows = []
    for mode in ("greedy", "sampled"):
        for name, effort, text in PROMPTS:
            ids = enc.encode([{"role": "user", "content": text}], reasoning_effort=effort)
            base = None
            for v in variants.values():  # trace every step first
                out, *_ = run(v, st, st_df, D, tok, ids, 48, greedy)
                base = base or out
                assert out == base, "greedy: a drafter changed the tokens"
            for rnd in range(args.rounds):
                ref = None
                for vn, v in variants.items():
                    choose = greedy if mode == "greedy" else Chooser(SAMPLING_THINKING if effort != "off" else SAMPLING_DIRECT, seed=1000 + rnd)
                    out, dt, (passes, drafted, kept), dsec = run(v, st, st_df, D, tok, ids, args.gen, choose)
                    if mode == "greedy":
                        ref = ref or out
                        assert out == ref, f"greedy: {vn} gave other tokens"
                    rows.append(dict(mode=mode, prompt=name, v=vn, n=len(out), dt=dt, passes=passes, drafted=drafted, kept=kept, dsec=dsec))
                    print(f"{mode:7s} {name:5s} {vn:12s} r{rnd}: {len(out) / dt:6.1f} tok/s  {len(out) / max(passes, 1):.2f} tok/pass  kept {kept}/{drafted}", flush=True)
    print()
    for mode in ("greedy", "sampled"):
        print(f"--- {mode}: all prompts")
        base = None
        for vn in variants:
            r = [x for x in rows if x["mode"] == mode and x["v"] == vn]
            n, dt, passes = sum(x["n"] for x in r), sum(x["dt"] for x in r), max(sum(x["passes"] for x in r), 1)
            base = base or n / dt
            print(f"{vn:12s} {n / dt:6.1f} tok/s ({n / dt / base:.2f}x)  {n / passes:.2f} tok/pass  {sum(x['drafted'] for x in r) / passes:.2f} drafts a pass, "
                  f"{sum(x['kept'] for x in r) / max(sum(x['drafted'] for x in r), 1):5.1%} kept  {1000 * dt / passes:5.1f} ms/pass ({1000 * sum(x['dsec'] for x in r) / passes:.1f} drafting)")
        for name, _, _ in PROMPTS:
            line = []
            for vn in variants:
                r = [x for x in rows if x["mode"] == mode and x["v"] == vn and x["prompt"] == name]
                line.append(f"{vn} {sum(x['n'] for x in r) / sum(x['dt'] for x in r):6.1f}")
            print(f"   {name:5s}: " + "   ".join(line))


def check(args):
    """`DFlash2.context` and `.hidden` against the forward pass written out step by step (SGLang's serving code,
    `srt/models/dflash.py`, as read in `qwen4/dflash.py`'s docstring), in float32 with plain products."""
    D = dflash.DFlash2(args.dflash, q8=args.q8)
    w = {k: v.astype(mx.float32) for k, v in mx.load(str(Path(args.dflash) / "model.safetensors")).items()}
    rms = dflash.rms
    B, n, L0, H, G, DH, d = D.block, 300, 5000, D.H, D.HKV, D.DH, D.d
    mx.random.seed(0)
    F, x = mx.random.normal((n, len(D.taps) * d)), mx.random.normal((B, d))
    inv = 1e7 ** (-np.arange(0, DH, 2) / DH)

    def rope(v, pos):  # [.., heads, DH] at positions pos: first half with second half
        ang = np.asarray(pos, dtype=np.float32)[:, None] * inv.astype(np.float32)
        c, s_ = mx.array(np.cos(ang))[:, None, :], mx.array(np.sin(ang))[:, None, :]
        a, b = v[..., : DH // 2], v[..., DH // 2 :]
        return mx.concatenate([a * c - b * s_, b * c + a * s_], axis=-1)

    def conv(v, delta, base):  # the row itself and the row before it in the block
        coef = base[None] + mx.repeat(delta, D.group, axis=-1)
        prev = mx.concatenate([mx.zeros((1, d)), v[:-1]])
        return coef[:, 0] * v + coef[:, 1] * prev

    C = rms(F @ w["fc.weight"].T, w["hidden_norm.weight"])
    pos = np.arange(L0, L0 + B)
    worst = 0.0
    got_ctx = D.context(F, L0 - n)
    for i in range(len(D.layers)):
        p = f"layers.{i}."
        cK = rope(rms((C @ w[p + "self_attn.k_proj.weight"].T).reshape(n, G, DH), w[p + "self_attn.k_norm.weight"]), np.arange(L0 - n, L0))
        cV = (C @ w[p + "self_attn.v_proj.weight"].T).reshape(n, G, DH)
        worst = max(worst, float(mx.abs(got_ctx[i][0] - cK).max() / mx.abs(cK).max()), float(mx.abs(got_ctx[i][1] - cV).max() / mx.abs(cV).max()))
        u = rms(x, w[p + "input_layernorm.weight"])
        dl = (u @ w[p + "attention_conv.kernel_projection.weight"].T).reshape(B, 2, 2, d // D.group)
        u = conv(u, dl[:, 0], w[p + "attention_conv.base_kernel"][0])
        q = rope(rms((u @ w[p + "self_attn.q_proj.weight"].T).reshape(B, H, DH), w[p + "self_attn.q_norm.weight"]), pos)
        k = rope(rms((u @ w[p + "self_attn.k_proj.weight"].T).reshape(B, G, DH), w[p + "self_attn.k_norm.weight"]), pos)
        v = (u @ w[p + "self_attn.v_proj.weight"].T).reshape(B, G, DH)
        keys, vals = mx.concatenate([cK, k]), mx.concatenate([cV, v])
        rows = []
        for r in range(B):  # row r sees the context and the block's rows up to itself
            heads = []
            for h in range(H):
                g = h // (H // G)
                sc = (keys[: n + r + 1, g] @ q[r, h]) * DH**-0.5
                heads.append(mx.softmax(sc) @ vals[: n + r + 1, g])
            rows.append(mx.concatenate(heads))
        x = x + conv(mx.stack(rows) @ w[p + "self_attn.o_proj.weight"].T, dl[:, 1], w[p + "attention_conv.base_kernel"][1])
        u = rms(x, w[p + "post_attention_layernorm.weight"])
        dl = (u @ w[p + "mlp_conv.kernel_projection.weight"].T).reshape(B, 2, 2, d // D.group)
        u = conv(u, dl[:, 0], w[p + "mlp_conv.base_kernel"][0])
        gate = u @ w[p + "mlp.gate_proj.weight"].T
        m = (gate * mx.sigmoid(gate) * (u @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        x = x + conv(m, dl[:, 1], w[p + "mlp_conv.base_kernel"][1])
    ref = rms(x, w["norm.weight"])
    mx.random.seed(0)
    F, x0 = mx.random.normal((n, len(D.taps) * d)), mx.random.normal((B, d))
    got = D.hidden(x0, mx.arange(L0, L0 + B), got_ctx, D.mask(n, L0))
    err = float(mx.abs(got - ref).max() / mx.abs(ref).max())
    l2 = float(mx.sqrt(((got - ref) ** 2).mean()) / mx.sqrt((ref ** 2).mean()))
    print(f"context keys and values: rel err {worst:.2e}   block after five layers: rel err {err:.2e} (l2 {l2:.2e})")
    # the window: a row further than `window` positions on does not see a context row
    m = np.array(D.mask(D.window - 1, 10_000))
    assert m.shape == (B, D.window - 1 + B) and np.isinf(m[3, :3]).all() and m[3, 3] == 0 and np.isinf(m[0, D.window - 1 + 1]) and m[5, D.window - 1 + 5] == 0
    # the selector's walk: each slot's choice is read in the row of the choice before it
    cand = np.arange(21).reshape(7, 3)
    score = np.zeros((7, 3, 3))
    for e in range(7):
        score[e, :, :] = -1
        score[e, (e * 2) % 3 if e else 0, (e * 2 + 2) % 3] = 1  # the row of the slot before's pick -> this slot's pick
    out, sure = D.walk(cand, score)
    assert out == [int(cand[e, (e * 2 + 2) % 3]) for e in range(7)], out
    ok = (worst < 3e-2 and err < 1.2e-1 and l2 < 8e-2) if args.q8 else (worst < 2e-3 and err < 2e-3)
    print(f"all ok ({D.nbytes / 2**30:.2f} GB, q8={args.q8})" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("part", choices=["check", "taps", "speed"])
    ap.add_argument("--dflash", default=str(dflash.DEFAULT_DIR))
    ap.add_argument("--q8", action="store_true", help="hold DFlash2 projection weights at Q8_0")
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--cands", default="mix:0,mix:-1,mix:1,nmean:0,out:0,mean:0", help="taps: the ways to try, how:layer offset")
    args = ap.parse_args()
    if args.part == "check":
        return check(args)
    model = Qwen4.from_gguf(args.gguf, dense_q8=True, mtp_path=str(MTP) if MTP else None)
    st = Stepper(model)
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    D = dflash.DFlash2(args.dflash, q8=args.q8)
    print(f"drafter: {D.nbytes / 2**30:.2f} GB, taps after layers {D.taps}, blocks of {D.block}", flush=True)
    {"taps": taps, "speed": speed}[args.part](args, model, st, tok, enc, D)


if __name__ == "__main__":
    main()
