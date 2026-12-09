"""`Session.surgery`: what each part does to the decode step, measured.

    python tests/qwen4_surgery.py [--only exact|experts|blocks|ple]

exact    a surgery of zeros gives the logits of no surgery, bit for bit; one session's surgery leaves another
         session of the same pass alone.
experts  expert cartography: a tap over 12k tokens of source code and 12k of prose says which experts tell them
         apart; the router is then biased against the 3% most typical of code, and held-out code and held-out
         prose are scored again (log-probability per token under the changed model).
blocks   a fact early in a 5k-token context, asked for at the end. Its blocks masked in the indexer (the question
         read through decode steps, so under the mask), and pinned instead.
ple      the n-gram block switched off, and scaled, on held-out prose.
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4.cli import find_gguf, find_mtp
from qwen4.model import Qwen4
from qwen4.step import Session, Stepper, verify_many
from qwen4.surgery import Surgery, Tap, contrast, router_bias
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

REPO = Path(__file__).resolve().parent.parent


def score(stepper, tok, text_ids, surgery=None, lead=64, n=8):
    """Mean log-probability per token of text_ids[lead:], the first `lead` read as a prompt, the rest through decode steps."""
    s = Session(stepper)
    s.surgery = surgery
    logits = s.prefill(text_ids[:lead])
    lps = []
    rest = text_ids[lead:]
    for i in range(0, len(rest), n):
        ch = rest[i : i + n]
        lg = mx.concatenate([logits[None], s.step(ch)])  # row j: the distribution of ch[j]
        lp = lg[: len(ch)].astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        lps += mx.take_along_axis(lp, mx.array(ch)[:, None], axis=-1)[:, 0].tolist()
        logits = lg[-1]
        mx.eval(logits)
    return float(np.mean(lps))


def exact(stepper, tok, enc):
    ids = enc.encode([{"role": "user", "content": "List four prime numbers and say why each is prime."}], reasoning_effort="off")
    feed = tok.encode("Here are four prime numbers: 2, 3, 5 and")
    outs = []
    for sur in (None, Surgery()):
        s = Session(stepper)
        s.surgery = sur
        s.prefill(ids)
        outs.append(mx.concatenate([s.step(feed[i : i + 2]) for i in range(0, len(feed), 2)]))
    d = float(mx.abs(outs[0] - outs[1]).max())
    print(f"exact: a surgery of zeros against none, largest logit difference {d}")
    assert d == 0.0
    # two sessions in one pass, one with a router bias: the other's logits are those it gets alone
    a, b = Session(stepper), Session(stepper)
    bias = np.zeros((stepper.cfg.n_layer, stepper.cfg.n_expert + 1), dtype=np.float32)
    bias[:, :64] = -8.0
    b.surgery = Surgery(router=bias)
    a.prefill(ids)
    b.prefill(ids)
    la, lb = verify_many([a, b], [feed[:2], feed[:2]])
    a.accept(2)
    b.accept(2)
    alone = outs[0][:2]
    print(f"  in one pass with a session under surgery: difference {float(mx.abs(la - alone).max())}; the session under surgery: {float(mx.abs(lb - alone).max()):.2f}")
    assert float(mx.abs(la - alone).max()) == 0.0 and float(mx.abs(lb - alone).max()) > 0.1


def read(stepper, tok, text, limit, skip=16):
    tap = Tap(stepper.cfg, skip=skip)
    stepper.model.tap = tap
    try:
        Session(stepper).prefill(tok.encode(text)[:limit])
    finally:
        stepper.model.tap = None
    return tap.stats()


def experts(stepper, tok, enc):
    code = "\n\n".join((REPO / "qwen4" / n).read_text() for n in ("model.py", "step.py"))
    prose = (REPO / "README.md").read_text()
    held_code = tok.encode((REPO / "qwen4" / "store.py").read_text())[:464]
    held_prose = tok.encode((REPO / "qwen4" / "README.md").read_text().split("## Exactness")[1])[:464]
    t0 = time.perf_counter()
    a, b = read(stepper, tok, code, 12288), read(stepper, tok, prose, 12288)
    c = contrast(a, b)
    L, E = c["experts"].shape
    print(f"experts: tapped {a['n']} tokens of code and {b['n']} of prose in {time.perf_counter() - t0:.1f}s")
    r = c["experts"]
    used = (a["picked"] > 0.002) | (b["picked"] > 0.002)
    print(f"  of {L * E} expert slots, {int(used.sum())} are among the eight on over 0.2% of tokens; {int((np.abs(r) > np.log(4)).sum())} are picked 4x more often on one text than the other, "
          f"{int((np.abs(r) > np.log(16)).sum())} 16x")
    per_layer = (np.abs(r) > np.log(4)).sum(1)
    print("  such slots per layer: " + " ".join(str(int(x)) for x in per_layer))
    rel = np.linalg.norm(c["steer"], axis=-1) / c["norm"]  # [L, hc]
    print("  mean residual, prose minus code, relative to the residual's norm, by stream (layers 0, 9, 19, 29, 39): "
          + "; ".join(" ".join(f"{rel[i, h]:.2f}" for h in range(rel.shape[1])) for i in (0, 9, 19, 29, 39)))
    base = {k: score(stepper, tok, ids) for k, ids in (("code", held_code), ("prose", held_prose))}
    print(f"  held-out log-probability per token, model as it is: code {base['code']:.3f}, prose {base['prose']:.3f}")
    rng = np.random.default_rng(0)
    for name, bias in (("against the 3% most typical of code, -4", router_bias(r, top=0.03, alpha=4.0)),
                       ("the same slots, never chosen", router_bias(r, top=0.03, alpha=np.inf)),
                       ("against the 3% most typical of prose, -4", router_bias(-r, top=0.03, alpha=4.0)),
                       ("against 3% of the used slots at random, -4", None)):
        if bias is None:
            bias = np.zeros((L, E + 1), dtype=np.float32)
            pick = rng.choice(np.flatnonzero(used.reshape(-1)), size=int(round(0.03 * L * E)), replace=False)
            bias[pick // E, pick % E] = -4.0
        got = {k: score(stepper, tok, ids, Surgery(router=bias)) for k, ids in (("code", held_code), ("prose", held_prose))}
        print(f"  router {name}: code {got['code']:.3f} ({got['code'] - base['code']:+.3f}), prose {got['prose']:.3f} ({got['prose'] - base['prose']:+.3f})")
    return c


def blocks(stepper, tok, enc):
    filler = "\n".join(f"Entry {i}: shelf {i % 17}, bin {i * 7 % 113}, checked by clerk {i % 9}." for i in range(260))
    fact = "Note for the night shift: the door code for the cold room is 7341."
    doc = f"Warehouse log.\n\n{filler[: len(filler) // 5]}\n{fact}\n{filler[len(filler) // 5 :]}"
    ids = enc.encode([{"role": "user", "content": doc + "\n\nWhat is the door code for the cold room? Reply with the number only."}], reasoning_effort="off")
    # where the fact's tokens are, and where the question begins
    fact_ids = tok.encode(fact)
    at = next(i for i in range(len(ids)) if ids[i : i + len(fact_ids) - 2] == fact_ids[1:-1])
    q_at = next(i for i in range(len(ids) - 1, 0, -1) if ids[i : i + 3] == tok.encode("\n\nWhat is the door")[:3])
    kp = stepper.cfg.kpool
    lo, hi = at // kp - 1, (at + len(fact_ids)) // kp + 1
    print(f"blocks: {len(ids)} tokens of context, the fact in tokens {at}..{at + len(fact_ids)} (blocks {lo}..{hi}), the question from token {q_at}")
    base = Session(stepper)
    base.prefill(ids[:q_at])
    code = tok.encode("7341")

    def ask(name, bias):
        s = base.fork(keep=True)
        if bias is not None:
            b = np.zeros(len(ids) // kp + 64, dtype=np.float32)
            b[lo : hi + 1] = bias
            s.surgery = Surgery(blocks=b)
        rest = ids[q_at:]
        for i in range(0, len(rest), 8):  # the question through decode steps: read under the surgery
            lg = s.step(rest[i : i + 8])
        out = []
        lp_code = None
        for _ in range(8):
            lg = lg[-1].astype(mx.float32)
            if lp_code is None:
                lp_code = float((lg - mx.logsumexp(lg))[code[0]])
            t = int(mx.argmax(lg))
            if t in tok.stop_ids:
                break
            out.append(t)
            lg = s.step([t])
        print(f"  {name}: answers {tok.decode(out)!r}; log-probability of {tok.decode(code[:1])!r} first: {lp_code:.2f}")
        return tok.decode(out)

    ask("as it is", None)
    ask("the fact's blocks masked (-inf)", -np.inf)
    ask("the fact's blocks pinned (+2)", 2.0)


def ple(stepper, tok, enc):
    held = tok.encode((REPO / "qwen4" / "README.md").read_text().split("## Exactness")[1])[:464]
    base = score(stepper, tok, held)
    for g in (0.0, 0.5, 1.5):
        print(f"ple: n-gram rows x {g}: held-out prose {score(stepper, tok, held, Surgery(ple_gain=g)):.3f} per token (as it is {base:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    model = Qwen4.from_gguf(str(find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    stepper = Stepper(model)
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    for name, fn in (("exact", exact), ("ple", ple), ("blocks", blocks), ("experts", experts)):
        if args.only in (None, name):
            fn(stepper, tok, enc)
    print("all ok")


if __name__ == "__main__":
    main()
