"""The 8-bit key/value cache (`--kv q8`) beside float16 and float32: how far it moves the next-token
distribution, the bytes it holds a token, and how fast prompts are read and tokens decoded with it.

    python tests/qwen4_kv8.py <...-00001-of-00002.gguf> [--long 30000] [--gen 200] [--fast-read] [--only kld,text,long,speed,store]

kld    the fixture prompts' llama.cpp continuations, teacher-forced through the step (short contexts: every
       key is read); KL(float32 cache || form) a token, and top-1 agreement.
text   this repository's sources as one text, read through the prompt pass with every next token scored: the
       loss a token under each form, and the paired difference from the float32 cache (does the form predict
       real text any worse?).
long   the same text: `--long` tokens read, then the next 96 tokens of the same text fed
       one by one (block selection is on past 2,048 tokens, where a small change in a key can change which
       blocks are read at all, so the float16 column is the yardstick, not zero).
speed  decoding from the long context and from a short prompt, the forms taking turns: plain passes (a pass
       is the same work whatever the text says, so this is the comparison), then with MTP drafting (where the
       forms write different text after a while and so keep different shares of their drafts).
store  a session saved and loaded back gives the same logits; a float cache refuses an 8-bit file, and the
       8-bit cache takes a float16 file in (so the sessions a server already has on disk stay good).
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4 import store
from qwen4.model import Qwen4
from qwen4.step import Decoder, Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

ROOT = Path(__file__).parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_llamacpp.json"
MTP = next(iter(sorted((Path.home() / "models/qwen4/gguf/MTP").glob("mtp-*.gguf"))), None)
FORMS = {"f32": mx.float32, "f16": mx.float16, "q8": mx.int8}
FAILS = []


def logp(rows: list) -> mx.array:
    lp = mx.stack(rows).astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


def compare(base: mx.array, lp: mx.array) -> tuple[np.ndarray, int]:
    kl = (mx.exp(base) * (base - lp)).sum(-1)
    return np.array(kl), int((mx.argmax(base, -1) == mx.argmax(lp, -1)).sum().item())


def report(name: str, stats: dict) -> None:
    print(f"--- {name}")
    for form, s in stats.items():
        kl = np.array(s["kl"])
        print(f"{form:4s} KL mean {kl.mean():.2e}  median {np.median(kl):.2e}  p99 {np.percentile(kl, 99):.2e}  max {kl.max():.2e}   top-1 {s['agree']}/{len(kl)}", flush=True)


def kld(steppers: dict, steps: int) -> None:
    fx = json.loads(FIXTURE.read_text())
    stats = {f: {"kl": [], "agree": 0} for f in steppers if f != "f32"}
    for case in fx.values():
        ids, cont = case["prompt_ids"], [st["id"] for st in case["steps"]][:steps]
        base = None
        for form, st in steppers.items():
            sess = Session(st)
            out = [sess.prefill(ids)]
            for t in cont[:-1]:
                out.append(sess.step([t])[0])
            lp = logp(out)
            if form == "f32":
                base = lp
                continue
            kl, agree = compare(base, lp)
            stats[form]["kl"].extend(kl.tolist())
            stats[form]["agree"] += agree
    report(f"fixtures, {steps} tokens each", stats)
    if "q8" in stats:
        mean = float(np.mean(stats["q8"]["kl"]))
        if not mean < 2e-2:
            FAILS.append(f"q8 KL on the fixtures {mean:.2e}")


def source_tokens(tok: Qwen4Tokenizer, n: int) -> list[int]:
    ids: list[int] = []
    files = sorted((ROOT / "qwen4").glob("*.py")) + sorted((ROOT / "tests").glob("qwen4_*.py")) + sorted(ROOT.glob("**/*.md"))
    for p in files:
        if ".venv" in p.parts:
            continue
        ids += tok.encode(f"\n\n# file: {p.relative_to(ROOT)}\n\n" + p.read_text(errors="replace"))
        if len(ids) >= n:
            break
    if len(ids) < n:
        raise SystemExit(f"only {len(ids)} tokens of source text; lower --long")
    return ids[:n]


def text(steppers: dict, tok: Qwen4Tokenizer, n: int, chunk: int = 1024) -> None:
    ids = source_tokens(tok, n + 1)
    nll = {}
    for form, st in steppers.items():
        model, cache = st.model, st.model.new_cache(kv_dtype=st.kv_dtype)
        rows = []
        with mx.config.scoped_update(MLX_ENABLE_TF32=int(st.fast_read)):
            for s in range(0, n, chunk):
                ch = ids[s : min(s + chunk, n)]
                lg = model(ch, cache, last_only=False, f16_attn=st.fast_read).astype(mx.float32)
                tgt = mx.array(ids[s + 1 : s + 1 + len(ch)])[:, None]
                r = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt, axis=-1)[:, 0]
                mx.eval(r, cache.ple_hist, [(x.conv, x.S) for x in cache.layers if hasattr(x, "conv")])
                rows.append(np.array(r))
                del lg, r
        nll[form] = np.concatenate(rows)
        del cache
    print(f"--- next-token loss over {n} tokens of this repository (prompt pass{', fast read' if next(iter(steppers.values())).fast_read else ''})")
    base = nll.get("f32")
    for form, v in nll.items():
        line = f"{form:4s} {v.mean():.4f} nats a token"
        if base is not None and form != "f32":
            d = v - base
            line += f"   against f32: {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} (worse on {np.mean(d > 0):.1%} of tokens, better on {np.mean(d < 0):.1%})"
        print(line, flush=True)
    if "q8" in nll and base is not None:
        d = nll["q8"] - base
        if d.mean() > 0.01 and d.mean() > 4 * d.std() / np.sqrt(len(d)):
            FAILS.append(f"q8 loss on text {d.mean():+.4f}")


def long(steppers: dict, tok: Qwen4Tokenizer, n: int, feed: int = 96) -> dict:
    ids = source_tokens(tok, n + feed)
    base, sessions = None, {}
    print(f"--- {n} tokens of this repository read, then {feed} more fed one by one")
    best, read = {}, {}
    for _ in range(2 if n <= 50000 else 1):  # reads timed with the forms taking turns; the better of two (one when long)
        read.clear()
        for form, st in steppers.items():
            sess = Session(st)
            t0 = time.perf_counter()
            first = sess.prefill(ids[:n])
            mx.eval(first)
            best[form] = min(best.get(form, 1e9), time.perf_counter() - t0)
            read[form] = (sess, first)
    ref = "f32" if "f32" in steppers else next(iter(steppers))
    stats = {f: {"kl": [], "agree": 0} for f in steppers if f != ref}
    for form in [ref] + [f for f in steppers if f != ref]:
        sess, first = read.pop(form)
        dt = best[form]
        out = [first]
        for t in ids[n : n + feed - 1]:
            out.append(sess.step([t])[0])
        lp = logp(out)
        # how well the form predicts the text itself: the loss on the tokens that really follow
        nll = -float(mx.take_along_axis(lp, mx.array(ids[n : n + feed])[:, None], axis=-1).mean())
        print(f"{form:4s} read at {n / dt:6.0f} tok/s   cache {sess.attn_nbytes() / sess.cache.cap / 1024:5.2f} KB a token of room "
              f"({sess.attn_nbytes() / 2**30:.2f} GB)   loss on the next {feed} tokens {nll:.4f}", flush=True)
        sessions[form] = sess
        if form == ref:
            base = lp
            continue
        kl, agree = compare(base, lp)
        stats[form]["kl"].extend(kl.tolist())
        stats[form]["agree"] += agree
    report(f"against the {ref} cache", stats)
    return sessions


def speed(steppers: dict, tok: Qwen4Tokenizer, sessions: dict, gen: int, rounds: int = 3) -> None:
    enc = ChatEncoder(tok)
    short = enc.encode([{"role": "user", "content": "Explain to a new engineer how a hash map handles collisions, in three short paragraphs."}], reasoning_effort="off")
    forms = [f for f in steppers if f != "f32"]
    starts = {"short prompt": None}
    if sessions:
        starts[f"after {next(iter(sessions.values())).n_tokens} tokens"] = sessions

    def greedy(lg):
        return mx.argmax(lg, axis=-1)

    for name, at in starts.items():
        for drafts in (0, 2):
            if drafts and steppers[forms[0]].model.mtp is None:
                continue
            rates = {f: [] for f in forms}
            for rnd in range(rounds + 1):  # the first round traces the steps
                for f in forms:
                    if at is None:
                        sess = Session(steppers[f])
                        logits = sess.prefill(short)
                    else:
                        sess = at[f].fork()
                        logits = sess.step([tok.encode("\n")[0]])[-1]
                    dec = Decoder(sess, greedy, n_draft=drafts, stop_ids=())
                    k, t0 = 0, time.perf_counter()
                    for _ in dec.tokens(logits):
                        k += 1
                        if k >= gen:
                            break
                    if rnd:
                        rates[f].append((k / (time.perf_counter() - t0), 1000 * (time.perf_counter() - t0) / max(dec.passes, 1)))
            how = "plain passes" if not drafts else f"drafting {drafts}"
            print(f"--- decoding, {name}, {how}: " + "   ".join(f"{f} {np.median([a for a, _ in r]):6.1f} tok/s, {np.median([b for _, b in r]):5.2f} ms a pass" for f, r in rates.items()), flush=True)


def stored(steppers: dict, tok: Qwen4Tokenizer) -> None:
    st = steppers["q8"]
    ids = source_tokens(tok, 3000)
    sess = Session(st)
    sess.prefill(ids[:2900])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "s.qsess"
        info = store.save(sess, path)
        back = store.load(st, path).session
        a = sess.step(ids[2900:2904])
        b = back.step(ids[2900:2904])
        mx.eval(a, b)
        same = bool(mx.array_equal(a, b).item())
        print(f"--- store: 2,900 tokens saved in {info['bytes'] / 2**20:.0f} MB; the loaded session gives {'the same' if same else 'OTHER'} logits")
        if not same:
            FAILS.append("store round trip")
        other = next((s for f, s in steppers.items() if f != "q8"), None)
        if other is not None:
            try:
                store.load(other, path)
                FAILS.append("a q8 file loaded into another form")
            except ValueError as e:
                print(f"    a float cache refuses the file: {e}")
        if "f16" in steppers:  # a float16 session's file, read into the 8-bit cache
            f16 = Session(steppers["f16"])
            f16.prefill(ids[:2900])
            store.save(f16, path)
            took = store.load(st, path).session
            assert took.cache.layers[3].kv.dtype == mx.int8 and took.cache.kidx_tail[0].shape == (st.cfg.kpool - 1, st.cfg.idx_dim) and took.cache.kidx_tail[0].dtype == mx.float32
            kl, agree = compare(logp(list(f16.step(ids[2900:2932]))), logp(list(took.step(ids[2900:2932]))))
            print(f"    a float16 file read into the 8-bit cache: KL mean {kl.mean():.2e} from the float16 session over 32 tokens, top-1 {agree}/32")
            if not kl.mean() < 5e-2:
                FAILS.append("float16 file into q8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--mtp", default=str(MTP) if MTP else None)
    ap.add_argument("--long", type=int, default=30000)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--steps", type=int, default=39)
    ap.add_argument("--only", default="kld,text,long,speed,store")
    ap.add_argument("--forms", default="f32,f16,q8")
    ap.add_argument("--fast-read", action="store_true", help="read prompts as the server's --fast-read does")
    args = ap.parse_args()
    only = set(args.only.split(","))
    model = Qwen4.from_gguf(args.gguf, dense_q8=True, mtp_path=args.mtp)
    steppers = {f: Stepper(model, kv_dtype=FORMS[f], fast_read=args.fast_read) for f in args.forms.split(",")}
    tok = Qwen4Tokenizer()
    if "kld" in only:
        kld(steppers, args.steps)
    if "text" in only:
        text(steppers, tok, args.long)
    sessions = long(steppers, tok, args.long) if "long" in only else {}
    if "speed" in only:
        speed(steppers, tok, sessions, args.gen)
    if "store" in only and "q8" in steppers:
        stored(steppers, tok)
    print("FAILED: " + "; ".join(FAILS) if FAILS else "all ok")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
