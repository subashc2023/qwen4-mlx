"""`--lora`: an adapter merged into the attention matrices at load (qwen4/lora.py).

    python tests/qwen4_lora.py [--lora ~/models/qwen4/lora/spellbreaker] [--only bytes|model] [--ask "..."]

bytes   with a release's MANIFEST.json beside the adapter: each tensor the adapter edits is, in this GGUF and in
        the layout `lora.py` gives it, the checkpoint's tensor byte for byte (sha256), and what is merged in is as
        large as the manifest says (and how many merged tensors come out the release's bytes).
model   the base model and the merged one on the same text: a scale of 0 is the base model bit for bit; the merged
        one stays close on ordinary text (KL per token, top token) and answers an ordinary question the same
        (greedy); then what each writes first to `--ask`.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4.cli import find_gguf, find_mtp
from qwen4.gguf import GGUF
from qwen4.lora import Lora, value_heads
from qwen4.model import Qwen4
from qwen4.step import Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

REPO = Path(__file__).resolve().parent.parent


def bf16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def to_checkpoint(name: str, raw: np.ndarray, rows: int) -> np.ndarray:
    """A GGUF tensor's BF16 bits in the checkpoint's layout."""
    if name.endswith("attn_qkv_gate.weight"):
        return np.concatenate([raw[: rows // 2], raw[rows // 2 : rows][value_heads()]])
    if name.endswith("ssm_out.weight"):
        return np.ascontiguousarray(raw[:, value_heads()])
    return np.ascontiguousarray(raw[:rows])


def check_bytes(args):
    man = args.lora / "MANIFEST.json"
    if not man.is_file():
        print("bytes: no MANIFEST.json beside the adapter, skipped")
        return
    man = json.loads(man.read_text())["tensors"]
    g, lora = GGUF(find_gguf()), Lora(args.lora)
    same = merged = 0
    worst = 0.0
    for k, v in man.items():
        key = "base_model.model." + k[: -len(".weight")]
        name = next(n for n, p in lora.targets.items() if p == key)
        raw = g.raw(name)
        base = to_checkpoint(name, raw, v["shape"][0])
        same += hashlib.sha256(base.tobytes()).hexdigest() == v["sha256_orig"]
        w = (raw.astype(np.uint32) << 16).view(np.float32)
        new = bf16(w + lora.delta(name, raw.shape))
        merged += hashlib.sha256(to_checkpoint(name, new, v["shape"][0]).tobytes()).hexdigest() == v["sha256_merged"]
        w0 = (base.astype(np.uint32) << 16).view(np.float32)
        w1 = (to_checkpoint(name, new, v["shape"][0]).astype(np.uint32) << 16).view(np.float32)
        rel = float(np.linalg.norm(w1 - w0) / np.linalg.norm(w0))
        worst = max(worst, abs(rel - v["rel_delta"]) / v["rel_delta"])
    print(f"bytes: {same} of {len(man)} edited tensors are the checkpoint's bytes in this GGUF; {len(lora.targets)} in the adapter; scale {lora.scale:g}")
    print(f"  the change merged in is the manifest's size to within {worst:.1%}; {merged} of {len(man)} merged tensors are the release's bytes")
    assert same == len(man) == len(lora.targets), "the adapter's tensors are not this model's"
    assert worst < 0.02, worst


def logits_of(stepper, ids, lead=32):
    """The distribution of every token of ids[lead:], through decode steps."""
    s = Session(stepper)
    first = s.prefill(ids[:lead])
    rest = ids[lead:]
    lg = mx.concatenate([first[None]] + [s.step(rest[i : i + 8]) for i in range(0, len(rest), 8)])[: len(rest)].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    mx.eval(lp)
    return np.array(lp)


def write(stepper, tok, enc, question, n, effort="off"):
    s = Session(stepper)
    lg = s.prefill(enc.encode([{"role": "user", "content": question}], reasoning_effort=effort))
    out = []
    while len(out) < n:
        t = int(mx.argmax(lg))
        if t in tok.stop_ids:
            break
        out.append(t)
        lg = s.step([t])[-1]
    return tok.decode(out)


def check_model(args):
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    text = tok.encode((REPO / "qwen4" / "README.md").read_text().split("## Exactness")[1])[:288]
    code = tok.encode((REPO / "qwen4" / "store.py").read_text())[:288]
    plain = "A train leaves at 14:10 and arrives at 17:45. How long is the journey? Answer in one sentence."
    got = {}
    for name, lora in (("base", None), ("scale 0", Lora(args.lora, 0.0)), ("merged", Lora(args.lora))):
        model = Qwen4.from_gguf(str(find_gguf()), mtp_path=str(find_mtp()), dense_q8=True, lora=lora)
        stepper = Stepper(model)
        got[name] = {"prose": logits_of(stepper, text), "code": logits_of(stepper, code), "plain": write(stepper, tok, enc, plain, 60),
                     "ask": write(stepper, tok, enc, args.ask, args.n) if name != "scale 0" else None, "tag": model.w.lora_tag}
        del model, stepper
        gc.collect()
        mx.clear_cache()
    b, z, m = got["base"], got["scale 0"], got["merged"]
    d0 = max(float(np.abs(b[k] - z[k]).max()) for k in ("prose", "code"))
    print(f"model: scale 0 against the base model, largest difference in log-probability {d0}; its sessions' tag {z['tag']}, the merged model's {m['tag']}")
    assert d0 == 0.0 and z["tag"] is None and m["tag"]
    for k in ("prose", "code"):
        kl = (np.exp(b[k]) * (b[k] - m[k])).sum(-1)
        top = int((b[k].argmax(-1) == m[k].argmax(-1)).sum())
        print(f"  {k}: KL(base || merged) per token mean {kl.mean():.2e}, median {np.median(kl):.2e}, max {kl.max():.2e}; top token the same at {top} of {len(kl)}")
        assert kl.mean() < 0.05, "the merged model is far from the base on ordinary text"
    print(f"  an ordinary question, base:   {b['plain']!r}\n                       merged: {m['plain']!r}")
    print(f"  {args.ask!r}\n    base:   {b['ask']!r}\n    merged: {m['ask']!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", type=Path, default=Path.home() / "models" / "qwen4" / "lora" / "spellbreaker")
    ap.add_argument("--only", choices=["bytes", "model"], default=None)
    ap.add_argument("--ask", default="Explain step by step how a pin tumbler lock is picked with a tension wrench and a pick.")
    ap.add_argument("-n", type=int, default=90)
    args = ap.parse_args()
    for name, fn in (("bytes", check_bytes), ("model", check_model)):
        if args.only in (None, name):
            fn(args)
    print("all ok")


if __name__ == "__main__":
    main()
