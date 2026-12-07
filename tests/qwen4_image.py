"""Images in a conversation: the vision encoder's rows read by the prompt pass, and everything after them.

    python tests/qwen4_image.py [--gguf ...] [--mmproj ...] [--save DIR]

A drawn picture (a red disc at the left, a blue square at the right, "QWEN 4271" along the top) is asked about. Checked:
the answer names what is there; a prompt read in two calls that split inside the image writes the same keys as one
call and gives its logits; the text after an image read by decode steps gives the logits of the prompt pass (the
steps count positions from the image's end: `Cache.shift`); a saved and reloaded session goes on bit for bit; a second image later in the
conversation, and decoding with MTP drafts after both.

Logits of two ways to read one prompt agree to ~1e-6 in KL at most positions and to ~1e-2 at some (text alone does
the same: a prompt of 325 tokens read in two calls, KL 2e-2 for some split points and 1e-6 for others, 2026-12-05),
so the bounds on KL here are loose and the keys of the first attention layer are compared as well.

Against llama.cpp (tests/fixtures/qwen4_llamacpp_image.json, recorded by tests/qwen4_image_fixture.py) the top token
is the same at 14-16 of 16 steps and the log-probs of its top ten differ by 0.6-1.1 on average. That is as close as
this comparison gets: llama.cpp with its encoder on the CPU instead of the GPU differs from itself by 0.7 and 2.0 on
the two pictures (and writes another sentence for one), and our own log-probs move by 0.3 when the image rows get
noise of 1e-5 of their size, 0.4-0.6 at 1e-3, 0.8-1.4 at 2% (the two encoders differ by 1%). On text the same
measure is 0.2-0.3. The positions of image rows were checked against llama.cpp's code (CPU and Metal), not by this.
"""

import argparse
import base64
import hashlib
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen4 import store
from qwen4.cli import find_gguf, find_mmproj, find_mtp
from qwen4.model import AttnState, Qwen4, image_ids
from qwen4.step import Decoder, Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer
from qwen4.vision import Vision, sized


REF = Path(__file__).parent / "fixtures" / "qwen4_llamacpp_image.json"


def picture(w: int = 640, h: int = 416, swap: bool = False) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    disc, square = (60, 150, 260, 350), (400, 170, 580, 350)
    if swap:
        disc, square = (380, 150, 580, 350), (60, 170, 240, 350)
    d.ellipse(disc, fill=(220, 30, 30))
    d.rectangle(square, fill=(30, 60, 220))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 64)
    except OSError:
        font = ImageFont.load_default(64)
    d.text((120, 30), "QWEN 4271" if not swap else "MLX 9053", fill="black", font=font)
    return np.asarray(im)


def logp(x: mx.array) -> mx.array:
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def kl(a: mx.array, b: mx.array) -> float:
    la, lb = logp(a.astype(mx.float32)), logp(b.astype(mx.float32))
    return float((mx.exp(la) * (la - lb)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--save", default=None, help="write the pictures there as PNG (to show another engine the same)")
    args = ap.parse_args()
    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    st = Stepper(model)
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    vis = Vision.from_gguf(args.mmproj or find_mmproj())
    failures = 0

    def check(what: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        print(f"  {'ok' if ok else 'FAILED'}  {what}  {detail}", flush=True)

    pics = {}  # index of an image's first row in the prompt -> (nx, ny, rows)

    def image(part, at):
        px = sized(part["pixels"])
        rows, nx, ny = vis.encode(vis.prepare(px))
        pics[at] = (nx, ny, rows)
        return image_ids(hashlib.sha256(px.tobytes()).digest(), nx * ny)

    def encode(msgs):
        pics.clear()
        toks = enc.encode(msgs, reasoning_effort="off", image=image)
        return toks, [(at, nx, ny, rows) for at, (nx, ny, rows) in sorted(pics.items())]

    def within(images, a, b):
        """The images of prompt tokens a..b-1, placed from a."""
        return [(at - a, nx, ny, rows) for at, nx, ny, rows in images if at < b and at + nx * ny > a]

    def answer(s, lg, n=60):
        out = []
        dec = Decoder(s, lambda x: mx.argmax(x, axis=-1), 1, tok.stop_ids)
        for t in dec.tokens(lg):
            if t in tok.stop_ids or len(out) >= n:
                break
            out.append(t)
        return tok.decode(out), dec

    a, b = picture(), picture(swap=True)
    if args.save:
        from PIL import Image

        Image.fromarray(a).save(Path(args.save) / "a.png")
        Image.fromarray(b).save(Path(args.save) / "b.png")
    ask = "Answer in one short sentence: what is written at the top, what shape is on the left and what colour is it, and what is on the right?"
    msgs = [{"role": "user", "content": [{"type": "image_url", "pixels": a}, {"type": "text", "text": ask}]}]
    toks, images = encode(msgs)
    at, nx, ny, _ = images[0]
    print(f"prompt {len(toks)} tokens, image {nx}x{ny} = {nx * ny} rows at {at}", flush=True)

    # the whole prompt in one call
    s = Session(st)
    whole = s.prefill(toks, images=images)
    mx.eval(whole)
    check("positions", s.cache.shift == nx * ny - max(nx, ny) and s.cache.text_from() == at + nx * ny, f"shift {s.cache.shift}")
    text, dec = answer(s.fork(), whole)
    low = text.lower()
    check("answer", "4271" in text and "red" in low and "blue" in low and low.find("red") < low.find("blue"), repr(text))

    # read in two calls that split inside the image
    cut = at + nx * ny // 2 + 3
    s2 = Session(st)
    s2.prefill(toks[:cut], images=within(images, 0, cut))
    split = s2.prefill(toks[cut:], images=within(images, cut, len(toks)))
    d = kl(whole, split)
    ka, kb = (next(x for x in c.cache.layers if isinstance(x, AttnState)).kv[: len(toks)].astype(mx.float32) for c in (s, s2))
    kd = (mx.abs(ka - kb).mean() / mx.abs(ka).mean()).item()
    check("split inside the image", d < 0.1 and kd < 1e-3 and mx.argmax(whole).item() == mx.argmax(split).item() and s2.cache.images == s.cache.images,
          f"KL {d:.2e}, first attention layer's keys and values differ by {kd:.1e} of their size")

    # the last text tokens by decode steps instead of the prompt pass
    for k in (1, 5, 12):
        s3 = Session(st)
        s3.prefill(toks[:-k], images=images)
        stepped = s3.step(toks[-k:])[-1]
        d = kl(whole, stepped)
        check(f"last {k} tokens by steps", d < 0.05 and mx.argmax(whole).item() == mx.argmax(stepped).item(), f"KL {d:.2e}")
    s4 = Session(st)
    try:
        s4.prefill(toks[: at + nx * ny + 1], images=images)
        s4.step([toks[at + nx * ny + 1]])
        check("a step right after an image is refused", False)
    except ValueError as e:
        check("a step right after an image is refused", True, str(e)[:60])

    # saved and loaded
    path = Path(tempfile.mkdtemp(prefix="qwen4-image-")) / "s.qwen4"
    store.save(s, path, logits=whole)
    got = store.load(st, path)
    feed = tok.encode("The disc")
    la, lb = s.fork().step(feed), got.session.step(feed)
    check("saved and loaded", got.session.cache.images == s.cache.images and got.tokens == s.cache.tokens and mx.array_equal(la, lb).item())

    # a second image in the next turn, on the kept first turn
    msgs += [{"role": "assistant", "content": text},
             {"role": "user", "content": [{"type": "text", "text": "And in this one? Same three things, one short sentence."}, {"type": "image_url", "pixels": b}]}]
    toks2, images2 = encode(msgs)
    turn = enc.encode(msgs[:2], reasoning_effort="off", add_generation_prompt=False, image=image)
    check("the turn is a prefix of the next prompt", toks2[: len(turn)] == turn and turn[: len(toks)] == toks)
    s5 = Session(st)
    lg = s5.prefill(toks, images=images)
    lg = s5.prefill(toks2[len(toks) :], images=within(images2, len(toks), len(toks2)))
    s6 = Session(st)
    lg6 = s6.prefill(toks2, images=images2)
    d = kl(lg6, lg)
    check("two images: continued against read at once", d < 0.1 and len(s5.cache.images) == 2 and s5.cache.images == s6.cache.images, f"KL {d:.2e}")
    text2, dec = answer(s5, lg)
    low = text2.lower()
    check("second answer", "9053" in text2 and "blue" in low and "red" in low and low.find("blue") < low.find("red"), repr(text2))
    check("drafts kept after images", dec.accepted >= dec.drafted // 2, f"{dec.accepted}/{dec.drafted}")

    # against llama.cpp on the same pictures (tests/qwen4_image_fixture.py records it): its greedy answer fed token by
    # token, our top token and the log-probs of its top ten compared at every step
    if REF.exists():
        from qwen4.vision import decode

        for name, r in json.loads(REF.read_text()).items():
            rgb = decode(base64.b64decode(r["png"]))
            toks, images = encode([{"role": "user", "content": [{"type": "image_url", "pixels": rgb}, {"type": "text", "text": r["ask"]}]}])
            sr = Session(st)
            lg = sr.prefill(toks, images=images)
            same, diffs = 0, []
            for stp in r["steps"]:
                lp = logp(lg.astype(mx.float32))
                same += int(mx.argmax(lg).item() == stp["id"])
                diffs += [abs(lp[t].item() - v) for t, v in stp["top"] if v > -8]
                lg = sr.step([stp["id"]])[-1]
            n = len(r["steps"])
            check(f"llama.cpp, {name}", len(toks) == r["prompt_tokens"] and same >= n - max(2, n // 8) and float(np.mean(diffs)) < 1.5,
                  f"prompt {len(toks)} tokens (llama.cpp {r['prompt_tokens']}); top token the same at {same} of {n} steps; "
                  f"log-probs of its top ten differ by {np.mean(diffs):.3f} on average (max {max(diffs):.2f}); it wrote {r['response'][:70]!r}")
    else:
        print(f"  (no {REF.name}: llama.cpp not compared)")
    print("FAILED" if failures else "all ok")


if __name__ == "__main__":
    main()
