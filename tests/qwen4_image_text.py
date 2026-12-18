"""How well text in pictures is read, by the fewest rows a picture is given (`--image-min-rows`).

    python tests/qwen4_image_text.py [pictures per kind, default 6]

Pictures of random letters and digits (signs with large letters, terminal-like screens of small ones) are read at
their own size and scaled up to at least 256 .. 4,096 rows. The true text is fed token by token after the question
and the tokens the model would not have picked are counted. Measured 2026-12-05, 10 pictures a kind, wrong tokens:

    kind                                  own size      256     512    1024    2048    4096   of
    sign 640x416, 64 px letters           0 (260 rows)    .       1       1       1       0    75
    sign 320x208, 32 px                   0 (60)          0       0       0       0       0    74
    sign 200x128, 20 px                   0 (24)          0       0       0       0       0    74
    terminal 480x160, 14 px, 5 lines     12 (75)          2       4       4       4       3   629
    terminal 640x320, 11 px, 12 lines    21 (200)        14      12       9       6       9  1532
    terminal 1000x500, 11 px, 20 lines   34 (496)         .      38      22      23      17  2593
    screen 1440x900, 13 px, 40 lines     59 (1260)        .       .       .      44      34  5156
    screen 1440x900, 10 px, 50 lines    218 (1260)        .       .       .      80      69  6466
    all                                 344                             313     158     132

Large letters are read at any size. Small dense text gets about half the errors at 2,048 rows (2.2 s to encode and
1.1 s to read, against 6.3 s and 2.1 s at 4,096 for a little more), and never none: random strings are the hardest
text there is. The launchd agent and scripts/qwen4pi run with --image-min-rows 2048.
"""
import hashlib
import random
import sys
import time
import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from qwen4.cli import find_gguf, find_mmproj
from qwen4.model import Qwen4, image_ids
from qwen4.step import Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer
from qwen4.vision import Vision, sized

def font(px, mono=False):
    return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc" if mono else "/System/Library/Fonts/Helvetica.ttc", px)

rng = random.Random(7)
def word(): return "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(rng.randint(3, 5)))
def num(n=4): return "".join(rng.choice("0123456789") for _ in range(n))

def sign(w, h, px):
    text = f"{word()} {num()}"
    im = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(im)
    d.ellipse((w*0.1, h*0.4, w*0.4, h*0.85), fill=(220, 30, 30)); d.rectangle((w*0.6, h*0.45, w*0.9, h*0.85), fill=(30, 60, 220))
    d.text((w*0.18, h*0.07), text, fill="black", font=font(px))
    return np.asarray(im), text

def term(w, h, px, lines):
    rows = [f"{word().lower()}_{word().lower()} = {num(5)}" for _ in range(lines)]
    im = Image.new("RGB", (w, h), (24, 24, 28)); d = ImageDraw.Draw(im)
    for i, r in enumerate(rows): d.text((12, 10 + i * int(px * 1.5)), r, fill=(220, 220, 220), font=font(px, True))
    return np.asarray(im), "\n".join(rows)

CASES = {
    "sign 640x416, 64 px letters": lambda: sign(640, 416, 64),
    "sign 320x208, 32 px letters": lambda: sign(320, 208, 32),
    "sign 200x128, 20 px letters": lambda: sign(200, 128, 20),
    "terminal 480x160, 14 px, 5 lines": lambda: term(480, 160, 14, 5),
    "terminal 640x320, 11 px, 12 lines": lambda: term(640, 320, 11, 12),
    "terminal 1000x500, 11 px, 20 lines": lambda: term(1000, 500, 11, 20),
    "screen 1440x900, 13 px, 40 lines": lambda: term(1440, 900, 13, 40),
    "screen 1440x900, 10 px, 50 lines": lambda: term(1440, 900, 10, 50),
}
MINS = [8, 256, 512, 1024, 2048, 4096]


def main() -> None:
    n_pics = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    mmproj = find_mmproj()
    if mmproj is None:
        raise SystemExit("qwen4_image_text: no mmproj GGUF found")
    model = Qwen4.from_gguf(str(find_gguf()), dense_q8=True)
    st = Stepper(model, fast_read=True)
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    vis = Vision.from_gguf(mmproj)

    def ask(px, min_rows, text):
        pics = {}

        def image(part, at):
            p = sized(part["pixels"], min_rows=min_rows)
            t0 = time.perf_counter()
            rows, nx, ny = vis.encode(vis.normalize(p))
            mx.eval(rows)
            pics[at] = (nx, ny, rows, time.perf_counter() - t0)
            return image_ids(hashlib.sha256(p.tobytes()).digest(), nx * ny)

        msgs = [{"role": "user", "content": [{"type": "image", "pixels": px}, {"type": "text", "text": "Transcribe all the text in this picture exactly, line by line. Reply with the text only."}]}]
        toks = enc.encode(msgs, reasoning_effort="off", image=image)
        s = Session(st)
        t0 = time.perf_counter()
        lg = s.prefill(toks, images=[(at, nx, ny, rows) for at, (nx, ny, rows, _) in pics.items()])
        mx.eval(lg)
        read = time.perf_counter() - t0
        want = tok.encode(text) + [tok.stop_ids[0] if isinstance(tok.stop_ids, (list, tuple)) else next(iter(tok.stop_ids))]
        nll, wrong = 0.0, 0
        for t in want[:-1]:
            lp = lg.astype(mx.float32).reshape(-1)
            lp = lp - mx.logsumexp(lp)
            nll -= float(lp[t])
            wrong += int(mx.argmax(lp)) != t
            lg = s.step([t])
        (nx, ny, _, te), = pics.values()
        return nll, wrong, len(want) - 1, nx * ny, te, read

    for name, make in CASES.items():
        pics = [make() for _ in range(n_pics)]
        print(name, flush=True)
        native = None
        for m in MINS:
            if native and m <= native:
                continue
            nll = wrong = n = 0
            te = tr = 0.0
            pw = 0
            for px, text in pics:
                l, w, k, rows, e, r = ask(px, m, text)
                nll += l
                wrong += w
                n += k
                te += e
                tr += r
                pw += w > 0
            print(f"  min {m:5d}: {rows:5d} rows, pictures with an error {pw}/{n_pics}, wrong tokens {wrong}/{n}, nll/token {nll / n:.4f}, encode {te / n_pics:.2f}s, read {tr / n_pics:.2f}s", flush=True)
            native = native or rows


if __name__ == "__main__":
    main()
