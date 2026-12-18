"""The vision encoder against llama.cpp's, and the image sizing rule.

    python tests/qwen4_vision.py [--mmproj FILE]

tests/fixtures/qwen4_vision.npz holds a 517 x 389 image (decoded pixels) and the rows llama.cpp's mtmd gives for it
(CPU, the same mmproj-F16.gguf, flash attention on, 2026-12-05). The pixels the encoder reads are the same bytes
(Pillow's bicubic is what llama.cpp's resize reproduces); the rows agree to ~1% (llama.cpp's own results with flash
attention on and off differ by 1.8%: its float16 keys and GELU table).
"""

import argparse
import time
from pathlib import Path

import numpy as np

from qwen4.cli import find_mmproj
from qwen4.vision import Vision, fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", default=None)
    args = ap.parse_args()
    failures = 0

    def check(what: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        print(f"  {'ok' if ok else 'FAILED'}  {what}  {detail}", flush=True)

    # sizes: llama.cpp's calc_size_preserved_ratio (each side to a multiple of 32, halves to even; 8 .. 4,096 rows)
    for (w, h), want in {(640, 488): (640, 480), (517, 389): (512, 384), (528, 48): (512, 64), (3840, 2160): (2720, 1536), (20, 20): (96, 96),
                         (8000, 200): (8000, 192), (16, 16): (96, 96)}.items():
        got = fit(w, h)
        check(f"fit {w}x{h}", got == want and 8 <= got[0] * got[1] // 1024 <= 4096, f"{got}")

    for w, h in ((480, 160), (200, 128), (1440, 900), (3000, 2000)):
        tw, th = fit(w, h, min_rows=2048)
        check(f"fit {w}x{h} with at least 2,048 rows", 2048 <= tw * th // 1024 <= 4096 and tw % 32 == 0 and th % 32 == 0 and abs(tw / th - w / h) < 0.1 * w / h, f"{tw}x{th}")

    fx = np.load(Path(__file__).parent / "fixtures" / "qwen4_vision.npz")
    vis = Vision.from_gguf(args.mmproj or find_mmproj())
    pre = vis.prepare(fx["rgb"])
    check("prepared size", pre.shape == (384, 512, 3) and pre.min() >= -1 and pre.max() <= 1, f"{pre.shape}")
    t0 = time.perf_counter()
    rows, nx, ny = vis.encode(pre)
    dt = time.perf_counter() - t0
    rows, ref = np.array(rows), fx["embd"].astype(np.float32)
    check("grid", (nx, ny) == (int(fx["nx"]), int(fx["ny"])) and rows.shape == ref.shape, f"{nx}x{ny}, {rows.shape}")
    rel = np.linalg.norm(rows - ref) / np.linalg.norm(ref)
    cos = (rows * ref).sum(1) / np.linalg.norm(rows, axis=1) / np.linalg.norm(ref, axis=1)
    check("rows against llama.cpp", rel < 0.03 and cos.min() > 0.99, f"relative difference {rel:.4f}, cosine per row min {cos.min():.4f} mean {cos.mean():.4f}; {dt:.2f}s")
    print("FAILED" if failures else "all ok")


if __name__ == "__main__":
    main()
