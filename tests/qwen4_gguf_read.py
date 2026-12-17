"""`GGUF.read` (file reads, what the loader uses) gives the bytes `GGUF.raw` (the mapped view) shows, in its shape and
dtype, as a copy of its own: for a small, a middling and the largest tensors of each type in the model's GGUF and the
drafter's, with a read size that does not divide them (so tensors split into several reads done at once, with a short
last one) and with the default. The loader's reads straight into MLX's memory (`model.read_mx`, `model._ReadAhead`)
give the same bytes in the same shape.

    python tests/qwen4_gguf_read.py
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4.cli import find_gguf, find_mtp  # noqa: E402
from qwen4.gguf import GGUF  # noqa: E402
from qwen4.model import _ReadAhead, read_mx  # noqa: E402

gguf = sys.modules[GGUF.__module__]  # mlx_core.gguf in the monorepo, qwen4.gguf where it is inlined: READ_CHUNK is read there

SKIP = "per_layer_token_embd.weight"  # the n-gram table: read in place, row by row, never whole


def picks(g):
    by_type = {}
    for name, t in g.tensors.items():
        if name != SKIP:
            by_type.setdefault(t.ggml_type, []).append(t)
    for ts in by_type.values():
        ts.sort(key=lambda t: t.nbytes)
        yield from {ts[0].name, ts[len(ts) // 2].name, ts[-1].name}


def main():
    n = 0
    for chunk in ((1 << 20) + 4097, gguf.READ_CHUNK):
        gguf.READ_CHUNK = chunk
        for path in filter(None, (find_gguf(), find_mtp())):
            g = GGUF(path)
            for name in picks(g):
                a, b = g.read(name), g.raw(name)
                assert a.shape == b.shape and a.dtype == b.dtype, f"{name}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}"
                assert a.flags.writeable and not np.shares_memory(a, b), f"{name}: not a copy of its own"
                assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), f"{name}: bytes differ (read size {chunk})"
                ra = _ReadAhead(g)
                ra.ahead(name)
                for how, m in (("read_mx", read_mx(g, [name])[name]), ("_ReadAhead", ra.read(name))):
                    assert tuple(m.shape) == b.shape, f"{name}: {how} gives {m.shape}, not {b.shape}"
                    assert np.array_equal(np.array(m.reshape(-1).view(mx.uint8)), b.reshape(-1).view(np.uint8)), f"{name}: {how}'s bytes differ"
                ra.close()
                n += 1
                del a, b  # the mapped view must go before the file closes
            g.close()
    print(f"gguf read: ok ({n} tensors, two read sizes, numpy and MLX)")


if __name__ == "__main__":
    main()
