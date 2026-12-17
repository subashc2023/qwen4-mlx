"""Choosing tokens with every row at once and the top k taken chunk by chunk (2026-12-17) picks what c9efdad's
`sample`, one row at a time with one sort of the whole vocabulary, picked. No model needed (small arrays on the GPU).

The reference below is that `sample` and that `Chooser.__call__`. Over the real vocabulary (248,320) and a small one,
logits in float32 and bfloat16, with ties (rounded logits: many tokens alike), masses of -inf, a few +inf and NaN,
temperature 0, top_k off, 1, 20, 64, past 64 and the whole vocabulary, top_p and min_p on and off, 1 to 4 rows:
`top_k` must be `argpartition`'s ids in its order, and `sample`, `sample_rows` and `Chooser` (with log-probabilities,
and with penalties) the same picks and statistics for the same keys.

    python tests/qwen4_sample_same.py
"""
import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen4.server import Chooser, Sampling, sample, sample_rows, top_k  # noqa: E402

V = 248_320


def ref_sample(logits: mx.array, s: Sampling, key: mx.array) -> mx.array:
    """`sample` at c9efdad."""
    if s.temperature <= 0:
        return mx.argmax(logits)
    lg = logits.astype(mx.float32) / s.temperature
    idx = None
    if 0 < s.top_k < lg.size:
        idx = mx.argpartition(-lg, s.top_k - 1)[: s.top_k]
        lg = lg[idx]
    if s.top_p < 1.0 or s.min_p > 0.0:
        order = mx.argsort(-lg)
        sv = lg[order]
        p = mx.softmax(sv)
        keep = (mx.cumsum(p) - p) < s.top_p
        if s.min_p > 0.0:
            keep = keep & (p >= s.min_p * p[0])
        pick = order[mx.random.categorical(mx.where(keep, sv, -mx.inf), key=key)]
    else:
        pick = mx.random.categorical(lg, key=key)
    return idx[pick] if idx is not None else pick


def ref_choose(ch: Chooser, lg: mx.array):
    """`Chooser.__call__` at c9efdad (on a Chooser's state): the picks and the log-probability statistics."""
    picks, ch._keys = [], [ch.key]
    if ch.penalized:
        ch._fold()
        s = ch.sampling
        n = mx.zeros((lg.shape[-1],), dtype=mx.float32)
        if ch.counts:
            n[mx.array(list(ch.counts), dtype=mx.int32)] = mx.array(list(ch.counts.values()), dtype=mx.float32)
    for row in range(lg.shape[0]):
        ch.key, sub = mx.random.split(ch.key)
        ch._keys.append(ch.key)
        x = lg[row]
        if ch.penalized:
            x = x.astype(mx.float32) - (s.presence * (n > 0) + s.frequency * n)
        picks.append(ref_sample(x, ch.sampling, sub))
        if ch.penalized and row + 1 < lg.shape[0]:
            n = n + (mx.arange(lg.shape[-1]) == picks[-1])
    picks = mx.stack(picks)
    if ch.penalized:
        ch._last = (picks, lg.shape[0])
    if ch.top is not None:
        lp = lg.astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        ids = mx.argpartition(-lp, ch.top - 1, axis=-1)[:, : ch.top] if ch.top else None
        ch.stats = (mx.take_along_axis(lp, picks[:, None].astype(mx.int32), axis=-1)[:, 0], -(mx.exp(lp) * lp).sum(axis=-1), ids,
                    mx.take_along_axis(lp, ids, axis=-1) if ch.top else None)
    return picks


def same(a: mx.array, b: mx.array) -> bool:
    a, b = np.array(a), np.array(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def logits(rng: np.random.Generator, rows: int, v: int) -> mx.array:
    x = rng.standard_normal((rows, v)).astype(np.float32) * rng.choice([0.5, 3.0, 12.0])
    form = rng.integers(0, 6)
    if form == 1:
        x = np.round(x * 2) / 2  # many tokens alike
    elif form == 2:
        x = np.round(x / 4)  # nearly all alike
    elif form == 3:
        x[:, rng.integers(0, v, v // 2)] = -np.inf  # half the vocabulary masked
    elif form == 4:
        x[:, rng.integers(0, v, 3)] = np.inf
    elif form == 5:
        x[:, rng.integers(0, v, 3)] = np.nan
    if rng.random() < 0.3:  # the top of the vocabulary tied with the rest
        x[:, rng.integers(0, v, 40)] = x.max()
    a = mx.array(x)
    return a.astype(mx.bfloat16) if rng.random() < 0.5 else a


def main() -> None:
    rng = np.random.default_rng(0)
    pr = random.Random(0)
    n_top = n_pick = 0
    for case in range(400):
        v = V if case % 4 else pr.choice([4096, 1940 * 16, 50_000])
        rows = pr.randint(1, 4)
        lg = logits(rng, rows, v)
        for k in (1, 2, 5, 8, 20, 64, 65, 200):
            x = lg.astype(mx.float32)
            assert same(top_k(x, k), mx.argpartition(-x, k - 1, axis=-1)[:, :k]), (case, k)
            n_top += 1
        s = Sampling(pr.choice([0.0, 0.0, 0.6, 1.0, 1.7]), pr.choice([1.0, 1.0, 0.95, 0.8, 0.3]), pr.choice([0, 1, 5, 20, 20, 64, 100, v - 1, v]),
                     pr.choice([0.0, 0.0, 0.05, 0.3]))
        keys = [mx.random.key(pr.randrange(1 << 30)) for _ in range(rows)]
        want = mx.stack([ref_sample(lg[r], s, keys[r]) for r in range(rows)])
        assert same(sample_rows(lg, s, keys), want), (case, s)
        assert all(same(sample(lg[r], s, keys[r]), want[r]) for r in range(rows)), (case, s)
        n_pick += rows
        # a Chooser over several passes, some rows turned down; with log-probabilities, sometimes with penalties
        if case % 2:
            pen = pr.random() < 0.3
            s2 = Sampling(s.temperature, s.top_p, s.top_k, s.min_p, 0.7 if pen else 0.0, 0.3 if pen else 0.0)
            seed, top = pr.randrange(1 << 30), pr.choice([None, 0, 1, 5, 8])
            a, b = Chooser(s2, seed, top), Chooser(s2, seed, top)
            for _ in range(3):
                got, exp = a(lg), ref_choose(b, lg)
                assert same(got, exp), (case, s2)
                if top is not None:
                    assert all(same(p, q) if p is not None else q is None for p, q in zip(a.stats, b.stats)), (case, s2, top)
                    assert repr(a.rows(rows)) == repr(b.rows(rows))  # NaN is not equal to itself
                keep = pr.randint(1, rows)
                a.used(keep)
                b.used(keep)
                assert same(a.key, b.key)
    print(f"all ok: {n_top} top-k lists in argpartition's order, {n_pick} picks the same as one row at a time, Choosers alike")


main()
