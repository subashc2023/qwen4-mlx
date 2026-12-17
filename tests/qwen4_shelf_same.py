"""The shelf on a plain dict, comparing tokens as numpy arrays (2026-12-17), makes every choice the OrderedDict
shelf made on token lists. No model needed.

The reference below is `Shelf` and the selection in `Engine.spill` as they were (c9efdad). Both are driven with the
same random puts, lookups, uses and evictions over a tiny vocabulary (so prompts share prefixes, and differ in their
last token or only before it), with marks and shared attention buffers; after every step the found session, the
lengths, the bytes, the order kept (least recently used first) and each session's bases must agree.

    python tests/qwen4_shelf_same.py [steps]
"""
import random
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen4.server import Engine, Kept, Shelf, common  # noqa: E402


class RefShelf:
    """`Shelf` at c9efdad."""

    CHEAP = Shelf.CHEAP

    def __init__(self, max_entries: int, max_bytes: int):
        self.items: OrderedDict[tuple, Kept] = OrderedDict()
        self.max_entries, self.max_bytes = max_entries, max_bytes

    def nbytes(self) -> int:
        shared: dict[int, int] = {}
        for e in list(self.items.values()):
            k = id(e.session.cache.shared)
            shared[k] = max(shared.get(k, 0), e.nbytes - e.own, e.session.attn_nbytes())
        return sum(e.own for e in list(self.items.values())) + sum(shared.values())

    def rebuild(self, e: Kept) -> int:
        return len(e.np) - max((len(u.np) for u in e.under), default=0)

    def best(self, tokens, mark=None) -> Kept | None:
        best = None
        for e in self.items.values():
            n = len(e.tokens)
            if e.mark in (None, mark) and n <= len(tokens) and (best is None or n > len(best.tokens)) and tokens[:n] == e.tokens:
                best = e
        if best is not None:
            self.items.move_to_end((best.mark, tuple(best.tokens)))
        return best

    def longest(self, tokens: np.ndarray, mark=None) -> int:
        return max((len(e.np) for e in self.items.values()
                    if e.mark in (None, mark) and len(e.np) <= len(tokens) and np.array_equal(e.np, tokens[: len(e.np)])), default=0)

    def shared(self, tokens: np.ndarray) -> int:
        return max((common(e.np, tokens) for e in self.items.values()), default=0)

    def put(self, kind, tokens, session, logits, mark=None) -> None:
        key = (mark, tuple(tokens))
        if key in self.items:
            self._remove(key)
        new = Kept(kind, list(tokens), session, logits, session.nbytes(), mark)
        for o in self.items.values():
            if new.extends(o):
                new.under.append(o)
            elif o.extends(new):
                o.under.append(new)
        self.items[key] = new
        while len(self.items) > 1 and (len(self.items) > self.max_entries or self.nbytes() > self.max_bytes):
            self.evict_one(keep=new)

    def _remove(self, key) -> Kept:
        e = self.items.pop(key)
        for o in self.items.values():
            if e in o.under:
                o.under = [u for u in o.under if u is not e]
        return e

    def evict_one(self, keep: Kept | None = None) -> bool:
        cand = [(k, e) for k, e in self.items.items() if e is not keep]
        if not cand:
            return False
        k = next((k for k, e in cand if self.rebuild(e) <= self.CHEAP), cand[0][0])
        self._remove(k)
        return True


def ref_spill_ends(shelf) -> list:
    """The sessions `Engine.spill` wrote at c9efdad, in order."""
    items = list(shelf.items.values())
    prompts = [o for o in items if o.kind == "prompt"]
    return [e for e in items if e.mark is None and e.session.n_tokens == len(e.tokens)
            and not any(len(o.tokens) > len(e.tokens) and o.tokens[: len(e.tokens)] == e.tokens for o in prompts)]


class Buffers:
    def __init__(self, nbytes):
        self.nbytes = nbytes


class Sess:
    def __init__(self, n, buf, own, n_tokens=None):
        self.n_tokens, self.buf, self._own = n if n_tokens is None else n_tokens, buf, own
        self.cache = type("C", (), {})()
        self.cache.shared = buf

    def attn_nbytes(self):
        return self.buf.nbytes

    def nbytes(self):
        return self.buf.nbytes + self._own


class Disk:
    """Records what `Engine.spill` offers it."""

    def __init__(self):
        self.got = []

    def wants(self, tokens, nbytes):
        return True

    def put(self, session, logits):
        self.got.append(session)
        return True


def state(shelf) -> list:
    return [(k, e.kind, tuple(e.tokens), e.mark, [u.key for u in e.under]) for k, e in shelf.items.items()]


def run(seed: int, steps: int) -> None:
    rng = random.Random(seed)
    vocab = rng.choice([2, 3, 5, 50])
    big = rng.random() < 0.3  # some runs with long prompts, so the cheap/expensive split matters
    new, ref = Shelf(rng.randint(1, 12), rng.randint(4, 40) << 20), RefShelf(0, 0)
    ref.max_entries, ref.max_bytes = new.max_entries, new.max_bytes
    bufs = [Buffers(rng.randint(0, 3) << 20) for _ in range(4)]
    seen: list[list[int]] = [[]]

    def tokens() -> list[int]:
        base = rng.choice(seen)
        r = rng.random()
        if r < 0.15 and base:
            t = base[: rng.randint(0, len(base))]  # a prefix of one seen
        elif r < 0.25 and base:
            t = list(base)
            t[rng.randrange(len(t))] = rng.randrange(vocab)  # one token changed (the last, the first, any)
        else:
            t = base + [rng.randrange(vocab) for _ in range(rng.choice([1, 2, 5, 40, 3000 if big else 9, 6000 if big else 12]))]
        seen.append(t)
        return t

    for step in range(steps):
        op = rng.random()
        mark = rng.choice([None, None, None, "v", "w"])
        if op < 0.4:
            t = tokens()
            if rng.random() < 0.08 and seen:  # the same tokens again: put replaces
                t = rng.choice(seen)
            buf = rng.choice(bufs) if rng.random() < 0.7 else Buffers(rng.randint(0, 2) << 20)
            if rng.random() < 0.2:
                buf.nbytes = rng.randint(0, 3) << 20  # a conversation's buffers grow
            s = Sess(len(t), buf, rng.randint(0, 2 << 20), n_tokens=len(t) - (rng.random() < 0.05))
            kind = rng.choice(["prompt", "turn", "head", "partial"])
            new.put(kind, t, s, None, mark)
            ref.put(kind, t, s, None, mark)
        elif op < 0.65:
            t = tokens()
            arg = np.asarray(t, dtype=np.int32) if rng.random() < 0.7 else t  # the engine passes job.np; tests pass lists
            a, b = new.best(arg, mark), ref.best(t, mark)
            assert (a is None and b is None) or (a is not None and b is not None and a.key == b.key), (seed, step, "best")
        elif op < 0.75:
            t = np.asarray(tokens(), dtype=np.int32)
            assert new.longest(t, mark) == ref.longest(t, mark), (seed, step, "longest")
            assert new.shared(t) == ref.shared(t), (seed, step, "shared")
        elif op < 0.85:
            keep_new = keep_ref = None
            if new.items and rng.random() < 0.5:
                k = rng.choice(list(new.items))
                keep_new, keep_ref = new.items[k], ref.items[k]
            assert new.evict_one(keep_new) == ref.evict_one(keep_ref), (seed, step, "evict")
        elif op < 0.9 and new.items:
            k = rng.choice(list(new.items))
            assert new._remove(k).key == ref._remove(k).key
        else:
            fake = type("E", (), {})()
            fake.shelf, fake.disk = new, Disk()
            Engine.spill(fake)
            want = [e.session for e in ref_spill_ends(ref)]
            assert fake.disk.got == want, (seed, step, "spill")
        assert state(new) == state(ref), (seed, step, "order or bases")
        assert new.nbytes() == ref.nbytes(), (seed, step, "nbytes")
        assert all(new.rebuild(e) == ref.rebuild(ref.items[k]) for k, e in new.items.items()), (seed, step, "rebuild")


steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for seed in range(200):
    run(seed, steps)
print(f"all ok: 200 runs of {steps} steps, the same choices as the OrderedDict shelf")
