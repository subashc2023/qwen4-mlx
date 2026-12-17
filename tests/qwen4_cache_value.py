"""The n-gram rows hashed with numpy, and the shelf's eviction by what a kept session saves. No model needed.

  * `Qwen4.ple_rows_of` gives the rows the per-token loop gave (copied here as the reference) for random token
    lists with end-of-text tokens and image ids, and reads only the tail of a long conversation
  * the shelf keeps a long head many requests start from while prompts read on top of it, each holding its own
    4 GB copy of the head's rows, come and go (evicting by age dropped the head under four of them)
  * a conversation's latest sessions stay findable; a session nobody starts from again is evicted in time; a
    surgery's session is not a base for the model's own; evicting forgets the session everywhere

    python tests/qwen4_cache_value.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen4.model import IMAGE_BASE, Qwen4  # noqa: E402
from qwen4.server import Shelf  # noqa: E402

FAILED = []
GB = 2**30


def check(ok, name, detail=""):
    if not ok:
        FAILED.append(name)
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)


# --------------------------------------------------------------------------- the row hash

CFG = SimpleNamespace(ple_ngram=3, ple_heads_per_ngram=8, ple_eos=151643, ple_image=151655,
                      ple_mult=[0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9],
                      ple_vocab=[1_000_003 + 2 * i for i in range(16)])
CFG.ple_offsets = list(np.cumsum([0] + CFG.ple_vocab[:-1]))


def rows_reference(cfg, toks, start, n_new):
    """The per-token loop `ple_rows_of` was before (2026-12-16)."""
    c = cfg
    eos = c.ple_eos
    n_heads = (c.ple_ngram - 1) * c.ple_heads_per_ngram
    mult = np.array(c.ple_mult, dtype=np.uint64)
    vocab = np.array(c.ple_vocab, dtype=np.uint64)
    offs = np.array(c.ple_offsets, dtype=np.uint64)
    rows = np.zeros((n_new, n_heads), dtype=np.int64)
    toks = [t if t < IMAGE_BASE else c.ple_image for t in toks]
    for i in range(n_new):
        p = start + i
        ctx = [toks[p]]
        cut = False
        for s in range(1, c.ple_ngram):
            t = toks[p - s] if p - s >= 0 and not cut else -1
            cut = cut or t < 0 or t == eos
            ctx.append(eos if cut else t)
        ctx = np.array(ctx, dtype=np.uint64)
        with np.errstate(over="ignore"):
            prods = ctx * mult[: len(ctx)]
        for n in range(2, c.ple_ngram + 1):
            mixed = np.bitwise_xor.reduce(prods[:n])
            base = (n - 2) * c.ple_heads_per_ngram
            hs = slice(base, base + c.ple_heads_per_ngram)
            rows[i, hs] = (mixed % vocab[hs] + offs[hs]).astype(np.int64)
    return rows


class TailOnly(list):
    """A conversation that fails if anything but its last few tokens is read."""

    def __init__(self, items, tail):
        super().__init__(items)
        self.tail = tail

    def __getitem__(self, i):
        lo = i.start if isinstance(i, slice) else i
        if lo is None or (lo if lo >= 0 else len(self) + lo) < len(self) - self.tail:
            raise AssertionError(f"read {i} of {len(self)} tokens")
        return list.__getitem__(self, i)

    def __iter__(self):
        raise AssertionError("iterated over the whole conversation")


def test_rows():
    m = Qwen4.__new__(Qwen4)
    m.cfg = CFG
    rng = np.random.default_rng(0)
    bad = 0
    for trial in range(500):
        L = int(rng.integers(1, 200))
        toks = [int(x) for x in rng.integers(0, 152_000, L)]
        for i in rng.integers(0, L, int(rng.integers(0, 6))):
            toks[i] = CFG.ple_eos
        if trial % 3 == 0:
            for i in rng.integers(0, L, 4):
                toks[i] = IMAGE_BASE + int(rng.integers(0, 10**6))
        s = int(rng.integers(0, L))
        n = int(rng.integers(0, L - s + 1))
        a, b = rows_reference(CFG, toks, s, n), m.ple_rows_of(toks, s, n)
        bad += not (a.shape == b.shape and np.array_equal(a, b))
    check(bad == 0, "rows equal the per-token loop's", f"{500 - bad} of 500 random cases (end-of-text tokens, images, the start)")
    long = TailOnly([int(x) for x in rng.integers(0, 152_000, 400_000)], tail=16)
    try:
        got = m.ple_rows(SimpleNamespace(tokens=long), 3)
        ok = np.array_equal(got, rows_reference(CFG, list.__getitem__(long, slice(-8, None)), 5, 3))
        check(ok, "a decode step reads only the conversation's tail", "3 new tokens at 400k")
    except AssertionError as e:
        check(False, "a decode step reads only the conversation's tail", str(e))


# --------------------------------------------------------------------------- the shelf


class Buffers:  # model.Shared: the attention buffers kept sessions may share
    def __init__(self, nbytes):
        self.nbytes = nbytes


class Sess:
    """What the shelf asks of a session: its size, its attention buffers' size and identity, and its length."""

    def __init__(self, n_tokens, buffers, own=64 << 20):
        self.n_tokens, self._own = n_tokens, own
        self.cache = SimpleNamespace(shared=buffers)

    def attn_nbytes(self):
        return self.cache.shared.nbytes

    def nbytes(self):
        return self._own + self.attn_nbytes()


def toks(prefix, n, seed):
    return prefix + [int(x) for x in np.random.default_rng(seed).integers(0, 150_000, n)]


def questions(shelf, head, row):
    """Six bursts of five questions about one document, as the pool sends them: the five start from the head
    together (`Engine._begin`), then each prompt is kept as its read ends. Returns how many found no head."""
    lost, seed = 0, 100
    for burst in range(6):
        qs = []
        for _ in range(5):
            seed += 1
            qs.append(toks(head, 300 + seed % 400, seed))
            got = shelf.best(qs[-1])
            lost += got is None or len(got.tokens) < len(head)
        for q in qs:
            shelf.put("prompt", q, Sess(len(q), Buffers(len(q) * row)), None)
    return lost


def test_document_questions():
    """Pool workers ask about one 139k-token document, five at a time: each starts from the head, holds a copy of its
    rows (4 GB at 29 KB a token; only one may write the head's), and its prompt is kept with that copy."""
    row = 29 * 1024
    head = toks([], 138_841, 1)
    shelf = Shelf(32, 16 * GB)
    shelf.put("head", head, Sess(len(head), Buffers(len(head) * row)), None)
    lost = questions(shelf, head, row)
    check(lost == 0 and shelf.longest(np.asarray(head + [1])) == len(head), "a 139k head outlasts the questions read on top of it",
          f"30 questions, {lost} found no head; {len(shelf.items)} kept, {shelf.nbytes() / GB:.1f} of 16 GB")

    lru = Shelf(32, 16 * GB)  # what evicting by age did with the same requests
    lru.evict_one = lambda keep=None: bool(lru.items) and (lru._remove(next(k for k, e in lru.items.items() if e is not keep)) is not None)
    lru.put("head", head, Sess(len(head), Buffers(len(head) * row)), None)
    lost_lru = questions(lru, head, row)
    check(lost_lru > 0, "evicting by age loses that head (the bug this replaces)", f"{lost_lru} of 30 questions found no head")


def test_conversation():
    """A Pi conversation of 12 turns (prompt and turn sessions sharing one set of buffers) while subagents start new
    conversations from the shared 8k head (kept apart) now and then."""
    shelf = Shelf(8, 16 * GB)
    row = 29 * 1024
    head = toks([], 8_000, 2)
    shelf.put("head", head, Sess(len(head), Buffers(len(head) * row)), None)
    buf = Buffers(0)
    t, missed = head, 0
    for turn in range(12):
        p = toks(t, 1_500, 200 + turn)  # the new message
        buf.nbytes = len(p) * row
        missed += shelf.best(p) is None
        shelf.put("prompt", p, Sess(len(p), buf), None)
        t = toks(p, 700, 300 + turn)  # the answer
        buf.nbytes = len(t) * row
        shelf.put("turn", t, Sess(len(t), buf), None)
        if turn % 3 == 2:  # a subagent: its own conversation from the head
            sub = toks(head, 3_000, 400 + turn)
            missed += shelf.best(sub) is None
            shelf.put("prompt", sub, Sess(len(sub), Buffers(len(sub) * row)), None)
    nxt = toks(t, 1_000, 999)
    got = shelf.best(nxt)
    check(got is not None and len(got.tokens) == len(t) and not missed, "a conversation's next turn finds its last turn",
          f"{len(shelf.items)} kept (at most 8), {missed} requests found nothing")
    check(shelf.longest(np.asarray(toks(head, 50, 7))) == len(head), "the shared head stays while subagents use it")


def test_ageing():
    """A head nobody starts from again goes once other work has evicted enough."""
    shelf = Shelf(8, 8 * GB)
    row = 29 * 1024
    old = toks([], 60_000, 3)
    shelf.put("head", old, Sess(len(old), Buffers(len(old) * row)), None)
    for i in range(400):
        other = toks([], 20_000 + i, 1000 + i)
        shelf.put("prompt", other, Sess(len(other), Buffers(len(other) * row)), None)
        if shelf.longest(np.asarray(old + [1])) == 0:
            break
    check(shelf.longest(np.asarray(old + [1])) == 0, "an unused head is evicted in time", f"after {i + 1} other prompts")


def test_marks_and_forgetting():
    shelf = Shelf(32, 64 * GB)
    base = toks([], 5_000, 4)
    shelf.put("turn", base, Sess(len(base), Buffers(GB)), None, mark="voice")
    longer = toks(base, 100, 5)
    shelf.put("prompt", longer, Sess(len(longer), Buffers(GB)), None)
    e = shelf.items[(None, tuple(longer))]
    check(e.under == [] and shelf.rebuild(e) == len(longer), "a surgery's session is no base for the model's own")
    shelf.put("head", base, Sess(len(base), Buffers(GB)), None)
    check([len(u.tokens) for u in e.under] == [len(base)], "a prefix put later counts as a base", f"rebuild {shelf.rebuild(e)} tokens")
    while shelf.evict_one():
        pass
    check(not shelf.items and not shelf.evict_one(), "evicting empties the shelf, then says there is nothing left")
    shelf.put("head", base, Sess(len(base), Buffers(GB)), None)
    shelf.put("prompt", longer, Sess(len(longer), Buffers(GB)), None)
    shelf._remove((None, tuple(base)))
    e = shelf.items[(None, tuple(longer))]
    check(e.under == [], "an evicted session is forgotten by the ones it was a base for")


test_rows()
test_document_questions()
test_conversation()
test_ageing()
test_marks_and_forgetting()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
sys.exit(1 if FAILED else 0)
