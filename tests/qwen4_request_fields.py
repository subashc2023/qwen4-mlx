"""Stop strings, presence/frequency penalties and the LoRA tag, without the model.

    python tests/qwen4_request_fields.py

Stop strings: content split at every place, and fed through the parser, comes out cut before the first stop string,
with nothing held back for good. Penalties: off, a pick is `sample`'s own (the logits untouched); on, picks made
several rows at a time (drafts checked in one pass) are the picks made one row at a time, also when only some rows
are kept. LoRA: two adapters of one shape and different weights get different tags.
"""

import json
import queue
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from qwen4.lora import Lora
from qwen4.server import BadRequest, Chooser, Engine, Sampling, StopText, sample
from qwen4.tokenizer import Qwen4Tokenizer, ResponseParser


def stops() -> None:
    cases = [("Hello world. STOP and more", ["STOP"], "Hello world. ", True),
             ("1, 2, 3, 4, 5, 6", [", 5", ", 4"], "1, 2, 3", True),
             ("no stop in here", ["STOP", "xyz"], "no stop in here", False),
             ("ends with ST", ["STOP"], "ends with ST", False),  # held back, then let go at the end
             ("aaab", ["aab"], "a", True),
             ("abab", ["abc"], "abab", False)]
    for text, ss, want, hit in cases:
        for cut in [[len(text)]] + [[i, len(text)] for i in range(1, len(text))] + [list(range(1, len(text) + 1))]:
            st, out, found, at = StopText(ss), "", False, 0
            for c in cut:
                t, found = st.feed(text[at:c])
                out += t
                at = c
                if found:
                    break
            if not found:
                out += st.flush()
            assert (out, found) == (want, hit), (text, ss, cut, out, found)
    print("stop strings: every split gives the same cut")

    # through the parser and the engine's event filter, token by token
    tok = Qwen4Tokenizer()
    for ss, want, hit in [(["</answer>"], "The answer is <answer>42", True), (["zzz"], "The answer is <answer>42</answer> done.", False)]:
        text = "The answer is <answer>42</answer> done."
        st = SimpleNamespace(stops=StopText(ss), job=SimpleNamespace(out=queue.Queue()))
        parser = ResponseParser(tok, False)
        found = False
        for t in tok.encode(text) + [tok.im_end]:
            if Engine._events(None, st, parser.feed(t)):
                found = True
                break
        if not found:
            Engine._events(None, st, parser.finish())
            held = st.stops.flush()
            if held:
                st.job.out.put(("event", ("content", held)))
        got = ""
        while not st.job.out.empty():
            kind, (k, v) = st.job.out.get()
            got += v if k == "content" else ""
        assert (got.strip(), found) == (want, hit), (got, found)
    print("stop strings: through the parser, cut before the stop string")


def penalties() -> None:
    mx.random.seed(0)
    V = 4096
    for s in [Sampling(1.0, 0.95, 20, 0.0), Sampling(0.0, 1.0, 0, 0.0), Sampling(0.7, 0.8, 20, 0.05)]:
        lg = mx.random.normal((5, V)) * 3
        ch = Chooser(s, seed=5)
        got = ch(lg).tolist()
        key = mx.random.key(5)
        want = []
        for r in range(5):
            key, sub = mx.random.split(key)
            want.append(sample(lg[r], s, sub).item())
        assert got == want, (s, got, want)
    print("penalties off: picks are sample()'s own, logits untouched")

    # one row at a time against several at once (rows kept: all, or only the first few)
    for s in [Sampling(0.0, 1.0, 0, 0.0, 1.5, 0.0), Sampling(0.0, 1.0, 0, 0.0, 0.0, 0.8), Sampling(1.0, 0.95, 20, 0.0, 0.5, 0.5)]:
        # logits that like a few tokens a lot, so penalties change the picks
        base = mx.random.normal((V,))
        base[mx.array([7, 8, 9])] = mx.array([9.0, 8.5, 8.0])
        rows = [base + 0.1 * mx.random.normal((V,)) for _ in range(40)]
        one = Chooser(s, seed=11, seen=[7])
        plain = [one(r[None]).tolist()[0] for r in rows]
        many, out, i = Chooser(s, seed=11, seen=[7]), [], 0
        rng = np.random.default_rng(3)
        while i < len(rows):
            n = min(int(rng.integers(1, 4)), len(rows) - i)
            picks = many(mx.stack(rows[i : i + n])).tolist()
            keep = n if rng.random() < 0.5 else int(rng.integers(1, n + 1))
            if keep < n:
                many.used(keep)
            out += picks[:keep]
            i += keep
        assert out == plain, (s, out, plain)
        if s.temperature == 0:
            assert plain[:3] != [7, 7, 7], plain[:3]
    g = Chooser(Sampling(0.0, 1.0, 0, 0.0, 2.0, 0.0), seed=0)
    base = mx.zeros((V,))
    base[mx.array([3, 4, 5])] = mx.array([3.0, 2.0, 1.5])
    assert [g(base[None]).tolist()[0] for _ in range(4)] == [3, 4, 5, 3], "presence 2 should walk down the liked tokens"
    print("penalties on: several rows at once pick what one at a time picks, also with rows turned down")


def lora_tag() -> None:
    def write(path: Path, seed: int):
        r = np.random.default_rng(seed)
        key = "base_model.model.model.language_model.layers.3.self_attn.q_proj"
        a, b = r.standard_normal((4, 16), dtype=np.float32), r.standard_normal((16, 4), dtype=np.float32)
        head = {f"{key}.lora_A.weight": {"dtype": "F32", "shape": [4, 16], "data_offsets": [0, a.nbytes]},
                f"{key}.lora_B.weight": {"dtype": "F32", "shape": [16, 4], "data_offsets": [a.nbytes, a.nbytes + b.nbytes]}}
        h = json.dumps(head).encode()
        path.write_bytes(struct.pack("<Q", len(h)) + h + a.tobytes() + b.tobytes())

    with tempfile.TemporaryDirectory() as d:
        p1, p2 = Path(d) / "a.safetensors", Path(d) / "b.safetensors"
        write(p1, 1)
        write(p2, 2)
        t1, t1b, t2 = Lora(p1).tag, Lora(p1).tag, Lora(p2).tag
        assert t1 == t1b and t1 != t2, (t1, t1b, t2)
        assert Lora(p1, 0.5).tag != t1
    print("lora: same file, same tag; same shape, other weights, other tag")


def fields() -> None:
    from qwen4.server import App
    app = App(Qwen4Tokenizer(), "m", 100, None, None, print)
    msgs = [{"role": "user", "content": "hi"}]
    j = app.job({"messages": msgs, "stop": "END", "presence_penalty": 1.5, "frequency_penalty": -0.5})
    assert j.stop == ["END"] and (j.sampling.presence, j.sampling.frequency) == (1.5, -0.5)
    j = app.job({"messages": msgs, "stop": ["a", "", "bc"]})
    assert j.stop == ["a", "bc"] and (j.sampling.presence, j.sampling.frequency) == (0.0, 0.0)
    for bad in [{"stop": 3}, {"stop": [1]}, {"stop": ["x"] * 17}, {"presence_penalty": 3}, {"frequency_penalty": "1"}]:
        try:
            app.job({"messages": msgs, **bad})
        except BadRequest:
            continue
        raise AssertionError(f"should be refused: {bad}")
    print("fields: stop and penalties read, bad values refused")


if __name__ == "__main__":
    stops()
    penalties()
    lora_tag()
    fields()
    print("all ok")
