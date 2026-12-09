"""A long conversation read once and saved at several lengths, so a test at long context starts in seconds.

Reading 500k tokens takes ~10 minutes; loading a saved session of that length takes a few seconds. Build once:

    python tests/qwen4_long_base.py [--text DIR] [--at 128000,256000,384000,500000] [--no-fast-read]

and again whenever the model, the cache's form (`store.VERSION`, key/value dtype, Q8_0) or the text changes: `load`
refuses a file that does not fit and says to rebuild. The files go to ~/.cache/qwen4-long-base (QWEN4_LONG_BASE
to put them elsewhere; not the server's --cache-dir, which it prunes): one session file per length (~30 MB per 1k
tokens: 3.8, 7.6, 11.5 and 15 GB) and conversation.json with the text.

The conversation is source files (llama.cpp's, by default, ~13k tokens each) in user messages of two files, each
answered "Noted.": what a Pi session reading files turns into. It is read in one pass, as the server reads prompts
(Q8_0 matrices, float16 cache, fast reading as the launchd agent has it), and saved wherever a turn ends nearest
under each length. From a test:

    import qwen4_long_base as long_base
    base = long_base.load(stepper, 384_000)   # Base(session, tokens, logits, messages, spare)

`base.messages` is the conversation so far (ending with the assistant's "Noted."), `base.tokens` its encoding
(what the server would have kept as the turn), `base.spare` the files not yet read, for the turns the test adds.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx

from qwen4 import store
from qwen4.cli import find_gguf, find_mtp
from qwen4.model import Qwen4
from qwen4.step import Session, Stepper
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer

DIR = Path(os.environ.get("QWEN4_LONG_BASE", "~/.cache/qwen4-long-base")).expanduser()
TEXT = Path.home() / "models/qwen4/ref/llama.cpp"
AT = (128_000, 256_000, 384_000, 500_000)
PART_CHARS = 45_000  # ~13k tokens of C++
SPARE = 16  # files kept beyond the longest base, for the turns tests add
REPLY = "Noted."


class Base(NamedTuple):
    session: Session
    tokens: list[int]
    logits: mx.array
    messages: list[dict]
    spare: list[str]


def user(parts: list[str], i: int, ask: str = "Read these; reply with one word.") -> dict:
    """The user message bringing files i and i + 1."""
    return {"role": "user", "content": f"File {i}:\n{parts[i]}\n\nFile {i + 1}:\n{parts[i + 1]}\n\n{ask}"}


def messages(parts: list[str], n: int) -> list[dict]:
    """The conversation over the first n files (n even), each pair answered."""
    out = []
    for i in range(0, n, 2):
        out += [user(parts, i), {"role": "assistant", "content": REPLY}]
    return out


def encode(enc: ChatEncoder, msgs: list[dict]) -> list[int]:
    return enc.encode(msgs, reasoning_effort="off", add_generation_prompt=False)


def gather(root: Path, n_parts: int) -> list[str]:
    """Source text under `root`, cut at line ends into parts of ~PART_CHARS characters."""
    parts, cur, size = [], [], 0
    for sub in ("src", "common", "tools", "ggml/src", "examples"):
        for path in sorted((root / sub).rglob("*")):
            if path.suffix not in (".cpp", ".h", ".hpp", ".c") or not path.is_file():
                continue
            for line in [f"// ===== {path.relative_to(root)} =====\n"] + path.read_text(errors="replace").splitlines(keepends=True):
                cur.append(line)
                size += len(line)
                if size >= PART_CHARS:
                    parts.append("".join(cur))
                    cur, size = [], 0
                    if len(parts) == n_parts:
                        return parts
    raise SystemExit(f"{root}: only {len(parts)} parts of text, {n_parts} wanted")


def path_for(at: int) -> Path:
    return DIR / f"{at // 1000}k.qwen4"


def available() -> list[int]:
    try:
        return sorted(int(k) for k in json.loads((DIR / "conversation.json").read_text())["bases"] if path_for(int(k)).exists())
    except (OSError, ValueError):
        return []


def load(stepper: Stepper, at: int) -> Base:
    """The saved conversation of about `at` tokens, as a session of `stepper`."""
    how = f"build it with: python tests/qwen4_long_base.py --at {at}"
    try:
        conv = json.loads((DIR / "conversation.json").read_text())
        n = conv["bases"][str(at)]["files"]
        got = store.load(stepper, path_for(at))
    except (OSError, KeyError) as e:
        raise SystemExit(f"no long base of {at} tokens in {DIR} ({e!r}); {how}") from None
    except ValueError as e:
        raise SystemExit(f"the long base in {DIR} does not fit this model ({e}); re{how}") from None
    if got.meta.get("text") != conv["text"]:
        raise SystemExit(f"{path_for(at)} is of another text than conversation.json; re{how}")
    return Base(got.session, got.tokens, got.logits, messages(conv["parts"], n), conv["parts"][n:])


def build(args) -> None:
    at = sorted(int(x) for x in args.at.split(","))
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    parts = gather(Path(args.text), max(at) // 10_000 + SPARE)  # a part is ~13k tokens: enough for the longest base and the spare
    text = hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]

    # where each base ends: the last turn's end under its length
    ends, n, cuts = {}, 0, []
    while len(ends) < len(at):
        n += 2
        assert n <= len(parts) - 2, "the text ran out before the longest base"
        cuts.append((n, len(encode(enc, messages(parts, n)))))
        for a in at:
            if a not in ends and cuts[-1][1] > a:
                assert len(cuts) > 1, f"a base of {a} tokens is shorter than one turn"
                ends[a] = cuts[-2]
    full = encode(enc, messages(parts, max(e[0] for e in ends.values())))
    nxt = enc.encode(messages(parts, 2) + [user(parts, 2)], reasoning_effort="off")
    assert nxt[: cuts[0][1]] == full[: cuts[0][1]], "a kept turn is not a prefix of the next request"

    DIR.mkdir(parents=True, exist_ok=True)
    conv_path = DIR / "conversation.json"
    try:
        conv = json.loads(conv_path.read_text())
    except (OSError, ValueError):
        conv = {}
    if conv.get("text") != text:
        conv = {"text": text, "parts": parts, "bases": {}}

    model = Qwen4.from_gguf(str(args.gguf or find_gguf()), mtp_path=str(find_mtp()), dense_q8=True)
    stepper = Stepper(model, fast_read=args.fast_read)
    sess = Session(stepper)
    t0 = time.perf_counter()
    for a in at:
        files, pos = ends[a]
        t1 = time.perf_counter()
        new = pos - sess.cache.pos
        logits = sess.prefill(full[sess.cache.pos : pos])
        mx.eval(logits)
        dt = time.perf_counter() - t1
        done = store.save(sess, path_for(a), meta={"text": text, "files": files, "fast_read": args.fast_read}, logits=logits)
        conv["bases"][str(a)] = {"files": files, "tokens": pos}
        conv_path.write_text(json.dumps(conv))
        print(f"{a:7d}: {files} files, {pos} tokens (the last {new} read at {new / dt:.0f} tok/s); {path_for(a)} "
              f"{done['bytes'] / 1e9:.1f} GB written in {done['seconds']:.1f}s; {time.perf_counter() - t0:.0f}s so far", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--text", default=str(TEXT), help="a llama.cpp checkout, or any tree with src/, common/, tools/ of C/C++")
    ap.add_argument("--at", default=",".join(map(str, AT)), help="lengths to save at, in tokens")
    ap.add_argument("--fast-read", action=argparse.BooleanOptionalAction, default=True)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
