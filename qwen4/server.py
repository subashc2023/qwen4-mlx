"""`qwen4 serve`: an OpenAI- and Anthropic-compatible HTTP server on 127.0.0.1 for Qwen4-35B-A3B.

    POST /v1/chat/completions    messages, tools, tool_choice, response_format, stream, max_tokens, temperature, top_p,
                                 top_k, min_p, presence_penalty, frequency_penalty, stop, seed, reasoning_effort,
                                 logprobs, top_logprobs, resumable, pause_entropy, pause_after, continue_final_message,
                                 surgery
    POST /v1/messages            Anthropic Messages API (system, messages, thinking, tools, tool_choice, cache_control,
                                 stop_sequences, stream)
    GET  /v1/models, GET /health, GET /metrics, POST /unload

One thread owns MLX (the engine, on the main thread). HTTP threads validate and encode a request, hand it
over as a `Job`, and read its events from the job's queue; a client that goes away sets `job.cancel`, and
the engine stops that request at its next token or prompt chunk.

Several requests at once. Up to `parallel` are in flight; the rest wait in arrival order. Their tokens are
decoded together, each in its own lane of one pass (`step.advance`: the weights are read once for all of
them, and each lane drafts with the MTP block), and a lane's logits are bit-identical to what it would get
alone, so a seeded request gives the same answer however busy the server is. Prompts are read one chunk
(2,048 tokens) at a time, the one with the least left to read first, and after each chunk the lanes decode
for as long as the chunk took, so a long prompt slows the others down without stalling them.

On demand (`--idle-unload MINUTES`). The server listens without the model; the first request loads it (requests
wait in the App's inbox meanwhile), and once nothing has been in flight or waiting for that long the engine
returns, and the model, its kept sessions and its traced steps are dropped until the next request. `/health`
says which: "unloaded" or "unloading" (200), "loading" (503), "ready" (200). With `--cache-dir` the host's kept
sessions are written to disk (`store.py`): as the model is dropped or the server stopped with `--cache-dir-on-unload`, else every
prompt of `--cache-dir-min-tokens` or more past what is stored; a new prompt then takes the longest stored prefix.

Guests (`--guest-port`). A second listener whose requests are guests': at most `--guest-parallel` in flight,
admitted after any waiting host request, with a shelf of kept sessions of their own (never the host's, never
on disk) that is emptied first when memory runs short. Director calls in as a guest. A second guest class
(`--pool-port`, `--pool-parallel`) has its own limit and shelf, so a pool of workers (Pi's subagents) and
Director cannot take each other's slots; host requests still go before both.

Prefix reuse. The linear-attention state cannot be rolled back, so a kept session is reused only when its
tokens are a whole prefix of the new prompt: it is forked (arrays shared, copied on first write) and only
the rest is ingested. Kept within a count and a byte budget (`Shelf`: cheap ones to read again go first):

  * the session at the end of every prompt, before generation. A follow-up turn hits it: the client sends
    the conversation back, which renders to the previous prompt plus the answer plus the new message;
  * the session at the end of a turn, if rendering the turn as a client sends it back (reasoning_content,
    content, tool_calls) gives exactly the tokens the session holds; then nothing is ingested twice.

Shared prefixes. Two prompts that begin alike are read once up to where they part. A prompt that shares
`HEAD_MIN` tokens or more past what it found kept with another kept or in-flight prompt, without either being a
whole prefix of the other, has the session kept at that point as it is read (the linear-attention state cannot
be rolled back, so the first two such prompts are each read; every later one starts from the kept point). And
a request that shares such a stretch with a prompt still being read waits for the reader to pass it instead of
reading it too: four questions about one document sent together read the document once.

Branching (for a client that forks, rewinds or redirects a turn; tests/qwen4_branch.py):

  * `logprobs: true` (`top_logprobs: 0..8`): each token with its log-probability under the model's own
    distribution (before temperature and top-k), the alternatives, and `entropy` (nats) of that distribution.
  * `continue_final_message: true`: the last message is the assistant's and unfinished; the reply goes on
    from it (inside its reasoning when it has no `content`, else in its content) and holds only what is new.
  * `resumable: true`: a turn cut at `max_tokens` leaves its session kept, so going on from it reads nothing
    (or its last token). Content and reasoning then come back with their outer whitespace.
  * `pause_entropy: X` (`pause_after: N` tokens, at least 1): the turn stops, `finish_reason: "pause"`, before
    the first token past N whose distribution has entropy X or more (not inside a tool call), and says what
    the alternatives were (`pause`). The session is kept at that point with those logits: every continuation
    of the same text starts there at once and draws its own next token. Such a request decodes without drafts.

Surgery (surgery.py; host only): `surgery: {"voice": NAME, "layer": 27, "strength": 1.0, "streams": [0, 1, 2, 3],
"ple_gain": 1.0}` changes this request's decode steps. `voice` names `NAME.npz` in `--voices` (written by
scripts/qwen4_calibrate.py): `strength` times its direction is added to the given residual streams after the
given layer (or list of layers). `ple_gain` scales the n-gram block's rows. The prompt is read by the model as
it is, so kept prompts serve every surgery; a turn written under a surgery is kept for requests with that same
surgery only (to any other request it is text to read), and is not written to the cache dir.

The wire format is the one Pi already speaks: reasoning streams as
`reasoning_content`, tool calls stream incrementally as OpenAI deltas (and Anthropic `input_json_delta`),
and the final chunk carries llama.cpp-style `timings`.
Images: `image_url` parts with a data: URL (PNG, JPEG, ...; nothing is fetched), when there is a vision encoder
(--mmproj). An image takes one token per 32 x 32 pixels, at most --image-rows and at least --image-min-rows
(a smaller image is scaled up).

Stop strings (`stop`) are looked for in the content only, never in the reasoning or a tool call; the content ends before
the first one found, with finish_reason "stop". Penalties (`presence_penalty`, `frequency_penalty`, -2 to 2) count the
answer's tokens (reasoning included, and an unfinished turn's own tokens when going on from it), not the prompt's; log-
probabilities stay the model's own. Without them the logits are not touched.

Not implemented: n > 1 (send the request n times: the prompt is read once), video.
"""

from __future__ import annotations

import base64
import binascii
import gc
import hashlib
import hmac
import json
import math
import os
import queue
import re
import select
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

from urllib.parse import parse_qs, unquote, urlsplit

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()

from .tokenizer import TOOL_CALL_O, ChatEncoder, Qwen4Tokenizer, ResponseParser, _reasoning_text, _reorder_tool_results, normalize_effort, tool_params

MAX_CONTEXT = 1 << 20
MAX_BODY = 64 << 20


class BadRequest(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class Sampling:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence: float = 0.0  # OpenAI's presence_penalty: taken off the logit of every token already in the answer
    frequency: float = 0.0  # frequency_penalty: taken off once for each time it is there


# Qwen's recommended settings (generation_config.json and the model card), used for what a request leaves out
SAMPLING_THINKING = Sampling(1.0, 0.95, 20, 0.0)
SAMPLING_DIRECT = Sampling(0.7, 0.8, 20, 0.0)


TOP_CHUNK = 1940  # 248,320 / 128
_CHUNK_AT: dict[int, mx.array] = {}  # each chunk's first id, by row length


def top_k(x: mx.array, k: int) -> mx.array:
    """The ids of the k largest of each row of x [..., n], largest first and ties by id: exactly `mx.argpartition(-x,
    k - 1, axis=-1)[..., :k]`, which on the GPU is a stable sort of the whole row. Over the vocabulary it is taken from
    each chunk's k largest (every one of the k is among its chunk's k), so that one sort of 248k logits a row, most of
    what choosing a token cost, is 128 small ones and one of 128 k."""
    n, c = x.shape[-1], TOP_CHUNK
    if k > 64 or n % c or n < 16 * c:
        return mx.argpartition(-x, k - 1, axis=-1)[..., :k]
    lead, x = x.shape[:-1], -x
    at = _CHUNK_AT.get(n)
    if at is None:
        at = _CHUNK_AT[n] = mx.arange(0, n, c, dtype=mx.uint32)[:, None]
    ids = mx.argpartition(x.reshape(*lead, n // c, c), k - 1, axis=-1)[..., :k] + at
    ids = ids.reshape(*lead, -1)  # chunk by chunk, so a stable sort of them keeps ties in id order
    return mx.take_along_axis(ids, mx.argpartition(mx.take_along_axis(x, ids, axis=-1), k - 1, axis=-1)[..., :k], axis=-1)


def sample_rows(logits: mx.array, s: Sampling, keys: list) -> mx.array:
    """A token from each row of logits [n, vocab], row i drawn with keys[i]: temperature, then top-k, top-p and min-p
    over what is left. All rows at once; each gets what it would alone (`sample`)."""
    if s.temperature <= 0:
        return mx.argmax(logits, axis=-1)
    lg = logits.astype(mx.float32) / s.temperature
    idx = None
    if 0 < s.top_k < lg.shape[-1]:
        idx = top_k(lg, s.top_k)
        lg = mx.take_along_axis(lg, idx, axis=-1)
    order = None
    if s.top_p < 1.0 or s.min_p > 0.0:
        order = mx.argsort(-lg, axis=-1)
        lg = mx.take_along_axis(lg, order, axis=-1)
        p = mx.softmax(lg, axis=-1)
        keep = (mx.cumsum(p, axis=-1) - p) < s.top_p
        if s.min_p > 0.0:
            keep = keep & (p >= s.min_p * p[:, :1])
        lg = mx.where(keep, lg, -mx.inf)
    pick = mx.stack([mx.random.categorical(lg[i], key=key) for i, key in enumerate(keys)])  # a draw is its key's alone
    for ids in (order, idx):
        if ids is not None:
            pick = mx.take_along_axis(ids, pick[:, None], axis=-1)[:, 0]
    return pick


def sample(logits: mx.array, s: Sampling, key: mx.array) -> mx.array:
    """One token from logits [vocab] (`sample_rows`)."""
    return sample_rows(logits[None], s, [key])[0]


SPEC_SPARSE_MAX = 256


def _filtered_dist(logits: mx.array, s: Sampling) -> tuple[mx.array | None, mx.array, mx.array]:
    """Filtered sampling distribution for logits [n, V]: temperature, top_k, top_p, min_p.
    Returns (ids [n, K] uint32 or None, probs [n, K or V], masked_lg [n, K or V]).
    Uses sparse K-element representation when 0 < top_k <= SPEC_SPARSE_MAX and top_k < V, else dense token-id order."""
    n, V = logits.shape
    lg = logits.astype(mx.float32) / s.temperature
    sparse = 0 < s.top_k <= SPEC_SPARSE_MAX and s.top_k < V
    idx = None
    if 0 < s.top_k < V:
        idx = top_k(lg, s.top_k)
        lg = mx.take_along_axis(lg, idx, axis=-1)
    order = None
    if s.top_p < 1.0 or s.min_p > 0.0:
        order = mx.argsort(-lg, axis=-1)
        lg = mx.take_along_axis(lg, order, axis=-1)
        p = mx.softmax(lg, axis=-1)
        keep = (mx.cumsum(p, axis=-1) - p) < s.top_p
        if s.min_p > 0.0:
            keep = keep & (p >= s.min_p * p[:, :1])
        lg = mx.where(keep, lg, -mx.inf)
    probs = mx.softmax(lg, axis=-1)
    if sparse:
        ids = idx if order is None else mx.take_along_axis(idx, order, axis=-1)
        return ids.astype(mx.uint32), probs, lg
    ids = order if idx is None else (idx if order is None else mx.take_along_axis(idx, order, axis=-1))
    if ids is None:
        return None, probs, lg
    p_full = mx.put_along_axis(mx.zeros((n, V), dtype=mx.float32), ids.astype(mx.int32), probs, axis=-1)
    lg_full = mx.put_along_axis(mx.full((n, V), -mx.inf, dtype=mx.float32), ids.astype(mx.int32), lg, axis=-1)
    return None, p_full, lg_full


class StopText:
    """Finds a request's stop strings in the content it generates, as it streams: a tail that could be the start of
    one is held back until the next text says whether it is."""

    def __init__(self, stops: list[str]):
        self.stops, self.held = stops, ""
        self.matched: str | None = None

    def feed(self, text: str) -> tuple[str, bool]:
        """The text that can go out now, and whether a stop string was found (then nothing from it on goes out)."""
        text = self.held + text
        best_pos, best_stop = -1, None
        for s in self.stops:
            pos = text.find(s)
            if pos >= 0 and (best_pos < 0 or pos < best_pos):
                best_pos, best_stop = pos, s
        if best_stop is not None:
            self.held = ""
            self.matched = best_stop
            return text[:best_pos], True
        k = 0
        for s in self.stops:
            for n in range(min(len(s) - 1, len(text)), k, -1):
                if text.endswith(s[:n]):
                    k = n
                    break
        self.held = text[len(text) - k :]
        return text[: len(text) - k], False

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held


@dataclass
class Picture:
    """An image of a prompt: its rows are tokens at .. at + nx * ny - 1 (ids `model.image_ids(digest, nx * ny)`)."""

    at: int
    nx: int
    ny: int
    digest: bytes
    pixels: np.ndarray  # uint8 [ny * 32, nx * 32, 3], as the encoder reads it


class Job:
    def __init__(self, tokens, sampling: Sampling, max_tokens: int, seed, thinking: bool, use_cache: bool, head: int = 0, guest: bool = False,
                 pictures: list | None = None):
        self.pictures = pictures or []
        self.tools = None  # the request's tools: they say how a tool call's arguments are typed
        self.stop: list[str] = []  # stop strings: the answer ends before the first of them in its content
        self.id = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = time.time()
        self.tokens, self.sampling, self.max_tokens, self.seed = tokens, sampling, max_tokens, seed
        self.head = head  # tokens of every message but the last (a prefix of `tokens`), 0 if none
        self.thinking, self.use_cache, self.guest = thinking, use_cache, guest
        self.np = np.asarray(tokens, dtype=np.int32)
        self.logprobs: int | None = None  # the alternatives to report with each token; None: no log-probabilities
        self.resumable = False  # keep the session of a turn that stops at max_tokens or pauses
        self.pause_entropy: float | None = None  # stop before a token drawn from a distribution of this entropy (nats) or more
        self.pause_after = 1  # ... once this many tokens were generated
        self.state: str | None = None  # where the parser starts, when the prompt ends inside an assistant turn (continue_final_message)
        self.base = len(tokens)  # the tokens up to and including the generation prompt
        self.before = ("", "")  # the reasoning and content the prompt holds after it
        self.surgery = None  # a `surgery.Surgery` for this request's decode steps
        self.mark: str | None = None  # what names that surgery: sessions that decoded under it are kept under this mark
        self.adapter_name: str | None = None  # runtime LoRA adapter name (None: base model)
        self.adapter_tag: str | None = None  # strict KV/DFlash2 isolation key for runtime LoRA (None: base model)
        self.lora = None  # optional materialized `lora.RuntimeLora`
        self.response_model: str = ""  # echoed in OpenAI/Anthropic responses (`model_id` or `model_id:adapter`)
        self.endpoint = "openai"  # "openai" | "anthropic"
        self.had_cache_control = False
        self.thinking_budget: int | None = None
        self.ban_tokens: list[int] = []  # e.g. [tok.tool_o] for tool_choice="none"
        self.no_parallel_tools = False
        self.force_after_think: list[int] = []  # tokens forced immediately upon entering content (tool_choice required/tool)
        self.fsm = None  # optional JsonFsm for response_format
        self.stop_id: int | None = None
        self.out: queue.Queue = queue.Queue()
        self.cancel = threading.Event()


class _Ctl:
    """Host admin RPC dispatched from HTTP threads onto the Engine main thread (single-thread MLX safety)."""

    def __init__(self, op: str, payload: dict):
        self.op = op
        self.payload = payload
        self.done = threading.Event()
        self._lock = threading.Lock()
        self._claimed = False
        self.result = None
        self.error: tuple[int, str] | None = None

    def try_claim(self) -> bool:
        with self._lock:
            if self._claimed:
                return False
            self._claimed = True
            return True


class Kept:
    def __init__(self, kind, tokens, session, logits, nbytes, mark=None, adapter_tag=None):
        self.kind, self.tokens, self.session, self.logits, self.nbytes = kind, tokens, session, logits, nbytes
        self.mark = mark  # the surgery its turns were written under (None: the model as it is); only such a request starts from it
        self.adapter_tag = adapter_tag  # strict runtime LoRA tag (None: base); LoRA alters prefill so never shared across adapters
        self.np = np.asarray(tokens, dtype=np.int32)
        self.key = (adapter_tag, mark, tuple(tokens))  # its key on a shelf, built once (a tuple does not keep its hash: 0.2 ms at 150k tokens)
        self.own = max(0, nbytes - session.attn_nbytes())  # without the attention buffers, which kept sessions may share
        self.suffix_attn = session.suffix_attn_nbytes() if hasattr(session, "suffix_attn_nbytes") else (nbytes - self.own)
        self.under: list[Kept] = []  # the other kept sessions a request extending this one could start from instead

    def extends(self, o: "Kept") -> bool:
        """Whether `o` is a shorter kept session that a request extending this one could start from."""
        n = len(o.np)
        return (0 < n < len(self.np) and o.adapter_tag == self.adapter_tag and o.mark in (None, self.mark)
                and o.session.n_tokens == n and o.np[-1] == self.np[n - 1] and np.array_equal(o.np, self.np[:n]))


def prefix(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether the tokens `a` begin `b` (the last one first: a kept session that is not a prefix mostly differs there)."""
    n = len(a)
    return n <= len(b) and (n == 0 or a[-1] == b[n - 1]) and np.array_equal(a, b[:n])


def common(a: np.ndarray, b: np.ndarray) -> int:
    """How many tokens two prompts begin with alike."""
    n = min(len(a), len(b))
    d = np.flatnonzero(a[:n] != b[:n])
    return int(d[0]) if d.size else n


class Shelf:
    """Kept sessions, within a count and a byte budget. When one is over, the least recently used session that is
    cheap to have again goes first (`CHEAP`: few tokens past another kept session it extends), and only then the
    least recently used of all. So a long head many requests start from outlasts the prompts read on top of it: a
    prompt 400 tokens past a kept 139k head is read again in a moment, while each of several requests started from
    that head at once holds a 4 GB copy of its rows (only one may write the head's buffers), and evicting by age
    alone dropped the head under four of them, so the next request read 139k tokens again (77-94 s, five times in
    one burst of questions about a document). A head nobody uses still goes once nothing cheap is left."""

    CHEAP = 4096  # tokens to read again (about two seconds): a session no more than this past another kept one is cheap

    def __init__(self, max_entries: int, max_bytes: int):
        # least recently used first (`Engine.spill` writes in that order). A dict, which keeps that order too, and not an
        # OrderedDict: each walk of one hashes every key again, a whole prompt each (with 30 kept 150k-token prompts 10 ms
        # a walk, and a request walks the shelf some twenty times on the engine thread)
        self.items: dict[tuple, Kept] = {}
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.evictions = 0

    def nbytes(self) -> int:
        """Bytes held: each session's own states, and each set of attention buffers (both suffix and shared
        read-only prefix) once across all kept sessions."""
        shared: dict[int, int] = {}
        for e in list(self.items.values()):
            sh = e.session.cache.shared
            k = id(sh)
            cur = e.session.suffix_attn_nbytes() if hasattr(e.session, "suffix_attn_nbytes") else e.session.attn_nbytes()
            shared[k] = max(shared.get(k, 0), e.suffix_attn, cur)
            psh = getattr(sh, "prefix_shared", None)
            if psh is not None:
                pk = id(psh)
                shared[pk] = max(shared.get(pk, 0), getattr(sh, "prefix_bytes", 0))
        return sum(e.own for e in list(self.items.values())) + sum(shared.values())

    def rebuild(self, e: Kept) -> int:
        """Tokens to read to have `e` again without it: past the longest other kept session it extends."""
        return len(e.np) - max((len(u.np) for u in e.under), default=0)

    def best(self, tokens, mark=None, adapter_tag=None) -> Kept | None:
        """The longest kept session whose tokens are a prefix of `tokens`: matching `adapter_tag` strictly, and
        written by the model as it is or under the surgery `mark` names."""
        t = tokens if isinstance(tokens, np.ndarray) else np.asarray(tokens, dtype=np.int32)
        best = None
        for e in self.items.values():
            if e.adapter_tag == adapter_tag and e.mark in (None, mark) and (best is None or len(e.np) > len(best.np)) and prefix(e.np, t):
                best = e
        if best is not None:
            self.items[best.key] = self.items.pop(best.key)  # to the end: the most recently used
        return best

    def longest(self, tokens: np.ndarray, mark=None, adapter_tag=None) -> int:
        """The length of the longest kept whole prefix of `tokens` (as `best`, without counting as a use)."""
        return max((len(e.np) for e in self.items.values()
                    if e.adapter_tag == adapter_tag and e.mark in (None, mark) and prefix(e.np, tokens)), default=0)

    def shared(self, tokens: np.ndarray, adapter_tag=None) -> int:
        """The most tokens `tokens` begins with alike with any kept session of the same `adapter_tag`."""
        return max((common(e.np, tokens) for e in self.items.values() if e.adapter_tag == adapter_tag), default=0)

    def put(self, kind, tokens, session, logits, mark=None, adapter_tag=None) -> None:
        if hasattr(session, "compact_states"):
            session.compact_states()
        new = Kept(kind, list(tokens), session, logits, session.nbytes(), mark, adapter_tag)
        if new.key in self.items:
            self._remove(new.key)
        for o in self.items.values():
            if new.extends(o):
                new.under.append(o)
            elif o.extends(new):
                o.under.append(new)
        self.items[new.key] = new
        # the one just put stays even if it alone is over the limit (a conversation past ~500k tokens is, at 16 GB:
        # dropped, every turn of it would be read again from its start, minutes each); the memory limit still holds
        while len(self.items) > 1 and (len(self.items) > self.max_entries or self.nbytes() > self.max_bytes):
            self.evict_one(keep=new)

    def purge_adapter(self, adapter_tag: str) -> int:
        """Remove all kept sessions tagged with `adapter_tag` (on adapter unload/replace); returns count removed."""
        keys = [k for k, e in self.items.items() if e.adapter_tag == adapter_tag]
        for k in keys:
            self._remove(k)
        return len(keys)

    def _remove(self, key) -> Kept:
        e = self.items.pop(key)
        for o in self.items.values():
            if e in o.under:
                o.under = [u for u in o.under if u is not e]
        return e

    def evict_one(self, keep: Kept | None = None) -> bool:
        """Drop the least recently used cheap session, else the least recently used (never `keep`); False if there is none."""
        cand = [(k, e) for k, e in self.items.items() if e is not keep]
        if not cand:
            return False
        k = next((k for k, e in cand if self.rebuild(e) <= self.CHEAP), cand[0][0])
        self._remove(k)
        self.evictions += 1
        return True


def memory() -> dict:
    return {"active": mx.get_active_memory(), "cache": mx.get_cache_memory(), "peak": mx.get_peak_memory()}


def _key(tokens, adapter_tag: str | None = None) -> str:
    h = hashlib.sha256(np.asarray(tokens, dtype=np.int32).tobytes())
    if adapter_tag is not None:
        h.update(b"\x00lora:" + adapter_tag.encode("ascii"))
    return h.hexdigest()[:32]


class DiskCache:
    """Kept sessions on disk (`store.save`), found again by their tokens after an unload or a restart.

    Only files this class wrote are indexed, and so only those are ever evicted: named by the hash of their
    tokens (plus runtime adapter tag when adapted) and marked in their header. Files of another model or cache form are left alone.
    """

    SUFFIX = ".qwen4"
    MARK = "kept session"
    RESERVE = 8 << 30  # free space to leave on the volume

    def __init__(self, stepper, root, max_bytes: int, min_tokens: int, log=lambda s: None):
        from . import store

        self.store, self.stepper = store, stepper
        self.root, self.max_bytes, self.min_tokens, self.log = Path(root), max_bytes, min_tokens, log
        self.root.mkdir(parents=True, exist_ok=True)
        self.items: dict[str, list] = {}  # key -> [tokens (int32), bytes, last used, adapter_tag]
        self.reads = self.writes = self.evictions = 0
        skipped = 0
        for p in self.root.glob("*" + self.SUFFIX + ".tmp*"):  # a write that was cut short
            p.unlink(missing_ok=True)
        for p in sorted(self.root.glob("*" + self.SUFFIX)):
            key = p.name[: -len(self.SUFFIX)]
            try:
                info, tokens = store.peek(p)
                store.check(stepper, info, any_runtime_lora=True)
            except (OSError, ValueError, KeyError):
                skipped += 1
                continue
            t = np.asarray(tokens, dtype=np.int32)
            tag = info.get("runtime_lora")
            if info["meta"].get("server") == self.MARK and _key(t, tag) == key:
                self.items[key] = [t, p.stat().st_size, p.stat().st_mtime, tag]
        self.log(f"cache dir {self.root}: {len(self.items)} sessions, {self.nbytes / 1e9:.2f} GB"
                 + (f" ({skipped} files not usable with this model and cache form, left alone)" if skipped else ""))

    @property
    def nbytes(self) -> int:
        return sum(v[1] for v in self.items.values())

    def path(self, key: str) -> Path:
        return self.root / (key + self.SUFFIX)

    def best(self, tokens: np.ndarray, more_than: int = 0, adapter_tag: str | None = None) -> str | None:
        """Key of the longest stored whole prefix of `tokens` for `adapter_tag`, if it beats what is in memory
        (`more_than` tokens) by enough to pay for reading the file (about 100 tokens of reading per GB, and 32 at least)."""
        best, n_best = None, more_than
        for k, (t, size, _, tag) in self.items.items():
            if tag != adapter_tag:
                continue
            n = len(t)
            if n <= len(tokens) and n > n_best and n - more_than >= max(32, size // 10_000_000) and np.array_equal(t, tokens[:n]):
                best, n_best = k, n
        return best

    def wants(self, tokens, nbytes: int, adapter_tag: str | None = None) -> bool:
        """Whether a session of these tokens (and `adapter_tag`) is worth a file: long enough, and `min_tokens` past the nearest stored prefix."""
        t = np.asarray(tokens, dtype=np.int32)
        if len(t) < self.min_tokens or nbytes > self.max_bytes or _key(t, adapter_tag) in self.items:
            return False
        near = max((len(x) for x, _, _, tag in self.items.values()
                    if tag == adapter_tag and len(x) <= len(t) and np.array_equal(x, t[: len(x)])), default=0)
        return len(t) - near >= self.min_tokens

    def put(self, session, logits) -> bool:
        t = np.asarray(session.cache.tokens, dtype=np.int32)
        sess_lora = getattr(session, "lora", None)
        tag = None if sess_lora is None else getattr(sess_lora, "tag", None)
        size = session.nbytes()
        if shutil.disk_usage(self.root).free < size + self.RESERVE:
            self.log(f"cache dir: not writing a {size / 1e9:.1f} GB session, the volume is nearly full")
            return False
        k = _key(t, tag)
        try:
            done = self.store.save(session, self.path(k), meta={"server": self.MARK}, logits=logits)
        except OSError as e:
            self.log(f"cache dir: could not write a session: {e}")
            return False
        self.items[k] = [t, done["bytes"], time.time(), tag]
        self.writes += 1
        while self.nbytes > self.max_bytes and len(self.items) > 1:
            self._drop(min((x for x in self.items if x != k), key=lambda x: self.items[x][2]))
            self.evictions += 1
        self.log(f"cache dir: wrote {len(t)} tokens, {done['bytes'] / 1e6:.0f} MB in {done['seconds']:.2f}s "
                 f"({len(self.items)} sessions, {self.nbytes / 1e9:.2f} GB)")
        return True

    def _drop(self, key: str) -> None:
        self.items.pop(key, None)
        try:
            self.path(key).unlink()
        except OSError:
            pass

    def load(self, key: str, lora=None):
        """The stored session as `store.Loaded`, or None if the file has gone bad (it is then forgotten)."""
        try:
            got = self.store.load(self.stepper, self.path(key), lora=lora)
        except (OSError, ValueError, KeyError) as e:
            self.log(f"cache dir: dropping {key}: {e}")
            self._drop(key)
            return None
        self.items[key][2] = time.time()
        self.reads += 1
        try:
            os.utime(self.path(key))
        except OSError:
            pass
        return got


class _SpecBatch(NamedTuple):
    d_toks: mx.array        # [k] uint32
    q_ds: mx.array          # [k] float32
    q_ids: mx.array | None  # [k, Kq] uint32 or None (dense q_p)
    q_p: mx.array           # [k, Kq] or [k, V_d] float32


class Chooser:
    """A request's token picker: its sampling settings and its own random key. Kept apart from the Stream so the
    lane holding it does not hold the stream: that cycle (stream -> lane -> stream.choose -> stream) kept every
    finished request's session in memory until a full collection, which a long-lived server seldom runs
    (tests/qwen4_server_memory.py)."""

    def __init__(self, sampling: Sampling, seed: int | None, top: int | None = None, keep: bool = False, seen=(),
                 fsm=None, ban_tokens=(), force_seq=(), stop_id: int | None = None):
        """seen: tokens of the answer that are already in the prompt (an unfinished turn going on), for the penalties."""
        self.sampling = sampling
        self.penalized = bool(sampling.presence or sampling.frequency)
        self.fsm = fsm
        self.fsm_active = False
        self.ban_tokens: set[int] = set(ban_tokens)
        self.force_seq: list[int] = list(force_seq)
        self.stop_id = stop_id
        # unseeded stochastic unpenalized requests use exact Leviathan speculative rejection sampling; seeded, greedy,
        # penalized, and ban-masked requests keep exact-match coupling so seeded runs stay invariant to batching and draft depth
        self.speculative = seed is None and sampling.temperature > 0 and not self.penalized and not self.ban_tokens
        self.key = mx.random.key(seed if seed is not None else int.from_bytes(uuid.uuid4().bytes[:4], "little"))
        self.top = top  # report each pick's log-probability and entropy with this many alternatives (None: nothing)
        self.keep = keep  # hold on to the logits last chosen from (`lg`), for a session kept mid-turn
        self.lg = self.stats = None
        self._keys = [self.key]
        self.counts: dict[int, int] = {}  # the answer's tokens so far, and how often each is there (with penalties only)
        for t in seen:
            self.counts[t] = self.counts.get(t, 0) + 1
        self._last = None  # the last call's picks and how many of them were kept, not yet in `counts`
        self._pen: mx.array | None = None
        self._cnt: mx.array | None = None
        self._dirty_pen: list[int] = list(self.counts)
        self._dirty_cnt: list[int] = list(self.counts)
        self._spec_q: list | _SpecBatch | None = None
        self._verify_drafts: list[int] | None = None

    @property
    def constrained(self) -> bool:
        """True when forced token emission or a completed JSON FSM requires single-row (no-draft) decode."""
        return bool(self.force_seq or (self.fsm_active and self.fsm is not None and self.fsm.is_done()))

    def set_drafts(self, drafts: list[int]) -> None:
        """Record the drafted token IDs `[d_0, ..., d_{k-1}]` verified alongside row 0 for per-row FSM masking."""
        self._verify_drafts = list(drafts) if drafts else None

    def draft_reset(self) -> None:
        self._spec_q = []

    def draft_uniforms(self, n: int) -> mx.array:
        """Draw `n` uniform samples on [0, 1) from this chooser's key for lattice-based speculative drafting."""
        self.key, sub = mx.random.split(self.key)
        return mx.random.uniform(shape=(n,), dtype=mx.float32, key=sub)

    def draft_record(self, d_tok: int, q_d: float, q_ids: np.ndarray, q_p: np.ndarray) -> None:
        """Record a pre-sampled sparse draft distribution `(d_tok, q(d_tok), q_ids, q_p)` for `_spec_verify`."""
        if not isinstance(self._spec_q, list):
            self._spec_q = []
        self._spec_q.append((
            mx.array(d_tok, dtype=mx.uint32),
            mx.array(q_d, dtype=mx.float32),
            mx.array(q_ids, dtype=mx.uint32),
            mx.array(q_p, dtype=mx.float32),
        ))

    def draft_record_batch(self, d_toks, q_ds, q_ids: np.ndarray, q_p: np.ndarray) -> None:
        """Record all `k` pre-sampled sparse draft distributions in 4 packed arrays for vectorized `_spec_verify`."""
        if len(d_toks) == 0:
            self._spec_q = []
            return
        self._spec_q = _SpecBatch(
            mx.array(d_toks, dtype=mx.uint32),
            mx.array(q_ds, dtype=mx.float32),
            mx.array(np.asarray(q_ids, dtype=np.uint32)),
            mx.array(np.asarray(q_p, dtype=np.float32)),
        )

    def draft_pick(self, logits_1d: mx.array) -> mx.array:
        """Sample a draft token from the drafter's filtered distribution and record (d, q(d), q) lazily."""
        if not isinstance(self._spec_q, list):
            self._spec_q = []
        ids, probs, mlg = _filtered_dist(logits_1d[None], self.sampling)
        self.key, sub = mx.random.split(self.key)
        pick = mx.random.categorical(mlg[0], key=sub)
        if ids is not None:
            d_tok = ids[0][pick].astype(mx.uint32)
            q_d = probs[0][pick]
            q_ids, q_p = ids[0], probs[0]
        else:
            d_tok = pick.astype(mx.uint32)
            q_d = probs[0][pick]
            q_ids, q_p = None, probs[0]
        self._spec_q.append((d_tok, q_d, q_ids, q_p))
        return d_tok

    def draft_arrays(self) -> list[mx.array]:
        """Lazy draft distribution arrays to evaluate alongside the draft tokens (zero extra GPU syncs)."""
        if not self._spec_q:
            return []
        if isinstance(self._spec_q, _SpecBatch):
            return [a for a in self._spec_q if a is not None]
        return [a for tup in self._spec_q for a in tup if a is not None]

    def pending_eval(self) -> tuple[mx.array, ...]:
        """Lazy stats arrays (logprobs / entropy) to fold into `verify_many`'s `mx.eval` (eliminates extra sync)."""
        if self.stats is None:
            return ()
        return tuple(a for a in self.stats if a is not None)

    def _fold(self) -> None:
        if self._last is not None:
            picks, n = self._last
            for t in picks.tolist()[:n]:
                self.counts[t] = self.counts.get(t, 0) + 1
                self._dirty_pen.append(t)
                self._dirty_cnt.append(t)
            self._last = None

    def _sync_pen(self, V: int, need_cnt: bool) -> None:
        self._fold()
        s = self.sampling
        if self._pen is None or self._pen.shape[0] != V:
            self._pen = mx.zeros((V,), dtype=mx.float32)
            self._cnt = None
            self._dirty_pen = list(self.counts)
            self._dirty_cnt = list(self.counts)
        if self._dirty_pen:
            ids = list(dict.fromkeys(self._dirty_pen))
            self._dirty_pen.clear()
            idx = mx.array(ids, dtype=mx.int32)
            c = mx.array([self.counts[t] for t in ids], dtype=mx.float32)
            self._pen[idx] = s.presence * (c > 0) + s.frequency * c
        if need_cnt:
            if self._cnt is None:
                self._cnt = mx.zeros((V,), dtype=mx.float32)
                self._dirty_cnt = list(self.counts)
            if self._dirty_cnt:
                ids = list(dict.fromkeys(self._dirty_cnt))
                self._dirty_cnt.clear()
                self._cnt[mx.array(ids, dtype=mx.int32)] = mx.array([self.counts[t] for t in ids], dtype=mx.float32)

    def _spec_verify(self, lg: mx.array, spec: list | _SpecBatch) -> mx.array:
        """Vectorized exact Leviathan speculative rejection sampling for k drafted rows + 1 bonus row.
        Exact even when drafter vocab V_d < V (tokens >= V_d have q(x) = 0, so residual keeps full p(x))."""
        if isinstance(spec, _SpecBatch):
            d_toks, q_ds, q_ids, q_p = spec
        else:
            d_toks = mx.stack([t[0] for t in spec])
            q_ds = mx.stack([t[1] for t in spec])
            q_ids = mx.stack([t[2] for t in spec]) if spec[0][2] is not None else None
            q_p = mx.stack([t[3] for t in spec])
        k = d_toks.shape[0]
        V = lg.shape[-1]
        p_ids, p_p, p_lg = _filtered_dist(lg, self.sampling)
        k0 = self.key
        self.key, sub_u, sub_c, sub_b = mx.random.split(k0, 4)
        self._keys = [k0] + [self.key] * (k + 1)
        p_p_k = p_p[:k]
        if p_ids is not None:
            p_ids_k = p_ids[:k]
            p_d = ((p_ids_k == d_toks[:, None]).astype(mx.float32) * p_p_k).sum(axis=-1)
            if q_ids is not None:
                q_on_p = ((p_ids_k[:, :, None] == q_ids[:, None, :]).astype(mx.float32) * q_p[:, None, :]).sum(axis=-1)
            else:
                V_d = q_p.shape[-1]
                q_on_p = mx.where(p_ids_k < V_d, mx.take_along_axis(q_p, mx.minimum(p_ids_k, V_d - 1).astype(mx.int32), axis=-1), 0.0)
            res = mx.maximum(p_p_k - q_on_p, 0.0)
            z = res.sum(axis=-1, keepdims=True)
            dist = mx.where(z > 0, res, p_p_k)
            corr_idx = mx.random.categorical(mx.where(dist > 0, mx.log(mx.maximum(dist, 1e-38)), -mx.inf), axis=-1, key=sub_c)
            corr = mx.take_along_axis(p_ids_k, corr_idx[:, None].astype(mx.int32), axis=-1)[:, 0].astype(mx.uint32)
        else:
            p_d = mx.take_along_axis(p_p_k, d_toks[:, None].astype(mx.int32), axis=-1)[:, 0]
            if q_ids is not None:
                rows = mx.arange(k, dtype=mx.int32)[:, None]
                q_full = mx.zeros((k, V), dtype=mx.float32).at[rows, q_ids.astype(mx.int32)].add(q_p)
                res = mx.maximum(p_p_k - q_full, 0.0)
            else:
                V_d = q_p.shape[-1]
                res = mx.concatenate([mx.maximum(p_p_k[:, :V_d] - q_p, 0.0), p_p_k[:, V_d:]], axis=-1) if V_d < V else mx.maximum(p_p_k - q_p, 0.0)
            z = res.sum(axis=-1, keepdims=True)
            dist = mx.where(z > 0, res, p_p_k)
            corr = mx.random.categorical(mx.where(dist > 0, mx.log(mx.maximum(dist, 1e-38)), -mx.inf), axis=-1, key=sub_c).astype(mx.uint32)
        u = mx.random.uniform(shape=(k,), dtype=mx.float32, key=sub_u)
        acc = (p_d > 0) & ((p_d >= q_ds) | (u * q_ds < p_d))
        draft_out = mx.where(acc, d_toks, corr)
        b_pick = mx.random.categorical(p_lg[k], key=sub_b)
        bonus = (p_ids[k][b_pick].astype(mx.uint32) if p_ids is not None else b_pick.astype(mx.uint32))[None]
        return mx.concatenate([draft_out, bonus], axis=0)

    def __call__(self, lg: mx.array) -> mx.array:
        """A token from each row of lg [n, vocab], each with its own key. With penalties, row j is penalized for the
        answer so far plus the picks of rows 0..j-1: when row j is kept, those picks are the drafts it followed, so the
        tokens are the ones plain steps would have drawn."""
        spec, self._spec_q = self._spec_q, None
        drafts, self._verify_drafts = self._verify_drafts, None
        raw_lg = lg
        n_rows = lg.shape[0]
        picks, self._keys = [], [self.key]
        spec_k = spec.d_toks.shape[0] if isinstance(spec, _SpecBatch) else (len(spec) if spec else 0)
        if self.force_seq:
            tid = self.force_seq.pop(0)
            self.key, _ = mx.random.split(self.key)
            self._keys.append(self.key)
            picks = mx.array([tid], dtype=mx.uint32)
            if self.penalized:
                self._fold()
                self._last = (picks, 1)
        elif n_rows == 1 and self.fsm_active and self.fsm is not None and self.fsm.is_done() and self.stop_id is not None:
            self.key, _ = mx.random.split(self.key)
            self._keys.append(self.key)
            picks = mx.array([self.stop_id], dtype=mx.uint32)
        else:
            if self.ban_tokens:
                ban_idx = mx.array(sorted(self.ban_tokens), dtype=mx.int32)
                lg = mx.put_along_axis(lg, mx.broadcast_to(ban_idx[None, :], (n_rows, ban_idx.shape[0])),
                                       mx.array(-mx.inf, dtype=lg.dtype), axis=-1)
            if self.fsm_active and self.fsm is not None:
                if n_rows == 1:
                    lg = mx.where(self.fsm.allowed_mask()[None, :], lg, -mx.inf)
                else:
                    if drafts is None and spec:
                        d_arr = spec.d_toks if isinstance(spec, _SpecBatch) else mx.stack([t[0] for t in spec])
                        drafts = d_arr.tolist()
                    assert drafts is not None and len(drafts) == n_rows - 1, (
                        f"Chooser requires {n_rows - 1} draft tokens for per-row FSM masking, got {drafts!r}"
                    )
                    row_masks, done_rows, st_e = [], [], self.fsm.states
                    for e in range(n_rows):
                        is_done = st_e is None or (self.stop_id is not None and self.fsm.is_done_states(st_e))
                        row_masks.append(self.fsm.stop_only_mask() if is_done else self.fsm.mask_mx(st_e))
                        done_rows.append(is_done)
                        if e < n_rows - 1:
                            st_e = None if st_e is None else self.fsm.next_states(st_e, drafts[e])
                    mask_2d = mx.stack(row_masks, axis=0)
                    lg = mx.where(mask_2d, lg, -mx.inf)
                    if any(done_rows):
                        done_mx = mx.array(done_rows)[:, None]
                        lg = mx.where(done_mx, mx.where(mask_2d, mx.array(0.0, dtype=lg.dtype), -mx.inf), lg)
            if spec_k and spec_k == n_rows - 1 and not self.ban_tokens:
                picks = self._spec_verify(lg, spec)
            elif not self.penalized:
                subs = []
                for _ in range(lg.shape[0]):
                    self.key, sub = mx.random.split(self.key)
                    self._keys.append(self.key)
                    subs.append(sub)
                picks = sample_rows(lg, self.sampling, subs)
            else:
                V, n_rows = lg.shape[-1], lg.shape[0]
                self._sync_pen(V, n_rows > 1)
                s = self.sampling
                X = lg.astype(mx.float32) - self._pen
                for row in range(n_rows):  # one at a time: a row's penalties count the picks before it
                    self.key, sub = mx.random.split(self.key)
                    self._keys.append(self.key)
                    if row == 0:
                        x = X[0]
                    else:
                        ps = mx.stack(picks).astype(mx.int32)
                        extra = (ps[:, None] == ps[None, :]).sum(axis=1).astype(mx.float32)
                        c = self._cnt[ps] + extra
                        x = X[row]
                        x[ps] = lg[row][ps].astype(mx.float32) - (s.presence * (c > 0) + s.frequency * c)
                    picks.append(sample(x, s, sub))
                picks = mx.stack(picks)
                self._last = (picks, n_rows)
        if self.keep:
            self.lg = raw_lg
        if self.top is not None:  # under the model's own distribution: no temperature, nothing cut off
            lp = raw_lg.astype(mx.float32)
            lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
            ids = top_k(lp, self.top) if self.top else None
            self.stats = (mx.take_along_axis(lp, picks[:, None].astype(mx.int32), axis=-1)[:, 0], -(mx.exp(lp) * lp).sum(axis=-1), ids,
                          mx.take_along_axis(lp, ids, axis=-1) if self.top else None)
        return picks

    def used(self, n: int) -> None:
        """Only the first n rows of the last call were kept (a draft was turned down after them): the key goes back
        to where n draws leave it, so the next token is drawn with the key plain steps would have reached. A seeded
        answer then does not depend on how many drafts a pass checked, which changes with how busy the server is."""
        self.key = self._keys[n]
        if self._last is not None:
            self._last = (self._last[0], n)

    def rows(self, n: int) -> list[tuple] | None:
        """For the first n rows last chosen from: (the pick's log-probability, the entropy, [(token, log-probability)] of the
        likeliest tokens, likeliest first)."""
        if self.stats is None:
            return None
        mine, ent, ids, vals = self.stats
        self.stats = None
        mx.eval(mine, ent, ids, vals)
        mine, ent = mine.tolist(), ent.tolist()
        alts = [sorted(zip(i, v), key=lambda x: -x[1]) for i, v in zip(ids.tolist(), vals.tolist())] if ids is not None else [[]] * len(mine)
        return list(zip(mine, ent, alts))[:n]


class Stream:
    """A request in flight: its prompt being read (`at` tokens so far), then its tokens decoded in `lane`."""

    def __init__(self, job: Job, sess, cached: int, how: str, cuts: list[int], logits):
        self.job, self.sess, self.cached, self.how, self.cuts, self.logits = job, sess, cached, how, cuts, logits
        self.at = cached
        self.mark: str | None = None  # the mark of the kept session it started from
        self.lane = None
        self.parser = None
        self.generated: list[int] = []
        self.reasoning_n = 0
        self.rounds = self.lanes_seen = 0  # decode rounds, and the lanes in them summed (for the average batch)
        self.t_start = time.perf_counter()
        self.queue_s = self.t_start - job.created
        self.t_prompt = None
        pausing = job.pause_entropy is not None
        self.choose = Chooser(job.sampling, job.seed, max(job.logprobs or 0, 5) if pausing else job.logprobs, job.resumable,
                              job.tokens[job.base :], fsm=job.fsm, ban_tokens=job.ban_tokens, stop_id=job.stop_id)
        self.base_draft = 0
        self.needs_think_stop = False
        self.row = 0  # the row of the logits last chosen from that follows everything the session holds
        self.stops = StopText(job.stop) if job.stop else None


class Engine:
    def __init__(self, stepper, tok: Qwen4Tokenizer, inbox: queue.Queue, cache_entries: int = 16, cache_gb: float = 8.0, log=print,
                 n_draft: int = 1, parallel: int = 4, memory_gb: float | None = None, guest_parallel: int | None = None, guest_cache_gb: float = 8.0, pool_parallel: int | None = None,
                 cache_dir=None, cache_dir_gb: float = 64.0, cache_dir_min_tokens: int = 2048, cache_dir_on_unload: bool = False, mmproj=None,
                 pool_cache_gb: float | None = None, metrics=None, loras=None, ctl: queue.Queue | None = None, model_id: str = "qwen4-35b-a3b"):
        from . import step

        self.metrics = metrics
        self.loras = loras
        self.ctl = ctl
        self.model_id = model_id
        self.unload = threading.Event()  # set (POST /unload) to drop the model as soon as nothing is in flight or waiting
        self.mmproj, self.vision = mmproj, None  # the vision encoder: loaded at the first image
        self.rows: OrderedDict[bytes, mx.array] = OrderedDict()  # encoded images by digest, least recently used first out

        self.step = step
        self.n_draft, self.parallel = n_draft, max(1, parallel)
        self.guest_parallel = guest_parallel  # most guest requests in flight (None: no guest port)
        self.pool_parallel = pool_parallel  # most pool requests in flight (None: no pool port)
        self.stepper, self.tok, self.inbox, self.log = stepper, tok, inbox, log
        self.enc = ChatEncoder(tok)
        self.shelf = Shelf(cache_entries, int(cache_gb * 2**30))
        self.guest_shelf = Shelf(16, int(guest_cache_gb * 2**30))
        self.pool_shelf = Shelf(16, int((guest_cache_gb if pool_cache_gb is None else pool_cache_gb) * 2**30))  # job.guest == "pool"
        self.disk = DiskCache(stepper, cache_dir, int(cache_dir_gb * 2**30), cache_dir_min_tokens, log) if cache_dir else None
        self.disk_on_unload = cache_dir_on_unload
        self.memory_limit = int(memory_gb * 2**30) if memory_gb else None
        self.stopping = threading.Event()
        self.nl = tok.encode("\n", special=True)
        self.served = 0
        self.waiting: list[Job] = []
        self.streams: list[Stream] = []
        self._health: dict = {}
        self._publish_health()

    HEAD_MIN = 1024  # keep the session before a prompt's last message when that saves at least this many tokens
    ROWS_KEPT = 1 << 16  # image rows kept encoded (8 KB each): a conversation's images are read again whenever its prompt is

    def _picture_rows(self, pic: Picture) -> mx.array:
        """The vision encoder's rows for an image [nx * ny, d]."""
        rows = self.rows.get(pic.digest)
        if rows is None:
            if self.vision is None:
                from .vision import Vision

                self.vision = Vision.from_gguf(self.mmproj)
            t0 = time.perf_counter()
            rows, nx, ny = self.vision.encode(self.vision.normalize(pic.pixels))
            assert (nx, ny) == (pic.nx, pic.ny), ((nx, ny), (pic.nx, pic.ny))
            self.log(f"image {pic.nx * 32}x{pic.ny * 32}: {nx * ny} rows encoded in {time.perf_counter() - t0:.2f}s")
            self.rows[pic.digest] = rows
            while len(self.rows) > 1 and sum(r.shape[0] for r in self.rows.values()) > self.ROWS_KEPT:
                self.rows.popitem(last=False)
        else:
            self.rows.move_to_end(pic.digest)
        return rows
    # Lanes draft while at most this many decode together. Measured 2026-12-06 (M-series, 128 GB, 500-token replies,
    # total tok/s at 1/2/4/6 lanes): drafting up to 6 lanes 104/137/159/157, never 91/126/164/181, up to 3 lanes
    # 103/134/166/182 (and 192 at 8). A wide batch already fills the GPU, so checking drafts there costs more than
    # it saves. QWEN4_DRAFT_LANES overrides it.
    DRAFT_LANES = int(os.environ.get("QWEN4_DRAFT_LANES", 3))
    RESERVE_ANSWER = 4096  # answer tokens the buffers have room for when a prompt is read (they grow by a quarter past it)
    GUEST_CHUNK = 512  # smaller chunk for guest/pool prompts while a host lane is actively decoding

    def _compute_health(self) -> dict:
        reading = sum(st.lane is None for st in self.streams)
        shelf_b = self.shelf.nbytes()
        return {"in_flight": len(self.streams), "reading": reading, "decoding": len(self.streams) - reading, "parallel": self.parallel,
                "waiting": len(self.waiting), "kept_sessions": len(self.shelf.items),
                "kept_bytes": shelf_b, "kept_gb": round(shelf_b / 2**30, 2), "served": self.served, "memory_gb": round(mx.get_active_memory() / 2**30, 1),
                "memory": {**memory(), "limit": self.memory_limit},
                "disk": None if self.disk is None else {"sessions": len(self.disk.items), "bytes": self.disk.nbytes},
                "guests": {"in_flight": self._guests_in_flight(), "waiting": sum(j.guest is True for j in self.waiting), "parallel": self.guest_parallel,
                           "kept": len(self.guest_shelf.items), "kept_bytes": self.guest_shelf.nbytes()},
                **({"pool": {"in_flight": self._guests_in_flight("pool"), "waiting": sum(j.guest == "pool" for j in self.waiting), "parallel": self.pool_parallel,
                             "kept": len(self.pool_shelf.items), "kept_bytes": self.pool_shelf.nbytes()}} if self.pool_parallel is not None else {})}

    def _publish_health(self) -> None:
        self._health = self._compute_health()

    @property
    def health(self) -> dict:
        h = self._health
        return {**h, "waiting": h["waiting"] + self.inbox.qsize()}

    def warm(self) -> None:
        """Trace what a first request needs before it arrives: the prompt pass, the step of one conversation with
        its drafts and their check, and the two tokens that close a turn. The steps of several conversations at
        once are traced the first time that many decode together, 20-80 ms each, once (as the steps past the dense
        length always were): tracing 1..parallel here held the first request 3.9 s at parallel 10, nearly all of
        it the passes run, not the tracing."""
        step = self.step
        s = step.Session(self.stepper)
        logits = s.prefill(self.tok.encode("Count from one to twenty: one, two, three,"))
        lane = step.Lane(s.fork(), lambda lg: mx.argmax(lg, axis=-1), self.n_draft)
        lane.start(logits)
        for _ in range(3):
            step.advance([lane])
        if getattr(self.stepper, "dflash", None) is not None and self.n_draft > 0:
            # trace remaining single-lane verify widths so the first request sees zero cold compiles
            tok0 = self.tok.encode("!")[0]
            max_nt = min(self.n_draft, self.stepper.dflash.D.block - 1) + 1
            w = s.fork()
            for nt in range(2, max_nt + 1):
                if (nt,) not in {k[0] for k in self.stepper._fns}:
                    w.verify([tok0] * nt)
                    w.accept(1)
        s.step([self.tok.im_end] + self.nl)
        mx.eval(s.step([self.tok.encode("!")[0]]))
        self._publish_health()

    # --- the loop ------------------------------------------------------------------------

    def run(self, idle_exit: float | None = None, idle_trim: float | None = None) -> bool:
        """Serve until stopped (-> False), or, given `idle_exit`, until nothing has been in flight or waiting for that
        many seconds (-> True; a request that arrives after that stays in the inbox for the next engine; `self.asked`
        says whether POST /unload ended it). Given `idle_trim`, once nothing has been in flight or waiting for that
        many seconds MLX's buffer cache (freed buffers kept for reuse, often 10-20 GB after a busy spell) is returned
        to the system; the model and the kept sessions stay."""
        busy = time.perf_counter()
        trimmed = False
        self.asked = False
        while not self.stopping.is_set():
            self._drain_ctl()
            self._collect(block=not self.streams and not self.waiting)
            self._drain_ctl()
            self.waiting = [j for j in self.waiting if not j.cancel.is_set()]
            if self.streams or self.waiting:
                busy, trimmed = time.perf_counter(), False
            elif idle_exit is not None and (time.perf_counter() - busy >= idle_exit or self.unload.is_set()):
                self.asked = self.unload.is_set()
                self.unload.clear()
                self._drain_ctl()
                self._publish_health()
                return True
            elif idle_trim is not None and not trimmed and time.perf_counter() - busy >= idle_trim:
                trimmed = True
                cached = mx.get_cache_memory()
                gc.collect()
                mx.clear_cache()
                self._publish_health()
                if cached >= 1e8:
                    self.log(f"idle {time.perf_counter() - busy:.0f}s: returned {cached / 1e9:.1f} GB of MLX buffer cache; {mx.get_active_memory() / 1e9:.1f} GB still held")
            self._admit()
            self._publish_health()
            if not self.streams:
                continue
            budget = 0.0
            for st in [st for st in self.streams if st.lane is None and st.job.cancel.is_set()]:
                self._drop(st)
            reading = [st for st in self.streams if st.lane is None]
            if reading:
                st = min(reading, key=lambda x: (bool(x.job.guest), len(x.job.tokens) - x.at))
                t0 = time.perf_counter()
                self._guard(st, self._read, st)
                budget = time.perf_counter() - t0
                self._publish_health()
            t0 = time.perf_counter()
            while True:  # decode for as long as the chunk took (one round when nothing is being read)
                lanes = [st for st in self.streams if st.lane is not None]
                if not lanes:
                    break
                self._round(lanes)
                if time.perf_counter() - t0 >= budget:
                    break
            st = reading = lanes = None  # each holds streams, so sessions: not while waiting for the next request
            self._publish_health()
        self._drain_ahead()
        for job in self.waiting + [st.job for st in self.streams]:
            job.out.put(("error", 503, "the server is shutting down"))
        self.waiting, self.streams = [], []
        self._publish_health()
        return False

    def stop(self) -> None:
        self.stopping.set()

    def spill(self, abort=None) -> tuple[int, int]:
        """Write the host's kept sessions where a conversation stands to the cache dir: those no kept prompt snapshot
        extends (the end of each conversation's last prompt, and of its last turn when that is `min_tokens` longer),
        least recently used first. Returns (files written, bytes). `abort()`: checked between files to cancel early."""
        if self.disk is None:
            return 0, 0
        items = list(self.shelf.items.values())
        prompts = [o for o in items if o.kind == "prompt"]
        ends = [e for e in items if e.mark is None and e.session.n_tokens == len(e.tokens)
                and not any(o.adapter_tag == e.adapter_tag and len(o.np) > len(e.np) and prefix(e.np, o.np) for o in prompts)]
        written = nbytes = 0
        for e in ends:
            if abort is not None and abort():
                break
            if self.disk.wants(e.tokens, e.nbytes, adapter_tag=e.adapter_tag) and self.disk.put(e.session, e.logits):
                written, nbytes = written + 1, nbytes + e.nbytes
        return written, nbytes

    def _drain_ahead(self) -> None:
        for st in self.streams:
            st.sess.cancel_ahead()
        if self.stepper is not None and hasattr(self.stepper.model, "ple_drain"):
            self.stepper.model.ple_drain()

    def close(self) -> None:
        """Let go of the model and every session, so that dropping the engine and the model frees their memory."""
        self._drain_ahead()
        self.shelf.items.clear()
        self.guest_shelf.items.clear()
        self.pool_shelf.items.clear()
        self.streams, self.waiting = [], []
        if self.stepper is not None:
            self.stepper._fns.clear()  # its traced steps hold it (and so the model) through their closures
            if getattr(self.stepper, "dflash", None) is not None:
                self.stepper.dflash.close()
                self.stepper.dflash = None
        self.rows.clear()
        self.vision = self.disk = self.stepper = None

    def _purge_adapter_shelves(self, adapter_tag: str | None) -> int:
        if not adapter_tag:
            return 0
        return (self.shelf.purge_adapter(adapter_tag)
                + self.guest_shelf.purge_adapter(adapter_tag)
                + self.pool_shelf.purge_adapter(adapter_tag))

    def _drain_ctl(self) -> None:
        if self.ctl is None or self.loras is None:
            return
        from .lora import RuntimeLora

        for stale_tag in self.loras.pop_purge_tags():
            self._purge_adapter_shelves(stale_tag)
        while True:
            try:
                ctl = self.ctl.get_nowait()
            except queue.Empty:
                return
            if not ctl.try_claim():
                continue
            try:
                if ctl.op == "lora_load":
                    spec = ctl.payload["spec"]
                    lora_obj = ctl.payload["lora"]
                    replace = bool(ctl.payload.get("replace", False))
                    if not replace and self.loras.has(spec.name):
                        ctl.error = (409, f"adapter {spec.name!r} is already loaded (pass replace=true to replace)")
                    else:
                        rt = RuntimeLora.from_lora(lora_obj, self.stepper.cfg, name=spec.name)
                        old, still_used = self.loras.install(spec, runtime=rt, replace=replace)
                        if old is not None and old.tag and not still_used:
                            self._purge_adapter_shelves(old.tag)
                        ctl.result = self.loras.info_of(spec.name, self.model_id)
                elif ctl.op == "lora_delete":
                    name = ctl.payload["name"]
                    old, still_used = self.loras.remove(name)
                    if old is None:
                        ctl.error = (404, f"no such adapter: {name!r}")
                    else:
                        purged = 0 if (still_used or not old.tag) else self._purge_adapter_shelves(old.tag)
                        ctl.result = {"deleted": name, "tag": old.tag, "purged_sessions": purged}
                else:
                    ctl.error = (400, f"unknown control op: {ctl.op}")
            except FileExistsError as e:
                ctl.error = (409, str(e))
            except (ValueError, OSError, KeyError, TypeError) as e:
                ctl.error = (400, str(e))
            except Exception as e:  # noqa: BLE001
                self.log("".join(traceback.format_exception(e)).rstrip())
                ctl.error = (500, f"{type(e).__name__}: {e}")
            finally:
                ctl.done.set()

    def _collect(self, block: bool) -> None:
        try:
            self.waiting.append(self.inbox.get(timeout=0.05) if block else self.inbox.get_nowait())
            while True:
                self.waiting.append(self.inbox.get_nowait())
        except queue.Empty:
            pass

    def _over(self) -> bool:
        return self.memory_limit is not None and mx.get_active_memory() > self.memory_limit

    def _room(self) -> bool:
        """Drop kept sessions while memory is over the limit, the guests' first, least recently used first; True if under it."""
        if self._over():
            gc.collect()  # anything held only in a reference cycle first
            mx.clear_cache()
        while self._over() and (self.guest_shelf.items or self.pool_shelf.items or self.shelf.items):
            next(s for s in (self.guest_shelf, self.pool_shelf, self.shelf) if s.items).evict_one()
            mx.clear_cache()
        return not self._over()

    def _guests_in_flight(self, kind=True) -> int:
        """Requests in flight of one guest class: True (the guest port) or "pool"."""
        return sum(1 for st in self.streams if st.job.guest == kind)

    def _next_waiting(self) -> Job | None:
        """The request to start next: the first host request waiting, else the first guest's whose class (guest or
        pool) has fewer than its limit in flight; a full class does not hold up the other."""
        for i, job in enumerate(self.waiting):
            if not job.guest and not self._behind(job):
                return self.waiting.pop(i)
        for i, job in enumerate(self.waiting):
            limit = self.pool_parallel if job.guest == "pool" else self.guest_parallel
            if (limit is None or self._guests_in_flight(job.guest) < limit) and not self._behind(job):
                return self.waiting.pop(i)
        return None

    def _behind(self, job: Job) -> bool:
        """Whether a waiting request should go on waiting: a prompt being read has yet to reach the end of what the
        two begin with alike, and that is `HEAD_MIN` tokens or more past what the request would find kept. The reader
        keeps its session there (a cut), so the request starts from it instead of reading the same tokens."""
        if not job.use_cache:
            return False
        best, at = None, 0
        for st in self.streams:
            if st.lane is None and st.job.guest == job.guest and st.job.adapter_tag == job.adapter_tag and st.job.use_cache:
                p = common(job.np, st.job.np)
                if p > st.at and p > at:
                    best, at = st, p
        if best is None or at - self._shelf(job).longest(job.np, job.mark, job.adapter_tag) < self.HEAD_MIN:
            return False
        if at < len(best.job.tokens) and at not in best.cuts:
            best.cuts.append(at)
        return True

    def _shelf(self, job: Job) -> Shelf:
        """Where a request's sessions are kept and looked for: a guest never sees the host's, nor the host a guest's,
        nor one guest class the other's."""
        return self.pool_shelf if job.guest == "pool" else self.guest_shelf if job.guest else self.shelf

    def _admit(self) -> None:
        while self.waiting and len(self.streams) < self.parallel:
            if self.streams and not self._room():
                return  # memory is short: wait for a request in flight to finish
            job = self._next_waiting()
            if job is None:
                return  # guests over their share, or requests waiting for a prompt being read (`_behind`)
            try:
                self._begin(job)
            except Exception as e:  # noqa: BLE001
                self.log("".join(traceback.format_exception(e)).rstrip())
                job.out.put(("error", 500, f"{type(e).__name__}: {e}"))
                self.served += 1

    def _guard(self, st: Stream, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            self.log("".join(traceback.format_exception(e)).rstrip())
            st.job.out.put(("error", 500, f"{type(e).__name__}: {e}"))
            self._drop(st)

    def _drop(self, st: Stream) -> None:
        st.sess.cancel_ahead()
        if st in self.streams:
            self.streams.remove(st)
            self.served += 1

    # --- a request's prompt ------------------------------------------------------------------

    def _begin(self, job: Job) -> None:
        if job.adapter_name is not None:
            rt = self.loras.get(job.adapter_name) if self.loras is not None else job.lora
            if rt is None and self.loras is not None and self.loras.has(job.adapter_name):
                try:
                    rt = self.loras.materialize_one(job.adapter_name, self.stepper.cfg)
                    for stale_tag in self.loras.pop_purge_tags():
                        self._purge_adapter_shelves(stale_tag)
                except (OSError, ValueError, KeyError, TypeError) as e:
                    job.out.put(("error", 400, f"adapter {job.adapter_name!r} could not be loaded: {e}"))
                    self.served += 1
                    return
            if rt is None:
                job.out.put(("error", 404, f"adapter {job.adapter_name!r} is no longer loaded"))
                self.served += 1
                return
            job.lora = rt
            job.adapter_tag = rt.tag
        shelf = self._shelf(job)
        kept = shelf.best(job.np, job.mark, job.adapter_tag) if job.use_cache else None
        from_disk = False
        if job.use_cache and self.disk is not None and not job.guest:
            key = self.disk.best(job.np, len(kept.tokens) if kept is not None else 0, adapter_tag=job.adapter_tag)
            got = self.disk.load(key, lora=job.lora) if key is not None else None
            if got is not None:
                shelf.put("prompt", got.tokens, got.session, got.logits, adapter_tag=job.adapter_tag)
                kept = shelf.best(job.np, job.mark, job.adapter_tag)
                if kept is None or len(kept.tokens) < len(got.tokens):  # too large to keep on the shelf: this request takes it
                    kept = Kept("prompt", got.tokens, got.session, got.logits, 0, adapter_tag=job.adapter_tag)
                from_disk = True
        if kept is not None and len(kept.tokens) == len(job.tokens):
            st = Stream(job, kept.session.fork(), len(kept.tokens), kept.kind, [], kept.logits)
        else:
            if kept is not None and kept.session.n_tokens == len(kept.tokens):
                sess, cached, how = kept.session.fork(), len(kept.tokens), kept.kind
            else:
                sess, cached, how = self.step.Session(self.stepper), 0, "none"
            # a new conversation shares its system prompt and tool list with the previous ones (Pi starts every
            # session and subagent with the same ~8k tokens): keep the session after every message but the last
            cuts = [job.head] if job.use_cache and job.head - cached >= self.HEAD_MIN and job.head < len(job.tokens) else []
            if job.use_cache:  # and where it parts from another prompt that begins alike: the next such prompt starts there
                p = max([shelf.shared(job.np, job.adapter_tag)]
                        + [common(job.np, o.job.np) for o in self.streams
                           if o.job.guest == job.guest and o.job.adapter_tag == job.adapter_tag])
                if p - cached >= self.HEAD_MIN and p < len(job.tokens) and p not in cuts:
                    cuts.append(p)
            st = Stream(job, sess, cached, how, cuts, None)
        if from_disk:
            st.how = "disk"
        st.mark = kept.mark if kept is not None and st.cached else None
        st.sess.surgery = job.surgery  # a fork has its source's
        st.sess.lora = job.lora
        self.streams.append(st)
        if st.at == len(job.tokens):
            self._guard(st, self._start, st)

    def _chunk_size(self, st: Stream) -> int:
        if st.job.guest and any(o.lane is not None and not o.job.guest for o in self.streams):
            return min(st.sess.prefill_chunk, self.GUEST_CHUNK)
        return st.sess.prefill_chunk

    def _read(self, st: Stream) -> None:
        """Read the next chunk of a stream's prompt (up to the next cut); start decoding after the last."""
        job = st.job
        if job.cancel.is_set():
            return self._drop(st)
        self._room()
        # room for the rest of the prompt and the start of the answer at once (a no-op after the first chunk)
        st.sess.reserve(len(job.tokens) - st.at + min(job.max_tokens, self.RESERVE_ANSWER))
        chunk = self._chunk_size(st)
        end = self._chunk_end(st, st.at, chunk)
        nxt = self._chunk_end(st, end, chunk) if end < len(job.tokens) else end
        images = [(p.at - st.at, p.nx, p.ny, self._picture_rows(p)) for p in job.pictures if p.at < end and p.at + p.nx * p.ny > st.at]
        st.logits = st.sess.prefill(job.tokens[st.at : end], ahead=job.tokens[end:nxt] or None, images=images)  # the next chunk's n-gram rows read meanwhile
        st.at = end
        if end in st.cuts:
            self._shelf(job).put("head", job.tokens[:end], st.sess.snapshot(apart=True), st.logits, st.mark, job.adapter_tag)  # its own rows: many conversations start from it
        if end == len(job.tokens):
            self._start(st)

    @staticmethod
    def _chunk_end(st: Stream, at: int, chunk: int | None = None) -> int:
        """Where the prompt chunk starting at `at` ends: a chunk's length, a cut, or the prompt's end."""
        step = st.sess.prefill_chunk if chunk is None else chunk
        return min([c for c in st.cuts if c > at] + [len(st.job.tokens), at + step])

    def _start(self, st: Stream) -> None:
        job = st.job
        if job.use_cache:
            self._shelf(job).put("prompt", job.tokens, st.sess.snapshot(), st.logits, st.mark, job.adapter_tag)
            if st.mark is None and self.disk is not None and not self.disk_on_unload and not job.guest and self.disk.wants(job.tokens, st.sess.nbytes(), adapter_tag=job.adapter_tag):
                self.disk.put(st.sess, st.logits)
        st.t_prompt = time.perf_counter()
        job.out.put(("start", {"prompt_tokens": len(job.tokens), "cached_tokens": st.cached, "head": job.head}))
        st.parser = ResponseParser(self.tok, job.thinking, job.tools, stream_tools=True)
        if job.state is not None:
            st.parser.state = job.state
        if st.parser.state != "reasoning":
            if job.fsm is not None:
                st.choose.fsm_active = True
            if job.force_after_think:
                st.choose.force_seq = list(job.force_after_think)
        st.needs_think_stop = (job.fsm is not None or bool(job.force_after_think)) and st.parser.state == "reasoning"
        # a request that may pause decodes without drafts: a kept draft cannot be taken back, and the pause must fall before its token
        st.base_draft = 0 if job.pause_entropy is not None else self.n_draft
        no_draft = st.choose.constrained or (st.choose.fsm_active and st.sess.dflash is None)
        st.lane = self.step.Lane(st.sess, st.choose, 0 if no_draft else st.base_draft)
        t = st.lane.start(st.logits)
        self._emit(st, t, (st.choose.rows(1) or [None])[0])

    # --- decoding ----------------------------------------------------------------------------

    def _round(self, streams: list[Stream]) -> None:
        live = []
        for st in streams:
            if st.job.cancel.is_set():
                self._finish(st, "cancelled")
            else:
                live.append(st)
        if not live:
            return
        for st in live:  # never draft past max_tokens, MAX_CONTEXT, thinking_budget, or non-DFlash FSM/forced constraints
            if st.choose.constrained or (st.choose.fsm_active and st.sess.dflash is None):
                st.lane.n_draft = 0
            else:
                cap = min(st.base_draft, max(0, st.job.max_tokens - len(st.generated) - 1), max(0, MAX_CONTEXT - st.sess.n_tokens - 3))
                if st.parser.state == "reasoning" and st.job.thinking_budget is not None:
                    cap = min(cap, max(0, st.job.thinking_budget - st.reasoning_n - 1))
                st.lane.n_draft = cap
        groups: dict[str | None, list[Stream]] = {}
        for st in live:
            groups.setdefault(st.job.adapter_tag, []).append(st)
        for grp in groups.values():
            use_draft = len(grp) <= self.DRAFT_LANES
            extra_stops = []
            if any(st.needs_think_stop for st in grp):
                extra_stops.append(self.tok.think_c)
            if any(st.job.no_parallel_tools and not st.parser.tool_calls for st in grp):
                extra_stops.append(self.tok.tool_c)
            stop_ids = (*self.tok.stop_ids, *extra_stops) if extra_stops else self.tok.stop_ids
            try:
                got = self.step.advance([st.lane for st in grp], stop_ids, draft=use_draft)
            except Exception as e:  # noqa: BLE001  (the sessions of a failed pass are not usable)
                self.log("".join(traceback.format_exception(e)).rstrip())
                for st in grp:
                    st.job.out.put(("error", 500, f"{type(e).__name__}: {e}"))
                    self._drop(st)
                continue
            for st, toks in zip(grp, got):
                st.rounds += 1
                st.lanes_seen += len(grp)
                st.row = len(toks) - 1
                rows = st.choose.rows(len(toks)) or [None] * len(toks)
                n_toks = len(toks)
                for idx, (t, row) in enumerate(zip(toks, rows)):
                    if self._emit(st, t, row, rem=n_toks - 1 - idx):
                        break

    def _entry(self, t: int | None, row: tuple, top: int) -> dict:
        """A token as OpenAI's `logprobs.content` holds it, with the entropy of the distribution it was drawn from; without
        a token, that distribution alone (a pause)."""
        def one(i: int, lp: float) -> dict:
            b = self.tok.token_bytes(i)
            return {"token": b.decode("utf-8", "replace"), "logprob": round(lp, 4), "bytes": list(b)}

        lp, ent, alts = row
        return {**(one(t, lp) if t is not None else {}), "entropy": round(ent, 4), "top_logprobs": [one(i, v) for i, v in alts[:top]]}

    def _emit(self, st: Stream, t: int, row: tuple | None = None, rem: int = 0) -> bool:
        """Pass one token to the request; True when that ended it. `row`: the token's `Chooser.rows` entry, if any.
        `rem`: tokens still to emit in this speculative pass after `t`, so `"context"` fires only on the boundary token."""
        job = st.job
        if (row is not None and job.pause_entropy is not None and row[1] >= job.pause_entropy and len(st.generated) >= job.pause_after
                and st.parser.state != "tool"):
            job.out.put(("pause", self._entry(None, row, st.choose.top)))  # `t` is not part of the turn: whoever goes on draws their own
            self._finish(st, "pause")
            return True
        st.generated.append(t)
        if row is not None and job.logprobs is not None:
            job.out.put(("logprob", self._entry(t, row, job.logprobs)))
        prev_state = st.parser.state
        if prev_state == "reasoning":
            st.reasoning_n += 1
        if st.choose.fsm_active and st.choose.fsm is not None and t not in self.tok.stop_ids:
            st.choose.fsm.advance(t)
        events = st.parser.feed(t)
        if prev_state == "reasoning" and st.parser.state == "content":
            st.needs_think_stop = False
            if st.choose.fsm is not None:
                st.choose.fsm_active = True
            if job.force_after_think:
                st.choose.force_seq = list(job.force_after_think)
        elif st.parser.state == "reasoning" and job.thinking_budget is not None and st.reasoning_n >= job.thinking_budget:
            if not st.choose.force_seq:
                st.choose.force_seq = [self.tok.think_c]
        if job.no_parallel_tools and len(st.parser.tool_calls) >= 1 and self.tok.tool_o not in st.choose.ban_tokens:
            st.choose.ban_tokens.add(self.tok.tool_o)
            st.choose.speculative = False
        if self._events(st, events):
            self._finish(st, "stop string")
            return True
        stop = ("stop" if t in self.tok.stop_ids else "max tokens" if len(st.generated) >= job.max_tokens else "cancelled" if job.cancel.is_set()
                else "context" if st.sess.n_tokens - rem + 2 >= MAX_CONTEXT else None)
        if stop is None:
            return False
        self._finish(st, stop)
        return True

    def _events(self, st: Stream, events) -> bool:
        """Pass the parser's events to the request, its content through the stop strings; True when one was found (the
        events after it are dropped)."""
        for ev in events:
            if st.stops is not None:
                if ev[0] == "content":
                    text, hit = st.stops.feed(ev[1])
                    if text:
                        st.job.out.put(("event", ("content", text)))
                    if hit:
                        return True
                    continue
                held = st.stops.flush()  # content held back goes out before what follows it
                if held:
                    st.job.out.put(("event", ("content", held)))
            st.job.out.put(("event", ev))
        return False

    def _finish(self, st: Stream, stop: str) -> None:
        job = st.job
        if stop != "stop string":
            self._events(st, st.parser.finish())
            held = st.stops.flush() if st.stops is not None else ""
            if held:
                job.out.put(("event", ("content", held)))
        t_end = time.perf_counter()
        info = {"prompt_tokens": len(job.tokens), "completion_tokens": len(st.generated), "cached_tokens": st.cached, "cache": st.how,
                "reasoning_tokens": st.reasoning_n, "prompt_seconds": st.t_prompt - st.t_start, "decode_seconds": t_end - st.t_prompt,
                "queue_seconds": st.queue_s, "stop": stop, "tool_calls": len(st.parser.tool_calls),
                "stop_sequence": st.stops.matched if (stop == "stop string" and st.stops is not None) else None,
                "drafted": st.lane.drafted, "accepted": st.lane.accepted,
                "batch": st.lanes_seen / st.rounds if st.rounds else 1.0}
        if self.metrics is not None:
            self.metrics.record_request(job, info)
        job.out.put(("done", info))
        self._drop(st)
        if stop == "stop" and job.use_cache and st.generated[-1] == self.tok.im_end:
            self._guard(st, self._keep_turn, job, st.sess, st.parser)
        elif stop in ("pause", "max tokens") and job.resumable and job.use_cache and st.choose.lg is not None:
            self._guard(st, self._keep_partial, st)

    def _keep_partial(self, st: Stream) -> None:
        """Keep the session of a turn that stopped part-way, with the logits that follow what it holds: at a pause that
        is the turn so far; at max_tokens the turn less its last token, which was chosen and never fed (or the turn)."""
        logits = st.choose.lg[st.row]
        mx.eval(logits)
        self._shelf(st.job).put("partial", list(st.sess.cache.tokens), st.sess, logits, st.job.mark, st.job.adapter_tag)

    def _keep_turn(self, job: Job, sess, parser: ResponseParser) -> None:
        """Keep the finished turn if a client sending it back would render exactly what the session holds."""
        tok = self.tok
        head = job.base - (1 if job.thinking else 2)  # the generation prompt ends "<think>" (or "<think></think>" with effort off)
        calls = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in parser.tool_calls]
        turn = self.enc.assistant_turn(job.before[0] + "".join(parser.reasoning), job.before[1] + "".join(parser.content), calls)
        expect = job.tokens[:head] + turn
        held = sess.cache.tokens + [tok.im_end] + self.nl
        if expect != held:
            return
        logits = sess.step([tok.im_end] + self.nl)[-1]
        self._shelf(job).put("turn", held, sess, logits, job.mark, job.adapter_tag)


# --------------------------------------------------------------------------- HTTP


class Reply:
    """Folds the parser's events into OpenAI's shapes: content, reasoning_content, tool_calls."""

    def __init__(self, raw: bool = False):
        self.raw = raw  # text as generated, outer whitespace included: a client that goes on from it needs every character
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: list[dict] = []
        self._active: dict[int, dict] = {}

    def feed(self, ev) -> dict:
        kind, val = ev
        if kind == "reasoning":
            self.reasoning.append(val)
            return {"reasoning_content": val}
        if kind == "content":
            self.content.append(val)
            return {"content": val}
        if kind == "tool_call_start":
            idx = val["index"]
            entry = {"index": idx, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "name": val["name"], "parts": []}
            self._active[idx] = entry
            return {"tool_calls": [{"index": idx, "id": entry["id"], "type": "function", "function": {"name": entry["name"], "arguments": ""}}]}
        if kind == "tool_call_delta":
            idx = val["index"]
            self._active[idx]["parts"].append(val["delta"])
            return {"tool_calls": [{"index": idx, "function": {"arguments": val["delta"]}}]}
        if kind == "tool_call_end":
            entry = self._active.pop(val["index"], None)
            if val["call"] is not None and entry is not None:
                self.calls.append({"index": entry["index"], "id": entry["id"], "type": "function",
                                   "function": {"name": entry["name"], "arguments": "".join(entry["parts"])}})
            elif val.get("raw"):
                self.content.append(val["raw"])
            return {}
        call = {"index": len(self.calls), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": val["name"], "arguments": json.dumps(val["arguments"], ensure_ascii=False)}}
        self.calls.append(call)
        return {"tool_calls": [call]}

    def message(self) -> dict:
        trim = (lambda s: s) if self.raw else str.strip
        msg: dict = {"role": "assistant", "content": trim("".join(self.content))}
        if self.reasoning:
            msg["reasoning_content"] = trim("".join(self.reasoning))
        if self.calls:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in self.calls]
            msg["content"] = msg["content"] or None
        return msg

    def finish_reason(self, stop: str) -> str:
        return "length" if stop in ("max tokens", "context") else "pause" if stop == "pause" else "tool_calls" if self.calls else "stop"


def usage_of(info: dict) -> tuple[dict, dict]:
    p, c, cached = info["prompt_tokens"], info["completion_tokens"], info["cached_tokens"]
    usage = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c, "prompt_tokens_details": {"cached_tokens": cached},
             "completion_tokens_details": {"reasoning_tokens": info["reasoning_tokens"]}}
    ps, ds = info["prompt_seconds"], info["decode_seconds"]
    timings = {"cache": info["cache"], "cache_n": cached, "prompt_n": p - cached, "prompt_ms": round(ps * 1e3, 1),
               "prompt_per_second": round((p - cached) / ps, 1) if ps > 0 else None, "predicted_n": c, "predicted_ms": round(ds * 1e3, 1),
               "predicted_per_second": round(c / ds, 1) if ds > 0 else None, "queue_ms": round(max(info["queue_seconds"], 0.0) * 1e3, 1),
               "draft_n": info["drafted"], "draft_n_accepted": info["accepted"], "batch": round(info["batch"], 2)}
    return usage, timings


class Metrics:
    """Process-lifetime observability counters & gauges for `GET /metrics` (survives --idle-unload reloads)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.started = time.monotonic()
        self.requests: dict[tuple[str, str, str], int] = {}  # (endpoint, class, status) -> count
        self.cache_hits: dict[str, int] = {}  # source -> count
        self.prompt_tokens = 0
        self.prompt_cached_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.draft_tokens = 0
        self.draft_accepted_tokens = 0
        self.prompt_seconds = 0.0
        self.decode_seconds = 0.0
        self.queue_seconds = 0.0
        self.shelf_evictions = {"host": 0, "guest": 0, "pool": 0}
        self.disk_reads = 0
        self.disk_writes = 0
        self.disk_evictions = 0
        self.x16_overflows = 0
        self.model_loads = 0
        self.model_unloads = 0

    @staticmethod
    def _cls(guest) -> str:
        return "pool" if guest == "pool" else "guest" if guest else "host"

    def record_request(self, job: Job, info: dict) -> None:
        stop = info["stop"]
        status = ("length" if stop in ("max tokens", "context") else "pause" if stop == "pause" else "cancelled" if stop == "cancelled"
                  else "tool_calls" if info.get("tool_calls") else "stop")
        key = (job.endpoint, self._cls(job.guest), status)
        src = info.get("cache") or "none"
        with self._lock:
            self.requests[key] = self.requests.get(key, 0) + 1
            self.cache_hits[src] = self.cache_hits.get(src, 0) + 1
            self.prompt_tokens += info["prompt_tokens"]
            self.prompt_cached_tokens += info["cached_tokens"]
            self.completion_tokens += info["completion_tokens"]
            self.reasoning_tokens += info["reasoning_tokens"]
            self.draft_tokens += info["drafted"]
            self.draft_accepted_tokens += info["accepted"]
            self.prompt_seconds += max(0.0, info["prompt_seconds"])
            self.decode_seconds += max(0.0, info["decode_seconds"])
            self.queue_seconds += max(0.0, info["queue_seconds"])

    def record_error(self, endpoint: str, guest) -> None:
        key = (endpoint, self._cls(guest), "error")
        with self._lock:
            self.requests[key] = self.requests.get(key, 0) + 1

    def record_load(self) -> None:
        with self._lock:
            self.model_loads += 1

    def record_unload(self) -> None:
        with self._lock:
            self.model_unloads += 1

    def fold_engine(self, engine: Engine, app: "App | None" = None) -> None:
        """Atomically fold live engine subcomponent counters into process totals before teardown on idle unload."""
        with self._lock:
            self.shelf_evictions["host"] += engine.shelf.evictions
            self.shelf_evictions["guest"] += engine.guest_shelf.evictions
            self.shelf_evictions["pool"] += engine.pool_shelf.evictions
            if engine.disk is not None:
                self.disk_reads += engine.disk.reads
                self.disk_writes += engine.disk.writes
                self.disk_evictions += engine.disk.evictions
            self.x16_overflows += getattr(engine.stepper, "x16_overflows", 0)
            if app is not None:
                app._unloading_engine = None

    def snapshot(self, app: "App") -> dict:
        with self._lock:
            engine = app.engine
            live_eng = engine or getattr(app, "_unloading_engine", None)
            reqs = dict(self.requests)
            chits = dict(self.cache_hits)
            p_tok, c_tok = self.prompt_tokens, self.prompt_cached_tokens
            comp_tok, reas_tok = self.completion_tokens, self.reasoning_tokens
            d_tok, d_acc = self.draft_tokens, self.draft_accepted_tokens
            p_s, d_s, q_s = self.prompt_seconds, self.decode_seconds, self.queue_seconds
            evict = dict(self.shelf_evictions)
            d_reads, d_writes, d_evict = self.disk_reads, self.disk_writes, self.disk_evictions
            x16_ovf = self.x16_overflows
            loads, unloads = self.model_loads, self.model_unloads
            if live_eng is not None:
                evict["host"] += live_eng.shelf.evictions
                evict["guest"] += live_eng.guest_shelf.evictions
                evict["pool"] += live_eng.pool_shelf.evictions
                if live_eng.disk is not None:
                    d_reads += live_eng.disk.reads
                    d_writes += live_eng.disk.writes
                    d_evict += live_eng.disk.evictions
                x16_ovf += getattr(live_eng.stepper, "x16_overflows", 0)
        if engine is not None:
            h = engine.health
            state = "ready"
            mem = h["memory"]
            in_flight_guest = h["guests"]["in_flight"]
            in_flight_pool = h["pool"]["in_flight"] if "pool" in h else 0
            in_flight_host = max(0, h["in_flight"] - in_flight_guest - in_flight_pool)
            waiting_guest = h["guests"]["waiting"]
            waiting_pool = h["pool"]["waiting"] if "pool" in h else 0
            waiting_host = max(0, h["waiting"] - waiting_guest - waiting_pool)
            reading, decoding = h["reading"], h["decoding"]
            shelf_sessions = {"host": h["kept_sessions"], "guest": h["guests"]["kept"],
                              "pool": h["pool"]["kept"] if "pool" in h else 0}
            shelf_bytes = {"host": h.get("kept_bytes", 0), "guest": h["guests"]["kept_bytes"],
                           "pool": h["pool"]["kept_bytes"] if "pool" in h else 0}
            disk = h["disk"] or {"sessions": 0, "bytes": 0}
        else:
            state = app.state
            mem = app.memory
            in_flight_host = in_flight_guest = in_flight_pool = 0
            waiting_host, waiting_guest, waiting_pool = app.inbox.qsize(), 0, 0
            reading = decoding = 0
            shelf_sessions = {"host": 0, "guest": 0, "pool": 0}
            shelf_bytes = {"host": 0, "guest": 0, "pool": 0}
            disk = {"sessions": 0, "bytes": 0}
        return {
            "state": state,
            "uptime_seconds": round(time.monotonic() - self.started, 3),
            "requests": [{"endpoint": e, "class": c, "status": s, "count": n} for (e, c, s), n in sorted(reqs.items())],
            "tokens": {"prompt": p_tok, "prompt_cached": c_tok, "prompt_evaluated": max(0, p_tok - c_tok),
                       "completion": comp_tok, "reasoning": reas_tok},
            "draft": {"tokens": d_tok, "accepted": d_acc, "acceptance_rate": round(d_acc / d_tok, 4) if d_tok else 0.0},
            "seconds": {"prompt": round(p_s, 6), "decode": round(d_s, 6), "queue": round(q_s, 6)},
            "cache": {"hits": chits, "shelf_sessions": shelf_sessions, "shelf_bytes": shelf_bytes,
                      "shelf_evictions": evict,
                      "disk": {"sessions": disk["sessions"], "bytes": disk["bytes"],
                               "reads": d_reads, "writes": d_writes, "evictions": d_evict}},
            "in_flight": {"host": in_flight_host, "guest": in_flight_guest, "pool": in_flight_pool,
                          "reading": reading, "decoding": decoding},
            "waiting": {"host": waiting_host, "guest": waiting_guest, "pool": waiting_pool},
            "memory": mem,
            "x16_overflows": x16_ovf,
            "model": {"loads": loads, "unloads": unloads},
        }

    def to_prometheus(self, app: "App") -> str:
        s = self.snapshot(app)
        lines: list[str] = []

        def metric(name: str, kind: str, help_text: str, samples: list[tuple[dict[str, str] | None, int | float]]) -> None:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {kind}")
            for labels, val in samples:
                if labels:
                    lbl = ",".join(f'{k}="{v}"' for k, v in labels.items())
                    lines.append(f"{name}{{{lbl}}} {val}")
                else:
                    lines.append(f"{name} {val}")

        metric("qwen4_up", "gauge", "Whether the qwen4 HTTP server is running.", [(None, 1)])
        metric("qwen4_state_info", "gauge", "Current model lifecycle state.",
               [({"state": st}, 1 if s["state"] == st else 0) for st in ("unloaded", "loading", "ready", "unloading")])
        metric("qwen4_uptime_seconds", "gauge", "Process uptime in seconds.", [(None, s["uptime_seconds"])])
        req_samples = [({"endpoint": r["endpoint"], "class": r["class"], "status": r["status"]}, r["count"]) for r in s["requests"]]
        if req_samples:
            metric("qwen4_requests_total", "counter", "Completed requests by endpoint, class, and status.", req_samples)
        metric("qwen4_prompt_tokens_total", "counter", "Total prompt tokens received.", [(None, s["tokens"]["prompt"])])
        metric("qwen4_prompt_cached_tokens_total", "counter", "Total prompt tokens served from prefix cache.", [(None, s["tokens"]["prompt_cached"])])
        metric("qwen4_prompt_evaluated_tokens_total", "counter", "Total prompt tokens freshly evaluated.", [(None, s["tokens"]["prompt_evaluated"])])
        metric("qwen4_completion_tokens_total", "counter", "Total completion tokens generated.", [(None, s["tokens"]["completion"])])
        metric("qwen4_reasoning_tokens_total", "counter", "Total reasoning tokens generated.", [(None, s["tokens"]["reasoning"])])
        metric("qwen4_draft_tokens_total", "counter", "Total speculative draft tokens proposed.", [(None, s["draft"]["tokens"])])
        metric("qwen4_draft_accepted_tokens_total", "counter", "Total speculative draft tokens accepted.", [(None, s["draft"]["accepted"])])
        metric("qwen4_prompt_seconds_total", "counter", "Cumulative prompt prefill seconds.", [(None, s["seconds"]["prompt"])])
        metric("qwen4_decode_seconds_total", "counter", "Cumulative decode seconds.", [(None, s["seconds"]["decode"])])
        metric("qwen4_queue_seconds_total", "counter", "Cumulative request queue wait seconds.", [(None, s["seconds"]["queue"])])
        hit_samples = [({"source": k}, v) for k, v in sorted(s["cache"]["hits"].items())]
        if hit_samples:
            metric("qwen4_cache_hits_total", "counter", "Prompt cache lookup outcomes by source.", hit_samples)
        metric("qwen4_shelf_evictions_total", "counter", "In-memory prefix shelf evictions by class.",
               [({"class": c}, s["cache"]["shelf_evictions"][c]) for c in ("host", "guest", "pool")])
        metric("qwen4_disk_cache_reads_total", "counter", "Sessions loaded from disk cache.", [(None, s["cache"]["disk"]["reads"])])
        metric("qwen4_disk_cache_writes_total", "counter", "Sessions written to disk cache.", [(None, s["cache"]["disk"]["writes"])])
        metric("qwen4_disk_cache_evictions_total", "counter", "Sessions evicted from disk cache.", [(None, s["cache"]["disk"]["evictions"])])
        metric("qwen4_x16_overflows_total", "counter", "Float16 prefill chunk overflow fallbacks.", [(None, s["x16_overflows"])])
        metric("qwen4_model_loads_total", "counter", "Total model loads.", [(None, s["model"]["loads"])])
        metric("qwen4_model_unloads_total", "counter", "Total model unloads.", [(None, s["model"]["unloads"])])
        metric("qwen4_requests_in_flight", "gauge", "Requests currently in flight by class.",
               [({"class": c}, s["in_flight"][c]) for c in ("host", "guest", "pool")])
        metric("qwen4_requests_reading", "gauge", "Requests currently prefilling prompts.", [(None, s["in_flight"]["reading"])])
        metric("qwen4_requests_decoding", "gauge", "Requests currently decoding tokens.", [(None, s["in_flight"]["decoding"])])
        metric("qwen4_requests_waiting", "gauge", "Requests queued waiting for a slot by class.",
               [({"class": c}, s["waiting"][c]) for c in ("host", "guest", "pool")])
        metric("qwen4_shelf_sessions", "gauge", "Kept sessions in memory shelf by class.",
               [({"class": c}, s["cache"]["shelf_sessions"][c]) for c in ("host", "guest", "pool")])
        metric("qwen4_shelf_bytes", "gauge", "Bytes held in memory shelf by class.",
               [({"class": c}, s["cache"]["shelf_bytes"][c]) for c in ("host", "guest", "pool")])
        metric("qwen4_disk_cache_sessions", "gauge", "Kept sessions on disk.", [(None, s["cache"]["disk"]["sessions"])])
        metric("qwen4_disk_cache_bytes", "gauge", "Bytes held in disk cache.", [(None, s["cache"]["disk"]["bytes"])])
        mem_samples = [({"kind": k}, v) for k, v in sorted(s["memory"].items()) if v is not None]
        if mem_samples:
            metric("qwen4_memory_bytes", "gauge", "MLX GPU memory usage in bytes.", mem_samples)
        return "\n".join(lines) + "\n"


def _anthropic_to_openai(body: dict, default_effort: str | None) -> tuple[dict, dict]:
    """Translate an Anthropic `/v1/messages` request body into an internal OpenAI body + Anthropic metadata."""
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= MAX_CONTEXT:
        raise BadRequest(f"`max_tokens` is required and must be an integer in [1, {MAX_CONTEXT}]")
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise BadRequest("`messages` must be a non-empty list")

    had_cc = False

    def note_cc(obj) -> None:
        nonlocal had_cc
        if isinstance(obj, dict) and obj.get("cache_control") is not None:
            had_cc = True

    def convert_image_block(b: dict) -> dict:
        src = b.get("source")
        if not isinstance(src, dict):
            raise BadRequest("Anthropic image block requires a `source` object")
        st = src.get("type")
        if st != "base64":
            raise BadRequest("only base64 image sources are supported (the server does not fetch URLs)")
        mt, data = src.get("media_type"), src.get("data")
        if not isinstance(mt, str) or not mt.startswith("image/") or not isinstance(data, str):
            raise BadRequest("Anthropic base64 image requires `media_type` (`image/...`) and string `data`")
        return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{data}"}}

    messages: list[dict] = []

    # Top-level `system`
    sys_raw = body.get("system")
    if sys_raw is not None:
        if isinstance(sys_raw, str):
            if sys_raw:
                messages.append({"role": "system", "content": sys_raw})
        elif isinstance(sys_raw, list):
            parts = []
            for blk in sys_raw:
                if not isinstance(blk, dict) or blk.get("type") != "text" or not isinstance(blk.get("text"), str):
                    raise BadRequest("`system` blocks must be `{type: \"text\", text: str}`")
                note_cc(blk)
                parts.append(blk["text"])
            if parts:
                messages.append({"role": "system", "content": "\n\n".join(parts)})
        else:
            raise BadRequest("`system` must be a string or a list of text blocks")

    # Messages
    for m in raw_msgs:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise BadRequest("each message must be an object with role `user` or `assistant`")
        role = m["role"]
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise BadRequest("message `content` must be a string or a list of content blocks")
        if role == "user":
            tool_msgs: list[dict] = []
            user_parts: list[dict] = []
            for blk in content:
                if not isinstance(blk, dict):
                    raise BadRequest("content block must be an object")
                note_cc(blk)
                bt = blk.get("type")
                if bt == "text":
                    if not isinstance(blk.get("text"), str):
                        raise BadRequest("text block requires string `text`")
                    user_parts.append({"type": "text", "text": blk["text"]})
                elif bt == "image":
                    user_parts.append(convert_image_block(blk))
                elif bt == "tool_result":
                    tid = blk.get("tool_use_id")
                    if not isinstance(tid, str) or not tid:
                        raise BadRequest("tool_result block requires non-empty `tool_use_id`")
                    rc = blk.get("content")
                    is_err = bool(blk.get("is_error"))
                    if rc is None:
                        t_content: object = "[tool error]" if is_err else ""
                    elif isinstance(rc, str):
                        t_content = f"[error] {rc}" if (is_err and not rc.startswith("[error]")) else (rc or ("[tool error]" if is_err else ""))
                    elif isinstance(rc, list):
                        t_parts = []
                        for sub in rc:
                            if not isinstance(sub, dict):
                                raise BadRequest("tool_result content item must be an object")
                            note_cc(sub)
                            st = sub.get("type")
                            if st == "text" and isinstance(sub.get("text"), str):
                                t_parts.append({"type": "text", "text": sub["text"]})
                            elif st == "image":
                                t_parts.append(convert_image_block(sub))
                            else:
                                raise BadRequest(f"unsupported tool_result content block type {st!r}")
                        if is_err:
                            t_parts.insert(0, {"type": "text", "text": "[error] "})
                        t_content = t_parts if t_parts else ("[tool error]" if is_err else "")
                    else:
                        raise BadRequest("tool_result `content` must be a string or block list")
                    tool_msgs.append({"role": "tool", "tool_call_id": tid, "content": t_content})
                else:
                    raise BadRequest(f"unsupported user content block type {bt!r}")
            messages.extend(tool_msgs)
            if user_parts:
                messages.append({"role": "user", "content": user_parts})
            elif not tool_msgs:
                messages.append({"role": "user", "content": ""})
        else:  # assistant
            think_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            for blk in content:
                if not isinstance(blk, dict):
                    raise BadRequest("content block must be an object")
                note_cc(blk)
                bt = blk.get("type")
                if bt == "thinking":
                    if isinstance(blk.get("thinking"), str):
                        think_parts.append(blk["thinking"])
                elif bt == "redacted_thinking":
                    pass
                elif bt == "text":
                    if not isinstance(blk.get("text"), str):
                        raise BadRequest("text block requires string `text`")
                    text_parts.append(blk["text"])
                elif bt == "tool_use":
                    tid, name, inp = blk.get("id"), blk.get("name"), blk.get("input")
                    if not isinstance(tid, str) or not isinstance(name, str) or not isinstance(inp, dict):
                        raise BadRequest("tool_use block requires string `id`, string `name`, and object `input`")
                    tool_calls.append({"id": tid, "type": "function",
                                       "function": {"name": name, "arguments": json.dumps(inp, ensure_ascii=False)}})
                else:
                    raise BadRequest(f"unsupported assistant content block type {bt!r}")
            amsg: dict = {"role": "assistant", "content": "".join(text_parts) if text_parts else (None if (tool_calls or think_parts) else "")}
            if think_parts:
                amsg["reasoning_content"] = "".join(think_parts)
            if tool_calls:
                amsg["tool_calls"] = tool_calls
            messages.append(amsg)

    # Anthropic assistant prefill -> continue_final_message
    continue_final = len(messages) > 1 and messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls")

    # Thinking config
    thinking_cfg = body.get("thinking")
    out_cfg = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
    out_effort = out_cfg.get("effort")
    thinking_budget: int | None = None
    if thinking_cfg is None:
        reasoning_effort = out_effort if out_effort is not None else default_effort
    elif isinstance(thinking_cfg, dict):
        tt = thinking_cfg.get("type")
        if tt == "disabled":
            reasoning_effort = "off"
        elif tt == "adaptive":
            reasoning_effort = out_effort or default_effort or "high"
        elif tt == "enabled":
            reasoning_effort = out_effort or "high"
            btok = thinking_cfg.get("budget_tokens")
            if btok is not None:
                if isinstance(btok, bool) or not isinstance(btok, int) or not 1 <= btok < max_tokens:
                    raise BadRequest("`thinking.budget_tokens` must be an integer in [1, max_tokens - 1]")
                thinking_budget = btok
        else:
            raise BadRequest(f"unsupported `thinking.type`: {tt!r}")
    else:
        raise BadRequest("`thinking` must be an object")

    # Tools
    oa_tools = None
    if body.get("tools") is not None:
        if not isinstance(body["tools"], list):
            raise BadRequest("`tools` must be a list")
        oa_tools = []
        for t in body["tools"]:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                raise BadRequest("each tool must be an object with string `name`")
            note_cc(t)
            fn: dict = {"name": t["name"]}
            if isinstance(t.get("description"), str):
                fn["description"] = t["description"]
            if isinstance(t.get("input_schema"), dict):
                fn["parameters"] = t["input_schema"]
            oa_tools.append({"type": "function", "function": fn})

    # Tool choice
    oa_tool_choice = None
    no_parallel = False
    tc = body.get("tool_choice")
    if tc is not None:
        if not isinstance(tc, dict):
            raise BadRequest("Anthropic `tool_choice` must be an object")
        no_parallel = bool(tc.get("disable_parallel_tool_use"))
        tct = tc.get("type")
        if tct == "auto":
            oa_tool_choice = "auto"
        elif tct == "none":
            oa_tool_choice = "none"
        elif tct == "any":
            oa_tool_choice = "required"
        elif tct == "tool":
            if not isinstance(tc.get("name"), str) or not tc["name"]:
                raise BadRequest("`tool_choice` with type `tool` requires string `name`")
            oa_tool_choice = {"type": "function", "function": {"name": tc["name"]}}
        else:
            raise BadRequest(f"unsupported `tool_choice.type`: {tct!r}")

    oa: dict = {
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": bool(body.get("stream")),
        "continue_final_message": continue_final,
    }
    if reasoning_effort is not None:
        oa["reasoning_effort"] = reasoning_effort
    if oa_tools is not None:
        oa["tools"] = oa_tools
    if oa_tool_choice is not None:
        oa["tool_choice"] = oa_tool_choice
    if no_parallel:
        oa["parallel_tool_calls"] = False
    if body.get("stop_sequences") is not None:
        oa["stop"] = body["stop_sequences"]
    for k in ("temperature", "top_p", "top_k", "seed", "cache_prompt", "model", "lora"):
        if body.get(k) is not None:
            oa[k] = body[k]
    meta = {"had_cache_control": had_cc, "thinking_budget": thinking_budget}
    return oa, meta


def _anthropic_usage(prompt_tokens: int, cached_tokens: int, head: int, use_cache: bool, had_cc: bool, output_tokens: int = 0) -> dict:
    cache_read = cached_tokens
    if use_cache and had_cc:
        cache_create = max(0, head - cached_tokens) if head > cached_tokens else (max(0, prompt_tokens - cached_tokens) if head == 0 else 0)
    else:
        cache_create = 0
    inp = max(0, prompt_tokens - cache_read - cache_create)
    return {
        "input_tokens": inp,
        "cache_creation_input_tokens": cache_create,
        "cache_read_input_tokens": cache_read,
        "output_tokens": output_tokens,
    }


class App:
    def __init__(self, tok: Qwen4Tokenizer, model_id: str, max_tokens: int, effort: str | None, api_key: str | None, log,
                 vision: bool = False, image_rows: int = 4096, image_min_rows: int = 8, voices=None, lora_dir=None,
                 static_lora: bool = False):
        from .lora import LoraRegistry

        self.voices = Path(voices) if voices else None  # where `surgery.voice` names a file
        self.loras = LoraRegistry(root=lora_dir)
        self.static_lora = static_lora
        self.ctl: queue.Queue = queue.Queue()
        self._surgeries: OrderedDict[str, object] = OrderedDict()
        self._surgery_lock = threading.Lock()
        self._vocab = None
        self._vocab_lock = threading.Lock()
        self.metrics = Metrics()
        self.vision, self.image_rows, self.image_min_rows = vision, image_rows, image_min_rows  # whether messages may hold images, and row bounds
        self.tok = tok
        self.model_id, self.max_tokens, self.effort, self.api_key, self.log = model_id, max_tokens, effort, api_key, log
        self.engine: Engine | None = None
        self._unloading_engine: Engine | None = None
        self.state, self.memory = "loading", memory()  # what /health says while there is no engine
        self.inbox: queue.Queue = queue.Queue()  # outlives an engine: requests wait here while the model loads
        self.started = int(time.time())
        self.lazy = False

    def resolve_lora(self, body: dict) -> tuple[str | None, str | None, object | None, str]:
        """Resolve per-request runtime adapter from `model: "<model_id>:<adapter>"` and/or `lora: "<adapter>"`."""
        explicit = body.get("lora")
        if explicit is not None and not isinstance(explicit, str):
            raise BadRequest("`lora` must be a string adapter name")
        model_str = body.get("model")
        prefix_s = self.model_id + ":"
        from_model = model_str[len(prefix_s) :] if (isinstance(model_str, str) and model_str.startswith(prefix_s)) else None
        if explicit is not None and from_model is not None and explicit != from_model:
            raise BadRequest(f"conflicting adapter selection: `model` selects {from_model!r} but `lora` selects {explicit!r}")
        name = explicit if explicit is not None else from_model
        if name is None:
            return None, None, None, self.model_id
        if not name:
            raise BadRequest("adapter name cannot be empty")
        spec = self.loras.get_spec(name)
        if spec is None:
            have = self.loras.names()
            raise BadRequest(f"unknown adapter {name!r}" + (f"; available: {', '.join(have)}" if have else " (no runtime adapters loaded)"))
        return name, spec.tag, self.loras.get(name), f"{self.model_id}:{name}"

    def ctl_call(self, op: str, payload: dict, timeout: float = 30.0) -> tuple[int, dict]:
        """Execute a host-only runtime LoRA admin op safely on the Engine thread (or directly while unloaded)."""
        if self.static_lora and op == "lora_load":
            raise BadRequest("cannot hot-load runtime LoRA adapters when server was started with static --lora", 409)
        if self.engine is not None:
            ctl = _Ctl(op, payload)
            self.ctl.put(ctl)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if ctl.done.wait(timeout=0.1):
                    if ctl.error is not None:
                        raise BadRequest(ctl.error[1], ctl.error[0])
                    return 200, ctl.result
                if self.engine is None:
                    if ctl.try_claim():
                        break
            else:
                if not ctl.try_claim():
                    raise BadRequest("timed out waiting for engine to complete adapter operation", 504)
                raise BadRequest("timed out waiting for engine to complete adapter operation", 504)
        # Unloaded / loading / spilling fallback: atomic metadata update (materialized & purged before Engine resumes)
        if op == "lora_load":
            spec = payload["spec"]
            replace = bool(payload.get("replace", False))
            try:
                self.loras.install(spec, runtime=None, replace=replace)
            except FileExistsError as e:
                raise BadRequest(str(e), 409) from None
            return 200, self.loras.info_of(spec.name, self.model_id)
        if op == "lora_delete":
            name = payload["name"]
            old, _ = self.loras.remove(name, record_purge=True)
            if old is None:
                raise BadRequest(f"no such adapter: {name!r}", 404)
            return 200, {"deleted": name, "tag": old.tag, "purged_sessions": 0}
        raise BadRequest(f"unknown control op: {op}", 400)

    def vocab_index(self):
        """Lazily build and cache `json_fsm.VocabIndex` on first constrained JSON request."""
        if self._vocab is None:
            with self._vocab_lock:
                if self._vocab is None:
                    from .json_fsm import VocabIndex

                    self._vocab = VocabIndex(self.tok)
        return self._vocab

    def _picture(self, part: dict, at: int) -> Picture:
        """An image part's picture, sized as the encoder reads it."""
        from .vision import decode, sized

        url = part["url"]
        if not url.startswith("data:") or "," not in url:
            raise BadRequest("an image must be a data: URL (base64); this server fetches nothing")
        try:
            head, data = url.split(",", 1)
            px = sized(decode(base64.b64decode(data, validate=False) if head.endswith(";base64") else data.encode()),
                       min_rows=self.image_min_rows, max_rows=self.image_rows)
        except BadRequest:
            raise
        except Exception as e:  # noqa: BLE001  (whatever the decoder makes of bad bytes)
            raise BadRequest(f"could not read an image: {type(e).__name__}: {e}") from None
        digest = hashlib.sha256(np.array(px.shape, dtype=np.int64).tobytes() + px.tobytes()).digest()
        return Picture(at, px.shape[1] // 32, px.shape[0] // 32, digest, px)

    def _message(self, m) -> dict:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise BadRequest("every message must be an object with a `role`")
        out = {k: m[k] for k in ("role", "content", "name", "tool_calls", "tool_call_id", "reasoning_content", "reasoning") if m.get(k) is not None}
        content = out.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                kind = part.get("type", "text") if isinstance(part, dict) else "text" if isinstance(part, str) else None
                if kind in ("image_url", "input_image") and self.vision and out["role"] != "assistant":
                    url = part.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    if not isinstance(url, str):
                        raise BadRequest("an image part needs `image_url.url`")
                    parts.append({"type": "image_url", "url": url})
                    continue
                if kind not in ("text", "input_text"):
                    raise BadRequest(f"unsupported content part {kind!r}: this server takes text{' and images (image_url)' if self.vision else ' only'}")
                parts.append(part if isinstance(part, str) else {"type": "text", "text": part.get("text", "")})
            out["content"] = parts
        elif content is not None and not isinstance(content, str):
            raise BadRequest("message `content` must be a string or a list of text parts")
        for tc in out.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise BadRequest("every tool call needs `function.name`")
        return out

    def surgery(self, spec) -> tuple[object, str]:
        """The `surgery` of a request as a `Surgery` and the mark that names it (the voice file's time in it: a voice
        calibrated again is another surgery)."""
        from .surgery import Surgery

        if not isinstance(spec, dict) or set(spec) - {"voice", "layer", "strength", "streams", "ple_gain"}:
            raise BadRequest("`surgery` must be an object of `voice`, `layer`, `strength`, `streams`, `ple_gain`")

        def number(name, default, lo, hi):
            v = spec.get(name, default)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise BadRequest(f"`surgery.{name}` must be a number in [{lo}, {hi}]")
            return float(v)

        cfg_layers, hc = 40, 4
        strength, gain = number("strength", 1.0, -8, 8), number("ple_gain", 1.0, 0, 4)
        layers = spec.get("layer", 27)
        layers = layers if isinstance(layers, list) else [layers]
        streams = spec.get("streams", list(range(hc)))
        if not layers or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < cfg_layers for i in layers):
            raise BadRequest(f"`surgery.layer` must be a layer, 0 to {cfg_layers - 1}, or a list of them")
        if not isinstance(streams, list) or not streams or any(isinstance(h, bool) or not isinstance(h, int) or not 0 <= h < hc for h in streams):
            raise BadRequest(f"`surgery.streams` must be a list of streams, 0 to {hc - 1}")
        voice, path = spec.get("voice"), None
        if voice is not None:
            if not isinstance(voice, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", voice):
                raise BadRequest("`surgery.voice` must be a name of letters, digits, - and _")
            path = self.voices / f"{voice}.npz" if self.voices else None
            if path is None or not path.is_file():
                have = sorted(p.stem for p in self.voices.glob("*.npz")) if self.voices and self.voices.is_dir() else []
                raise BadRequest(f"no voice {voice!r}" + (f"; there are: {', '.join(have)}" if have else " (the server has no --voices directory, or it is empty)"))
        mark = json.dumps([voice, path.stat().st_mtime_ns if path else 0, sorted(set(layers)), strength, sorted(set(streams)), gain])
        with self._surgery_lock:
            got = self._surgeries.get(mark)
            if got is not None:
                self._surgeries.move_to_end(mark)
        if got is None:
            steer = None
            if path is not None and strength:
                with np.load(path) as z:
                    v = z["steer"]
                if v.shape != (cfg_layers, hc, v.shape[-1]):
                    raise BadRequest(f"voice {voice!r} is not of this model")
                steer = np.zeros_like(v, dtype=np.float32)
                for i in set(layers):
                    steer[i, sorted(set(streams))] = strength * v[i, sorted(set(streams))]
            built = Surgery(steer=steer, ple_gain=gain)
            with self._surgery_lock:
                got = self._surgeries.get(mark)
                if got is None:
                    got = self._surgeries[mark] = built
                    while len(self._surgeries) > 8:
                        self._surgeries.popitem(last=False)
                else:
                    self._surgeries.move_to_end(mark)
        return got, mark

    def job(self, body, guest: bool = False) -> Job:
        if not isinstance(body, dict):
            raise BadRequest("the request body must be a JSON object")
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise BadRequest("`messages` must be a non-empty list")
        if body.get("n") not in (None, 1):
            raise BadRequest("only n = 1 is supported")
        messages = [self._message(m) for m in body["messages"]]
        kwargs = body.get("chat_template_kwargs") or {}
        try:
            effort = normalize_effort(body.get("reasoning_effort", self.effort), kwargs.get("enable_thinking"))
        except ValueError as e:
            raise BadRequest(str(e)) from None
        thinking = effort != "off"
        base = SAMPLING_THINKING if thinking else SAMPLING_DIRECT

        def num(name, default, lo, hi, kind=float):
            v = body.get(name)
            if v is None:
                return default
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise BadRequest(f"`{name}` must be a number in [{lo}, {hi}]")
            return kind(v)

        sampling = Sampling(num("temperature", base.temperature, 0, 100), num("top_p", base.top_p, 0, 1), num("top_k", base.top_k, 0, 1 << 20, int),
                            num("min_p", base.min_p, 0, 1), num("presence_penalty", 0.0, -2, 2), num("frequency_penalty", 0.0, -2, 2))
        if sampling.top_p <= 0:
            raise BadRequest("`top_p` must be above 0")
        max_tokens = num("max_completion_tokens", None, 1, MAX_CONTEXT, int) or num("max_tokens", None, 1, MAX_CONTEXT, int) or self.max_tokens
        seed = num("seed", None, -(1 << 63), 1 << 64, int)
        from .model import image_ids

        pictures: dict[int, Picture] = {}  # by the image's position: the encoder deep-copies the messages, so the
        # head encoding meets new part objects (an id() key registered the same image twice whenever it was not in
        # the last message, and prefill's rows then covered T + the image's rows: the assert in Model.__call__ fired)

        def image(part: dict, at: int) -> list[int]:
            pic = pictures.get(at)
            if pic is None:
                pic = pictures[at] = self._picture(part, at)
            return image_ids(pic.digest, pic.nx * pic.ny)

        def flag(name):
            v = body.get(name)
            if v is not None and not isinstance(v, bool):
                raise BadRequest(f"`{name}` must be true or false")
            return bool(v)

        logprobs = num("top_logprobs", 0, 0, 8, int) if flag("logprobs") else None
        pause_entropy = num("pause_entropy", None, 0, 100)
        pause_after = num("pause_after", 1, 1, MAX_CONTEXT, int)
        resumable = flag("resumable") or pause_entropy is not None
        unfinished = None  # the assistant's unfinished turn that the reply goes on from
        if flag("continue_final_message"):
            unfinished = messages.pop()
            if unfinished["role"] != "assistant" or unfinished.get("tool_calls") or not messages:
                raise BadRequest("`continue_final_message` needs a last message from the assistant, without tool calls, after at least one other")
        enc = ChatEncoder(self.tok)  # its own: requests are parsed on several threads, and an encoder holds the callback
        preserve = kwargs.get("preserve_thinking", True) is not False
        try:
            tokens = enc.encode(messages, body.get("tools") or None, reasoning_effort=effort, preserve_thinking=preserve, image=image)
        except (ValueError, TypeError, KeyError) as e:
            raise BadRequest(f"could not encode the conversation: {e}") from None
        base, state, before = len(tokens), None, ("", "")
        if unfinished is not None:
            # as generated, character for character (a turn in history has its outer whitespace trimmed; this one is still open)
            reasoning = _reasoning_text(unfinished.get("reasoning_content", unfinished.get("reasoning")))
            content = unfinished.get("content")
            if isinstance(content, list):
                content = "".join(p if isinstance(p, str) else p.get("text", "") for p in content)
            if reasoning and not thinking:
                raise BadRequest("the unfinished message has reasoning, and reasoning is off for this request")
            tokens = tokens + self.tok.encode(reasoning)
            state = "reasoning" if thinking else "content"
            if content is not None:  # the reasoning is closed (an empty string says so too)
                tokens = tokens + ([self.tok.think_c] if thinking else []) + self.tok.encode(content)
                state = "content"
            before = (reasoning, content or "")
        if len(tokens) >= MAX_CONTEXT:
            raise BadRequest(f"the prompt is {len(tokens)} tokens; the context is {MAX_CONTEXT}")
        pics = sorted(pictures.values(), key=lambda p: p.at)  # what the whole prompt registered: the head encoding below must not add to it
        head = base if unfinished is not None and base < len(tokens) else 0
        # Unless taking the last message away reorders the tool results before it or changes which assistant turns keep
        # their reasoning, every other message renders as in the whole prompt (a message's tokens depend only on it and
        # where it starts), so the head ends where the last message starts: at the last <|im_start|> but the generation
        # prompt's (no message text or image holds one). Found so instead of encoding the head again (23 ms at 150k
        # tokens, before the first token); otherwise encoded and compared, as before.
        last_starts = (unfinished is None and len(messages) > 1 and (preserve or messages[-1]["role"] != "user")
                       and all(a is b for a, b in zip(_reorder_tool_results(messages[:-1]), _reorder_tool_results(messages))))
        if unfinished is None and len(messages) > 1 and not last_starts:
            try:
                h = enc.encode(messages[:-1], body.get("tools") or None, add_generation_prompt=False, reasoning_effort=effort,
                               preserve_thinking=preserve, image=image)
                head = len(h) if 0 < len(h) < len(tokens) and tokens[: len(h)] == h else 0
            except (ValueError, TypeError, KeyError):
                head = 0
        job = Job(tokens, sampling, min(max_tokens, MAX_CONTEXT - len(tokens)), None if seed is None else seed % (1 << 32), thinking,
                  body.get("cache_prompt") is not False, head, guest, pics)
        if last_starts:
            job.head = int(np.flatnonzero(job.np == self.tok.im_start)[-2])
        job.logprobs, job.resumable, job.pause_entropy, job.pause_after = logprobs, resumable, pause_entropy, pause_after
        job.state, job.base, job.before = state, base, before
        job.tools = body.get("tools") or None
        stop = body.get("stop")
        stop = [stop] if isinstance(stop, str) else stop
        if stop is not None and (not isinstance(stop, list) or len(stop) > 16 or not all(isinstance(x, str) and len(x) <= 256 for x in stop)):
            raise BadRequest("`stop` must be a string or a list of at most 16 strings, each at most 256 characters")
        job.stop = [x for x in stop or [] if x]
        job.stop_id = self.tok.im_end
        if body.get("parallel_tool_calls") is False:
            job.no_parallel_tools = True
        # Unified tool_choice (OpenAI string/dict)
        tc = body.get("tool_choice")
        if tc is not None:
            known_tools = tool_params(job.tools)
            if tc == "auto":
                pass
            elif tc == "none":
                job.ban_tokens = [self.tok.tool_o]
            elif tc == "required":
                if not known_tools:
                    raise BadRequest("`tool_choice` is `required` but no `tools` were provided")
                job.force_after_think = [self.tok.tool_o]
            elif isinstance(tc, dict) and tc.get("type") == "function" and isinstance(tc.get("function"), dict) and isinstance(tc["function"].get("name"), str):
                tname = tc["function"]["name"]
                if tname not in known_tools:
                    raise BadRequest(f"`tool_choice` names unknown tool {tname!r}")
                job.force_after_think = self.tok.encode(f"{TOOL_CALL_O}\n", special=True) + self.tok.encode(f"<function={tname}>\n", special=False)
            else:
                raise BadRequest("`tool_choice` must be `auto`, `none`, `required`, or `{type: \"function\", function: {name}}`")
        # Constrained response_format (`text` | `json_object` | `json_schema`)
        rf = body.get("response_format")
        if rf is not None:
            if not isinstance(rf, dict) or not isinstance(rf.get("type"), str):
                raise BadRequest("`response_format` must be an object with string `type`")
            rft = rf["type"]
            if rft == "text":
                pass
            elif rft in ("json_object", "json_schema"):
                if job.force_after_think:
                    raise BadRequest("cannot combine JSON `response_format` with a forced `tool_choice`")
                schema = None
                if rft == "json_schema":
                    js = rf.get("json_schema")
                    if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
                        raise BadRequest("`response_format.json_schema` must contain a `schema` object")
                    schema = js["schema"]
                from .json_fsm import JsonFsm, compile_schema

                try:
                    compiled = compile_schema(schema)
                except ValueError as e:
                    raise BadRequest(f"invalid JSON schema in `response_format`: {e}") from None
                fsm = JsonFsm(self.vocab_index(), compiled, self.tok.im_end)
                if job.state == "content" and job.before[1]:
                    if not fsm.advance_bytes(job.before[1].encode("utf-8")):
                        raise BadRequest("`continue_final_message` content does not match `response_format`")
                job.fsm = fsm
            else:
                raise BadRequest(f"unsupported `response_format.type`: {rft!r}")
        if body.get("surgery") is not None:
            if guest:
                raise BadRequest("`surgery` is the host's")
            job.surgery, job.mark = self.surgery(body["surgery"])
        job.adapter_name, job.adapter_tag, job.lora, job.response_model = self.resolve_lora(body)
        return job

    def anthropic_job(self, body, guest: bool = False) -> Job:
        oa, meta = _anthropic_to_openai(body, self.effort)
        job = self.job(oa, guest)
        job.id = "msg_" + uuid.uuid4().hex[:24]
        job.endpoint = "anthropic"
        job.had_cache_control = meta["had_cache_control"]
        job.thinking_budget = meta["thinking_budget"]
        return job


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "qwen4"
    sys_version = ""

    def log_message(self, fmt, *args):
        pass

    @property
    def app(self) -> App:
        return self.server.app

    def _send(self, status: int, obj) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, status: int, content_type: str, text: str) -> None:
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _fail(self, status: int, message: str) -> None:
        self.close_connection = True
        self._send(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error", "param": None, "code": None}})

    def _fail_anthropic(self, status: int, message: str) -> None:
        self.close_connection = True
        err_type = {401: "authentication_error", 404: "not_found_error", 429: "rate_limit_error", 503: "overloaded_error"}.get(
            status, "invalid_request_error" if status < 500 else "api_error")
        self._send(status, {"type": "error", "error": {"type": err_type, "message": message}})

    def _authorized(self) -> bool:
        key = self.app.api_key
        if not key:
            return True
        auth = self.headers.get("Authorization", "")
        if auth and hmac.compare_digest(auth.encode(), f"Bearer {key}".encode()):
            return True
        xkey = self.headers.get("x-api-key", "")
        return bool(xkey) and hmac.compare_digest(xkey.encode(), key.encode())

    def _gone(self) -> bool:
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            return bool(ready) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def do_GET(self):
        parsed = urlsplit(self.path)
        path = parsed.path.rstrip("/")
        app = self.app
        if path == "/health":
            engine = app.engine
            if engine is not None:
                return self._send(200, {"status": "ok", "state": "ready", "model": app.model_id, **engine.health})
            if app.state in ("unloaded", "unloading"):  # up: a request (waits for the unload to finish and) loads the model
                return self._send(200, {"status": "ok", "state": app.state, "model": app.model_id, "waiting": app.inbox.qsize(), "memory": app.memory})
            return self._send(503, {"status": "loading model", "state": "loading", "waiting": app.inbox.qsize(), "memory": app.memory})
        if path == "/metrics":
            qs = parse_qs(parsed.query)
            accept = self.headers.get("Accept", "")
            want_json = qs.get("format", [""])[0].lower() == "json" or ("application/json" in accept and "text/plain" not in accept)
            if want_json:
                return self._send(200, app.metrics.snapshot(app))
            return self._send_text(200, "text/plain; version=0.0.4; charset=utf-8", app.metrics.to_prometheus(app))
        if not self._authorized():
            return self._fail(401, "missing or wrong API key")
        if path in ("/v1/models", "/models"):
            models = [{"id": app.model_id, "object": "model", "created": app.started, "owned_by": "qwen4"}] + app.loras.model_entries(app.model_id)
            return self._send(200, {"object": "list", "data": models})
        if path in ("/v1/loras", "/loras"):
            if self.server.guest:
                return self._fail(403, "adapter management is host-only")
            return self._send(200, {"object": "list", "data": app.loras.list_info(app.model_id)})
        self._fail(404, f"no such endpoint: GET {path}")

    def do_DELETE(self):
        path = urlsplit(self.path).path.rstrip("/")
        app = self.app
        if not self._authorized():
            return self._fail(401, "missing or wrong API key")
        for prefix_s in ("/v1/loras/", "/loras/"):
            if path.startswith(prefix_s):
                if self.server.guest:
                    return self._fail(403, "adapter management is host-only")
                name = unquote(path[len(prefix_s) :])
                if not name or "/" in name:
                    return self._fail(400, f"invalid adapter name: {name!r}")
                try:
                    from .lora import validate_adapter_name

                    validate_adapter_name(name)
                    status, res = app.ctl_call("lora_delete", {"name": name})
                    return self._send(status, res)
                except ValueError as e:
                    return self._fail(400, str(e))
                except BadRequest as e:
                    return self._fail(e.status, str(e))
        self._fail(404, f"no such endpoint: DELETE {path}")

    def _read_body(self) -> bytes:
        """Read POST body via Transfer-Encoding: chunked or Content-Length, enforcing MAX_BODY."""
        te_headers = self.headers.get_all("Transfer-Encoding") or []
        cl_headers = self.headers.get_all("Content-Length") or []
        if te_headers and cl_headers:
            raise BadRequest("cannot send both Transfer-Encoding and Content-Length", 400)
        if te_headers:
            codings = [c.strip().lower() for h in te_headers for c in h.split(",") if c.strip()]
            if not codings:
                raise BadRequest("empty Transfer-Encoding header", 400)
            if codings != ["chunked"]:
                raise BadRequest(f"unsupported Transfer-Encoding: {', '.join(te_headers)}", 501)
            chunks, total = [], 0
            while True:
                line = self.rfile.readline(8192)
                if not line or not line.endswith(b"\n"):
                    raise BadRequest("malformed chunked request body", 400)
                size_hex = line.split(b";", 1)[0].strip()
                if not re.fullmatch(rb"[0-9a-fA-F]+", size_hex):
                    raise BadRequest("invalid chunk size", 400)
                n = int(size_hex, 16)
                if n == 0:
                    for _ in range(65):
                        trailer = self.rfile.readline(8192)
                        if not trailer or not trailer.endswith(b"\n"):
                            raise BadRequest("truncated chunked trailer", 400)
                        if trailer in (b"\r\n", b"\n"):
                            break
                    else:
                        raise BadRequest("too many chunked trailers", 400)
                    break
                total += n
                if total > MAX_BODY:
                    raise BadRequest(f"the request body must be 1 to {MAX_BODY} bytes", 413)
                data = self.rfile.read(n)
                if len(data) != n:
                    raise BadRequest("truncated chunked request body", 400)
                end = self.rfile.readline(4)
                if end not in (b"\r\n", b"\n"):
                    raise BadRequest("missing chunk terminator", 400)
                chunks.append(data)
            if total == 0:
                raise BadRequest(f"the request body must be 1 to {MAX_BODY} bytes", 400)
            return b"".join(chunks)
        if not cl_headers:
            raise BadRequest("Content-Length is required", 411)
        if len(cl_headers) > 1:
            raise BadRequest("duplicate Content-Length headers", 400)
        raw_cl = cl_headers[0].strip()
        if not re.fullmatch(r"[0-9]+", raw_cl):
            raise BadRequest("invalid Content-Length", 400)
        length = int(raw_cl)
        if not 0 < length <= MAX_BODY:
            raise BadRequest(f"the request body must be 1 to {MAX_BODY} bytes", 413)
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise BadRequest("truncated request body", 400)
        return raw

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        app = self.app
        is_anthropic = path in ("/v1/messages", "/messages")
        fail = self._fail_anthropic if is_anthropic else self._fail
        if not is_anthropic and path not in ("/v1/chat/completions", "/chat/completions", "/unload", "/v1/loras/load", "/loras/load"):
            return self._fail(404, f"no such endpoint: POST {path}")
        if not self._authorized():
            return fail(401, "missing or wrong API key")
        if path in ("/v1/loras/load", "/loras/load"):
            if self.server.guest:
                return self._fail(403, "adapter management is host-only")
            try:
                raw = self._read_body()
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise BadRequest("request body must be a JSON object")
                name = body.get("name")
                adapter_path = body.get("path")
                if not isinstance(name, str) or not isinstance(adapter_path, str):
                    raise BadRequest("`name` and `path` strings are required")
                scale = body.get("scale", 1.0)
                if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
                    raise BadRequest("`scale` must be a finite number")
                replace = body.get("replace", False)
                if not isinstance(replace, bool):
                    raise BadRequest("`replace` must be true or false")
                spec, lora_obj = app.loras.validate_spec(name, adapter_path, scale=float(scale))
                status, res = app.ctl_call("lora_load", {"spec": spec, "lora": lora_obj, "replace": replace})
                return self._send(status, res)
            except BadRequest as e:
                return self._fail(e.status, str(e))
            except FileExistsError as e:
                return self._fail(409, str(e))
            except (ValueError, OSError, KeyError, TypeError) as e:
                return self._fail(400, str(e))
        if path == "/unload":
            # drop the model now instead of after --idle-unload minutes (once what is in flight has finished)
            if self.server.guest or not app.lazy:
                return self._fail(409, "this server does not unload its model (--idle-unload)")
            engine = app.engine
            if engine is not None:
                engine.unload.set()
            return self._send(200, {"state": app.state, "unloading": engine is not None})
        try:
            raw = self._read_body()
            body = json.loads(raw)
            job = app.anthropic_job(body, self.server.guest) if is_anthropic else app.job(body, self.server.guest)
        except BadRequest as e:
            return fail(e.status, str(e))
        except ValueError:
            return fail(400, "the request body is not valid JSON")
        app.inbox.put(job)
        try:
            if is_anthropic:
                self._respond_anthropic(job, bool(body.get("stream")))
            else:
                self._respond(job, bool(body.get("stream")), bool((body.get("stream_options") or {}).get("include_usage")))
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True
        finally:
            job.cancel.set()

    def _next(self, job: Job):
        while True:
            try:
                return job.out.get(timeout=0.25)
            except queue.Empty:
                if self._gone():
                    return None

    def _respond(self, job: Job, stream: bool, with_usage: bool) -> None:
        app, reply = self.app, Reply(raw=job.resumable or job.state is not None)
        base = {"id": job.id, "created": int(job.created), "model": job.response_model or app.model_id}
        probs: list[dict] = []  # tokens' log-probabilities: streamed with the next piece of text, or all in the one reply
        pause = None

        def chunk(delta: dict, finish=None, **extra) -> bytes:
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            if probs:
                choice["logprobs"] = {"content": probs[:]}
                probs.clear()
            return b"data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [choice], **extra}).encode() + b"\n\n"

        started = False
        while True:
            ev = self._next(job)
            if ev is None:
                self.close_connection = True
                return app.log(f"{job.id[-6:]} client went away")
            if ev[0] == "error":
                app.metrics.record_error(job.endpoint, job.guest)
                if not started:
                    return self._fail(ev[1], ev[2])
                self.wfile.write(b"data: " + json.dumps({"error": {"message": ev[2], "type": "server_error", "param": None, "code": None}}).encode() + b"\n\n")
                return
            if ev[0] == "start":
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    self.wfile.write(chunk({"role": "assistant", "content": ""}))
                    self.wfile.flush()
                started = stream
            elif ev[0] == "logprob":
                probs.append(ev[1])
            elif ev[0] == "pause":
                pause = ev[1]
            elif ev[0] == "event":
                delta = reply.feed(ev[1])
                if stream and delta:
                    self.wfile.write(chunk(delta))
                    self.wfile.flush()
            elif ev[0] == "done":
                info = ev[1]
                usage, timings = usage_of(info)
                finish = reply.finish_reason(info["stop"])
                extra = {"timings": timings, **({"pause": pause} if pause is not None else {})}
                if stream:
                    self.wfile.write(chunk({}, finish, **extra))
                    if with_usage:
                        self.wfile.write(b"data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [], "usage": usage}).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    choice = {"index": 0, "message": reply.message(), "finish_reason": finish, **({"logprobs": {"content": probs}} if job.logprobs is not None else {})}
                    self._send(200, {**base, "object": "chat.completion", "choices": [choice], "usage": usage, **extra})
                drafts = f", {info['accepted']}/{info['drafted']} drafts kept" if info["drafted"] else ""
                drafts += f", {info['batch']:.1f} lanes on average" if info["batch"] > 1.05 else ""
                who = {True: "guest ", "pool": "pool "}.get(job.guest, "")  # which listener: kept sessions are per class
                waited = f", waited {info['queue_seconds']:.1f}s" if info["queue_seconds"] >= 1 else ""
                return app.log(f"{job.id[-6:]} {who}prompt {usage['prompt_tokens']} tok ({info['cached_tokens']} cached, {info['cache']}{waited}) "
                               f"{timings['prompt_ms'] / 1e3:.2f}s | generated {usage['completion_tokens']} tok at "
                               f"{timings['predicted_per_second'] or 0:.1f} tok/s{drafts} | {finish} ({info['stop']})")

    def _respond_anthropic(self, job: Job, stream: bool) -> None:
        app = self.app
        started = False
        open_kind: str | None = None
        block_idx = -1
        had_tool_use = False
        tool_ids: dict[int, str] = {}
        # Non-streaming accumulators
        blocks: list[dict] = []
        think_buf: list[str] = []
        text_buf: list[str] = []

        def sse(event: str, payload: dict) -> None:
            self.wfile.write(f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))

        def close_stream_block() -> None:
            nonlocal open_kind
            if open_kind is not None:
                sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                open_kind = None

        def open_stream_block(kind: str, content_block: dict) -> None:
            nonlocal open_kind, block_idx
            if open_kind != kind:
                close_stream_block()
                block_idx += 1
                open_kind = kind
                sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": content_block})

        def flush_non_stream() -> None:
            if think_buf:
                s = "".join(think_buf)
                think_buf.clear()
                if s:
                    blocks.append({"type": "thinking", "thinking": s})
            if text_buf:
                s = "".join(text_buf)
                text_buf.clear()
                if s:
                    blocks.append({"type": "text", "text": s})

        while True:
            ev = self._next(job)
            if ev is None:
                self.close_connection = True
                return app.log(f"{job.id[-6:]} client went away")
            if ev[0] == "error":
                app.metrics.record_error(job.endpoint, job.guest)
                if not started:
                    return self._fail_anthropic(ev[1], ev[2])
                sse("error", {"type": "error", "error": {"type": "api_error", "message": ev[2]}})
                self.wfile.flush()
                return
            if ev[0] == "start":
                start_info = ev[1] if len(ev) > 1 else {"prompt_tokens": len(job.tokens), "cached_tokens": 0, "head": job.head}
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    usage0 = _anthropic_usage(start_info["prompt_tokens"], start_info["cached_tokens"], start_info["head"],
                                              job.use_cache, job.had_cache_control, 0)
                    sse("message_start", {"type": "message_start", "message": {
                        "id": job.id, "type": "message", "role": "assistant", "content": [],
                        "model": job.response_model or app.model_id, "stop_reason": None, "stop_sequence": None, "usage": usage0,
                    }})
                    self.wfile.flush()
                started = stream
            elif ev[0] == "event":
                kind, val = ev[1]
                if kind == "reasoning":
                    if stream:
                        open_stream_block("thinking", {"type": "thinking", "thinking": ""})
                        sse("content_block_delta", {"type": "content_block_delta", "index": block_idx,
                                                    "delta": {"type": "thinking_delta", "thinking": val}})
                        self.wfile.flush()
                    else:
                        if text_buf:
                            flush_non_stream()
                        think_buf.append(val)
                elif kind == "content":
                    if stream:
                        open_stream_block("text", {"type": "text", "text": ""})
                        sse("content_block_delta", {"type": "content_block_delta", "index": block_idx,
                                                    "delta": {"type": "text_delta", "text": val}})
                        self.wfile.flush()
                    else:
                        if think_buf:
                            flush_non_stream()
                        text_buf.append(val)
                elif kind == "tool_call_start":
                    tid = "toolu_" + uuid.uuid4().hex[:24]
                    tool_ids[val["index"]] = tid
                    if stream:
                        close_stream_block()
                        block_idx += 1
                        open_kind = "tool_use"
                        sse("content_block_start", {"type": "content_block_start", "index": block_idx,
                                                    "content_block": {"type": "tool_use", "id": tid, "name": val["name"], "input": {}}})
                        self.wfile.flush()
                elif kind == "tool_call_delta":
                    if stream:
                        sse("content_block_delta", {"type": "content_block_delta", "index": block_idx,
                                                    "delta": {"type": "input_json_delta", "partial_json": val["delta"]}})
                        self.wfile.flush()
                elif kind == "tool_call_end":
                    tid = tool_ids.pop(val["index"], "toolu_" + uuid.uuid4().hex[:24])
                    if stream:
                        close_stream_block()
                        self.wfile.flush()
                    if val["call"] is not None:
                        had_tool_use = True
                        if not stream:
                            flush_non_stream()
                            blocks.append({"type": "tool_use", "id": tid, "name": val["call"]["name"], "input": val["call"]["arguments"]})
                    elif not stream and val.get("raw"):
                        text_buf.append(val["raw"])
                elif kind == "tool_call":
                    tid = "toolu_" + uuid.uuid4().hex[:24]
                    had_tool_use = True
                    if stream:
                        close_stream_block()
                        block_idx += 1
                        sse("content_block_start", {"type": "content_block_start", "index": block_idx,
                                                    "content_block": {"type": "tool_use", "id": tid, "name": val["name"], "input": {}}})
                        sse("content_block_delta", {"type": "content_block_delta", "index": block_idx,
                                                    "delta": {"type": "input_json_delta",
                                                              "partial_json": json.dumps(val["arguments"], ensure_ascii=False)}})
                        sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        self.wfile.flush()
                    else:
                        flush_non_stream()
                        blocks.append({"type": "tool_use", "id": tid, "name": val["name"], "input": val["arguments"]})
            elif ev[0] == "done":
                info = ev[1]
                _, timings = usage_of(info)
                stop = info["stop"]
                stop_reason = ("max_tokens" if stop in ("max tokens", "context") else "stop_sequence" if stop == "stop string"
                               else "tool_use" if had_tool_use else "end_turn")
                stop_seq = info.get("stop_sequence")
                usage = _anthropic_usage(info["prompt_tokens"], info["cached_tokens"], job.head, job.use_cache,
                                         job.had_cache_control, info["completion_tokens"])
                if stream:
                    close_stream_block()
                    sse("message_delta", {"type": "message_delta",
                                          "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq},
                                          "usage": {"output_tokens": info["completion_tokens"]}})
                    sse("message_stop", {"type": "message_stop"})
                    self.wfile.flush()
                else:
                    flush_non_stream()
                    if not blocks:
                        blocks.append({"type": "text", "text": ""})
                    self._send(200, {"id": job.id, "type": "message", "role": "assistant", "model": job.response_model or app.model_id,
                                     "content": blocks, "stop_reason": stop_reason, "stop_sequence": stop_seq, "usage": usage})
                drafts = f", {info['accepted']}/{info['drafted']} drafts kept" if info["drafted"] else ""
                drafts += f", {info['batch']:.1f} lanes on average" if info["batch"] > 1.05 else ""
                who = {True: "guest ", "pool": "pool "}.get(job.guest, "")
                waited = f", waited {info['queue_seconds']:.1f}s" if info["queue_seconds"] >= 1 else ""
                return app.log(f"{job.id[-6:]} {who}anthropic prompt {info['prompt_tokens']} tok ({info['cached_tokens']} cached, {info['cache']}{waited}) "
                               f"{timings['prompt_ms'] / 1e3:.2f}s | generated {info['completion_tokens']} tok at "
                               f"{timings['predicted_per_second'] or 0:.1f} tok/s{drafts} | {stop_reason} ({stop})")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    app: App
    guest = False  # the --guest-port listener: True, its requests are guests'; the --pool-port listener: "pool"


def _first_job(inbox: queue.Queue, stopping: threading.Event) -> Job | None:
    """The next request whose client is still there, or None once the server is stopping."""
    while not stopping.is_set():
        try:
            job = inbox.get(timeout=0.5)
        except queue.Empty:
            continue
        if not job.cancel.is_set():
            return job
    return None


def serve(args) -> None:
    """Run until interrupted. The sockets are bound first, so clients can poll /health while the model loads.

    With `--idle-unload` the model is not loaded at start: the first request loads it, and once nothing has been in
    flight or waiting for that many minutes the engine returns and the model and every kept session are dropped,
    until the next request."""
    from .model import Qwen4
    from .step import Stepper

    def log(s: str) -> None:
        if not args.quiet:
            print(s, file=sys.stderr, flush=True)

    if os.environ.get("QWEN4_SERVE_LIFELINE"):  # tests: exit when whoever started us goes away (they hold the other end of our stdin)
        def lifeline(fd=sys.stdin.fileno()):
            while os.read(fd, 4096):
                pass
            os._exit(0)

        threading.Thread(target=lifeline, name="lifeline", daemon=True).start()
    lazy = args.idle_unload is not None
    idle_exit = max(args.idle_unload, 0.0) * 60 if lazy else None
    idle_trim = args.idle_trim if getattr(args, "idle_trim", None) is not None and args.idle_trim >= 0 else None
    if args.cache_dir_on_unload and not (args.cache_dir and lazy):
        raise SystemExit("qwen4 serve: --cache-dir-on-unload needs --cache-dir and --idle-unload")
    stopping = threading.Event()
    tok = Qwen4Tokenizer()
    lora_dir = getattr(args, "lora_dir", None)
    app = App(tok, args.model_id, args.max_tokens, args.effort, args.api_key, log, vision=bool(getattr(args, "mmproj", None)),
              image_rows=getattr(args, "image_rows", 4096), image_min_rows=getattr(args, "image_min_rows", 8),
              voices=getattr(args, "voices", None), lora_dir=lora_dir, static_lora=bool(getattr(args, "lora", None)))
    if lora_dir is not None:
        specs = app.loras.register_dir(lora_dir, default_scale=getattr(args, "lora_scale", 1.0))
        log(f"lora dir {lora_dir}: registered {len(specs)} runtime adapter(s): {', '.join(s.name for s in specs) or '(none)'}")
    app.state = "unloaded" if lazy else "loading"
    app.lazy = lazy

    def on_term(*_):
        stopping.set()
        if app.engine is not None:
            app.engine.stop()  # it ends what is in flight and returns
        else:
            raise KeyboardInterrupt  # waiting for a request, loading or unloading: nothing to finish

    signal.signal(signal.SIGTERM, on_term)
    servers = [Server(("127.0.0.1", args.port), Handler)]
    if args.guest_port is not None:
        servers.append(Server(("127.0.0.1", args.guest_port), Handler))
        servers[-1].guest = True
    if getattr(args, "pool_port", None) is not None:
        servers.append(Server(("127.0.0.1", args.pool_port), Handler))
        servers[-1].guest = "pool"
    for httpd in servers:
        httpd.app = app
        threading.Thread(target=httpd.serve_forever, name="http", daemon=True).start()
    listening = f"listening on http://127.0.0.1:{args.port}"
    if args.guest_port is not None:
        listening += f", guests on {args.guest_port} (at most {args.guest_parallel} at once)"
    if getattr(args, "pool_port", None) is not None:
        listening += f", pool on {args.pool_port} (at most {args.pool_parallel} at once)"
    try:
        if lazy:
            print(f"qwen4: {listening}; the model loads on the first request and is dropped after {args.idle_unload:g} min idle", file=sys.stderr, flush=True)
        while not stopping.is_set():
            first = _first_job(app.inbox, stopping) if lazy else None
            if lazy and first is None:
                break
            app.memory, app.state = memory(), "loading"
            t0 = time.perf_counter()
            model = stepper = engine = dflash_model = None
            try:
                from .cli import engram_arg, kv_dtype, load_lora

                model = Qwen4.from_gguf(str(args.gguf), dense_q8=args.q8, mtp_path=str(args.mtp) if args.mtp else None, lora=load_lora(args),
                                        engram=engram_arg(args))
                dflash_path = getattr(args, "dflash", None)
                if dflash_path is not None:
                    from .dflash import DFlash2

                    dflash_model = DFlash2(dflash_path, q8=getattr(args, "dflash_q8", True))
                stepper = Stepper(model, kv_dtype=kv_dtype(args.kv), fast_read=args.fast_read,
                                  dflash=dflash_model, dflash_sure=getattr(args, "dflash_sure", 0.5))
                stepper.set_draft_vocab(getattr(args, "draft_vocab", Stepper.DRAFT_VOCAB))
                n_draft = args.draft if (args.mtp or dflash_model is not None) else 0
                app.loras.materialize_all(model.cfg, log=log)
                engine = Engine(stepper, tok, app.inbox, args.cache_entries, args.cache_gb, log, n_draft=n_draft,
                                parallel=args.parallel, memory_gb=args.memory_gb, guest_parallel=args.guest_parallel if args.guest_port is not None else None,
                                pool_parallel=args.pool_parallel if getattr(args, "pool_port", None) is not None else None,
                                guest_cache_gb=args.guest_cache_gb, pool_cache_gb=getattr(args, "pool_cache_gb", None),
                                cache_dir=args.cache_dir, cache_dir_gb=args.cache_dir_gb,
                                cache_dir_min_tokens=args.cache_dir_min_tokens, cache_dir_on_unload=args.cache_dir_on_unload,
                                mmproj=getattr(args, "mmproj", None), metrics=app.metrics, loras=app.loras, ctl=app.ctl,
                                model_id=app.model_id)
                engine.warm()
                app.metrics.record_load()
            except Exception as e:  # noqa: BLE001
                if not lazy:
                    raise
                log("".join(traceback.format_exception(e)).rstrip())
                err_msg = f"the model could not be loaded: {type(e).__name__}: {e}"
                if engine is not None:
                    engine.close()
                elif stepper is not None:
                    stepper._fns.clear()
                    if getattr(stepper, "dflash", None) is not None:
                        stepper.dflash.close()
                        stepper.dflash = None
                if model is not None:
                    model.close()
                app.loras.drop_weights()
                model = stepper = engine = dflash_model = None
                if e.__traceback__ is not None:
                    traceback.clear_frames(e.__traceback__)
                    e.__traceback__ = None
                failed = [first]
                while not app.inbox.empty():
                    failed.append(app.inbox.get_nowait())
                for job in failed:
                    job.out.put(("error", 503, err_msg))
                gc.collect()
                mx.clear_cache()
                app.memory, app.state = memory(), "unloaded"
                continue
            if first is not None:
                engine.waiting.append(first)
            vocab_note = f" among the first {stepper.draft_vocab:,} ids" if stepper.draft_vocab < model.cfg.n_vocab else ""
            draft_note = (f"DFlash2 ({'Q8' if dflash_model.q8 else 'BF16'}) drafting, up to {min(args.draft, dflash_model.block - 1)} per pass "
                          f"(min_sure={stepper.dflash.min_sure:g}){vocab_note}" if dflash_model is not None and args.draft
                          else f"MTP drafting, {args.draft} per pass{vocab_note}" if args.mtp and args.draft else "")
            kv_note = "8-bit attention cache" if args.kv == "q8" else "4-bit attention cache" if args.kv == "q4" else ""
            notes = [n for n in ("dense matrices at Q8_0" if args.q8 else "", "n-gram table BF16" if model.w.ple_form == "bf16" else "n-gram table NOT BF16 (the GGUF's own)",
                                 "prompts read fast (float16 products, TF32)" if args.fast_read else "", kv_note, draft_note,
                                 f"{engine.parallel} requests at once") if n]
            print(f"qwen4: loaded in {time.perf_counter() - t0:.1f}s, {mx.get_active_memory() / 2**30:.1f} GB"
                  f"{' (' + '; '.join(notes) + ')' if notes else ''}; {listening}", file=sys.stderr, flush=True)
            while True:
                app.loras.materialize_all(model.cfg, log=log)
                for stale_tag in app.loras.pop_purge_tags():
                    engine._purge_adapter_shelves(stale_tag)
                app.engine, app._unloading_engine, app.state = engine, None, "ready"
                engine._publish_health()
                idle = engine.run(idle_exit, idle_trim)
                asked = engine.asked
                if idle and not asked and not stopping.is_set() and not app.inbox.empty():
                    continue  # a request arrived right as idle expired: stay loaded
                app._unloading_engine = engine
                app.engine = None
                if idle:
                    app.memory, app.state = memory(), "unloading"  # a request from here on waits in the inbox
                if engine.disk is not None and engine.disk_on_unload:
                    # also when stopped (SIGTERM, a restart): the kept sessions would be lost with the process. A file is
                    # written beside its name and renamed when done, so being killed part-way leaves no half file
                    abort = (lambda: not app.inbox.empty()) if (idle and not asked and not stopping.is_set()) else None
                    t1 = time.perf_counter()
                    written, nbytes = engine.spill(abort=abort)
                    if written or not (abort is not None and abort()):
                        print(f"qwen4: wrote {written} kept sessions to the cache dir, {nbytes / 1e9:.1f} GB in {time.perf_counter() - t1:.1f}s", file=sys.stderr, flush=True)
                    if abort is not None and abort():
                        print("qwen4: cancelled idle unload (a request arrived)", file=sys.stderr, flush=True)
                        continue
                if idle and not asked and not stopping.is_set() and not app.inbox.empty():
                    print("qwen4: cancelled idle unload (a request arrived)", file=sys.stderr, flush=True)
                    continue
                break
            if not idle:
                app.metrics.fold_engine(engine, app)
                break
            app.metrics.fold_engine(engine, app)
            app.metrics.record_unload()
            app.loras.drop_weights()
            engine.close()
            model.close()
            del engine, stepper, model, dflash_model
            gc.collect()
            mx.clear_cache()
            app.memory, app.state = memory(), "unloaded"  # in this order, so "unloaded" never shows the memory of before
            why = "as asked (POST /unload)" if asked else f"after {args.idle_unload:g} min idle"
            print(f"qwen4: unloaded {why}; {app.memory['active'] / 1e9:.2f} GB still in use", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for httpd in servers:
            httpd.shutdown()
            httpd.server_close()
