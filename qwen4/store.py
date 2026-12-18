"""Save and load a `Session` (step.py): one file per session, for the server's cache dir.

    save(session, "ctx.qwen4", meta={...}, logits=lg)
    got = load(stepper, "ctx.qwen4")          # Loaded(session, tokens, meta, logits)
    info, tokens = peek("ctx.qwen4")          # the header, without the arrays

A restored session gives the original's logits on its next steps, bit for bit (tests/qwen4_store.py):

  * every array is written as it is (same dtype, same layout), the recurrent states whole;
  * of the attention buffers only the context's rows are written (rows past the context are never
    read: they hold zeros or the keys of drafts that were not kept), and on load the buffers get back
    the capacity they had, so the step runs with the shapes, and the traces, of the original;
  * the MTP block's buffers and its pending residuals are kept with the session.

The file is a safetensors file (8-byte little-endian header length, JSON header, raw data) written by
hand, array by array from MLX's memory through the buffer protocol, so nothing is held twice. The
header names the model (its config and a hash of a few small weights) and the form of the cache
(key/value dtype, dense matrices BF16 or Q8_0, MTP state or not); `load` refuses a file of another model or form.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()

from . import kernels_step as K
from .model import AttnState, LinState, empty

FORMAT = "qwen4-session"
VERSION = 1
_DT = {mx.float32: ("F32", np.float32), mx.float16: ("F16", np.float16), mx.uint32: ("U32", np.uint32), mx.int32: ("I32", np.int32), mx.int8: ("I8", np.int8), mx.uint8: ("U8", np.uint8)}
_MX = {name: dt for dt, (name, _) in _DT.items()}
_KV = {"float16": mx.float16, "float32": mx.float32, "int8": mx.int8, "uint8": mx.uint8}
CHUNK = 64 << 20  # bytes per read in `load`, several at once: ~2.8x one buffered read where the file is cached


def _fill(fd: int, parts) -> None:
    """parts: (array, offset in the file, bytes there): each array's first bytes read from the file and the rest
    zeroed, CHUNK at a time on a few threads, through its buffer."""
    mx.eval([a for a, _, _ in parts])
    jobs = []
    for a, off, n in parts:
        if a.size == 0:
            continue
        mv = memoryview(a).cast("B")
        jobs += [(mv[s : min(s + CHUNK, n)], off + s) for s in range(0, n, CHUNK)]
        jobs += [(mv[s : min(s + CHUNK, mv.nbytes)], None) for s in range(n, mv.nbytes, CHUNK)]

    def one(job):
        mv, off = job
        if off is None:
            np.frombuffer(mv, dtype=np.uint8).fill(0)
            return
        while len(mv):
            got = os.preadv(fd, [mv], off)
            if got <= 0:
                raise ValueError("the file is cut short")
            mv, off = mv[got:], off + got

    with ThreadPoolExecutor(4, thread_name_prefix="qwen4-store-read") as ex:
        list(ex.map(one, jobs))


class Loaded(NamedTuple):
    session: object  # step.Session
    tokens: list[int]
    meta: dict
    logits: mx.array | None


def _dense(model) -> str:
    """The form of the dense matrices and of the n-gram table (the fingerprint's weights are the same in all): the
    states a session holds were computed with them, so a session continues only under the same form. A table that is
    not BF16 adds nothing to the name, so sessions saved before the BF16 table was read (2026-12-14) keep theirs."""
    tag = getattr(model.w, "lora_tag", None)  # a merged adapter is another model
    ngram = "+ngram-bf16" if getattr(model.w, "ple_form", "q8") == "bf16" else ""  # the n-gram table's rows went into them too
    return ("q8" if model.w.dense_q8 else "bf16") + ngram + (f"+lora-{tag}" if tag else "")


def fingerprint(model) -> dict:
    """What a saved session belongs to: the architecture, and a hash of a few small weights of this checkpoint."""
    fp = getattr(model, "_store_fingerprint", None)
    if fp is None:
        d = dataclasses.asdict(model.cfg)
        d.pop("ple_image", None)  # a field added after sessions were first saved (2026-12-05): theirs stay good
        cfg = json.dumps(d, sort_keys=True, default=str)
        h = hashlib.sha256()
        for a in (model.w.out_hc["norm"], model.w.layers[0]["hc_attn"]["norm"], model.w.layers[-1]["hc_ffn"]["norm"]):
            h.update(np.asarray(a.astype(mx.float32)).tobytes())
        fp = {"config": hashlib.sha256(cfg.encode()).hexdigest()[:16], "weights": h.hexdigest()[:16]}
        model._store_fingerprint = fp
    return fp


class _Split:
    """Two-segment tensor (read-only prefix + writable suffix) streamed to disk without concatenating in RAM."""

    def __init__(self, a: mx.array, b: mx.array):
        assert a.dtype == b.dtype and a.shape[1:] == b.shape[1:]
        self.parts = (a, b)
        self.dtype = a.dtype
        self.shape = (a.shape[0] + b.shape[0], *a.shape[1:])
        self.nbytes = a.nbytes + b.nbytes


def _rows(c, n: int, st: AttnState, tail: mx.array, pn: int = 0) -> dict:
    """The first n positions' rows of an attention state's buffers (only the unfinished block's raw indexer keys)."""
    kp = c.kpool
    if pn > 0:
        pb = pn // kp
        kv = st.prefix_kv if n == pn else _Split(st.prefix_kv, st.kv[: n - pn])
        pooled = st.prefix_pooled if n // kp == pb else _Split(st.prefix_pooled, st.pooled[: n // kp - pb])
        return {"kv": kv, "kidx": tail[: n % kp], "pooled": pooled}
    return {"kv": st.kv[:n], "kidx": tail[: n % kp], "pooled": st.pooled[: n // kp]}


def _arrays(session) -> dict:
    model, cache = session.model, session.cache
    c = model.cfg
    pn = cache.prefix_n
    out = {"ple_hist": cache.ple_hist}
    ai = 0
    for i, st in enumerate(cache.layers):
        if isinstance(st, LinState):
            out[f"L{i}.conv"], out[f"L{i}.S"] = st.conv, st.S
        else:
            if cache.cap:
                for k, v in _rows(c, cache.pos, st, cache.kidx_tail[ai], pn).items():
                    out[f"L{i}.{k}"] = v
            ai += 1
    if cache.mtp is not None and cache.cap:
        for k, v in _rows(c, cache.mtp_n, cache.mtp, cache.mtp_kidx_tail, pn).items():
            out[f"mtp.{k}"] = v
        hs = cache.mtp_pending()
        if hs is not None:
            out["mtp.hs"] = hs
    if getattr(session, "dflash", None) is not None:
        runner = session.stepper.dflash
        runner.eval_state(session.dflash)
        assert session.dflash.n == cache.pos, f"DFlash2 state pos {session.dflash.n} != cache pos {cache.pos}"
        valid = min(cache.pos, runner.W)
        for i in range(len(runner.D.layers)):
            k, v = session.dflash.ctx[2 * i], session.dflash.ctx[2 * i + 1]
            out[f"dflash.L{i}.k"] = k if valid == runner.W else k[:, :valid, :]
            out[f"dflash.L{i}.v"] = v if valid == runner.W else v[:, :valid, :]
    return out


def save(session, path, meta: dict | None = None, logits: mx.array | None = None) -> dict:
    """Write the session, with its token ids, to `path` (atomically: a temporary file renamed into place).
    Returns {"bytes", "seconds"}."""
    assert session._pending is None, "save() between verify() and accept()"
    t0 = time.perf_counter()
    cache = session.cache
    arrays = _arrays(session)
    if logits is not None:
        arrays["logits"] = logits.reshape(-1).astype(mx.float32)
    mx.eval(*(p for a in arrays.values() for p in (a.parts if isinstance(a, _Split) else (a,))))
    header, offset = {}, 0
    for name, a in arrays.items():
        n = a.nbytes
        header[name] = {"dtype": _DT[a.dtype][0], "shape": list(a.shape), "data_offsets": [offset, offset + n]}
        offset += n
    info_d = {
        "model": fingerprint(session.model), "dense": _dense(session.model), "pos": cache.pos, "cap": cache.cap,
        "kv_dtype": next(name for name, dt in _KV.items() if dt == cache.kv_dtype),
        "mtp": cache.mtp is not None, "mtp_n": cache.mtp_n, "tokens": list(map(int, cache.tokens)),
        "images": [list(map(int, im)) for im in cache.images], "meta": meta or {},
    }
    if getattr(session, "dflash", None) is not None:
        info_d["dflash"] = session.stepper.dflash.fingerprint
    sess_lora = getattr(session, "lora", None)
    if sess_lora is not None and getattr(sess_lora, "tag", None) is not None:
        info_d["runtime_lora"] = sess_lora.tag
    header["__metadata__"] = {"format": FORMAT, "version": str(VERSION), "info": json.dumps(info_d)}
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(head)))
            f.write(head)
            for a in arrays.values():
                for p in (a.parts if isinstance(a, _Split) else (a,)):
                    if p.nbytes:
                        f.write(memoryview(mx.contiguous(p) if not _row_contiguous(p) else p).cast("B"))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return {"bytes": 8 + len(head) + offset, "seconds": time.perf_counter() - t0}


def _row_contiguous(a: mx.array) -> bool:
    try:
        return memoryview(a).c_contiguous
    except (TypeError, ValueError):
        return False


def read_header(f) -> tuple[dict, dict, int]:
    """(tensor entries, info, offset of the data) of an open file."""
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("not a session file")
    n = struct.unpack("<Q", raw)[0]
    if n > 64 << 20:
        raise ValueError("not a session file")
    header = json.loads(f.read(n))
    md = header.pop("__metadata__", {})
    if md.get("format") != FORMAT or md.get("version") != str(VERSION):
        raise ValueError(f"not a {FORMAT} v{VERSION} file")
    return header, json.loads(md["info"]), 8 + n


def peek(path) -> tuple[dict, list[int]]:
    """The file's info and token ids, without reading its arrays."""
    with open(path, "rb") as f:
        _, info, _ = read_header(f)
    return info, info.get("tokens")


def check(stepper, info: dict, lora=None, any_runtime_lora: bool = False) -> None:
    """Raise ValueError unless a session of this info can be loaded into this model and step form."""
    model = stepper.model
    if info["model"] != fingerprint(model):
        raise ValueError("saved from another model")
    if info.get("dense", "bf16") != _dense(model):  # files from before this key: every server held BF16 matrices then
        raise ValueError(f"saved with {info.get('dense', 'bf16')} dense matrices")
    file_kv = _KV.get(info["kv_dtype"])
    if file_kv is None or (file_kv != stepper.kv_dtype and not (file_kv in (mx.float16, mx.float32) and stepper.kv_dtype in (mx.int8, mx.uint8))):
        raise ValueError(f"saved with a {info['kv_dtype']} key/value cache")
    df = getattr(stepper, "dflash", None)
    want_mtp = model.mtp is not None and df is None
    if info["mtp"] != want_mtp:
        raise ValueError("saved with" + ("" if info["mtp"] else "out") + " the MTP block")
    if df is not None and info.get("dflash") != df.fingerprint:
        raise ValueError("saved without matching DFlash2 state")
    if not any_runtime_lora:
        want_tag = None if lora is None else (lora if isinstance(lora, str) else getattr(lora, "tag", None))
        if info.get("runtime_lora") != want_tag:
            raise ValueError(f"saved with runtime_lora={info.get('runtime_lora')!r}, expected {want_tag!r}")


def load(stepper, path, lora=None) -> Loaded:
    """Read a session saved by `save` into a new `step.Session` of `stepper`."""
    from .step import Session

    model = stepper.model
    c = model.cfg
    with open(path, "rb") as f:
        entries, info, base = read_header(f)
        check(stepper, info, lora=lora)
        size, pending = os.fstat(f.fileno()).st_size, []

        def read(name, rows=0):
            """The array, at `rows` rows where it saved fewer (the saved rows, then zeros), made now and filled by
            `fill`: read straight into its memory, with no copy in numpy and none to grow it."""
            e = entries[name]
            a, b = e["data_offsets"]
            if base + b > size:
                raise ValueError(f"{name}: the file is cut short")
            shape = list(e["shape"])
            if shape and rows > shape[0]:
                shape[0] = rows
            out = empty(shape, _MX[e["dtype"]])
            pending.append((out, base + a, b - a))
            return out

        def fill():
            _fill(f.fileno(), pending)
            pending.clear()

        def kv_form(a):  # a float cache's rows into this stepper's 8-bit or 4-bit form, a part at a time
            fn = K.kv4 if stepper.kv_dtype == mx.uint8 else K.kv8
            if a.shape[0] == 0:
                return mx.zeros((0, *a.shape[1:-1], K.kv_width(a.shape[-1], stepper.kv_dtype)), dtype=stepper.kv_dtype)
            parts = [fn(a[s : s + 65536]) for s in range(0, a.shape[0], 65536)]
            mx.eval(parts)
            return parts[0] if len(parts) == 1 else mx.concatenate(parts)

        def grown(name, rows, dtype=None, form=None):  # a buffer back at its capacity: the saved rows, then zeros
            if dtype is None or _DT[dtype][0] == entries[name]["dtype"]:
                return read(name, rows)
            a = read(name)  # into another form (`form`, to `dtype`): one buffer at a time, its saved rows held only while they convert
            fill()
            a = form(a)
            if a.shape[0] < rows:
                a = mx.concatenate([a, mx.zeros((rows - a.shape[0], *a.shape[1:]), dtype=a.dtype)])
            mx.eval(a)
            return a

        def read_tail(name, n):
            """The unfinished block's raw indexer keys [kpool - 1, idx_dim] float32: accepts both new tail-only
            files ([n % kpool, idx_dim] F32) and legacy full-history v1 files ([n, idx_dim] F32 or F16)."""
            e = entries[name]
            a, b = e["data_offsets"]
            if base + b > size:
                raise ValueError(f"{name}: the file is cut short")
            shape, dt = e["shape"], e["dtype"]
            kp = c.kpool
            rem = n % kp
            if len(shape) != 2 or shape[1] != c.idx_dim or shape[0] not in (n, rem):
                raise ValueError(f"{name}: unexpected kidx shape {shape} for pos {n}")
            if dt not in ("F32", "F16"):
                raise ValueError(f"{name}: unsupported kidx dtype {dt}")
            row_bytes = c.idx_dim * (4 if dt == "F32" else 2)
            if b - a != shape[0] * row_bytes:
                raise ValueError(f"{name}: byte size mismatch")
            if rem == 0:
                return mx.zeros((kp - 1, c.idx_dim), dtype=mx.float32)
            skip = (shape[0] - rem) * row_bytes
            if dt == "F32":
                out = empty((kp - 1, c.idx_dim), mx.float32)
                pending.append((out, base + a + skip, rem * row_bytes))
                return out
            raw = os.pread(f.fileno(), rem * row_bytes, base + a + skip)
            if len(raw) != rem * row_bytes:
                raise ValueError(f"{name}: the file is cut short")
            part = mx.array(np.frombuffer(raw, dtype=np.float16).reshape(rem, c.idx_dim)).astype(mx.float32)
            out = part if rem == kp - 1 else mx.concatenate([part, mx.zeros((kp - 1 - rem, c.idx_dim), dtype=mx.float32)], axis=0)
            mx.eval(out)
            return out

        sess = Session(stepper)
        sess.lora = lora if not isinstance(lora, str) else None
        cache = sess.cache
        cache.pos, cache.cap, cache.mtp_n = info["pos"], info["cap"], info["mtp_n"]
        cache.tokens = list(info["tokens"])
        cache.images = [tuple(im) for im in info.get("images", [])]
        cache.ple_hist = read("ple_hist")
        ai = 0
        for i, st in enumerate(cache.layers):
            if isinstance(st, LinState):
                st.conv, st.S = read(f"L{i}.conv"), read(f"L{i}.S")
            else:
                if cache.cap:  # check() let a float cache into the 8-bit one only
                    st.kv = grown(f"L{i}.kv", cache.cap, stepper.kv_dtype, kv_form)
                    cache.kidx_tail[ai] = read_tail(f"L{i}.kidx", cache.pos)
                    st.pooled = grown(f"L{i}.pooled", cache.cap // c.kpool)
                ai += 1
        if cache.mtp is not None and cache.cap:
            cache.mtp.kv = grown("mtp.kv", cache.cap, stepper.kv_dtype, kv_form)
            cache.mtp_kidx_tail = read_tail("mtp.kidx", cache.mtp_n)
            cache.mtp.pooled = grown("mtp.pooled", cache.cap // c.kpool)
        cache.mtp_hs = [read("mtp.hs")] if "mtp.hs" in entries else []
        df = getattr(stepper, "dflash", None)
        df_raw = None
        if df is not None:
            valid = min(cache.pos, df.W)
            df_raw = []
            for i in range(len(df.D.layers)):
                for suffix in ("k", "v"):
                    name = f"dflash.L{i}.{suffix}"
                    if name not in entries:
                        raise ValueError(f"{name}: missing DFlash2 tensor")
                    e = entries[name]
                    if e["shape"] != [df.D.HKV, valid, df.D.DH] or e["dtype"] != "F16":
                        raise ValueError(f"{name}: unexpected shape/dtype {e['shape']}/{e['dtype']} for pos {cache.pos}")
                    df_raw.append(read(name))
        logits = read("logits") if "logits" in entries else None
        fill()
        if df is not None:
            from .dflash import DFlashState

            valid = min(cache.pos, df.W)
            if valid == 0:
                sess.dflash = df.new_state()
            elif valid < df.W:
                pad = mx.zeros((df.D.HKV, df.W - valid, df.D.DH), dtype=mx.float16)
                ctx = tuple(mx.concatenate([a, pad], axis=1) for a in df_raw)
                mx.eval(*ctx)
                sess.dflash = DFlashState(ctx, cache.pos, 0)
            else:
                sess.dflash = DFlashState(tuple(df_raw), cache.pos, 0)
    if len(cache.tokens) != cache.pos:
        raise ValueError("the token ids do not match the context")
    return Loaded(sess, info["tokens"], info["meta"], logits)


def state_bytes(session) -> int:
    return session.nbytes()
