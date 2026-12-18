"""Unified memory-mapped GGUF v2/v3 reader across single or split shard files.

Supports zero-copy raw views, copies read with plain file reads (`GGUF.read`), and float32 reference
dequantization for:
  - F32 (0), F16 (1), BF16 (30)
  - Q4_0 (2), Q4_1 (3), Q8_0 (8)
  - Q4_K (12), Q5_K (13), Q6_K (14)
  - FP8_E4M3 (26 / custom) and NVFP4 (40: 64 values = 4 UE4M3 scale bytes + 32 nibble bytes)

Shapes are exposed in NumPy / MLX order `[out, in]` (GGUF stores fastest-varying dimension first).
"""

from __future__ import annotations

import mmap
import os
import re
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ggml tensor type codes
F32 = GGML_F32 = 0
F16 = GGML_F16 = 1
Q4_0 = GGML_Q4_0 = 2
Q4_1 = GGML_Q4_1 = 3
Q8_0 = GGML_Q8_0 = 8
Q4_K = GGML_Q4_K = 12
Q5_K = GGML_Q5_K = 13
Q6_K = GGML_Q6_K = 14
BF16 = GGML_BF16 = 30
NVFP4 = GGML_NVFP4 = 40

Q4_0_BLOCK, Q4_0_BYTES = 32, 18
Q4_1_BLOCK, Q4_1_BYTES = 32, 20
Q8_0_BLOCK, Q8_0_BYTES = 32, 34
QK_K = 256
Q4_K_BYTES = 144
Q5_K_BYTES = 176
Q6_K_BYTES = 210
NVFP4_BLOCK = NVFP4_BLOCK_VALUES = 64
NVFP4_BYTES = NVFP4_BLOCK_BYTES = 36

_BLOCK_SPECS: dict[int, tuple[int, int, str]] = {
    Q4_0: (Q4_0_BLOCK, Q4_0_BYTES, "Q4_0"),
    Q4_1: (Q4_1_BLOCK, Q4_1_BYTES, "Q4_1"),
    Q8_0: (Q8_0_BLOCK, Q8_0_BYTES, "Q8_0"),
    Q4_K: (QK_K, Q4_K_BYTES, "Q4_K"),
    Q5_K: (QK_K, Q5_K_BYTES, "Q5_K"),
    Q6_K: (QK_K, Q6_K_BYTES, "Q6_K"),
    NVFP4: (NVFP4_BLOCK, NVFP4_BYTES, "NVFP4"),
}

# E2M1 values doubled (0.5 folded into UE4M3 lookup), matching ggml's kvalues_fp4.
KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def _ue4m3_lut() -> np.ndarray:
    codes = np.arange(256)
    exp = (codes >> 3) & 0xF
    man = (codes & 0x7).astype(np.float64)
    raw = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
    raw[(codes == 0) | ((codes & 0x7F) == 0x7F)] = 0.0
    return (raw * 0.5).astype(np.float32)


UE4M3_HALF_LUT = _ue4m3_lut()

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_SKIP = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type")


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]  # numpy order
    ggml_type: int
    offset: int  # absolute offset in its file
    nbytes: int
    file: "_File | None" = None


def tensor_nbytes(name: str, shape: tuple[int, ...], ggml_type: int) -> int:
    n = int(np.prod(shape)) if shape else 1
    if ggml_type == F32:
        return 4 * n
    if ggml_type in (F16, BF16):
        return 2 * n
    spec = _BLOCK_SPECS.get(ggml_type)
    if spec is not None:
        blk_vals, blk_bytes, label = spec
        if shape[-1] % blk_vals:
            raise ValueError(f"{name}: {label} row length {shape[-1]} is not a multiple of {blk_vals}")
        return (n // blk_vals) * blk_bytes
    raise ValueError(f"{name}: unsupported GGUF tensor type {ggml_type}")


READ_CHUNK = 64 << 20  # bytes per read in `GGUF.read`
READ_THREADS = 4
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def _read_pool() -> ThreadPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(READ_THREADS, thread_name_prefix="gguf-read")
        return _pool


class _File:
    def __init__(self, path: Path, skip: tuple[str, ...]):
        self.path = path
        self._f = open(path, "rb")
        self.mm = None
        try:
            self.mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        except BaseException:
            self._f.close()
            self._f = None
            raise
        self._pos = 0
        self.metadata: dict[str, object] = {}

    def close(self) -> None:
        try:
            if getattr(self, "mm", None) is not None:
                self.mm.close()
                self.mm = None
        finally:
            if getattr(self, "_f", None) is not None:
                self._f.close()
                self._f = None

    def __del__(self) -> None:
        try:
            mm = getattr(self, "mm", None)
            self.mm = None
            if mm is not None:
                try:
                    mm.close()
                except BufferError:
                    pass  # a NumPy view still holds an exported pointer; mmap_dealloc unmaps when it drops
        finally:
            f = getattr(self, "_f", None)
            self._f = None
            if f is not None:
                f.close()

    def read_into(self, out: np.ndarray, offset: int) -> None:
        """Fill the uint8 array `out` with the file's bytes from `offset`, READ_CHUNK at a time (several reads at
        once for a large tensor)."""
        mv, fd, n = memoryview(out).cast("B"), self._f.fileno(), out.nbytes

        def one(start: int) -> None:
            end = min(start + READ_CHUNK, n)
            while start < end:
                got = os.preadv(fd, [mv[start:end]], offset + start)
                if got <= 0:
                    raise EOFError(f"{self.path}: {offset + start} is past the end of the file")
                start += got

        starts = range(0, n, READ_CHUNK)
        if len(starts) == 1:
            one(0)
        else:
            list(_read_pool().map(one, starts))

    def _unpack(self, fmt: str):
        value = struct.unpack_from("<" + fmt, self.mm, self._pos)[0]
        self._pos += struct.calcsize("<" + fmt)
        return value

    def _string(self) -> str:
        n = self._unpack("Q")
        s = self.mm[self._pos : self._pos + n].decode("utf-8", "replace")
        self._pos += n
        return s

    def _value(self, vtype: int, keep: bool):
        if vtype in _SCALAR:
            return self._unpack(_SCALAR[vtype])
        if vtype == _STRING:
            return self._string()
        if vtype == _ARRAY:
            etype = self._unpack("I")
            n = self._unpack("Q")
            if etype in _SCALAR:
                fmt = _SCALAR[etype]
                out = list(struct.unpack_from(f"<{n}{fmt}", self.mm, self._pos)) if keep else None
                self._pos += struct.calcsize("<" + fmt) * n
                return out
            if etype == _STRING and not keep:
                for _ in range(n):
                    self._pos += 8 + struct.unpack_from("<Q", self.mm, self._pos)[0]
                return None
            return [self._value(etype, keep) for _ in range(n)]
        raise ValueError(f"unsupported GGUF value type {vtype}")

    def _parse(self, skip: set[str]) -> list[TensorInfo]:
        if self.mm[:4] != b"GGUF":
            raise ValueError(f"{self.path} is not a GGUF file")
        self._pos = 4
        version = self._unpack("I")
        if version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")
        n_tensors = self._unpack("Q")
        n_kv = self._unpack("Q")
        for _ in range(n_kv):
            key = self._string()
            value = self._value(self._unpack("I"), keep=key not in skip)
            if key not in skip:
                self.metadata[key] = value
        raw = []
        for _ in range(n_tensors):
            name = self._string()
            dims = [self._unpack("Q") for _ in range(self._unpack("I"))]
            raw.append((name, tuple(reversed(dims)), self._unpack("I"), self._unpack("Q")))
        align = int(self.metadata.get("general.alignment", 32))
        start = (self._pos + align - 1) // align * align
        return [TensorInfo(name, shape, t, start + off, tensor_nbytes(name, shape, t), self) for name, shape, t, off in raw]


def _dequant_q4_k(r: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize Q4_K super-blocks (..., nblk, 144) to float32."""
    flat = r.reshape(-1, Q4_K_BYTES)
    d = flat[:, 0:2].copy().view(np.float16).astype(np.float32)  # (N, 1)
    dmin = flat[:, 2:4].copy().view(np.float16).astype(np.float32)  # (N, 1)
    sc_raw = flat[:, 4:16]  # (N, 12)
    qs = flat[:, 16:144].reshape(-1, 4, 32)  # (N, 4, 32) -> 8 sub-blocks of 32

    scales = np.empty((flat.shape[0], 8), dtype=np.float32)
    mins = np.empty((flat.shape[0], 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = sc_raw[:, j] & 63
        mins[:, j] = sc_raw[:, j + 4] & 63
        scales[:, j + 4] = (sc_raw[:, j + 8] & 0xF) | ((sc_raw[:, j] >> 6) << 4)
        mins[:, j + 4] = (sc_raw[:, j + 8] >> 4) | ((sc_raw[:, j + 4] >> 6) << 4)

    q_lo = qs & 0xF  # (N, 4, 32)
    q_hi = qs >> 4   # (N, 4, 32)
    q_sub = np.stack([q_lo, q_hi], axis=2).reshape(-1, 8, 32).astype(np.float32)
    out = (d[:, :, None] * scales[:, :, None]) * q_sub - (dmin[:, :, None] * mins[:, :, None])
    return out.reshape(shape)


def _dequant_q6_k(r: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize Q6_K super-blocks (..., nblk, 210) to float32."""
    flat = r.reshape(-1, Q6_K_BYTES)
    ql = flat[:, 0:128].reshape(-1, 2, 64)
    qh = flat[:, 128:192].reshape(-1, 2, 32)
    sc = flat[:, 192:208].view(np.int8).astype(np.float32)  # (N, 16)
    d = flat[:, 208:210].copy().view(np.float16).astype(np.float32)  # (N, 1)

    q1 = ((ql[:, :, 0:32] & 0xF) | (((qh >> 0) & 3) << 4)).astype(np.int8) - 32
    q2 = ((ql[:, :, 32:64] & 0xF) | (((qh >> 2) & 3) << 4)).astype(np.int8) - 32
    q3 = ((ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int8) - 32
    q4 = ((ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int8) - 32
    q = np.concatenate([q1, q2, q3, q4], axis=2).reshape(-1, 16, 16).astype(np.float32)
    out = d[:, :, None] * sc[:, :, None] * q
    return out.reshape(shape)


def _dequant_q5_k(r: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize Q5_K super-blocks (..., nblk, 176) to float32."""
    flat = r.reshape(-1, Q5_K_BYTES)
    d = flat[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = flat[:, 2:4].copy().view(np.float16).astype(np.float32)
    sc_raw = flat[:, 4:16]
    qh = flat[:, 16:48]  # (N, 32)
    qs = flat[:, 48:176].reshape(-1, 4, 32)

    scales = np.empty((flat.shape[0], 8), dtype=np.float32)
    mins = np.empty((flat.shape[0], 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = sc_raw[:, j] & 63
        mins[:, j] = sc_raw[:, j + 4] & 63
        scales[:, j + 4] = (sc_raw[:, j + 8] & 0xF) | ((sc_raw[:, j] >> 6) << 4)
        mins[:, j + 4] = (sc_raw[:, j + 8] >> 4) | ((sc_raw[:, j + 4] >> 6) << 4)

    q_sub = np.empty((flat.shape[0], 8, 32), dtype=np.float32)
    for n in range(4):
        hb_lo = ((qh >> (2 * n)) & 1) << 4
        hb_hi = ((qh >> (2 * n + 1)) & 1) << 4
        q_sub[:, 2 * n] = (qs[:, n] & 0xF) | hb_lo
        q_sub[:, 2 * n + 1] = (qs[:, n] >> 4) | hb_hi
    out = (d[:, :, None] * scales[:, :, None]) * q_sub - (dmin[:, :, None] * mins[:, :, None])
    return out.reshape(shape)


class GGUF:
    """A model stored in one or more GGUF files. Given `-00001-of-NNNNN.gguf`, opens all shards."""

    def __init__(self, path: str | Path, extra: list[str | Path] = (), skip_keys: tuple[str, ...] = _SKIP):
        path = Path(path)
        self.path = str(path)
        paths = [path]
        m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", path.name)
        if m:
            n = int(m.group(2))
            paths += [path.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(2, n + 1)]
        paths += [Path(p) for p in extra]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing GGUF parts: {missing}")
        skip_set = set(skip_keys)
        self.files: list[_File] = []
        self.tensors: dict[str, TensorInfo] = {}
        parsed: list[list[TensorInfo]] = []
        try:
            for p in paths:
                f = _File(p, skip_keys)
                self.files.append(f)
                parsed.append(f._parse(skip_set))
        except BaseException:
            self.close()
            raise
        self.metadata: dict[str, object] = {}
        for f in reversed(self.files):
            self.metadata.update(f.metadata)
        for ts in parsed:
            for t in ts:
                self.tensors.setdefault(t.name, t)

    def close(self) -> None:
        for t in self.tensors.values():
            t.file = None
        self.tensors.clear()
        err = None
        for f in self.files:
            try:
                f.close()
            except BufferError as e:
                err = err or e
        if err is not None:
            raise err

    def __enter__(self) -> "GGUF":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def raw(self, name: str) -> np.ndarray:
        """Zero-copy view of a tensor's stored bytes.

        - F32 -> float32 `shape`
        - F16 -> float16 `shape`
        - BF16 -> uint16 bit patterns `shape`
        - Block types (Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, NVFP4) -> uint8 `(*shape[:-1], n_blocks, block_bytes)`
        """
        t = self.tensors[name]
        return self._shaped(t, np.frombuffer(t.file.mm, dtype=np.uint8, count=t.nbytes, offset=t.offset))

    def read(self, name: str) -> np.ndarray:
        """A copy of a tensor's stored bytes, in `raw`'s shape and dtype, read with plain file reads. Where the
        file is not in the system's file cache this runs at the disk's speed (11-13 GB/s on an M5 Max), where
        copying from `raw`'s mapped view faults the file in 16 KB pages at about 2 GB/s; where it is cached the
        two are about as fast. For loading whole tensors; `raw` for reading parts of one in place."""
        t = self.tensors[name]
        buf = np.empty(t.nbytes, dtype=np.uint8)
        t.file.read_into(buf, t.offset)
        return self._shaped(t, buf)

    @staticmethod
    def _shaped(t: TensorInfo, buf: np.ndarray) -> np.ndarray:
        if t.ggml_type == F32:
            return buf.view(np.float32).reshape(t.shape)
        if t.ggml_type == F16:
            return buf.view(np.float16).reshape(t.shape)
        if t.ggml_type == BF16:
            return buf.view(np.uint16).reshape(t.shape)
        blk_vals, blk_bytes, _ = _BLOCK_SPECS[t.ggml_type]
        return buf.reshape(*t.shape[:-1], t.shape[-1] // blk_vals, blk_bytes)

    def dequant(self, name: str) -> np.ndarray:
        """Dequantize a tensor to float32 (a copy). Useful for small tensors and parity tests."""
        t = self.tensors[name]
        r = self.raw(name)
        if t.ggml_type == F32:
            return r.copy()
        if t.ggml_type == F16:
            return r.astype(np.float32)
        if t.ggml_type == BF16:
            return (r.astype(np.uint32) << 16).view(np.float32)
        if t.ggml_type == Q8_0:
            d = r[..., :2].copy().view(np.float16).astype(np.float32)
            q = r[..., 2:].view(np.int8).astype(np.float32)
            return (q * d).reshape(t.shape)
        if t.ggml_type == Q4_0:
            d = r[..., :2].copy().view(np.float16).astype(np.float32)
            qs = r[..., 2:]
            nib = np.concatenate([qs & 0xF, qs >> 4], axis=-1).astype(np.float32) - 8.0
            return (nib * d).reshape(t.shape)
        if t.ggml_type == Q4_1:
            d = r[..., :2].copy().view(np.float16).astype(np.float32)
            m = r[..., 2:4].copy().view(np.float16).astype(np.float32)
            qs = r[..., 4:]
            nib = np.concatenate([qs & 0xF, qs >> 4], axis=-1).astype(np.float32)
            return (nib * d + m).reshape(t.shape)
        if t.ggml_type == NVFP4:
            d = UE4M3_HALF_LUT[r[..., :4]]  # (..., nblk, 4)
            qs = r[..., 4:].reshape(*r.shape[:-1], 4, 8)
            nib = np.concatenate([qs & 0xF, qs >> 4], axis=-1)
            return (KVALUES_FP4[nib] * d[..., None]).reshape(t.shape)
        if t.ggml_type == Q4_K:
            return _dequant_q4_k(r, t.shape)
        if t.ggml_type == Q5_K:
            return _dequant_q5_k(r, t.shape)
        if t.ggml_type == Q6_K:
            return _dequant_q6_k(r, t.shape)
        raise ValueError(f"{name}: dequant not implemented for type {t.ggml_type}")
