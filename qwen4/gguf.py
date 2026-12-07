"""Memory-mapped GGUF reader for Qwen4: metadata, and raw tensor bytes across split files.

Types: F32, F16, BF16 and Q8_0 (blocks of 32 int8 values after one f16 scale). Shapes are in
numpy order (GGUF stores dimensions fastest-varying first).
"""

from __future__ import annotations

import mmap
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

F32, F16, Q8_0, BF16 = 0, 1, 8, 30
Q8_0_BLOCK = 32
Q8_0_BYTES = 34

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
    file: "_File"


def _nbytes(name: str, shape: tuple[int, ...], ggml_type: int) -> int:
    n = int(np.prod(shape)) if shape else 1
    if ggml_type == F32:
        return 4 * n
    if ggml_type in (F16, BF16):
        return 2 * n
    if ggml_type == Q8_0:
        if shape[-1] % Q8_0_BLOCK:
            raise ValueError(f"{name}: Q8_0 row length {shape[-1]} is not a multiple of 32")
        return n // Q8_0_BLOCK * Q8_0_BYTES
    raise ValueError(f"{name}: unsupported tensor type {ggml_type}")


class _File:
    def __init__(self, path: Path, skip: tuple[str, ...]):
        self.path = path
        self._f = open(path, "rb")
        self.mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self._pos = 0
        self.metadata: dict[str, object] = {}
        self.tensors: list[TensorInfo] = []
        self._parse(set(skip))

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

    def _parse(self, skip: set[str]):
        if self.mm[:4] != b"GGUF":
            raise ValueError(f"{self.path} is not a GGUF file")
        self._pos = 4
        if self._unpack("I") not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version")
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
        for name, shape, t, off in raw:
            self.tensors.append(TensorInfo(name, shape, t, start + off, _nbytes(name, shape, t), self))


class GGUF:
    """A model in one or more GGUF files. Given the first file of a split set, opens the rest."""

    def __init__(self, path: str | Path, extra: list[str | Path] = (), skip_keys: tuple[str, ...] = _SKIP):
        path = Path(path)
        paths = [path]
        m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", path.name)
        if m:
            n = int(m.group(2))
            paths += [path.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(2, n + 1)]
        paths += [Path(p) for p in extra]
        self.files = [_File(p, skip_keys) for p in paths if p.exists()]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing GGUF parts: {missing}")
        self.metadata = dict(self.files[0].metadata)
        self.tensors: dict[str, TensorInfo] = {}
        for f in self.files:
            for t in f.tensors:
                self.tensors.setdefault(t.name, t)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def raw(self, name: str) -> np.ndarray:
        """Zero-copy view of a tensor's stored bytes.

        F32 -> float32, F16 -> float16, BF16 -> uint16 bit patterns,
        Q8_0 -> uint8 of shape (*shape[:-1], shape[-1] // 32, 34).
        """
        t = self.tensors[name]
        buf = np.frombuffer(t.file.mm, dtype=np.uint8, count=t.nbytes, offset=t.offset)
        if t.ggml_type == F32:
            return buf.view(np.float32).reshape(t.shape)
        if t.ggml_type == F16:
            return buf.view(np.float16).reshape(t.shape)
        if t.ggml_type == BF16:
            return buf.view(np.uint16).reshape(t.shape)
        return buf.reshape(*t.shape[:-1], t.shape[-1] // Q8_0_BLOCK, Q8_0_BYTES)

    def dequant(self, name: str) -> np.ndarray:
        """The tensor as float32 (a copy). For small tensors and tests."""
        t = self.tensors[name]
        r = self.raw(name)
        if t.ggml_type == BF16:
            return (r.astype(np.uint32) << 16).view(np.float32)
        if t.ggml_type == Q8_0:
            d = r[..., :2].copy().view(np.float16).astype(np.float32)
            q = r[..., 2:].view(np.int8).astype(np.float32)
            return (q * d).reshape(t.shape)
        return r.astype(np.float32)
