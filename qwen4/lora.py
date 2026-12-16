"""A LoRA adapter merged into the attention matrices as the model is loaded (`--lora`).

The adapter is PEFT's `adapter_model.safetensors` for the original checkpoint (with `adapter_config.json` beside
it: `lora_alpha / r`, times `spellbreaker_mult` if there, is the scale), on the attention projections only:

    layers.i.linear_attn.in_proj_qkv [8192, d]   blk.i.attn_qkv_gate, its first 8192 rows (the gate's rows stay)
    layers.i.linear_attn.out_proj    [d, 4096]   blk.i.ssm_out
    layers.i.self_attn.{q,k,v,o}_proj            blk.i.attn_q, attn_k, attn_v, attn_output

The GGUF holds the linear attention's 32 value heads in another order than the checkpoint (original head i, which
reads key head i // 2, is the GGUF's head (i % 2) * 16 + i // 2, which reads key head j % 16): the value rows of
in_proj_qkv and the columns of out_proj move with them. Checked against the checksums a release's MANIFEST.json
gives for the checkpoint's tensors (tests/qwen4_lora.py): with that order all 100 are this GGUF's bytes.

W + scale * B @ A is computed in float32 from the BF16 matrix and rounded back to BF16, before it is held at
Q8_0 or not, so the merged model costs what the model costs. The drafter is not touched: it drafts as the base
model would, and the merged model checks its drafts.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

TARGETS = {"linear_attn.in_proj_qkv": "attn_qkv_gate", "linear_attn.out_proj": "ssm_out", "self_attn.q_proj": "attn_q",
            "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output"}
_KEY = re.compile(r"layers\.(\d+)\.(linear_attn|self_attn)\.(\w+)\.lora_A\.weight$")
PREFIX = "base_model.model.model.language_model.layers."  # PEFT's names for the checkpoint's modules


def value_heads(n_heads: int = 32, n_key: int = 16, dim: int = 128) -> np.ndarray:
    """For each value channel of the checkpoint, in order, its channel in the GGUF."""
    rep = n_heads // n_key
    src = np.array([(i % rep) * n_key + i // rep for i in range(n_heads)])
    return (src[:, None] * dim + np.arange(dim)[None]).reshape(-1)


class Lora:
    def __init__(self, path: str | Path, scale: float = 1.0):
        """path: the adapter's .safetensors, or the directory holding `adapter_model.safetensors`. scale: times the
        adapter's own (1: as released; 0: the base model)."""
        path = Path(path)
        if path.is_dir():
            path = path / "adapter_model.safetensors"
        self.path = path
        self._buf = np.memmap(path, dtype=np.uint8, mode="r")
        n = struct.unpack("<Q", bytes(self._buf[:8]))[0]
        self._head = json.loads(bytes(self._buf[8 : 8 + n]))
        self._at = 8 + n
        own = 1.0
        cfg = path.with_name("adapter_config.json")
        if cfg.is_file():
            c = json.loads(cfg.read_text())
            own = float(c.get("lora_alpha", c.get("r", 1))) / float(c.get("r", 1)) * float(c.get("spellbreaker_mult", 1.0))
        self.scale = own * scale
        self.targets: dict[str, str] = {}  # GGUF tensor name -> the adapter's key up to ".lora_A.weight"
        for k in self._head:
            m = _KEY.search(k)
            if m:
                kind = f"{m.group(2)}.{m.group(3)}"
                if kind not in TARGETS:
                    raise ValueError(f"{path}: an adapter on {kind}, which this engine does not merge")
                self.targets[f"blk.{m.group(1)}.{TARGETS[kind]}.weight"] = k[: -len(".lora_A.weight")]
        if not self.targets:
            raise ValueError(f"{path}: no LoRA tensors found")
        self.used: set[str] = set()
        # what names the merged model: sessions kept on disk were computed with it (store.py). The whole file, weights
        # and all: two adapters of one shape have the same header, and once had the same tag
        h = hashlib.sha256(self._buf)
        h.update(f"{self.scale:.6g}".encode())
        self.tag = h.hexdigest()[:12]

    def _tensor(self, key: str) -> np.ndarray:
        t = self._head[key]
        if t["dtype"] != "F32":
            raise ValueError(f"{self.path}: {key} is {t['dtype']}, expected F32")
        a, b = t["data_offsets"]
        return np.frombuffer(self._buf, dtype=np.float32, count=(b - a) // 4, offset=self._at + a).reshape(t["shape"])

    def factors(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        """The adapter's A [r, in] and B [out, r] for the GGUF tensor `name`, in the GGUF's layout (B's rows for
        attn_qkv_gate, which are its first 8,192; A's columns for ssm_out), or None if the adapter leaves it."""
        key = self.targets.get(name)
        if key is None:
            return None
        A, B = self._tensor(key + ".lora_A.weight"), self._tensor(key + ".lora_B.weight")
        return _to_gguf(name, A, B)

    def delta(self, name: str, shape: tuple) -> np.ndarray | None:
        """What to add to the GGUF tensor `name` (float32, the GGUF's layout), or None if the adapter leaves it."""
        if name not in self.targets or not self.scale:
            return None
        A, B = self.factors(name)
        d = np.float32(self.scale) * (B @ A)
        self.used.add(name)
        if name.endswith("attn_qkv_gate.weight"):  # [q | k | v] rows, then the gate's, which no adapter has
            d = np.concatenate([d, np.zeros((shape[0] - d.shape[0], d.shape[1]), dtype=np.float32)])
        if d.shape != tuple(shape):
            raise ValueError(f"{self.path}: {self.targets[name]} is {d.shape}, the model's {name} {tuple(shape)}")
        return d

    def check(self) -> None:
        """After loading: every tensor of the adapter went somewhere."""
        missed = sorted(set(self.targets) - self.used)
        if missed and self.scale:
            raise ValueError(f"{self.path}: {len(missed)} adapter tensors have no place in this model, e.g. {missed[0]}")


def target_rows(name: str, rows: int) -> int:
    """The rows of the GGUF tensor `name` (which has `rows`) an adapter's B has: all but attn_qkv_gate's gate rows."""
    return rows * 2 // 3 if name.endswith("attn_qkv_gate.weight") else rows


def _to_gguf(name: str, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if name.endswith("attn_qkv_gate.weight"):
        nv = B.shape[0] // 2
        out = np.empty_like(B)
        out[:nv] = B[:nv]
        out[nv + value_heads()] = B[nv:]
        B = out
    elif name.endswith("ssm_out.weight"):
        out = np.empty_like(A)
        out[:, value_heads()] = A
        A = out
    return A, B


def _to_checkpoint(name: str, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if name.endswith("attn_qkv_gate.weight"):
        nv = B.shape[0] // 2
        B = np.concatenate([B[:nv], B[nv + value_heads()]])
    elif name.endswith("ssm_out.weight"):
        A = A[:, value_heads()]
    return A, B


def save(path: str | Path, factors: dict, alpha: float, meta: dict | None = None) -> Path:
    """Write factors {GGUF tensor name: (A [r, in], B [out, r])}, in the GGUF's layout, as a PEFT adapter in the
    directory `path` (adapter_model.safetensors in the checkpoint's layout, adapter_config.json): what `Lora` reads,
    at scale alpha / r. meta goes into the config as it is."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    kinds = {v: k for k, v in TARGETS.items()}
    head, blobs, at, r = {}, [], 0, None
    for name in sorted(factors):
        _, i, kind, _ = name.split(".")
        A, B = _to_checkpoint(name, *(np.asarray(x, dtype=np.float32) for x in factors[name]))
        r = A.shape[0]
        for part, x in (("lora_A", A), ("lora_B", B)):
            b = np.ascontiguousarray(x).tobytes()
            head[f"{PREFIX}{i}.{kinds[kind]}.{part}.weight"] = {"dtype": "F32", "shape": list(x.shape), "data_offsets": [at, at + len(b)]}
            blobs.append(b)
            at += len(b)
    h = json.dumps(head, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    tmp = path / "adapter_model.safetensors.tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)
    tmp.replace(path / "adapter_model.safetensors")
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": r, "lora_alpha": float(alpha), "lora_dropout": 0.0, "bias": "none",
           "fan_in_fan_out": False, "target_modules": sorted({kinds[n.split(".")[2]].split(".")[1] for n in factors}),
           "base_model_name_or_path": "Qwen/Qwen4-35B-A3B"}
    if meta:
        cfg["qwen4_mlx"] = meta
    (path / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return path
