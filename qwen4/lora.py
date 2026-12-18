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
import math
import re
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGETS = {"linear_attn.in_proj_qkv": "attn_qkv_gate", "linear_attn.out_proj": "ssm_out", "self_attn.q_proj": "attn_q",
            "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output"}
_KEY = re.compile(r"layers\.(\d+)\.(linear_attn|self_attn)\.(\w+)\.lora_A\.weight$")
PREFIX = "base_model.model.model.language_model.layers."  # PEFT's names for the checkpoint's modules
ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_adapter_name(name: str) -> str:
    """Validate a runtime adapter identifier (URL-safe, non-empty, <= 64 chars)."""
    if not isinstance(name, str) or not ADAPTER_NAME_RE.match(name):
        raise ValueError(f"invalid adapter name {name!r}: expected [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}")
    return name


def value_heads(n_heads: int = 32, n_key: int = 16, dim: int = 128) -> np.ndarray:
    """For each value channel of the checkpoint, in order, its channel in the GGUF."""
    rep = n_heads // n_key
    src = np.array([(i % rep) * n_key + i // rep for i in range(n_heads)])
    return (src[:, None] * dim + np.arange(dim)[None]).reshape(-1)


class Lora:
    def __init__(self, path: str | Path, scale: float = 1.0):
        """path: the adapter's .safetensors, or the directory holding `adapter_model.safetensors`. scale: times the
        adapter's own (1: as released; 0: the base model)."""
        if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(float(scale)):
            raise ValueError(f"{path}: invalid scale {scale!r}")
        path = Path(path)
        if path.is_dir():
            path = path / "adapter_model.safetensors"
        self.path = path
        if not path.is_file() or path.stat().st_size < 8:
            raise ValueError(f"{path}: missing or truncated safetensors file")
        self._buf = np.memmap(path, dtype=np.uint8, mode="r")
        n = struct.unpack("<Q", bytes(self._buf[:8]))[0]
        if n > 256 << 20 or 8 + n > len(self._buf):
            raise ValueError(f"{path}: invalid safetensors header length {n}")
        try:
            self._head = json.loads(bytes(self._buf[8 : 8 + n]))
        except (ValueError, UnicodeDecodeError) as e:
            raise ValueError(f"{path}: malformed safetensors header: {e}") from e
        if not isinstance(self._head, dict):
            raise ValueError(f"{path}: safetensors header must be a JSON object")
        self._at = 8 + n
        own = 1.0
        cfg = path.with_name("adapter_config.json")
        if cfg.is_file():
            c = json.loads(cfg.read_text())
            if not isinstance(c, dict):
                raise ValueError(f"{cfg}: adapter_config.json must be a JSON object")
            r_val = float(c.get("r", 1))
            alpha_val = float(c.get("lora_alpha", r_val))
            mult_val = float(c.get("spellbreaker_mult", 1.0))
            if not (math.isfinite(r_val) and r_val > 0 and math.isfinite(alpha_val) and math.isfinite(mult_val)):
                raise ValueError(f"{cfg}: invalid r={r_val}, lora_alpha={alpha_val}, or spellbreaker_mult={mult_val}")
            own = alpha_val / r_val * mult_val
        self.cli_scale = float(scale)
        self.scale = own * float(scale)
        self.targets: dict[str, str] = {}  # GGUF tensor name -> the adapter's key up to ".lora_A.weight"
        for k in self._head:
            m = _KEY.search(k)
            if m:
                kind = f"{m.group(2)}.{m.group(3)}"
                if kind not in TARGETS:
                    raise ValueError(f"{path}: an adapter on {kind}, which this engine does not merge")
                base = k[: -len(".lora_A.weight")]
                if base + ".lora_B.weight" not in self._head:
                    raise ValueError(f"{path}: missing {base}.lora_B.weight")
                self.targets[f"blk.{m.group(1)}.{TARGETS[kind]}.weight"] = base
        if not self.targets:
            raise ValueError(f"{path}: no LoRA tensors found")
        self.rank = max(int(self._head[k + ".lora_A.weight"]["shape"][0]) for k in self.targets.values())
        self.used: set[str] = set()
        # what names the merged model: sessions kept on disk were computed with it (store.py). The whole file, weights
        # and all: two adapters of one shape have the same header, and once had the same tag
        h = hashlib.sha256(self._buf)
        h.update(f"{self.scale:.6g}".encode())
        self.tag = h.hexdigest()[:12]

    def _tensor(self, key: str) -> np.ndarray:
        t = self._head[key]
        dt = t["dtype"]
        a, b = int(t["data_offsets"][0]), int(t["data_offsets"][1])
        shape = tuple(int(x) for x in t["shape"])
        if a < 0 or b < a or self._at + b > len(self._buf):
            raise ValueError(f"{self.path}: {key} data_offsets {[a, b]} out of bounds")
        elems = 1
        for dim in shape:
            elems *= dim
        item = 4 if dt == "F32" else 2 if dt in ("BF16", "F16") else 0
        if not item:
            raise ValueError(f"{self.path}: {key} is {dt}, expected F32, BF16, or F16")
        if b - a != elems * item:
            raise ValueError(f"{self.path}: {key} byte size {b - a} != shape {shape} * {item}")
        if dt == "F32":
            return np.frombuffer(self._buf, dtype=np.float32, count=elems, offset=self._at + a).reshape(shape)
        if dt == "BF16":
            u16 = np.frombuffer(self._buf, dtype=np.uint16, count=elems, offset=self._at + a)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return np.frombuffer(self._buf, dtype=np.float16, count=elems, offset=self._at + a).reshape(shape).astype(np.float32)

    def factors(self, name: str, cfg=None) -> tuple[np.ndarray, np.ndarray] | None:
        """The adapter's A [r, in] and B [out, r] for the GGUF tensor `name`, in the GGUF's layout (B's rows for
        attn_qkv_gate, which are its first 8,192; A's columns for ssm_out), or None if the adapter leaves it."""
        key = self.targets.get(name)
        if key is None:
            return None
        A, B = self._tensor(key + ".lora_A.weight"), self._tensor(key + ".lora_B.weight")
        if cfg is None:
            return _to_gguf(name, A, B)
        return _to_gguf(name, A, B, n_heads=cfg.lin_v_heads, n_key=cfg.lin_k_heads, dim=cfg.lin_dim)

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


def _to_gguf(name: str, A: np.ndarray, B: np.ndarray, n_heads: int = 32, n_key: int = 16, dim: int = 128) -> tuple[np.ndarray, np.ndarray]:
    if name.endswith("attn_qkv_gate.weight"):
        nv = n_heads * dim
        nk2 = B.shape[0] - nv
        out = np.empty_like(B)
        out[:nk2] = B[:nk2]
        out[nk2 + value_heads(n_heads, n_key, dim)] = B[nk2:]
        B = out
    elif name.endswith("ssm_out.weight"):
        out = np.empty_like(A)
        out[:, value_heads(n_heads, n_key, dim)] = A
        A = out
    return A, B


def _to_checkpoint(name: str, A: np.ndarray, B: np.ndarray, n_heads: int = 32, n_key: int = 16, dim: int = 128) -> tuple[np.ndarray, np.ndarray]:
    if name.endswith("attn_qkv_gate.weight"):
        nv = n_heads * dim
        nk2 = B.shape[0] - nv
        B = np.concatenate([B[:nk2], B[nk2 + value_heads(n_heads, n_key, dim)]])
    elif name.endswith("ssm_out.weight"):
        A = A[:, value_heads(n_heads, n_key, dim)]
    return A, B


def save(path: str | Path, factors: dict, alpha: float, meta: dict | None = None, cfg=None) -> Path:
    """Write factors {GGUF tensor name: (A [r, in], B [out, r])}, in the GGUF's layout, as a PEFT adapter in the
    directory `path` (adapter_model.safetensors in the checkpoint's layout, adapter_config.json): what `Lora` reads,
    at scale alpha / r. meta goes into the config as it is."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    kinds = {v: k for k, v in TARGETS.items()}
    head, blobs, at, r = {}, [], 0, None
    vh = (cfg.lin_v_heads, cfg.lin_k_heads, cfg.lin_dim) if cfg is not None else (32, 16, 128)
    for name in sorted(factors):
        _, i, kind, _ = name.split(".")
        A, B = _to_checkpoint(name, *(np.asarray(x, dtype=np.float32) for x in factors[name]), *vh)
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


@dataclass(frozen=True)
class RuntimeLora:
    """Unmerged runtime LoRA packed into 10 stacked float32 MLX arrays for zero-copy per-request switching.

    Packed tuple layout (`effective_scale` pre-multiplied into B; pre-transposed to [in, r] and [r, out]):
      0: lin_qkv_A  [n_lin, d, r]               1: lin_qkv_B  [n_lin, r, 2*nk*D + nv*D]
      2: lin_out_A  [n_lin, nv*D, r]            3: lin_out_B  [n_lin, r, d]
      4: att_qkv_A  [n_att, d, 3*r]             5: att_q_B    [n_att, r, H*2*Dh]
      6: att_k_B    [n_att, r, Hkv*Dh]          7: att_v_B    [n_att, r, Hkv*Dh]
      8: att_out_A  [n_att, H*Dh, r]            9: att_out_B  [n_att, r, d]
    """

    name: str
    path: Path
    scale: float
    effective_scale: float
    rank: int
    tag: str | None
    n_targets: int
    nbytes: int
    packed: tuple | None

    @classmethod
    def from_lora(cls, lora: Lora, cfg, name: str = "") -> "RuntimeLora":
        """Materialize a validated `Lora` into stacked MLX float32 arrays matching `cfg`."""
        import mlx.core as mx

        from . import init_mlx

        init_mlx()

        d = cfg.d
        nqkv = 2 * cfg.lin_k_heads * cfg.lin_dim + cfg.lin_v_heads * cfg.lin_dim
        nvo = cfg.lin_v_heads * cfg.lin_dim
        nq = cfg.n_head * 2 * cfg.head_dim
        nkv = cfg.n_kv_head * cfg.head_dim
        no = cfg.n_head * cfg.head_dim

        lin_idx: dict[int, int] = {}
        att_idx: dict[int, int] = {}
        li = ai = 0
        for i in range(cfg.n_layer):
            if cfg.recurrent[i]:
                lin_idx[i] = li
                li += 1
            else:
                att_idx[i] = ai
                ai += 1
        n_lin, n_att = li, ai

        expected_shapes = {
            "attn_qkv_gate": (True, nqkv, d),
            "ssm_out": (True, d, nvo),
            "attn_q": (False, nq, d),
            "attn_k": (False, nkv, d),
            "attn_v": (False, nkv, d),
            "attn_output": (False, d, no),
        }

        r_max = 0
        parsed: list[tuple[int, str, np.ndarray, np.ndarray]] = []
        for gguf_name in sorted(lora.targets):
            parts = gguf_name.split(".")
            if len(parts) != 4 or parts[0] != "blk" or parts[3] != "weight":
                raise ValueError(f"{lora.path}: unexpected target {gguf_name}")
            layer = int(parts[1])
            kind = parts[2]
            if layer < 0 or layer >= cfg.n_layer or kind not in expected_shapes:
                raise ValueError(f"{lora.path}: target {gguf_name} does not match model layers (0..{cfg.n_layer - 1})")
            want_rec, out_dim, in_dim = expected_shapes[kind]
            if bool(cfg.recurrent[layer]) != want_rec:
                raise ValueError(f"{lora.path}: target {gguf_name} mismatches layer {layer} type")
            A, B = lora.factors(gguf_name, cfg=cfg)
            if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1] or A.shape[1] != in_dim or B.shape[0] != out_dim:
                raise ValueError(
                    f"{lora.path}: {gguf_name} factors A{tuple(A.shape)} B{tuple(B.shape)} mismatch expected ({out_dim}, {in_dim})"
                )
            r_max = max(r_max, int(A.shape[0]))
            parsed.append((layer, kind, A, B))

        if lora.scale == 0.0 or r_max == 0:
            return cls(
                name=name,
                path=lora.path,
                scale=lora.cli_scale,
                effective_scale=0.0,
                rank=0,
                tag=None,
                n_targets=len(parsed),
                nbytes=0,
                packed=None,
            )

        scale_f = np.float32(lora.scale)
        lin_qkv_A = np.zeros((n_lin, d, r_max), dtype=np.float32)
        lin_qkv_B = np.zeros((n_lin, r_max, nqkv), dtype=np.float32)
        lin_out_A = np.zeros((n_lin, nvo, r_max), dtype=np.float32)
        lin_out_B = np.zeros((n_lin, r_max, d), dtype=np.float32)
        att_qkv_A = np.zeros((n_att, d, 3 * r_max), dtype=np.float32)
        att_q_B = np.zeros((n_att, r_max, nq), dtype=np.float32)
        att_k_B = np.zeros((n_att, r_max, nkv), dtype=np.float32)
        att_v_B = np.zeros((n_att, r_max, nkv), dtype=np.float32)
        att_out_A = np.zeros((n_att, no, r_max), dtype=np.float32)
        att_out_B = np.zeros((n_att, r_max, d), dtype=np.float32)

        for layer, kind, A, B in parsed:
            rt = A.shape[0]
            AT = np.ascontiguousarray(A.T, dtype=np.float32)
            BT = np.ascontiguousarray(B.T, dtype=np.float32) * scale_f
            if kind == "attn_qkv_gate":
                idx = lin_idx[layer]
                lin_qkv_A[idx, :, :rt] = AT
                lin_qkv_B[idx, :rt, :] = BT
            elif kind == "ssm_out":
                idx = lin_idx[layer]
                lin_out_A[idx, :, :rt] = AT
                lin_out_B[idx, :rt, :] = BT
            elif kind == "attn_q":
                idx = att_idx[layer]
                att_qkv_A[idx, :, :rt] = AT
                att_q_B[idx, :rt, :] = BT
            elif kind == "attn_k":
                idx = att_idx[layer]
                att_qkv_A[idx, :, r_max : r_max + rt] = AT
                att_k_B[idx, :rt, :] = BT
            elif kind == "attn_v":
                idx = att_idx[layer]
                att_qkv_A[idx, :, 2 * r_max : 2 * r_max + rt] = AT
                att_v_B[idx, :rt, :] = BT
            elif kind == "attn_output":
                idx = att_idx[layer]
                att_out_A[idx, :, :rt] = AT
                att_out_B[idx, :rt, :] = BT

        packed = tuple(
            mx.array(arr)
            for arr in (lin_qkv_A, lin_qkv_B, lin_out_A, lin_out_B, att_qkv_A, att_q_B, att_k_B, att_v_B, att_out_A, att_out_B)
        )
        mx.eval(*packed)
        nbytes = sum(int(a.nbytes) for a in packed)
        return cls(
            name=name,
            path=lora.path,
            scale=lora.cli_scale,
            effective_scale=float(lora.scale),
            rank=r_max,
            tag=lora.tag,
            n_targets=len(parsed),
            nbytes=nbytes,
            packed=packed,
        )

    def lin_layer(self, li: int) -> tuple:
        p = self.packed
        return (p[0][li], p[1][li], p[2][li], p[3][li])

    def att_layer(self, ai: int) -> tuple:
        p = self.packed
        return (p[4][ai], p[5][ai], p[6][ai], p[7][ai], p[8][ai], p[9][ai])


@dataclass(frozen=True)
class LoraSpec:
    """Lightweight metadata for a registered runtime adapter (persists across `--idle-unload`)."""

    name: str
    path: Path
    scale: float
    effective_scale: float
    rank: int
    n_targets: int
    tag: str | None
    loaded_at: int


class LoraRegistry:
    """Thread-safe registry of hot-swappable runtime LoRA adapters with `--idle-unload` persistence."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root).resolve() if root is not None else None
        self._lock = threading.RLock()
        self._specs: dict[str, LoraSpec] = {}
        self._loaded: dict[str, RuntimeLora] = {}
        self._purge_tags: set[str] = set()

    def pop_purge_tags(self) -> list[str]:
        """Return and clear adapter tags removed/replaced while unloaded (for shelf purging on resume)."""
        with self._lock:
            tags = sorted(self._purge_tags)
            self._purge_tags.clear()
            return tags

    def validate_spec(self, name: str, path: str | Path, scale: float = 1.0) -> tuple[LoraSpec, Lora]:
        validate_adapter_name(name)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
            raise ValueError(f"invalid scale {scale!r}: must be a finite number")
        p = Path(path).expanduser()
        if not p.is_absolute():
            if self.root is None:
                raise ValueError(f"relative adapter path {str(path)!r} requires --lora-dir")
            resolved = (self.root / p).resolve()
            try:
                resolved.relative_to(self.root)
            except ValueError as e:
                raise ValueError(f"relative adapter path {str(path)!r} escapes --lora-dir") from e
            p = resolved
        else:
            p = p.resolve()
        if p.is_dir():
            sf = p / "adapter_model.safetensors"
        else:
            sf = p
        if not sf.is_file():
            raise FileNotFoundError(f"adapter weights not found: {sf}")
        lora = Lora(sf, scale=float(scale))
        tag = lora.tag if lora.scale != 0.0 else None
        spec = LoraSpec(
            name=name,
            path=sf,
            scale=float(scale),
            effective_scale=float(lora.scale),
            rank=lora.rank if lora.scale != 0.0 else 0,
            n_targets=len(lora.targets),
            tag=tag,
            loaded_at=int(time.time()),
        )
        return spec, lora

    def register_dir(self, root: str | Path, default_scale: float = 1.0) -> list[LoraSpec]:
        """Discover immediate `<root>/<name>/adapter_model.safetensors` directories and register specs."""
        root_p = Path(root).expanduser().resolve()
        if not root_p.is_dir():
            raise FileNotFoundError(f"lora directory not found: {root_p}")
        with self._lock:
            self.root = root_p
        specs: list[LoraSpec] = []
        for child in sorted(root_p.iterdir()):
            if not child.is_dir():
                continue
            sf = child / "adapter_model.safetensors"
            if not sf.is_file():
                continue
            spec, _ = self.validate_spec(child.name, sf, scale=default_scale)
            self.install(spec, runtime=None)
            specs.append(spec)
        return specs

    def install(self, spec: LoraSpec, runtime: RuntimeLora | None = None, *, replace: bool = True) -> tuple[LoraSpec | None, bool]:
        """Install/replace a spec and optional materialized RuntimeLora atomically under the registry lock.
        Raises `FileExistsError` when `replace=False` and `spec.name` already exists.
        Returns `(replaced_spec, old_tag_still_in_use)`."""
        with self._lock:
            old = self._specs.get(spec.name)
            if not replace and old is not None:
                raise FileExistsError(f"adapter {spec.name!r} is already loaded (pass replace=true to replace)")
            self._specs[spec.name] = spec
            if runtime is not None:
                self._loaded[spec.name] = runtime
            else:
                self._loaded.pop(spec.name, None)
            old_tag = old.tag if old is not None else None
            still_used = bool(old_tag and any(s.tag == old_tag for s in self._specs.values()))
            if old_tag and not still_used and runtime is None:
                self._purge_tags.add(old_tag)
            return old, still_used

    def materialize_one(self, name: str, cfg) -> RuntimeLora | None:
        """Materialize MLX arrays for a single registered spec (refreshing spec metadata if file changed)."""
        with self._lock:
            spec = self._specs.get(name)
            if spec is None:
                return None
            cur = self._loaded.get(name)
            if cur is not None and cur.tag == spec.tag and cur.scale == spec.scale:
                return cur
        lora = Lora(spec.path, scale=spec.scale)
        rt = RuntimeLora.from_lora(lora, cfg, name=name)
        refreshed = LoraSpec(
            name=spec.name,
            path=spec.path,
            scale=rt.scale,
            effective_scale=rt.effective_scale,
            rank=rt.rank,
            n_targets=rt.n_targets,
            tag=rt.tag,
            loaded_at=spec.loaded_at,
        )
        with self._lock:
            if self._specs.get(name) == spec:
                old_tag = spec.tag
                self._specs[name] = refreshed
                self._loaded[name] = rt
                if old_tag and old_tag != refreshed.tag and not any(s.tag == old_tag for s in self._specs.values()):
                    self._purge_tags.add(old_tag)
                return rt
            return self._loaded.get(name)

    def materialize_all(self, cfg, log=None) -> list[RuntimeLora]:
        """Materialize MLX arrays for all registered specs (skips and logs broken adapters instead of bricking base load)."""
        with self._lock:
            names = sorted(self._specs)
        out: list[RuntimeLora] = []
        for name in names:
            try:
                rt = self.materialize_one(name, cfg)
                if rt is not None:
                    out.append(rt)
            except (OSError, ValueError, KeyError, TypeError) as e:
                if log is not None:
                    log(f"lora {name!r}: skipped during load ({type(e).__name__}: {e})")
        return out

    def drop_weights(self) -> None:
        """Drop materialized MLX tensors on model unload while preserving registered specs."""
        with self._lock:
            self._loaded.clear()
            self._purge_tags.clear()

    def get(self, name: str) -> RuntimeLora | None:
        with self._lock:
            return self._loaded.get(name)

    def get_spec(self, name: str) -> LoraSpec | None:
        with self._lock:
            return self._specs.get(name)

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._specs

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._specs)

    def remove(self, name: str, *, record_purge: bool = False) -> tuple[LoraSpec | None, bool]:
        """Remove an adapter by name. Returns `(removed_spec, tag_still_in_use)`."""
        with self._lock:
            spec = self._specs.pop(name, None)
            self._loaded.pop(name, None)
            if spec is None:
                return None, False
            still_used = bool(spec.tag and any(s.tag == spec.tag for s in self._specs.values()))
            if record_purge and spec.tag and not still_used:
                self._purge_tags.add(spec.tag)
            return spec, still_used

    def info_of(self, name: str, model_id: str) -> dict | None:
        with self._lock:
            spec = self._specs.get(name)
            if spec is None:
                return None
            rt = self._loaded.get(name)
            return {
                "name": spec.name,
                "model": f"{model_id}:{spec.name}",
                "path": str(spec.path),
                "scale": spec.scale,
                "effective_scale": spec.effective_scale,
                "rank": spec.rank,
                "targets": spec.n_targets,
                "tag": spec.tag,
                "loaded": rt is not None,
                "nbytes": 0 if rt is None else rt.nbytes,
            }

    def list_info(self, model_id: str) -> list[dict]:
        with self._lock:
            return [self.info_of(n, model_id) for n in sorted(self._specs)]

    def model_entries(self, model_id: str) -> list[dict]:
        with self._lock:
            return [
                {
                    "id": f"{model_id}:{spec.name}",
                    "object": "model",
                    "created": spec.loaded_at,
                    "owned_by": "qwen4",
                    "parent": model_id,
                }
                for _, spec in sorted(self._specs.items())
            ]
