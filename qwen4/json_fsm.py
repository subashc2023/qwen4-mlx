"""Zero-dependency incremental JSON & JSON Schema finite-state recognizer for Qwen4 constrained decoding.

Builds a compact, vocabulary-indexed lookup table (`VocabIndex`) once per tokenizer (V = 248,320) so
per-token logit masks run in <0.3 ms cold and ~0.002 ms cached without scanning all 248k tokens, while
preserving multi-boundary BPE tokens such as `{"`, `": "`, `", "`, and `"},`.

Supported JSON Schema subset:
- `type`: object, array, string, integer, number, boolean, null (single or list)
- `object`: `properties`, `required`, `additionalProperties` (bool or schema)
- `array`: `items`, `minItems`, `maxItems`
- `string`: `minLength`, `maxLength`
- `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `nullable`, `$ref` / `$defs` / `definitions` (including recursive refs)
- Annotation keywords (`title`, `description`, `default`, `examples`, `$schema`, `$id`, `$comment`, `format`, `pattern`)
  are accepted and ignored so Pydantic/Zod schemas never fail validation.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from typing import Any

import mlx.core as mx
import numpy as np

from . import init_mlx

init_mlx()

from .tokenizer import Qwen4Tokenizer

MAX_DEPTH = 64
MAX_BRANCHES = 64
MASK_CACHE_SIZE = 256

_WS_BYTES = frozenset(b" \t\r\n")
_NON_STR_CHARS = frozenset(b" \t\r\n{}[]:,-0123456789.eE+truefalsn")
_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")
_ESC_SIMPLE = frozenset(b'"\\/bfnrt')
_DIGITS = frozenset(b"0123456789")
_DIGITS_19 = frozenset(b"123456789")


# --------------------------------------------------------------------------- compiled schema IR


@dataclass(frozen=True)
class AnyNode:
    pass


@dataclass(frozen=True)
class NullNode:
    pass


@dataclass(frozen=True)
class BoolNode:
    pass


@dataclass(frozen=True)
class NumberNode:
    integer_only: bool


@dataclass(frozen=True)
class StringNode:
    min_len: int = 0
    max_len: int | None = None


@dataclass(frozen=True)
class EnumStrNode:
    """Finite set of JSON-encoded string bodies including their closing quote, e.g. (b'red"', b'blue"')."""

    suffixes: tuple[bytes, ...]


@dataclass(frozen=True)
class ConstLitNode:
    """Finite set of non-string primitive JSON literals, e.g. (b'true', b'42', b'null')."""

    lits: tuple[bytes, ...]


@dataclass(frozen=True)
class ObjectNode:
    props: tuple[tuple[str, int], ...]
    prop_map: dict[str, int]
    prop_keys_encoded: tuple[tuple[bytes, str, int], ...]  # (json_escaped_key + b'"', key, val_node_id)
    required: frozenset[str]
    extra: int | None  # None => additionalProperties: false; int => node_id for extra properties


@dataclass(frozen=True)
class ArrayNode:
    item: int
    min_items: int = 0
    max_items: int | None = None


@dataclass(frozen=True)
class TupleArrayNode:
    """Fixed positional array matching exact `const` list values (preserves heterogeneity and 1 != True)."""

    items: tuple[int, ...]


@dataclass(frozen=True)
class UnionNode:
    options: tuple[int, ...]


SchemaNode = AnyNode | NullNode | BoolNode | NumberNode | StringNode | EnumStrNode | ConstLitNode | ObjectNode | ArrayNode | TupleArrayNode | UnionNode

_ANNOTATION_KEYS = frozenset({
    "title", "description", "default", "examples", "$schema", "$id", "$comment",
    "format", "pattern", "readOnly", "writeOnly", "deprecated", "$defs", "definitions",
})


class CompiledSchema:
    __slots__ = ("nodes", "root", "any_id", "key_id")

    def __init__(self, nodes: tuple[SchemaNode, ...], root: int, any_id: int):
        self.nodes = nodes
        self.root = root
        self.any_id = any_id


def _deref(ref: str, root: dict) -> Any:
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported external $ref: {ref!r}")
    cur: Any = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(cur, dict) or key not in cur:
            raise ValueError(f"unresolved $ref: {ref!r}")
        cur = cur[key]
    return cur


def _merge_all_of(parts: list[dict], root: dict) -> dict:
    """Recursively flatten and merge an `allOf` list (including nested `allOf` behind `$ref`) into one schema dict."""
    flat: list[dict] = []
    work = list(parts)
    seen_depth = 0
    while work:
        seen_depth += 1
        if seen_depth > 256:
            raise ValueError("nested allOf depth limit exceeded")
        raw = work.pop(0)
        sub = _resolve_shallow(raw, root)
        if not isinstance(sub, dict):
            raise ValueError("allOf entry must be a schema object")
        if "allOf" in sub:
            if not isinstance(sub["allOf"], list) or not sub["allOf"]:
                raise ValueError("allOf must be a non-empty list")
            rest = {k: v for k, v in sub.items() if k != "allOf"}
            extra_parts = ([rest] if rest else []) + list(sub["allOf"])
            work = extra_parts + work
            continue
        flat.append(sub)

    merged: dict[str, Any] = {}
    types: set[str] | None = None
    props: dict[str, Any] = {}
    req: set[str] = set()
    extra: Any = None
    has_extra = False
    for sub in flat:
        if "type" in sub:
            t = {sub["type"]} if isinstance(sub["type"], str) else set(sub["type"])
            types = t if types is None else (types & t)
            if not types:
                raise ValueError("unsatisfiable allOf type intersection")
        if isinstance(sub.get("properties"), dict):
            for k, v in sub["properties"].items():
                props[k] = {"allOf": [props[k], v]} if k in props else v
        if isinstance(sub.get("required"), list):
            req.update(sub["required"])
        if "additionalProperties" in sub:
            ap = sub["additionalProperties"]
            if not has_extra:
                extra, has_extra = ap, True
            elif extra is False or ap is False:
                extra = False
            elif extra is True:
                extra = ap
            elif ap is not True:
                extra = {"allOf": [extra, ap]}
        for k, v in sub.items():
            if k not in ("type", "properties", "required", "additionalProperties", "allOf"):
                merged[k] = v
    if types is not None:
        merged["type"] = next(iter(types)) if len(types) == 1 else sorted(types)
    if props:
        merged["properties"] = props
    if req:
        merged["required"] = sorted(req)
    if has_extra:
        merged["additionalProperties"] = extra
    return merged


def _resolve_shallow(schema: Any, root: dict, seen: tuple[str, ...] = ()) -> Any:
    while isinstance(schema, dict) and "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str):
            raise ValueError("$ref must be a string")
        if ref in seen:
            raise ValueError(f"direct unguarded cyclic $ref: {ref!r}")
        target = _deref(ref, root)
        if not isinstance(target, dict):
            raise ValueError(f"$ref target is not an object: {ref!r}")
        # Preserve sibling keywords if any (JSON Schema 2020-12)
        if len(schema) == 1:
            schema = target
        else:
            schema = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
        seen = seen + (ref,)
    return schema


def _encode_str_body_closed(s: str) -> bytes:
    """JSON string body + closing quote as UTF-8 bytes (without leading quote)."""
    return json.dumps(s, ensure_ascii=False).encode("utf-8")[1:]


def compile_schema(schema: dict | None) -> CompiledSchema:
    """Compile a JSON Schema dict (or None / `{"type": "object"}`) into a `CompiledSchema`."""
    if schema is None:
        schema = {"type": "object"}
    if not isinstance(schema, dict):
        raise ValueError("schema must be a JSON object")

    nodes: list[SchemaNode | None] = [AnyNode()]
    any_id = 0
    ref_slots: dict[str, int] = {}

    def alloc(node: SchemaNode | None = None) -> int:
        idx = len(nodes)
        nodes.append(node)
        return idx

    def compile_const_value(val: Any) -> int:
        if val is None:
            return alloc(NullNode())
        if isinstance(val, bool):
            return alloc(ConstLitNode((b"true" if val else b"false",)))
        if isinstance(val, (int, float)):
            return alloc(ConstLitNode((json.dumps(val).encode("ascii"),)))
        if isinstance(val, str):
            return alloc(EnumStrNode((_encode_str_body_closed(val),)))
        if isinstance(val, list):
            return alloc(TupleArrayNode(tuple(compile_const_value(x) for x in val)))
        if isinstance(val, dict):
            props_list = [(k, compile_const_value(v)) for k, v in val.items()]
            return alloc(
                ObjectNode(
                    props=tuple(props_list),
                    prop_map=dict(props_list),
                    prop_keys_encoded=tuple((_encode_str_body_closed(k), k, nid) for k, nid in props_list),
                    required=frozenset(val.keys()),
                    extra=None,
                )
            )
        raise ValueError(f"unsupported const value: {val!r}")

    def compile_node(s: Any, ref_chain: tuple[str, ...] = ()) -> int:
        if s is True:
            return any_id
        if s is False:
            raise ValueError("unsatisfiable false schema")
        if not isinstance(s, dict):
            raise ValueError("schema node must be an object or boolean")

        # Handle $ref (with optional annotation-only siblings / nullable) lazily to allow recursive schemas
        if "$ref" in s:
            non_ann = {k for k in s if k != "$ref" and k not in _ANNOTATION_KEYS}
            if non_ann <= {"nullable"}:
                ref = s["$ref"]
                if not isinstance(ref, str):
                    raise ValueError("$ref must be a string")
                if ref in ref_slots:
                    if ref in ref_chain:
                        # Cycle is valid only if a container broke the chain; ref_chain resets at containers
                        raise ValueError(f"direct unguarded cyclic $ref: {ref!r}")
                    slot = ref_slots[ref]
                else:
                    target = _deref(ref, schema)
                    slot = alloc(None)
                    ref_slots[ref] = slot
                    nid = compile_node(target, ref_chain + (ref,))
                    if nodes[slot] is None:
                        nodes[slot] = UnionNode((nid,)) if nid != slot else AnyNode()
                if s.get("nullable") is True:
                    return alloc(UnionNode((slot, alloc(NullNode()))))
                return slot
            s = _resolve_shallow(s, schema, ref_chain)

        if "allOf" in s:
            if not isinstance(s["allOf"], list) or not s["allOf"]:
                raise ValueError("allOf must be a non-empty list")
            rest = {k: v for k, v in s.items() if k != "allOf"}
            merged = _merge_all_of(([rest] if rest else []) + list(s["allOf"]), schema)
            return compile_node(merged, ref_chain)

        # anyOf / oneOf
        for comb in ("anyOf", "oneOf"):
            if comb in s:
                subs = s[comb]
                if not isinstance(subs, list) or not subs:
                    raise ValueError(f"{comb} must be a non-empty list")
                opts = [compile_node(sub, ref_chain) for sub in subs]
                if s.get("nullable") is True:
                    opts.append(alloc(NullNode()))
                return alloc(UnionNode(tuple(opts)))

        if "const" in s:
            nid = compile_const_value(s["const"])
            if s.get("nullable") is True and s["const"] is not None:
                return alloc(UnionNode((nid, alloc(NullNode()))))
            return nid

        if "enum" in s:
            vals = s["enum"]
            if not isinstance(vals, list) or not vals:
                raise ValueError("enum must be a non-empty list")
            str_sufs: list[bytes] = []
            lit_bytes: list[bytes] = []
            other_ids: list[int] = []
            for v in vals:
                if isinstance(v, str):
                    str_sufs.append(_encode_str_body_closed(v))
                elif v is None:
                    lit_bytes.append(b"null")
                elif isinstance(v, bool):
                    lit_bytes.append(b"true" if v else b"false")
                elif isinstance(v, (int, float)):
                    lit_bytes.append(json.dumps(v).encode("ascii"))
                else:
                    other_ids.append(compile_const_value(v))
            opts: list[int] = []
            if str_sufs:
                opts.append(alloc(EnumStrNode(tuple(dict.fromkeys(str_sufs)))))
            if lit_bytes:
                opts.append(alloc(ConstLitNode(tuple(dict.fromkeys(lit_bytes)))))
            opts.extend(other_ids)
            if s.get("nullable") is True and b"null" not in lit_bytes:
                opts.append(alloc(NullNode()))
            return opts[0] if len(opts) == 1 else alloc(UnionNode(tuple(opts)))

        t = s.get("type")
        if t is None:
            # Infer type if structural keywords are present
            if any(k in s for k in ("properties", "required", "additionalProperties")):
                t = "object"
            elif any(k in s for k in ("items", "minItems", "maxItems")):
                t = "array"
            elif any(k in s for k in ("minLength", "maxLength")):
                t = "string"
            else:
                return any_id

        if isinstance(t, list):
            if not t:
                raise ValueError("type list must be non-empty")
            opts = [compile_node({**s, "type": ti}, ref_chain) for ti in t]
            if s.get("nullable") is True and "null" not in t:
                opts.append(alloc(NullNode()))
            return opts[0] if len(opts) == 1 else alloc(UnionNode(tuple(opts)))

        if not isinstance(t, str):
            raise ValueError(f"invalid schema type: {t!r}")

        nid: int
        if t == "null":
            nid = alloc(NullNode())
        elif t == "boolean":
            nid = alloc(BoolNode())
        elif t == "integer":
            nid = alloc(NumberNode(integer_only=True))
        elif t == "number":
            nid = alloc(NumberNode(integer_only=False))
        elif t == "string":
            mn = int(s.get("minLength", 0))
            mx_l = s.get("maxLength")
            mx_l = None if mx_l is None else int(mx_l)
            if mn < 0 or (mx_l is not None and mx_l < mn):
                raise ValueError(f"invalid string length bounds: min={mn}, max={mx_l}")
            nid = alloc(StringNode(min_len=mn, max_len=mx_l))
        elif t == "array":
            mn = int(s.get("minItems", 0))
            mx_i = s.get("maxItems")
            mx_i = None if mx_i is None else int(mx_i)
            if mn < 0 or (mx_i is not None and mx_i < mn):
                raise ValueError(f"invalid array item bounds: min={mn}, max={mx_i}")
            # Container breaks direct ref_chain cycle!
            item_s = s.get("items", True)
            item_id = any_id if item_s is True else compile_node(item_s, ())
            nid = alloc(ArrayNode(item=item_id, min_items=mn, max_items=mx_i))
        elif t == "object":
            raw_props = s.get("properties") or {}
            if not isinstance(raw_props, dict):
                raise ValueError("properties must be a dict")
            raw_req = s.get("required") or []
            if not isinstance(raw_req, list) or not all(isinstance(r, str) for r in raw_req):
                raise ValueError("required must be a list of strings")
            ap = s.get("additionalProperties", True)
            if ap is False:
                extra_id = None
            elif ap is True:
                extra_id = any_id
            else:
                extra_id = compile_node(ap, ())
            # Container breaks direct ref_chain cycle!
            props_list = [(k, compile_node(v, ())) for k, v in raw_props.items()]
            prop_map = dict(props_list)
            req_set = frozenset(raw_req)
            if extra_id is None and not (req_set <= prop_map.keys()):
                missing = sorted(req_set - prop_map.keys())
                raise ValueError(f"required keys {missing} not in properties with additionalProperties=false")
            # For required keys absent from properties when extra_id is allowed, add them with extra_id so closed tracking works
            for rk in sorted(req_set - prop_map.keys()):
                assert extra_id is not None
                props_list.append((rk, extra_id))
                prop_map[rk] = extra_id
            nid = alloc(
                ObjectNode(
                    props=tuple(props_list),
                    prop_map=prop_map,
                    prop_keys_encoded=tuple((_encode_str_body_closed(k), k, pid) for k, pid in props_list),
                    required=req_set,
                    extra=extra_id,
                )
            )
        else:
            raise ValueError(f"unsupported schema type: {t!r}")

        if s.get("nullable") is True and t != "null":
            return alloc(UnionNode((nid, alloc(NullNode()))))
        return nid

    root_id = compile_node(schema)
    final_nodes = tuple(n if n is not None else AnyNode() for n in nodes)
    return CompiledSchema(final_nodes, root_id, any_id)


# --------------------------------------------------------------------------- UTF-8 & string scanner helpers


def _scan_str_chunk(data: bytes, esc: int = 0, u_rem: int = 0, u_lo: int = 0x80, u_hi: int = 0xBF) -> tuple[str, Any]:
    """Scan `data` inside an open JSON string starting from `(esc, u_rem, u_lo, u_hi)`.

    Returns:
      - `("bad", None)` if invalid control char, invalid escape, or invalid UTF-8 byte sequence
      - `("cont", (esc, u_rem, u_lo, u_hi, n_chars))` if entire `data` stays inside the string
      - `("close", (n_chars, suffix_bytes))` if an unescaped `"` closes the string at `i` (`suffix_bytes = data[i+1:]`)
    """
    n_chars = 0
    n = len(data)
    i = 0
    while i < n:
        b = data[i]
        i += 1
        if u_rem:
            if b < u_lo or b > u_hi:
                return ("bad", None)
            u_rem -= 1
            u_lo, u_hi = 0x80, 0xBF
            if u_rem == 0:
                n_chars += 1
            continue
        if esc:
            if esc == 1:
                if b in _ESC_SIMPLE:
                    esc = 0
                    n_chars += 1
                elif b == 0x75:  # 'u'
                    esc = 2
                else:
                    return ("bad", None)
            else:
                if b not in _HEX_BYTES:
                    return ("bad", None)
                esc = esc + 1 if esc < 5 else 0
                if esc == 0:
                    n_chars += 1
            continue
        if b < 0x80:
            if b == 0x22:  # '"'
                return ("close", (n_chars, data[i:]))
            if b == 0x5C:  # '\'
                esc = 1
                continue
            if b < 0x20:
                return ("bad", None)
            n_chars += 1
        elif 0xC2 <= b <= 0xDF:
            u_rem, u_lo, u_hi = 1, 0x80, 0xBF
        elif b == 0xE0:
            u_rem, u_lo, u_hi = 2, 0xA0, 0xBF
        elif (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
            u_rem, u_lo, u_hi = 2, 0x80, 0xBF
        elif b == 0xED:
            u_rem, u_lo, u_hi = 2, 0x80, 0x9F
        elif b == 0xF0:
            u_rem, u_lo, u_hi = 3, 0x90, 0xBF
        elif 0xF1 <= b <= 0xF3:
            u_rem, u_lo, u_hi = 3, 0x80, 0xBF
        elif b == 0xF4:
            u_rem, u_lo, u_hi = 3, 0x80, 0x8F
        else:
            return ("bad", None)
    return ("cont", (esc, u_rem, u_lo, u_hi, n_chars))


# --------------------------------------------------------------------------- VocabIndex (built once per tokenizer)


class VocabIndex:
    """Pre-indexed vocabulary tables for sub-millisecond JSON FSM token masking over V = 248,320."""

    def __init__(self, tok: Qwen4Tokenizer):
        n_vocab = tok.enc.n_vocab
        self.n_vocab = n_vocab
        special_ids = set(tok.special.values())

        tok_bytes: list[bytes] = [b""] * n_vocab
        bytes_to_id: dict[bytes, int] = {}

        # 1. Pure whitespace & non-string tokens (split by whether they start with WS)
        pure_ws: list[int] = []
        non_str_no_ws: dict[bytes, list[int]] = defaultdict(list)
        non_str_ws: dict[bytes, list[int]] = defaultdict(list)

        # 2. Inside-string tokens starting from normal state (esc=0, u_rem=0)
        mask_str_cont = np.zeros(n_vocab, dtype=np.bool_)
        str_cont_len: list[tuple[int, int]] = []  # (tid, n_chars) only used when min/max length active
        str_closers: dict[bytes, list[int]] = defaultdict(list)
        str_closers_with_len: list[tuple[int, int, bytes]] = []

        # 3. Inside-string continuation from mid-escape (esc=1..5) and mid-UTF-8 (u_rem>0)
        mask_esc1_cont = np.zeros(n_vocab, dtype=np.bool_)
        esc1_closers: dict[bytes, list[int]] = defaultdict(list)
        hex_cont_masks = [np.zeros(n_vocab, dtype=np.bool_) for _ in range(4)]  # need 1..4 hex digits
        hex_closers: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(4)]
        utf8_cont_ids: list[int] = []  # all tokens starting with 0x80..0xBF (~3-5k)

        # 4. Tokens containing a non-string prefix + opening `"` (e.g. `"`, ` "foo`, `{"`, `": "`)
        # Split by `has_ws` so states that forbid leading WS don't accept WS-prefixed openers
        open_stay_nows: dict[bytes, list[int]] = defaultdict(list)
        open_stay_ws: dict[bytes, list[int]] = defaultdict(list)
        open_close_nows: dict[bytes, dict[bytes, list[int]]] = defaultdict(lambda: defaultdict(list))
        open_close_ws: dict[bytes, dict[bytes, list[int]]] = defaultdict(lambda: defaultdict(list))
        # Sorted (after_quote_bytes, tid) per stripped prefix for exact enum/key prefix bisect
        open_by_prefix_nows: dict[bytes, list[tuple[bytes, int]]] = defaultdict(list)
        open_by_prefix_ws: dict[bytes, list[tuple[bytes, int]]] = defaultdict(list)

        # Fast-path sets for ASCII scanning
        decode_one = tok.enc.decode_single_token_bytes
        sorted_pairs: list[tuple[bytes, int]] = []

        for tid in range(n_vocab):
            if tid in special_ids:
                continue
            b = decode_one(tid)
            if not b:
                continue
            tok_bytes[tid] = b
            bytes_to_id[b] = tid
            sorted_pairs.append((b, tid))

            b0 = b[0]

            # --- A. Mid-UTF-8 continuation candidate ---
            if 0x80 <= b0 <= 0xBF:
                utf8_cont_ids.append(tid)
                continue

            # --- B. Inside-string from normal state (esc=0, u_rem=0) ---
            # Fast path for pure safe ASCII (no '"', '\\', or < 0x20): ~85% of all tokens!
            if b.isascii():
                has_q = b.find(0x22)
                has_bs = b.find(0x5C)
                # Check control bytes < 0x20 quickly
                if has_q < 0 and has_bs < 0:
                    if min(b) >= 0x20:
                        mask_str_cont[tid] = True
                else:
                    kind, info = _scan_str_chunk(b)
                    if kind == "cont":
                        mask_str_cont[tid] = True
                    elif kind == "close":
                        nc, suf = info
                        str_closers[suf].append(tid)
                        str_closers_with_len.append((tid, nc, suf))
            else:
                kind, info = _scan_str_chunk(b)
                if kind == "cont":
                    mask_str_cont[tid] = True
                elif kind == "close":
                    nc, suf = info
                    str_closers[suf].append(tid)
                    str_closers_with_len.append((tid, nc, suf))

            # --- C. Inside-string from mid-escape (esc=1..5) ---
            if b0 in _ESC_SIMPLE or b0 == 0x75:
                kind, info = _scan_str_chunk(b, esc=1)
                if kind == "cont":
                    mask_esc1_cont[tid] = True
                elif kind == "close":
                    esc1_closers[info[1]].append(tid)
            if b0 in _HEX_BYTES:
                for need in range(1, 5):  # esc = 6 - need in {5, 4, 3, 2}
                    kind, info = _scan_str_chunk(b, esc=6 - need)
                    if kind == "cont":
                        hex_cont_masks[need - 1][tid] = True
                    elif kind == "close":
                        hex_closers[need - 1][info[1]].append(tid)

            # --- D. Outside-string structural / literal / number / opener tokens ---
            if b0 in _NON_STR_CHARS or b0 == 0x22:
                qpos = b.find(0x22)
                if qpos < 0:
                    if all(c in _NON_STR_CHARS for c in b):
                        stripped = b.lstrip(b" \t\r\n")
                        if not stripped:
                            pure_ws.append(tid)
                        elif len(stripped) == len(b):
                            non_str_no_ws[b].append(tid)
                        else:
                            non_str_ws[stripped].append(tid)
                else:
                    prefix = b[:qpos]
                    if all(c in _NON_STR_CHARS for c in prefix):
                        stripped_p = prefix.lstrip(b" \t\r\n")
                        had_ws = len(stripped_p) != len(prefix)
                        after_q = b[qpos + 1 :]
                        kind, info = _scan_str_chunk(after_q)
                        if kind == "cont":
                            (open_stay_ws if had_ws else open_stay_nows)[stripped_p].append(tid)
                            (open_by_prefix_ws if had_ws else open_by_prefix_nows)[stripped_p].append((after_q, tid))
                        elif kind == "close":
                            suf = info[1]
                            (open_close_ws if had_ws else open_close_nows)[stripped_p][suf].append(tid)
                            (open_by_prefix_ws if had_ws else open_by_prefix_nows)[stripped_p].append((after_q, tid))

        sorted_pairs.sort(key=lambda p: p[0])
        self.tok_bytes = tok_bytes
        self.bytes_to_id = bytes_to_id
        self.sorted_bytes = [p[0] for p in sorted_pairs]
        self.sorted_ids = np.array([p[1] for p in sorted_pairs], dtype=np.int32)

        self.pure_ws_ids = np.array(pure_ws, dtype=np.int32)
        self.non_str_no_ws = {k: np.array(v, dtype=np.int32) for k, v in non_str_no_ws.items()}
        self.non_str_ws = {k: np.array(v, dtype=np.int32) for k, v in non_str_ws.items()}

        self.mask_str_cont = mask_str_cont
        self.str_closers = {k: np.array(v, dtype=np.int32) for k, v in str_closers.items()}
        self.str_closers_with_len = str_closers_with_len

        self.mask_esc1_cont = mask_esc1_cont
        self.esc1_closers = {k: np.array(v, dtype=np.int32) for k, v in esc1_closers.items()}
        self.hex_cont_masks = hex_cont_masks
        self.hex_closers = [{k: np.array(v, dtype=np.int32) for k, v in d.items()} for d in hex_closers]
        self.utf8_cont_ids = utf8_cont_ids

        self.open_stay_nows = {k: np.array(v, dtype=np.int32) for k, v in open_stay_nows.items()}
        self.open_stay_ws = {k: np.array(v, dtype=np.int32) for k, v in open_stay_ws.items()}
        self.open_close_nows = {p: {s: np.array(ids, dtype=np.int32) for s, ids in d.items()} for p, d in open_close_nows.items()}
        self.open_close_ws = {p: {s: np.array(ids, dtype=np.int32) for s, ids in d.items()} for p, d in open_close_ws.items()}

        self.open_prefixes_nows = tuple(sorted(set(open_stay_nows) | set(open_close_nows)))
        self.open_prefixes_ws = tuple(sorted(set(open_stay_ws) | set(open_close_ws)))

        self.open_sorted_nows: dict[bytes, tuple[list[bytes], np.ndarray]] = {}
        for p, pairs in open_by_prefix_nows.items():
            pairs.sort(key=lambda x: x[0])
            self.open_sorted_nows[p] = ([x[0] for x in pairs], np.array([x[1] for x in pairs], dtype=np.int32))
        self.open_sorted_ws: dict[bytes, tuple[list[bytes], np.ndarray]] = {}
        for p, pairs in open_by_prefix_ws.items():
            pairs.sort(key=lambda x: x[0])
            self.open_sorted_ws[p] = ([x[0] for x in pairs], np.array([x[1] for x in pairs], dtype=np.int32))

        # Precompute character lengths for mask_str_cont lazily only if a schema uses minLength/maxLength
        self._str_cont_lens: np.ndarray | None = None
        self._str_cont_ids: np.ndarray | None = None

    def str_cont_lengths(self) -> tuple[np.ndarray, np.ndarray]:
        if self._str_cont_ids is None:
            ids = np.flatnonzero(self.mask_str_cont).astype(np.int32)
            lens = np.empty(len(ids), dtype=np.int32)
            tb = self.tok_bytes
            for idx, tid in enumerate(ids):
                _, info = _scan_str_chunk(tb[int(tid)])
                # Reserve +1 char if token ends mid-escape or mid-UTF-8 so maxLength never dead-ends
                lens[idx] = info[4] + (1 if (info[0] > 0 or info[1] > 0) else 0)
            self._str_cont_ids = ids
            self._str_cont_lens = lens
        assert self._str_cont_lens is not None
        return self._str_cont_ids, self._str_cont_lens


# --------------------------------------------------------------------------- byte-level FSM

# Phases (small ints for fast tuple hashing)
PH_DONE = 0
PH_VAL = 1
PH_LIT = 2
PH_NUM = 3
PH_STR = 4
PH_ENUM_STR = 5
PH_OBJ_START = 6
PH_OBJ_COMMA = 7
PH_OBJ_KEY = 8
PH_KEY_ENUM = 9
PH_KEY_OPEN = 10
PH_OBJ_COLON = 11
PH_ARR_START = 12
PH_ARR_COMMA = 13
PH_ARR_NEXT = 14


def _expand_val(nodes: tuple[SchemaNode, ...], node_id: int, stack: tuple) -> list[tuple]:
    """Expand `PH_VAL(node_id)` through any `UnionNode`s into concrete branch states."""
    out: list[tuple] = []
    work = [node_id]
    seen_ids: set[int] = set()
    while work:
        nid = work.pop()
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        nd = nodes[nid]
        if isinstance(nd, UnionNode):
            work.extend(reversed(nd.options))
        else:
            out.append((PH_VAL, nid, stack))
    return out


def _complete_value(stack: tuple) -> tuple:
    if not stack:
        return (PH_DONE, None, ())
    top = stack[-1]
    rest = stack[:-1]
    if top[0] == 0:  # object frame: (0, obj_id, seen)
        return (PH_OBJ_COMMA, (top[1], top[2]), rest)
    # array frame: (1, arr_id, count)
    return (PH_ARR_COMMA, (top[1], top[2]), rest)


def _step_byte(nodes: tuple[SchemaNode, ...], st: tuple, b: int) -> list[tuple]:
    """Advance one `BranchState` by a single byte `b` (0..255). Returns 0..N successor states."""
    ph, det, stack = st

    if ph == PH_DONE:
        return [st] if b in _WS_BYTES else []

    if ph == PH_VAL:
        if b in _WS_BYTES:
            return [st]
        nd = nodes[det]
        if isinstance(nd, AnyNode):
            out: list[tuple] = []
            if b == 0x7B:  # '{'
                if len(stack) < MAX_DEPTH:
                    out.append((PH_OBJ_START, (-1, frozenset()), stack))
            elif b == 0x5B:  # '['
                if len(stack) < MAX_DEPTH:
                    out.append((PH_ARR_START, (-1, 0), stack))
            elif b == 0x22:  # '"'
                out.append((PH_STR, (0, 0, 0x80, 0xBF, 0, None, 0), stack))
            elif b == 0x74:  # 't'
                out.append((PH_LIT, b"rue", stack))
            elif b == 0x66:  # 'f'
                out.append((PH_LIT, b"alse", stack))
            elif b == 0x6E:  # 'n'
                out.append((PH_LIT, b"ull", stack))
            elif b == 0x2D:  # '-'
                out.append((PH_NUM, (False, 0), stack))
            elif b == 0x30:  # '0'
                out.append((PH_NUM, (False, 1), stack))
            elif b in _DIGITS_19:
                out.append((PH_NUM, (False, 2), stack))
            return out

        if isinstance(nd, NullNode):
            return [(PH_LIT, b"ull", stack)] if b == 0x6E else []
        if isinstance(nd, BoolNode):
            if b == 0x74:
                return [(PH_LIT, b"rue", stack)]
            if b == 0x66:
                return [(PH_LIT, b"alse", stack)]
            return []
        if isinstance(nd, NumberNode):
            if b == 0x2D:
                return [(PH_NUM, (nd.integer_only, 0), stack)]
            if b == 0x30:
                return [(PH_NUM, (nd.integer_only, 1), stack)]
            if b in _DIGITS_19:
                return [(PH_NUM, (nd.integer_only, 2), stack)]
            return []
        if isinstance(nd, StringNode):
            if b == 0x22:
                return [(PH_STR, (0, 0, 0x80, 0xBF, nd.min_len, nd.max_len, 0), stack)]
            return []
        if isinstance(nd, EnumStrNode):
            if b == 0x22:
                return [(PH_ENUM_STR, nd.suffixes, stack)]
            return []
        if isinstance(nd, ConstLitNode):
            rem = tuple(lit[1:] for lit in nd.lits if lit[0] == b)
            if not rem:
                return []
            out = []
            if b"" in rem:
                out.append(_complete_value(stack))
            non_empty = tuple(x for x in rem if x)
            if non_empty:
                for x in non_empty:
                    out.append((PH_LIT, x, stack))
            return out
        if isinstance(nd, ObjectNode):
            if b == 0x7B and len(stack) < MAX_DEPTH:
                return [(PH_OBJ_START, (det, frozenset()), stack)]
            return []
        if isinstance(nd, (ArrayNode, TupleArrayNode)):
            if b == 0x5B and len(stack) < MAX_DEPTH:
                return [(PH_ARR_START, (det, 0), stack)]
            return []
        return []

    if ph == PH_LIT:
        if det[0] != b:
            return []
        if len(det) == 1:
            return [_complete_value(stack)]
        return [(PH_LIT, det[1:], stack)]

    if ph == PH_NUM:
        int_only, sub = det
        if sub == 0:  # after '-'
            if b == 0x30:
                return [(PH_NUM, (int_only, 1), stack)]
            if b in _DIGITS_19:
                return [(PH_NUM, (int_only, 2), stack)]
            return []
        if sub == 1:  # after '0'
            if not int_only and b == 0x2E:  # '.'
                return [(PH_NUM, (int_only, 3), stack)]
            if not int_only and b in (0x65, 0x45):  # 'e'/'E'
                return [(PH_NUM, (int_only, 5), stack)]
            return _step_byte(nodes, _complete_value(stack), b)
        if sub == 2:  # digits
            if b in _DIGITS:
                return [st]
            if not int_only and b == 0x2E:
                return [(PH_NUM, (int_only, 3), stack)]
            if not int_only and b in (0x65, 0x45):
                return [(PH_NUM, (int_only, 5), stack)]
            return _step_byte(nodes, _complete_value(stack), b)
        if sub == 3:  # after '.'
            return [(PH_NUM, (int_only, 4), stack)] if b in _DIGITS else []
        if sub == 4:  # frac digits
            if b in _DIGITS:
                return [st]
            if b in (0x65, 0x45):
                return [(PH_NUM, (int_only, 5), stack)]
            return _step_byte(nodes, _complete_value(stack), b)
        if sub == 5:  # after 'e'/'E'
            if b in (0x2B, 0x2D):  # '+'/'-'
                return [(PH_NUM, (int_only, 6), stack)]
            if b in _DIGITS:
                return [(PH_NUM, (int_only, 7), stack)]
            return []
        if sub == 6:  # after 'e+'/'e-'
            return [(PH_NUM, (int_only, 7), stack)] if b in _DIGITS else []
        if sub == 7:  # exp digits
            if b in _DIGITS:
                return [st]
            return _step_byte(nodes, _complete_value(stack), b)
        return []

    if ph == PH_STR:
        esc, u_rem, u_lo, u_hi, mn, mx_l, cur = det
        kind, info = _scan_str_chunk(bytes((b,)), esc, u_rem, u_lo, u_hi)
        if kind == "bad":
            return []
        if kind == "close":
            if cur < mn:
                return []
            return [_complete_value(stack)]
        nesc, nrem, nlo, nhi, dc = info
        ncur = cur + dc if (mn > 0 or mx_l is not None) else 0
        if mx_l is not None and ncur + (1 if (nesc > 0 or nrem > 0) else 0) > mx_l:
            return []
        return [(PH_STR, (nesc, nrem, nlo, nhi, mn, mx_l, ncur), stack)]

    if ph == PH_ENUM_STR:
        rem = tuple(s[1:] for s in det if s[0] == b)
        if not rem:
            return []
        out = []
        if b"" in rem:
            out.append(_complete_value(stack))
        left = tuple(s for s in rem if s)
        if left:
            out.append((PH_ENUM_STR, left, stack))
        return out

    if ph == PH_OBJ_START or ph == PH_OBJ_KEY:
        if b in _WS_BYTES:
            return [st]
        obj_id, seen = det
        if obj_id == -1:  # generic AnyNode object
            if ph == PH_OBJ_START and b == 0x7D:  # '}'
                return [_complete_value(stack)]
            if b == 0x22:
                return [(PH_KEY_OPEN, (-1, seen, 0, 0, 0x80, 0xBF, None), stack)]
            return []
        obj = nodes[obj_id]
        assert isinstance(obj, ObjectNode)
        if ph == PH_OBJ_START and b == 0x7D:
            return [_complete_value(stack)] if obj.required <= seen else []
        if b == 0x22:
            if obj.extra is None:
                rem_keys = tuple((kb, k, pid) for kb, k, pid in obj.prop_keys_encoded if k not in seen)
                if not rem_keys:
                    return []
                return [(PH_KEY_ENUM, (obj_id, seen, rem_keys), stack)]
            # Open schema (additionalProperties allowed)
            key_buf = b"" if obj.props else None
            return [(PH_KEY_OPEN, (obj_id, seen, 0, 0, 0x80, 0xBF, key_buf), stack)]
        return []

    if ph == PH_KEY_ENUM:
        obj_id, seen, rem_keys = det
        nxt = []
        closed: list[tuple[str, int]] = []
        for kb, k, pid in rem_keys:
            if kb[0] == b:
                if len(kb) == 1:  # just matched closing '"'
                    closed.append((k, pid))
                else:
                    nxt.append((kb[1:], k, pid))
        out = []
        for k, pid in closed:
            out.append((PH_OBJ_COLON, pid, stack + ((0, obj_id, seen | {k}),)))
        if nxt:
            out.append((PH_KEY_ENUM, (obj_id, seen, tuple(nxt)), stack))
        return out

    if ph == PH_KEY_OPEN:
        obj_id, seen, esc, u_rem, u_lo, u_hi, key_buf = det
        kind, info = _scan_str_chunk(bytes((b,)), esc, u_rem, u_lo, u_hi)
        if kind == "bad":
            return []
        if kind == "close":
            if obj_id == -1:
                return [(PH_OBJ_COLON, 0, stack + ((0, -1, frozenset()),))]
            obj = nodes[obj_id]
            assert isinstance(obj, ObjectNode)
            if key_buf is not None:
                # Check if key_buf + b'"' matches a declared property
                target = key_buf + b'"'
                for kb, k, pid in obj.prop_keys_encoded:
                    if kb == target:
                        nseen = seen | {k} if (obj.required or obj.props) else seen
                        return [(PH_OBJ_COLON, pid, stack + ((0, obj_id, nseen),))]
            assert obj.extra is not None
            return [(PH_OBJ_COLON, obj.extra, stack + ((0, obj_id, seen),))]
        nesc, nrem, nlo, nhi, _ = info
        nbuf = None
        if key_buf is not None and obj_id >= 0:
            cand = key_buf + bytes((b,))
            obj = nodes[obj_id]
            assert isinstance(obj, ObjectNode)
            if any(kb.startswith(cand) for kb, _, _ in obj.prop_keys_encoded):
                nbuf = cand
        return [(PH_KEY_OPEN, (obj_id, seen, nesc, nrem, nlo, nhi, nbuf), stack)]

    if ph == PH_OBJ_COLON:
        if b in _WS_BYTES:
            return [st]
        if b == 0x3A:  # ':'
            return _expand_val(nodes, det, stack)
        return []

    if ph == PH_OBJ_COMMA:
        if b in _WS_BYTES:
            return [st]
        obj_id, seen = det
        if obj_id == -1:
            if b == 0x7D:
                return [_complete_value(stack)]
            if b == 0x2C:  # ','
                return [(PH_OBJ_KEY, (-1, frozenset()), stack)]
            return []
        obj = nodes[obj_id]
        assert isinstance(obj, ObjectNode)
        if b == 0x7D:
            return [_complete_value(stack)] if obj.required <= seen else []
        if b == 0x2C:
            if obj.extra is not None or len(seen) < len(obj.props):
                return [(PH_OBJ_KEY, (obj_id, seen), stack)]
        return []

    if ph == PH_ARR_START or ph == PH_ARR_NEXT:
        if b in _WS_BYTES:
            return [st]
        arr_id, count = det
        if arr_id == -1:
            if ph == PH_ARR_START and b == 0x5D:  # ']'
                return [_complete_value(stack)]
            out = []
            for ns in _expand_val(nodes, 0, stack + ((1, -1, 0),)):
                out.extend(_step_byte(nodes, ns, b))
            return out
        arr = nodes[arr_id]
        if isinstance(arr, TupleArrayNode):
            if ph == PH_ARR_START and b == 0x5D:
                return [_complete_value(stack)] if len(arr.items) == 0 else []
            if count >= len(arr.items):
                return []
            out = []
            for ns in _expand_val(nodes, arr.items[count], stack + ((1, arr_id, count + 1),)):
                out.extend(_step_byte(nodes, ns, b))
            return out
        assert isinstance(arr, ArrayNode)
        if ph == PH_ARR_START and b == 0x5D:
            return [_complete_value(stack)] if arr.min_items == 0 else []
        if arr.max_items is not None and count >= arr.max_items:
            return []
        ncount = count + 1 if (arr.min_items > 0 or arr.max_items is not None) else 0
        out = []
        for ns in _expand_val(nodes, arr.item, stack + ((1, arr_id, ncount),)):
            out.extend(_step_byte(nodes, ns, b))
        return out

    if ph == PH_ARR_COMMA:
        if b in _WS_BYTES:
            return [st]
        arr_id, count = det
        if arr_id == -1:
            if b == 0x5D:
                return [_complete_value(stack)]
            if b == 0x2C:
                return [(PH_ARR_NEXT, (-1, 0), stack)]
            return []
        arr = nodes[arr_id]
        if isinstance(arr, TupleArrayNode):
            if b == 0x5D:
                return [_complete_value(stack)] if count == len(arr.items) else []
            if b == 0x2C:
                return [(PH_ARR_NEXT, (arr_id, count), stack)] if count < len(arr.items) else []
            return []
        assert isinstance(arr, ArrayNode)
        if b == 0x5D:
            return [_complete_value(stack)] if count >= arr.min_items else []
        if b == 0x2C:
            if arr.max_items is None or count < arr.max_items:
                return [(PH_ARR_NEXT, (arr_id, count), stack)]
        return []

    return []


def _step_bytes_from(nodes: tuple[SchemaNode, ...], states: tuple[tuple, ...], data: bytes) -> tuple[tuple, ...]:
    cur = states
    for b in data:
        nxt: list[tuple] = []
        seen: set[tuple] = set()
        for st in cur:
            for ns in _step_byte(nodes, st, b):
                if ns not in seen:
                    seen.add(ns)
                    nxt.append(ns)
                    if len(nxt) >= MAX_BRANCHES:
                        break
            if len(nxt) >= MAX_BRANCHES:
                break
        if not nxt:
            return ()
        cur = tuple(nxt)
    return cur


def _branch_accepts_bytes(nodes: tuple[SchemaNode, ...], st: tuple, data: bytes) -> bool:
    return bool(_step_bytes_from(nodes, (st,), data))


def _branch_is_done(st: tuple) -> bool:
    ph, det, stack = st
    if ph == PH_DONE:
        return True
    if ph == PH_NUM and not stack and det[1] in (1, 2, 4, 7):
        return True
    return False


# --------------------------------------------------------------------------- JsonFsm


class JsonFsm:
    """Stateful JSON / JSON Schema constrained decoder bound to a `VocabIndex` and `CompiledSchema`."""

    def __init__(self, vocab: VocabIndex, compiled: CompiledSchema, stop_id: int):
        self.vocab = vocab
        self.compiled = compiled
        self.nodes = compiled.nodes
        self.stop_id = stop_id
        self.states: tuple[tuple, ...] = tuple(_expand_val(self.nodes, compiled.root, ()))
        self._mask_np_cache = lru_cache(maxsize=MASK_CACHE_SIZE)(self._compute_mask_np)
        self._mask_mx_cache = lru_cache(maxsize=MASK_CACHE_SIZE)(self._compute_mask_mx)
        self._stop_only_mx: mx.array | None = None

    @staticmethod
    def is_done_states(states: tuple[tuple, ...]) -> bool:
        """True when every active branch in `states` is in a completed root state (e.g., after root `}` / `]`)."""
        return bool(states) and all(st[0] == PH_DONE for st in states)

    def is_done(self) -> bool:
        """True when every active branch is in a completed root state (e.g., after root `}` / `]`)."""
        return self.is_done_states(self.states)

    def can_stop(self) -> bool:
        """True when at least one active branch is a complete valid root JSON value."""
        return any(_branch_is_done(st) for st in self.states)

    def next_states(self, states: tuple[tuple, ...], token_id: int) -> tuple[tuple, ...] | None:
        """Pure non-mutating transition from `states` on `token_id`; returns None on stop/empty/invalid token."""
        if token_id == self.stop_id or not (0 <= token_id < self.vocab.n_vocab):
            return None
        b = self.vocab.tok_bytes[token_id]
        if not b:
            return None
        nxt = _step_bytes_from(self.nodes, states, b)
        return nxt if nxt else None

    def advance_bytes(self, data: bytes) -> bool:
        """Advance the FSM by raw bytes (e.g. a token's bytes or a `continue_final_message` prefix).
        Returns True if the state remained non-empty."""
        nxt = _step_bytes_from(self.nodes, self.states, data)
        if not nxt:
            return False
        self.states = nxt
        return True

    def advance(self, token_id: int) -> None:
        nxt = self.next_states(self.states, token_id)
        if nxt is not None:
            self.states = nxt

    def mask_np(self, states: tuple[tuple, ...]) -> np.ndarray:
        """Return a cached read-only `np.ndarray` bool mask `[n_vocab]` for `states` (zero GPU syncs)."""
        return self._mask_np_cache(states)

    def mask_mx(self, states: tuple[tuple, ...]) -> mx.array:
        """Return a cached `mx.array` bool mask `[n_vocab]` for `states`."""
        return self._mask_mx_cache(states)

    def allowed_mask(self) -> mx.array:
        """Return a cached `mx.array` bool mask of shape `[n_vocab]` of tokens legal from the current state."""
        return self.mask_mx(self.states)

    def stop_only_mask(self) -> mx.array:
        """Return a cached one-hot `mx.array` bool mask `[n_vocab]` allowing only `self.stop_id`."""
        if self._stop_only_mx is None:
            m = np.zeros(self.vocab.n_vocab, dtype=np.bool_)
            m[self.stop_id] = True
            self._stop_only_mx = mx.array(m)
        return self._stop_only_mx

    def _compute_mask_np(self, states: tuple[tuple, ...]) -> np.ndarray:
        mask = np.zeros(self.vocab.n_vocab, dtype=np.bool_)
        for st in states:
            self._or_branch_mask(mask, st)
        if not mask.any():
            mask[self.stop_id] = True
        mask.flags.writeable = False
        return mask

    def _compute_mask_mx(self, states: tuple[tuple, ...]) -> mx.array:
        return mx.array(self._mask_np_cache(states))

    def _mark_target_bytes(self, mask: np.ndarray, targets: tuple[bytes, ...], st: tuple) -> None:
        """Mark all tokens in vocab matching a prefix of any target, or starting with a target + valid suffix."""
        v = self.vocab
        b2id = v.bytes_to_id
        sb = v.sorted_bytes
        sids = v.sorted_ids
        n_sb = len(sb)
        nodes = self.nodes
        for t in targets:
            # 1. Strict prefixes and exact match
            for k in range(1, len(t) + 1):
                tid = b2id.get(t[:k])
                if tid is not None:
                    mask[tid] = True
            # 2. Tokens longer than `t` that start with `t` (e.g. `true,`, `name": `)
            idx = bisect_left(sb, t)
            while idx < n_sb:
                tb = sb[idx]
                if not tb.startswith(t):
                    break
                if len(tb) > len(t) and _branch_accepts_bytes(nodes, st, tb):
                    mask[int(sids[idx])] = True
                idx += 1

    def _mark_open_str_from(self, mask: np.ndarray, prefix: bytes, had_ws: bool, post_open: tuple[tuple, ...], st_orig: tuple) -> None:
        """Given tokens `([ws] + prefix + '"' + rest)` where `post_open = step(st_orig, prefix + '"')`."""
        v = self.vocab
        nodes = self.nodes
        stay_map = v.open_stay_ws if had_ws else v.open_stay_nows
        close_map = v.open_close_ws if had_ws else v.open_close_nows
        sorted_map = v.open_sorted_ws if had_ws else v.open_sorted_nows

        for po in post_open:
            ph, det, stack = po
            if ph == PH_STR:
                _, _, _, _, mn, mx_l, _ = det
                if mn == 0 and mx_l is None:
                    ids = stay_map.get(prefix)
                    if ids is not None:
                        mask[ids] = True
                    post_close = _complete_value(stack)
                    for suf, cids in close_map.get(prefix, {}).items():
                        if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                            mask[cids] = True
                else:
                    # Bounded string length: check tokens in this prefix bucket
                    sp = sorted_map.get(prefix)
                    if sp is not None:
                        sbytes, sids = sp
                        for i, after_q in enumerate(sbytes):
                            if _branch_accepts_bytes(nodes, po, after_q):
                                mask[int(sids[i])] = True
            elif ph == PH_KEY_OPEN:
                obj_id, seen, _, _, _, _, key_buf = det
                # Generic extra property close state
                if obj_id == -1:
                    ids = stay_map.get(prefix)
                    if ids is not None:
                        mask[ids] = True
                    post_close = (PH_OBJ_COLON, 0, stack + ((0, -1, frozenset()),))
                    for suf, cids in close_map.get(prefix, {}).items():
                        if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                            mask[cids] = True
                else:
                    obj = nodes[obj_id]
                    assert isinstance(obj, ObjectNode) and obj.extra is not None
                    post_extra = (PH_OBJ_COLON, obj.extra, stack + ((0, obj_id, seen),))
                    if not obj.props:
                        ids = stay_map.get(prefix)
                        if ids is not None:
                            mask[ids] = True
                        for suf, cids in close_map.get(prefix, {}).items():
                            if not suf or _branch_accepts_bytes(nodes, post_extra, suf):
                                mask[cids] = True
                    else:
                        sp = sorted_map.get(prefix)
                        if sp is not None:
                            sbytes, sids = sp
                            n_sp = len(sbytes)
                            bmask = np.zeros(v.n_vocab, dtype=np.bool_)
                            ids2 = stay_map.get(prefix)
                            if ids2 is not None:
                                bmask[ids2] = True
                            for suf, cids in close_map.get(prefix, {}).items():
                                if not suf or _branch_accepts_bytes(nodes, post_extra, suf):
                                    bmask[cids] = True
                            for kb, _, _ in obj.prop_keys_encoded:
                                idx = bisect_left(sbytes, kb)
                                while idx < n_sp and sbytes[idx].startswith(kb):
                                    bmask[int(sids[idx])] = _branch_accepts_bytes(nodes, po, sbytes[idx])
                                    idx += 1
                            mask |= bmask
            elif ph == PH_ENUM_STR or ph == PH_KEY_ENUM:
                targets = det if ph == PH_ENUM_STR else tuple(kb for kb, _, _ in det[2])
                sp = sorted_map.get(prefix)
                if sp is not None:
                    sbytes, sids = sp
                    n_sp = len(sbytes)
                    idx0 = 0
                    while idx0 < n_sp and sbytes[idx0] == b"":
                        mask[int(sids[idx0])] = True
                        idx0 += 1
                    for t in targets:
                        for k in range(1, len(t) + 1):
                            sub = t[:k]
                            idx = bisect_left(sbytes, sub)
                            while idx < n_sp and sbytes[idx] == sub:
                                mask[int(sids[idx])] = True
                                idx += 1
                        idx = bisect_left(sbytes, t)
                        while idx < n_sp and sbytes[idx].startswith(t):
                            if len(sbytes[idx]) > len(t) and _branch_accepts_bytes(nodes, po, sbytes[idx]):
                                mask[int(sids[idx])] = True
                            idx += 1

    def _or_branch_mask(self, mask: np.ndarray, st: tuple) -> None:
        v = self.vocab
        nodes = self.nodes
        ph, det, stack = st

        if _branch_is_done(st):
            mask[self.stop_id] = True

        if ph == PH_DONE:
            mask[v.pure_ws_ids] = True
            return

        if ph == PH_LIT:
            self._mark_target_bytes(mask, (det,), st)
            return

        if ph == PH_ENUM_STR:
            self._mark_target_bytes(mask, det, st)
            return

        if ph == PH_KEY_ENUM:
            self._mark_target_bytes(mask, tuple(kb for kb, _, _ in det[2]), st)
            return

        if ph == PH_STR or ph == PH_KEY_OPEN:
            if ph == PH_STR:
                esc, u_rem, u_lo, u_hi, mn, mx_l, cur = det
                bounded = mn > 0 or mx_l is not None
                post_close = _complete_value(stack)
                obj_key_props = None
            else:
                obj_id, seen, esc, u_rem, u_lo, u_hi, key_buf = det
                mn, mx_l, cur, bounded = 0, None, 0, False
                if obj_id == -1:
                    post_close = (PH_OBJ_COLON, 0, stack + ((0, -1, frozenset()),))
                    obj_key_props = None
                else:
                    obj = nodes[obj_id]
                    assert isinstance(obj, ObjectNode) and obj.extra is not None
                    post_close = (PH_OBJ_COLON, obj.extra, stack + ((0, obj_id, seen),))
                    obj_key_props = (obj, key_buf) if key_buf is not None else None

            if u_rem > 0:
                tb = v.tok_bytes
                for tid in v.utf8_cont_ids:
                    if _branch_accepts_bytes(nodes, st, tb[tid]):
                        mask[tid] = True
                return

            def _fix_obj_key_props(bmask: np.ndarray) -> None:
                assert obj_key_props is not None
                obj_p, kbuf = obj_key_props
                sb, sids = v.sorted_bytes, v.sorted_ids
                n_sb = len(sb)
                for kb, _, _ in obj_p.prop_keys_encoded:
                    if kb.startswith(kbuf):
                        rem = kb[len(kbuf) :]
                        idx = bisect_left(sb, rem)
                        while idx < n_sb and sb[idx].startswith(rem):
                            bmask[int(sids[idx])] = _branch_accepts_bytes(nodes, st, sb[idx])
                            idx += 1

            if esc == 1:
                if not bounded:
                    if obj_key_props is not None:
                        bmask = v.mask_esc1_cont.copy()
                        for suf, cids in v.esc1_closers.items():
                            if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                                bmask[cids] = True
                        _fix_obj_key_props(bmask)
                        mask |= bmask
                    else:
                        mask |= v.mask_esc1_cont
                        for suf, cids in v.esc1_closers.items():
                            if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                                mask[cids] = True
                else:
                    # Bounded string length inside escape: rare; scan esc1 valid tokens
                    ids = np.flatnonzero(v.mask_esc1_cont)
                    tb = v.tok_bytes
                    for tid in ids:
                        if _branch_accepts_bytes(nodes, st, tb[int(tid)]):
                            mask[int(tid)] = True
                    for cids in v.esc1_closers.values():
                        for tid in cids:
                            if _branch_accepts_bytes(nodes, st, tb[int(tid)]):
                                mask[int(tid)] = True
                return

            if esc >= 2:
                need = 6 - esc  # 1..4
                if not bounded:
                    if obj_key_props is not None:
                        bmask = v.hex_cont_masks[need - 1].copy()
                        for suf, cids in v.hex_closers[need - 1].items():
                            if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                                bmask[cids] = True
                        _fix_obj_key_props(bmask)
                        mask |= bmask
                    else:
                        mask |= v.hex_cont_masks[need - 1]
                        for suf, cids in v.hex_closers[need - 1].items():
                            if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                                mask[cids] = True
                else:
                    ids = np.flatnonzero(v.hex_cont_masks[need - 1])
                    tb = v.tok_bytes
                    for tid in ids:
                        if _branch_accepts_bytes(nodes, st, tb[int(tid)]):
                            mask[int(tid)] = True
                    for cids in v.hex_closers[need - 1].values():
                        for tid in cids:
                            if _branch_accepts_bytes(nodes, st, tb[int(tid)]):
                                mask[int(tid)] = True
                return

            # Normal inside-string state (esc == 0, u_rem == 0)
            if not bounded:
                if obj_key_props is not None:
                    bmask = v.mask_str_cont.copy()
                    for suf, cids in v.str_closers.items():
                        if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                            bmask[cids] = True
                    _fix_obj_key_props(bmask)
                    mask |= bmask
                else:
                    mask |= v.mask_str_cont
                    for suf, cids in v.str_closers.items():
                        if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                            mask[cids] = True
            else:
                cont_ids, cont_lens = v.str_cont_lengths()
                if mx_l is None:
                    mask[cont_ids] = True
                else:
                    mask[cont_ids[cont_lens <= (mx_l - cur)]] = True
                for tid, nc, suf in v.str_closers_with_len:
                    tot = cur + nc
                    if tot >= mn and (mx_l is None or tot <= mx_l):
                        if not suf or _branch_accepts_bytes(nodes, post_close, suf):
                            mask[tid] = True
            return

        # --- Structural / PH_VAL / PH_NUM / PH_OBJ_* / PH_ARR_* ---
        allows_ws = bool(_step_byte(nodes, st, 0x20))
        if allows_ws:
            mask[v.pure_ws_ids] = True

        # Non-string tokens without leading WS
        for b, ids in v.non_str_no_ws.items():
            if _branch_accepts_bytes(nodes, st, b):
                mask[ids] = True

        # Non-string tokens WITH leading WS (only if leading WS is legal)
        if allows_ws:
            st_ws = tuple(_step_byte(nodes, st, 0x20))
            for b, ids in v.non_str_ws.items():
                if _step_bytes_from(nodes, st_ws, b):
                    mask[ids] = True

        # String-opening tokens (`[ws] + prefix + '"' + rest`)
        for prefix in v.open_prefixes_nows:
            post_open = _step_bytes_from(nodes, (st,), prefix + b'"')
            if post_open:
                self._mark_open_str_from(mask, prefix, False, post_open, st)
        if allows_ws:
            st_ws = tuple(_step_byte(nodes, st, 0x20))
            for prefix in v.open_prefixes_ws:
                post_open = _step_bytes_from(nodes, st_ws, prefix + b'"')
                if post_open:
                    self._mark_open_str_from(mask, prefix, True, post_open, st)
