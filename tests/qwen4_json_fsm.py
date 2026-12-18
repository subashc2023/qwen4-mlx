"""Tests and latency benchmark for `qwen4.json_fsm` (zero-dep JSON / JSON Schema constrained decoding).

Verifies:
1. `VocabIndex` builds cleanly on the full Qwen4 tokenizer (V = 248,320).
2. Exact mask soundness & completeness against brute-force byte-level FSM stepping over a random sample + edge tokens
   (including multi-boundary BPE tokens like `{"`, `": "`, `", "`, `"},`, UTF-8, escapes, numbers).
3. Schema coverage: json_object, closed/open objects, required, additionalProperties (bool/schema), arrays (items,
   minItems, maxItems), strings (minLength, maxLength, escapes, multi-byte UTF-8), integer vs number, boolean, null,
   enum, const, anyOf/oneOf, allOf, nullable, recursive $ref/$defs, annotation keywords, invalid schema rejection.
4. Random constrained rollouts always produce valid JSON conforming to the schema.
5. Cold & warm mask latency on V = 248,320.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from qwen4.json_fsm import JsonFsm, VocabIndex, _step_bytes_from, compile_schema
from qwen4.tokenizer import Qwen4Tokenizer


def _verify_mask_exact(fsm: JsonFsm, sample_ids: list[int], label: str) -> None:
    """Assert `fsm.allowed_mask()` matches brute-force byte stepping on `sample_ids` with ZERO false positives
    and ZERO false negatives."""
    m = np.asarray(fsm.allowed_mask())
    tb = fsm.vocab.tok_bytes
    for tid in sample_ids:
        got = bool(m[tid])
        if tid == fsm.stop_id:
            want = fsm.can_stop()
        elif not tb[tid]:
            want = False
        else:
            want = bool(_step_bytes_from(fsm.nodes, fsm.states, tb[tid]))
        assert got == want, f"{label}: mismatch on tid={tid} bytes={tb[tid]!r}: mask={got} want={want} states={fsm.states[:2]}"


def _rollout(vocab: VocabIndex, tok: Qwen4Tokenizer, schema: dict | None, seed: int, max_steps: int = 128) -> str:
    rng = random.Random(seed)
    fsm = JsonFsm(vocab, compile_schema(schema), tok.im_end)
    out_ids: list[int] = []
    for _ in range(max_steps):
        if fsm.is_done():
            break
        m = np.asarray(fsm.allowed_mask())
        cands = np.flatnonzero(m)
        assert len(cands) > 0, f"dead-end state: {fsm.states}"
        # Bias slightly toward closing/short tokens so random rollouts terminate cleanly within max_steps
        if len(cands) > 64:
            # Prefer a mix of random allowed non-WS tokens and short structural/closing tokens so rollout finishes quickly
            closing = [int(i) for i in cands if i == tok.im_end or (vocab.tok_bytes[int(i)].strip() and any(c in vocab.tok_bytes[int(i)] for c in b'"}]'))]
            if closing and rng.random() < 0.35:
                tid = rng.choice(closing[:32])
            else:
                non_ws = [int(cands[rng.randrange(len(cands))]) for _ in range(32)]
                non_ws = [i for i in non_ws if i == tok.im_end or vocab.tok_bytes[i].strip()] or non_ws
                tid = rng.choice(non_ws)
        else:
            non_ws = [int(i) for i in cands if i == tok.im_end or vocab.tok_bytes[int(i)].strip()]
            tid = rng.choice(non_ws or [int(i) for i in cands])
        if tid == tok.im_end:
            assert fsm.can_stop(), f"stop_id allowed when !can_stop: {fsm.states}"
            break
        out_ids.append(tid)
        fsm.advance(tid)
    assert fsm.can_stop(), f"rollout did not finish in {max_steps} steps: {tok.decode(out_ids)!r}"
    return tok.decode(out_ids)


def _check_replay(vocab: VocabIndex, tok: Qwen4Tokenizer, schema: dict | None, text: str, expect_ok: bool = True) -> None:
    """Encode `text` with real Qwen4 BPE tokens and check that EVERY token is allowed by `JsonFsm.allowed_mask()`."""
    fsm = JsonFsm(vocab, compile_schema(schema), tok.im_end)
    ids = tok.encode(text, special=False)
    for step, tid in enumerate(ids):
        m = np.asarray(fsm.allowed_mask())
        if not bool(m[tid]):
            if expect_ok:
                raise AssertionError(
                    f"valid JSON rejected at step {step} tid={tid} ({vocab.tok_bytes[tid]!r}) of {text!r}; states={fsm.states}"
                )
            return
        fsm.advance(tid)
    ok = fsm.can_stop()
    if expect_ok:
        assert ok, f"valid JSON did not reach stoppable state: {text!r}, states={fsm.states}"
    else:
        assert not ok, f"invalid JSON unexpectedly accepted: {text!r}"


def main() -> None:
    tok = Qwen4Tokenizer()
    t0 = time.perf_counter()
    vocab = VocabIndex(tok)
    dt_init = (time.perf_counter() - t0) * 1e3
    print(f"VocabIndex built in {dt_init:.1f} ms (V={vocab.n_vocab}, non_str={len(vocab.non_str_no_ws)}+{len(vocab.non_str_ws)}, closers={len(vocab.str_closers)})")

    # Build a rich probe set of tokens: all edge BPE tokens + 4000 deterministic random tokens
    rng = random.Random(0)
    probe_strs = [
        "{", "}", "[", "]", ":", ",", '"', '""', '{"', '": "', '", "', '"},', '": {', '": [', '": true', '": false',
        '": null', '": 0', '": 1', ' "hello', ' "hello"', ' "red"', ' "red",', ' "a": 1}', ' "a": 1,', 'true', 'false',
        'null', '0', '1', '01', '-0', '-12', '3.14', '1e-5', '1E+2', '\\', '\\n', '\\"', '\\u00', '41"', ' ', '\n',
        '\t', '  "', 'name"', 'name": ', 'age": 42}', 'é', '🚀',
    ]
    sample_set = {tok.im_end, tok.eot, tok.think_c, tok.tool_o}
    for s in probe_strs:
        for tid in tok.encode(s, special=False):
            sample_set.add(tid)
        tid = vocab.bytes_to_id.get(s.encode("utf-8"))
        if tid is not None:
            sample_set.add(tid)
    # Include multi-byte UTF-8 continuation tokens, escape tokens, and random sample
    sample_set.update(vocab.utf8_cont_ids[:200])
    sample_set.update(rng.sample(range(vocab.n_vocab), 3000))
    sample_ids = sorted(sample_set)

    # 1. Closed object schema with types, required, enum, const, array, nested object, nullable, annotations
    person_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Person",
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Full name", "format": "text"},
            "age": {"type": "integer"},
            "score": {"type": "number", "nullable": True},
            "role": {"enum": ["admin", "user", "guest"]},
            "kind": {"const": "member"},
            "active": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        },
        "required": ["name", "age", "role"],
        "additionalProperties": False,
    }
    valid_people = [
        '{"name": "Alice", "age": 30, "role": "admin"}',
        '{"role":"guest","age":-5,"name":"Bob\\nSmith \\"B\\" \\u0041 🚀","score":null,"kind":"member","active":false,"tags":["a","b"]}',
        '{\n  "age": 0,\n  "score": -12.5e+2,\n  "name": "é",\n  "role": "user"\n}',
    ]
    invalid_people = [
        '{"name": "Alice", "age": 30}',  # missing required "role"
        '{"name": "Alice", "age": 30.5, "role": "admin"}',  # float for integer
        '{"name": "Alice", "age": 01, "role": "admin"}',  # leading zero
        '{"name": "Alice", "age": 30, "role": "root"}',  # bad enum
        '{"name": "Alice", "age": 30, "role": "admin", "extra": 1}',  # additionalProperties=false
        '{"name": "Alice", "age": 30, "role": "admin", "tags": []}',  # minItems=1
        '{"name": "Alice", "age": 30, "role": "admin", "tags": ["a","b","c","d"]}',  # maxItems=3
        '{"name": "Alice", "age": 30, "role": "admin",}',  # trailing comma
        '{"name": "Alice", "age": 30, "role": "admin", "kind": "other"}',  # bad const
        '{"name": "Alice", "age": 30, "role": "admin", "name": "Dup"}',  # duplicate key in closed schema
    ]
    for s in valid_people:
        _check_replay(vocab, tok, person_schema, s, expect_ok=True)
    for s in invalid_people:
        _check_replay(vocab, tok, person_schema, s, expect_ok=False)

    # Exact brute-force mask verification across every token step of a complex valid doc!
    fsm = JsonFsm(vocab, compile_schema(person_schema), tok.im_end)
    for step, tid in enumerate(tok.encode(valid_people[1], special=False)):
        _verify_mask_exact(fsm, sample_ids, f"person step {step}")
        fsm.advance(tid)
    _verify_mask_exact(fsm, sample_ids, "person done")
    assert fsm.is_done()

    # 2. json_object (open) & object with properties + additionalProperties schema
    _check_replay(vocab, tok, None, '{"any": [1, true, null, {"nested": "ok \\t\\u0020"}], "empty": {}}', True)
    _check_replay(vocab, tok, None, '[1, 2, 3]', False)

    open_typed = {
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "required": ["id"],
        "additionalProperties": {"type": "string"},
    }
    _check_replay(vocab, tok, open_typed, '{"id": 7, "note": "hi", "other": "ok"}', True)
    _check_replay(vocab, tok, open_typed, '{"id": "not-int"}', False)
    _check_replay(vocab, tok, open_typed, '{"id": 7, "extra": 123}', False)
    fsm_ot = JsonFsm(vocab, compile_schema(open_typed), tok.im_end)
    for step, tid in enumerate(tok.encode('{"id": 7, "note": "hi"}', special=False)):
        _verify_mask_exact(fsm_ot, sample_ids, f"open_typed step {step}")
        fsm_ot.advance(tid)

    # 3. anyOf / oneOf discriminated union & allOf & recursive $ref/$defs
    union_schema = {
        "anyOf": [
            {"type": "object", "properties": {"type": {"const": "ok"}, "val": {"type": "integer"}}, "required": ["type", "val"], "additionalProperties": False},
            {"type": "object", "properties": {"type": {"const": "err"}, "msg": {"type": "string"}}, "required": ["type", "msg"], "additionalProperties": False},
        ]
    }
    _check_replay(vocab, tok, union_schema, '{"type": "ok", "val": 42}', True)
    _check_replay(vocab, tok, union_schema, '{"type": "err", "msg": "boom"}', True)
    _check_replay(vocab, tok, union_schema, '{"type": "ok", "msg": "wrong"}', False)
    fsm_u = JsonFsm(vocab, compile_schema(union_schema), tok.im_end)
    for step, tid in enumerate(tok.encode('{"type": "ok", "val": 42}', special=False)):
        _verify_mask_exact(fsm_u, sample_ids, f"union step {step}")
        fsm_u.advance(tid)

    tree_schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "v": {"type": "integer"},
                    "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
                },
                "required": ["v"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/Node",
    }
    _check_replay(vocab, tok, tree_schema, '{"v": 1, "children": [{"v": 2}, {"v": 3, "children": [{"v": 4}]}]}', True)
    _check_replay(vocab, tok, tree_schema, '{"v": 1, "children": [{"v": "bad"}]}', False)

    allof_schema = {
        "allOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"], "additionalProperties": False},
        ]
    }
    _check_replay(vocab, tok, allof_schema, '{"a": 1, "b": "x"}', True)
    _check_replay(vocab, tok, allof_schema, '{"a": 1}', False)

    # Critic regressions:
    # P0 #1: recursive $ref with sibling annotations (Pydantic v2 / OpenAPI) + nullable
    rec_annot = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "v": {"type": "integer"},
                    "next": {"$ref": "#/$defs/Node", "description": "next node", "nullable": True},
                },
                "required": ["v"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/Node",
        "title": "RootNode",
    }
    _check_replay(vocab, tok, rec_annot, '{"v": 1, "next": {"v": 2, "next": null}}', True)
    _check_replay(vocab, tok, rec_annot, '{"v": 1, "next": {"v": "bad"}}', False)

    # P1 #5: maxLength never allows escape '\\' or UTF-8 lead bytes when cur == maxLength
    mx1_schema = {"type": "object", "properties": {"c": {"type": "string", "maxLength": 1}}, "required": ["c"], "additionalProperties": False}
    fsm_mx1 = JsonFsm(vocab, compile_schema(mx1_schema), tok.im_end)
    assert fsm_mx1.advance_bytes(b'{"c": "a')
    m_mx1 = np.asarray(fsm_mx1.allowed_mask())
    assert not m_mx1[vocab.bytes_to_id[b"\\"]], "backslash must be rejected at maxLength"
    assert m_mx1[vocab.bytes_to_id[b'"']], "closing quote must be allowed at maxLength"
    _verify_mask_exact(fsm_mx1, sample_ids, "maxLength=1 at cap")

    # P1 #6: heterogeneous const list + 1 != True
    het_const = {"const": [1, True, "x"]}
    _check_replay(vocab, tok, het_const, '[1, true, "x"]', True)
    _check_replay(vocab, tok, het_const, '[1, 1, "x"]', False)
    _check_replay(vocab, tok, het_const, '[true, 1, "x"]', False)

    # P1 #7: nested allOf behind $ref
    nested_allof = {
        "$defs": {
            "Base": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            "Mid": {"allOf": [{"$ref": "#/$defs/Base"}, {"properties": {"b": {"type": "string"}}, "required": ["b"]}]},
        },
        "allOf": [{"$ref": "#/$defs/Mid"}, {"properties": {"c": {"type": "boolean"}}, "required": ["c"], "additionalProperties": False}],
    }
    _check_replay(vocab, tok, nested_allof, '{"a": 1, "b": "hi", "c": true}', True)
    _check_replay(vocab, tok, nested_allof, '{"b": "hi", "c": true}', False)

    # 4. String length bounds + UTF-8 multi-byte codepoints split across tokens
    len_schema = {"type": "object", "properties": {"code": {"type": "string", "minLength": 2, "maxLength": 4}}, "required": ["code"], "additionalProperties": False}
    _check_replay(vocab, tok, len_schema, '{"code": "ab"}', True)
    _check_replay(vocab, tok, len_schema, '{"code": "a"}', False)
    _check_replay(vocab, tok, len_schema, '{"code": "abcde"}', False)
    _check_replay(vocab, tok, len_schema, '{"code": "🚀a"}', True)

    # 5. Invalid schema rejection
    for bad in (
        {"enum": []},
        {"$ref": "#/$defs/Missing"},
        {"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"},
        {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["missing"], "additionalProperties": False},
    ):
        try:
            compile_schema(bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass

    # 6. Random constrained rollouts -> all must parse via json.loads & match schema!
    for s in range(10):
        txt = _rollout(vocab, tok, person_schema, seed=100 + s)
        obj = json.loads(txt)
        assert set(obj) >= {"name", "age", "role"} and set(obj) <= {"name", "age", "role", "score", "kind", "active", "tags"}
        assert isinstance(obj["name"], str) and isinstance(obj["age"], int) and not isinstance(obj["age"], bool)
        assert obj["role"] in ("admin", "user", "guest")

    # 7. Latency benchmark on real V = 248,320
    doc = '{"name": "Ada Lovelace", "age": 36, "score": 99.5, "role": "admin", "kind": "member", "active": true, "tags": ["math", "code"]}'
    ids = tok.encode(doc, special=False)
    fsm_b = JsonFsm(vocab, compile_schema(person_schema), tok.im_end)
    cold_times = []
    for tid in ids:
        t0 = time.perf_counter()
        m = fsm_b.allowed_mask()
        cold_times.append((time.perf_counter() - t0) * 1e3)
        fsm_b.advance(tid)
    # Warm cached mask lookup (e.g. inside a long string)
    fsm_s = JsonFsm(vocab, compile_schema(person_schema), tok.im_end)
    assert fsm_s.advance_bytes(b'{"name": "hello')
    _ = fsm_s.allowed_mask()  # prime cache
    warm_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = fsm_s.allowed_mask()
        warm_times.append((time.perf_counter() - t0) * 1e3)
    cold_med = sorted(cold_times)[len(cold_times) // 2]
    cold_mean = sum(cold_times) / len(cold_times)
    warm_med = sorted(warm_times)[len(warm_times) // 2]
    print(f"Mask latency (V={vocab.n_vocab}): cold median={cold_med:.3f} ms, mean={cold_mean:.3f} ms, max={max(cold_times):.3f} ms | warm median={warm_med:.4f} ms")
    print("qwen4_json_fsm: all checks passed!")


if __name__ == "__main__":
    main()
