"""Unit tests for incremental streaming tool-call parsing in `ResponseParser(stream_tools=True)`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwen4.tokenizer import Qwen4Tokenizer, ResponseParser, parse_tool_call

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "line": {"type": "integer"},
                    "flags": {"type": "array", "items": {"type": "string"}},
                    "extra": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _run_stream(tok: Qwen4Tokenizer, text: str, thinking: bool = False, tools=TOOLS, byte_chunks: list[int] | None = None):
    p = ResponseParser(tok, thinking=thinking, tools=tools, stream_tools=True)
    ids = tok.encode(text, special=True) if byte_chunks is None else byte_chunks
    events = []
    for tid in ids:
        events.extend(p.feed(tid))
    events.extend(p.finish())
    return p, events


def _reconstruct_calls(events: list[tuple]) -> tuple[list[dict], list[dict]]:
    """Reconstruct streamed calls (by index) and verify every delta stream yields valid JSON."""
    active: dict[int, dict] = {}
    done: list[dict] = []
    aborted: list[dict] = []
    for kind, val in events:
        if kind == "tool_call_start":
            idx = val["index"]
            assert idx not in active
            active[idx] = {"index": idx, "name": val["name"], "parts": []}
        elif kind == "tool_call_delta":
            active[val["index"]]["parts"].append(val["delta"])
        elif kind == "tool_call_end":
            entry = active.pop(val["index"])
            if val["call"] is not None:
                raw_json = "".join(entry["parts"])
                parsed = json.loads(raw_json)
                assert parsed == val["call"]["arguments"], (parsed, val["call"]["arguments"])
                done.append({"name": entry["name"], "arguments": parsed, "deltas": entry["parts"], "raw_json": raw_json})
            else:
                aborted.append({"name": entry["name"], "raw": val["raw"], "deltas": entry["parts"]})
    assert not active, f"unclosed tool calls: {active}"
    return done, aborted


def main() -> None:
    tok = Qwen4Tokenizer()

    # 1. Pure string streaming + typed params + multi-byte UTF-8 + newlines/quotes/backslashes + </function> inside string
    body = (
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n/tmp/a.py\n</parameter>\n"
        "<parameter=content>\nline1 \"quoted\" \\path\n</function>\nline2 🚀 é\n\n</parameter>\n"
        "<parameter=line>\n42\n</parameter>\n"
        "<parameter=flags>\n[\"a\", \"b\"]\n</parameter>\n"
        "<parameter=extra>\n123\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    p, events = _run_stream(tok, body)
    done, aborted = _reconstruct_calls(events)
    assert not aborted and len(done) == 1
    assert len(p.tool_calls) == 1
    expected = parse_tool_call(body[len("<tool_call>") : -len("</tool_call>")], p.params)
    assert done[0]["arguments"] == expected["arguments"]
    assert p.tool_calls[0] == expected
    # Confirm `content` streamed incrementally across multiple delta events (not one big chunk!)
    assert len(done[0]["deltas"]) > 8, f"expected incremental deltas, got {done[0]['deltas']}"
    # Confirm JSON matches canonical json.dumps(args, ensure_ascii=False)
    assert done[0]["raw_json"] == json.dumps(expected["arguments"], ensure_ascii=False)

    # 2. Empty string param & zero-arg tool call & multiple tool calls in one turn (prompt already ends with <think>)
    multi = (
        "plan</think>hi"
        "<tool_call>\n<function=write_file>\n<parameter=path>\n\n</parameter>\n<parameter=content>\n\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
    )
    p2, ev2 = _run_stream(tok, multi, thinking=True)
    done2, ab2 = _reconstruct_calls(ev2)
    assert not ab2 and len(done2) == 2
    assert done2[0]["arguments"] == {"path": "", "content": ""}
    assert done2[1] == {**done2[1], "name": "ping", "arguments": {}, "raw_json": "{}"}
    assert "".join(p2.reasoning) == "plan" and "".join(p2.content) == "hi"

    # 3. Adversarial token splitting of `\r\n</parameter>` and `\n</parameter>` across individual characters
    raw_call = (
        "<function=write_file>\r\n"
        "<parameter=content>\r\n"
        "a\n</para_not_end\r\n</param\r\n"
        "real end\r\n"
        "</parameter>\r\n"
        "</function>\r\n"
    )
    char_ids = [tok.tool_o]
    for ch in raw_call:
        char_ids.extend(tok.encode(ch, special=False))
    char_ids.append(tok.tool_c)
    p3, ev3 = _run_stream(tok, "", byte_chunks=char_ids)
    done3, ab3 = _reconstruct_calls(ev3)
    assert not ab3 and len(done3) == 1
    assert done3[0]["arguments"] == {"content": "a\n</para_not_end\r\n</param\r\nreal end"}
    assert p3.tool_calls[0] == parse_tool_call(raw_call, p3.params)

    # 4. Malformed BEFORE <function=NAME>\n -> exact legacy fallback to ("content", raw)
    bad_before = "<tool_call>not a function</tool_call>"
    p4, ev4 = _run_stream(tok, bad_before)
    done4, ab4 = _reconstruct_calls(ev4)
    assert not done4 and not ab4
    assert ("content", bad_before) in ev4 and "".join(p4.content) == bad_before and not p4.tool_calls

    # 5. Truncated AFTER <function=NAME>\n (max_tokens hit mid-string) -> tool_call_end(call=None, raw=...)
    trunc_after = "<tool_call>\n<function=write_file>\n<parameter=content>\npartial text"
    p5, ev5 = _run_stream(tok, trunc_after)
    done5, ab5 = _reconstruct_calls(ev5)
    assert not done5 and len(ab5) == 1
    assert ab5[0]["raw"] == trunc_after and "".join(p5.content) == trunc_after and not p5.tool_calls

    # 6. Malformed AFTER <function=NAME>\n (missing </parameter> before </function></tool_call>)
    bad_after = "<tool_call>\n<function=write_file>\n<parameter=content>\nunclosed\n</function>\n</tool_call>"
    p6, ev6 = _run_stream(tok, bad_after)
    done6, ab6 = _reconstruct_calls(ev6)
    assert not done6 and len(ab6) == 1
    assert ab6[0]["raw"] == bad_after and "".join(p6.content) == bad_after and not p6.tool_calls

    # 6b. Critic regression (P1 #8): monotonic tool_call index after an aborted tool call
    aborted_then_ok = bad_after + "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
    p6b, ev6b = _run_stream(tok, aborted_then_ok)
    starts = [v["index"] for k, v in ev6b if k == "tool_call_start"]
    assert starts == [0, 1], f"expected monotonic indices [0, 1], got {starts}"
    done6b, ab6b = _reconstruct_calls(ev6b)
    assert len(ab6b) == 1 and len(done6b) == 1 and done6b[0]["name"] == "ping"

    # 7. Legacy default stream_tools=False stays unchanged
    p_leg = ResponseParser(tok, thinking=False, tools=TOOLS)
    ev_leg = []
    for tid in tok.encode(body, special=True):
        ev_leg.extend(p_leg.feed(tid))
    ev_leg.extend(p_leg.finish())
    assert ev_leg == [("tool_call", expected)]

    print("qwen4_stream_tools: all checks passed!")


if __name__ == "__main__":
    main()
