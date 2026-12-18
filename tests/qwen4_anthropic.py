"""Unit & loopback HTTP tests for Wave 6 server features (no 35B model load required):
- Anthropic `/v1/messages` request translation, SSE framing, non-streaming JSON, `x-api-key` auth, error envelopes
- Unified `tool_choice`, `thinking.budget_tokens`, `response_format` (`json_object` / `json_schema`), `StopText.matched`
- Incremental streaming tool-call deltas on both OpenAI & Anthropic endpoints
- `GET /metrics` in Prometheus text `0.0.4` and JSON (`?format=json` & `Accept: application/json`)
"""

from __future__ import annotations

import base64
import http.client
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

from qwen4.server import (
    SAMPLING_DIRECT,
    App,
    BadRequest,
    Chooser,
    Handler,
    Reply,
    Server,
    StopText,
    _anthropic_to_openai,
)
from qwen4.tokenizer import Qwen4Tokenizer, ResponseParser


def _parse_sse(raw: bytes) -> list[tuple[str | None, str]]:
    out = []
    cur_ev = None
    cur_data = []
    for line in raw.decode("utf-8").splitlines():
        if not line:
            if cur_data:
                out.append((cur_ev, "\n".join(cur_data)))
            cur_ev, cur_data = None, []
        elif line.startswith("event: "):
            cur_ev = line[7:]
        elif line.startswith("data: "):
            cur_data.append(line[6:])
    if cur_data:
        out.append((cur_ev, "\n".join(cur_data)))
    return out


def test_translation_and_validation(app: App) -> None:
    tok = app.tok
    # 1. StopText.matched picks earliest occurrence
    st = StopText(["END", "STOP"])
    out, hit = st.feed("hello STO")
    assert out == "hello " and not hit and st.matched is None
    out, hit = st.feed("P then END")
    assert out == "" and hit and st.matched == "STOP"

    # 2. Anthropic translation: system blocks, cache_control, tool_use/tool_result split, thinking budget, tool_choice
    tools = [
        {
            "name": "read_file",
            "description": "Read a file.",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            "cache_control": {"type": "ephemeral"},
        }
    ]
    body = {
        "model": "qwen4-35b-a3b",
        "max_tokens": 512,
        "system": [{"type": "text", "text": "Be terse.", "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": True},
        "thinking": {"type": "enabled", "budget_tokens": 64},
        "stop_sequences": ["DONE"],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Inspect a.py"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "check file", "signature": "sig123"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.py"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "print(1)"},
                    {"type": "text", "text": "Now inspect b.py"},
                ],
            },
        ],
    }
    oa, meta = _anthropic_to_openai(body, app.effort)
    assert meta["had_cache_control"] is True and meta["thinking_budget"] == 64
    assert [m["role"] for m in oa["messages"]] == ["system", "user", "assistant", "tool", "user"]
    assert oa["messages"][2]["reasoning_content"] == "check file"
    assert oa["messages"][3]["tool_call_id"] == "toolu_1" and oa["messages"][3]["content"] == "print(1)"
    assert oa["parallel_tool_calls"] is False

    job = app.anthropic_job(body)
    assert job.id.startswith("msg_") and job.endpoint == "anthropic"
    assert job.thinking is True and job.thinking_budget == 64
    assert job.no_parallel_tools is True and job.stop == ["DONE"]
    assert job.force_after_think == tok.encode("<tool_call>\n", special=True) + tok.encode("<function=read_file>\n", special=False)

    # 3. tool_choice="none" keeps tools in prompt (prefix cache preserved) and bans tok.tool_o
    j_none = app.job({"messages": [{"role": "user", "content": "hi"}], "tools": oa["tools"], "tool_choice": "none"})
    assert j_none.ban_tokens == [tok.tool_o] and not j_none.force_after_think

    # 4. Assistant prefill in Anthropic -> continue_final_message (text prefill AND thinking-only prefill)
    j_pre = app.anthropic_job({
        "max_tokens": 64,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "say hi"}, {"role": "assistant", "content": "Hello, "}],
    })
    assert j_pre.state == "content" and j_pre.before == ("", "Hello, ") and not j_pre.thinking
    j_pre_t = app.anthropic_job({
        "max_tokens": 64,
        "thinking": {"type": "enabled"},
        "messages": [{"role": "user", "content": "think"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "step 1"}]}],
    })
    assert j_pre_t.state == "reasoning" and j_pre_t.before == ("step 1", "") and j_pre_t.thinking

    # 5. response_format json_object / json_schema + conflict checks
    j_rf = app.job({
        "messages": [{"role": "user", "content": "json"}],
        "reasoning_effort": "off",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "Resp",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False},
            },
        },
    })
    assert j_rf.fsm is not None and j_rf.stop_id == tok.im_end

    # Contradictory JSON response_format + forced tool_choice -> 400
    try:
        app.job({
            "messages": [{"role": "user", "content": "x"}],
            "tools": oa["tools"],
            "tool_choice": "required",
            "response_format": {"type": "json_object"},
        })
        raise AssertionError("expected BadRequest")
    except BadRequest:
        pass

    # Invalid continue_final_message JSON prefix -> 400
    try:
        app.job({
            "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "[not object"}],
            "continue_final_message": True,
            "reasoning_effort": "off",
            "response_format": {"type": "json_object"},
        })
        raise AssertionError("expected BadRequest")
    except BadRequest:
        pass

    # Invalid budget_tokens >= max_tokens -> 400
    try:
        app.anthropic_job({
            "max_tokens": 32,
            "thinking": {"type": "enabled", "budget_tokens": 32},
            "messages": [{"role": "user", "content": "hi"}],
        })
        raise AssertionError("expected BadRequest")
    except BadRequest:
        pass

    # Remote image URL rejected cleanly with 400
    try:
        _anthropic_to_openai({
            "max_tokens": 32,
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}],
        }, None)
        raise AssertionError("expected BadRequest")
    except BadRequest:
        pass

    # Base64 image translated cleanly into data URL
    oa_img, _ = _anthropic_to_openai({
        "max_tokens": 32,
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b"x").decode()}}]}],
    }, None)
    assert oa_img["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_chooser_constraints(app: App) -> None:
    tok = app.tok
    V = tok.enc.n_vocab
    # 1. ban_tokens masks out the highest-logit token while preserving raw logprobs!
    lg = mx.zeros((1, V), dtype=mx.float32)
    lg[0, tok.tool_o] = 50.0
    lg[0, 42] = 10.0
    ch = Chooser(SAMPLING_DIRECT, seed=0, top=2, ban_tokens=[tok.tool_o], stop_id=tok.im_end)
    assert not ch.speculative
    pick = int(ch(lg)[0].item())
    assert pick == 42, f"expected 42, got {pick}"
    rows = ch.rows(1)
    assert rows is not None and rows[0][2][0][0] == tok.tool_o  # top raw logprob stays unmasked!

    # 2. force_seq emits exact sequence regardless of logits
    ch2 = Chooser(SAMPLING_DIRECT, seed=0, force_seq=[tok.tool_o, 100], stop_id=tok.im_end)
    assert ch2.constrained
    assert int(ch2(lg)[0].item()) == tok.tool_o
    assert int(ch2(lg)[0].item()) == 100
    assert not ch2.constrained

    # 3. JsonFsm active forces valid JSON then emits stop_id when root closes
    j = app.job({
        "messages": [{"role": "user", "content": "x"}],
        "reasoning_effort": "off",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "Flag",
                "schema": {"type": "object", "properties": {"ok": {"const": True}}, "required": ["ok"], "additionalProperties": False},
            },
        },
    })
    ch3 = Chooser(SAMPLING_DIRECT, seed=0, fsm=j.fsm, stop_id=tok.im_end)
    ch3.fsm_active = True
    # Put massive logit on illegal token 'hello' and moderate logits on all tokens so greedy picks a legal JSON token
    base_lg = mx.zeros((1, V), dtype=mx.float32)
    bad_id = tok.encode("hello", special=False)[0]
    base_lg[0, bad_id] = 100.0
    for ch_b in ('{"ok":true}',):
        # Slightly bias canonical tokens so greedy finishes cleanly
        for tid in tok.encode(ch_b, special=False):
            base_lg[0, tid] = 2.0
    out_ids = []
    for _ in range(16):
        tid = int(ch3(base_lg)[0].item())
        if tid == tok.im_end:
            break
        out_ids.append(tid)
        j.fsm.advance(tid)
    assert json.loads(tok.decode(out_ids)) == {"ok": True}


def test_http_anthropic_streaming_and_metrics(tok: Qwen4Tokenizer) -> None:
    app = App(tok, "qwen4-35b-a3b", 1024, "high", "secret-key", lambda s: None)
    app.state = "unloaded"
    app.lazy = True
    httpd = Server(("127.0.0.1", 0), Handler)
    httpd.app = app
    port = httpd.server_address[1]
    stop = threading.Event()

    def fake_engine():
        while not stop.is_set():
            try:
                job = app.inbox.get(timeout=0.05)
            except Exception:
                continue
            job.out.put(("start", {"prompt_tokens": len(job.tokens), "cached_tokens": 10, "head": job.head}))
            parser = ResponseParser(tok, thinking=job.thinking, tools=job.tools, stream_tools=True)
            sample = (
                "thought</think>hello"
                "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
                "<parameter=content>\nline1\nline2\n</parameter>\n</function>\n</tool_call>"
            ) if job.tools else "thought</think>plain answer"
            if not job.thinking:
                sample = sample.split("</think>", 1)[1]
            ids = tok.encode(sample, special=True) + [tok.im_end]
            st_stop = StopText(job.stop) if job.stop else None
            hit_stop = False
            for tid in ids:
                for ev in parser.feed(tid):
                    if st_stop is not None and ev[0] == "content":
                        txt, hit = st_stop.feed(ev[1])
                        if txt:
                            job.out.put(("event", ("content", txt)))
                        if hit:
                            hit_stop = True
                            break
                    else:
                        job.out.put(("event", ev))
                if hit_stop:
                    break
            if not hit_stop:
                for ev in parser.finish():
                    job.out.put(("event", ev))
                if st_stop is not None:
                    h = st_stop.flush()
                    if h:
                        job.out.put(("event", ("content", h)))
            info = {
                "prompt_tokens": len(job.tokens),
                "completion_tokens": len(ids),
                "cached_tokens": 10,
                "cache": "prompt",
                "reasoning_tokens": 2 if job.thinking else 0,
                "prompt_seconds": 0.05,
                "decode_seconds": 0.1,
                "queue_seconds": 0.01,
                "stop": "stop string" if hit_stop else "stop",
                "stop_sequence": st_stop.matched if (hit_stop and st_stop is not None) else None,
                "tool_calls": len(parser.tool_calls),
                "drafted": 6,
                "accepted": 5,
                "batch": 1.0,
            }
            app.metrics.record_request(job, info)
            job.out.put(("done", info))

    t_http = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_eng = threading.Thread(target=fake_engine, daemon=True)
    t_http.start()
    t_eng.start()
    try:
        tools_anth = [{
            "name": "write_file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        }]
        tools_oa = [{"type": "function", "function": {"name": "write_file", "parameters": tools_anth[0]["input_schema"]}}]

        def call(method: str, path: str, body=None, headers=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            hdrs = dict(headers or {})
            raw = None
            if body is not None:
                raw = json.dumps(body).encode()
                hdrs["Content-Type"] = "application/json"
            c.request(method, path, body=raw, headers=hdrs)
            r = c.getresponse()
            data = r.read()
            ct = r.getheader("Content-Type", "")
            c.close()
            return r.status, ct, data

        # 1. Auth checks: missing key -> 401 Anthropic envelope; x-api-key accepted!
        st, _, data = call("POST", "/v1/messages", {"max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]})
        err = json.loads(data)
        assert st == 401 and err["type"] == "error" and err["error"]["type"] == "authentication_error"

        # 2. Anthropic SSE streaming with thinking + text + incremental tool_use
        st, ct, data = call(
            "POST",
            "/v1/messages",
            {
                "max_tokens": 128,
                "stream": True,
                "tools": tools_anth,
                "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": "write a.py"}],
            },
            headers={"x-api-key": "secret-key"},
        )
        assert st == 200 and "text/event-stream" in ct
        evts = _parse_sse(data)
        ev_names = [e for e, _ in evts]
        assert ev_names[0] == "message_start" and ev_names[-2:] == ["message_delta", "message_stop"]
        msg_start = json.loads(evts[0][1])["message"]
        assert msg_start["id"].startswith("msg_") and msg_start["usage"]["cache_read_input_tokens"] == 10
        assert sum(msg_start["usage"][k] for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")) > 10
        # Reconstruct streamed tool_use input_json_delta
        json_deltas = [json.loads(d)["delta"]["partial_json"] for e, d in evts if e == "content_block_delta" and json.loads(d)["delta"]["type"] == "input_json_delta"]
        assert len(json_deltas) >= 3, f"expected incremental input_json_delta, got {json_deltas}"
        assert json.loads("".join(json_deltas)) == {"path": "a.py", "content": "line1\nline2"}
        msg_delta = json.loads(evts[-2][1])
        assert msg_delta["delta"]["stop_reason"] == "tool_use" and msg_delta["usage"]["output_tokens"] > 0

        # 3. Anthropic non-streaming with stop_sequence
        st, _, data = call(
            "POST",
            "/v1/messages",
            {"max_tokens": 64, "thinking": {"type": "disabled"}, "stop_sequences": ["answer"], "messages": [{"role": "user", "content": "hi"}]},
            headers={"x-api-key": "secret-key"},
        )
        assert st == 200
        res = json.loads(data)
        assert res["type"] == "message" and res["stop_reason"] == "stop_sequence" and res["stop_sequence"] == "answer"
        assert res["content"] == [{"type": "text", "text": "plain "}]

        # 4. OpenAI streaming incremental tool deltas via Reply.feed
        st, _, data = call(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "write"}], "tools": tools_oa, "stream": True, "reasoning_effort": "off"},
            headers={"Authorization": "Bearer secret-key"},
        )
        assert st == 200
        chunks = [json.loads(d) for _, d in _parse_sse(data) if d != "[DONE]"]
        tc_deltas = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks if c["choices"] and "tool_calls" in c["choices"][0]["delta"]]
        assert len(tc_deltas) >= 4
        assert tc_deltas[0]["id"].startswith("call_") and tc_deltas[0]["function"]["name"] == "write_file" and tc_deltas[0]["function"]["arguments"] == ""
        merged_args = "".join(d["function"]["arguments"] for d in tc_deltas)
        assert json.loads(merged_args) == {"path": "a.py", "content": "line1\nline2"}

        # 5. GET /metrics (unauthenticated, Prometheus text & JSON)
        st, ct, data = call("GET", "/metrics")
        assert st == 200 and "text/plain" in ct
        prom = data.decode("utf-8")
        assert "qwen4_up 1" in prom and 'qwen4_state_info{state="unloaded"} 1' in prom
        assert 'qwen4_requests_total{endpoint="anthropic",class="host",status="tool_calls"} 1' in prom
        assert 'qwen4_requests_total{endpoint="openai",class="host",status="tool_calls"} 1' in prom
        assert "qwen4_draft_accepted_tokens_total 15" in prom

        st, ct, data = call("GET", "/metrics?format=json")
        assert st == 200 and "application/json" in ct
        mj = json.loads(data)
        assert mj["draft"]["tokens"] == 18 and mj["draft"]["accepted"] == 15
        assert mj["tokens"]["prompt_cached"] == 30

        st, ct, data = call("GET", "/metrics", headers={"Accept": "application/json"})
        assert st == 200 and "application/json" in ct
    finally:
        stop.set()
        httpd.shutdown()
        httpd.server_close()


def main() -> None:
    tok = Qwen4Tokenizer()
    app = App(tok, "qwen4-35b-a3b", 1024, "high", None, lambda s: None)
    test_translation_and_validation(app)
    test_chooser_constraints(app)
    test_http_anthropic_streaming_and_metrics(tok)
    print("qwen4_anthropic: all checks passed!")


if __name__ == "__main__":
    main()
