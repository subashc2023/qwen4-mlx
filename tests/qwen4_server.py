"""A running `qwen4 serve`, end to end: streaming, a tool call and its result, prefix reuse across turns,
string arguments that read as JSON, and several requests at once (a seeded answer the same alone and in
company; a long prompt read while others decode).

    python tests/qwen4_server.py [--port 8082] [--only turns|typed|parallel]
"""

import argparse
import json
import threading
import time
import urllib.request

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file from the workspace.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path relative to the workspace"}}, "required": ["path"]}}}]
WRITE = {"type": "function", "function": {
    "name": "write_file", "description": "Create or overwrite a text file in the workspace.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path relative to the workspace"},
                                                    "content": {"type": "string", "description": "the whole text of the file"}}, "required": ["path", "content"]}}}


def post(port, body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps({**body, "stream": stream}).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.load(r)
    msg = {"content": "", "reasoning_content": "", "tool_calls": []}
    timings, finish = None, None
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ch = json.loads(line[6:])
        for c in ch.get("choices", []):
            d = c["delta"]
            msg["content"] += d.get("content") or ""
            msg["reasoning_content"] += d.get("reasoning_content") or ""
            msg["tool_calls"] += d.get("tool_calls") or []
            finish = c.get("finish_reason") or finish
        timings = ch.get("timings", timings)
    return {"message": msg, "finish": finish, "timings": timings}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--only", choices=["turns", "typed", "parallel"], default=None)
    args = ap.parse_args()
    for part in (turns, typed, parallel):
        if args.only in (None, part.__name__):
            part(args)
    print("all ok")


def turns(args):
    sys_msg = {"role": "system", "content": "You are a coding agent working in a small Python repository. Use tools to look at files before answering."}
    msgs = [sys_msg, {"role": "user", "content": "What does main.py print? Look at it first."}]

    t0 = time.time()
    r = post(args.port, {"messages": msgs, "tools": TOOLS, "max_tokens": 4000}, stream=True)
    m, t = r["message"], r["timings"]
    print(f"turn 1: finish {r['finish']}, {t['prompt_n']} new prompt tok ({t['cache_n']} cached), {t['predicted_n']} tok at {t['predicted_per_second']} tok/s, {time.time() - t0:.1f}s")
    print(f"  reasoning: {m['reasoning_content'][:200]!r}")
    print(f"  content:   {m['content'][:200]!r}")
    print(f"  tool calls: {m['tool_calls']}")
    assert r["finish"] == "tool_calls" and m["tool_calls"], "expected a tool call"
    call = m["tool_calls"][0]
    assert call["function"]["name"] == "read_file" and json.loads(call["function"]["arguments"]).get("path", "").endswith("main.py")

    msgs.append({"role": "assistant", "content": m["content"] or None, "reasoning_content": m["reasoning_content"], "tool_calls": m["tool_calls"]})
    msgs.append({"role": "tool", "tool_call_id": call["id"], "content": 'import sys\n\ndef main():\n    print("hello from", sys.platform)\n\nmain()\n'})
    t0 = time.time()
    r = post(args.port, {"messages": msgs, "tools": TOOLS, "max_tokens": 4000}, stream=True)
    m, t = r["message"], r["timings"]
    print(f"turn 2: finish {r['finish']}, {t['prompt_n']} new prompt tok ({t['cache_n']} cached, {t['cache']}), {t['predicted_n']} tok at {t['predicted_per_second']} tok/s, {time.time() - t0:.1f}s")
    print(f"  content: {m['content'][:300]!r}")
    assert t["cache_n"] > 0, "the follow-up should reuse the first turn's prompt"

    msgs.append({"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning_content"]})
    msgs.append({"role": "user", "content": "Thanks. In one sentence: what would it print on a Mac?"})
    r = post(args.port, {"messages": msgs, "tools": TOOLS, "max_tokens": 4000})
    t = r["timings"]
    print(f"turn 3: {t['prompt_n']} new prompt tok ({t['cache_n']} cached, {t['cache']}), {t['predicted_n']} tok at {t['predicted_per_second']} tok/s")
    print(f"  content: {r['choices'][0]['message']['content'][:300]!r}")


def typed(args):
    """File contents that are JSON, or a bare number, reach the client as the strings the tool asks for, and the turn
    that wrote them is kept: the request that brings the results goes on from it."""
    tools = TOOLS + [WRITE]
    msgs = [{"role": "system", "content": "You are a coding agent working in a small repository. Use the tools; do not ask questions."},
            {"role": "user", "content": 'Create two files with write_file: package.json for a private project named "demo" at version 1.0.0 with a '
                                        '"test" script that runs "node test.js", and VERSION holding only the number 3.'}]
    files, held = {}, 0
    for turn in range(1, 5):
        r = post(args.port, {"messages": msgs, "tools": tools, "max_tokens": 4000, "seed": 1}, stream=True)
        m, t = r["message"], r["timings"]
        print(f"typed turn {turn}: finish {r['finish']}, {t['prompt_n']} new prompt tok ({t['cache_n']} cached, {t['cache']}), {t['predicted_n']} tok")
        # a turn that is not kept leaves only its prompt to go on from (a rerun finds this very prompt kept, which is as good)
        assert t["cache_n"] >= held, f"the turn with the calls was not kept: {t['cache_n']} tokens reused ({t['cache']}), it held {held}"
        held = t["cache_n"] + t["prompt_n"] + t["predicted_n"] - 1
        if not m["tool_calls"]:
            break
        msgs.append({"role": "assistant", "content": m["content"] or None, "reasoning_content": m["reasoning_content"], "tool_calls": m["tool_calls"]})
        for call in m["tool_calls"]:
            a = json.loads(call["function"]["arguments"])
            print(f"  {call['function']['name']} {a!r}")
            assert call["function"]["name"] == "write_file", call
            assert isinstance(a.get("path"), str) and isinstance(a.get("content"), str), f"path and content must be strings: {a!r}"
            files[a["path"].lstrip("./")] = a["content"]
            msgs.append({"role": "tool", "tool_call_id": call["id"], "content": f"wrote {len(a['content'])} characters to {a['path']}"})
    assert set(files) >= {"package.json", "VERSION"}, f"expected both files, got {sorted(files)}"
    pkg = json.loads(files["package.json"])
    assert pkg.get("name") == "demo" and pkg.get("version") == "1.0.0", pkg
    assert files["VERSION"].strip() == "3", files["VERSION"]
    print(f"  package.json is {len(files['package.json'])} characters of JSON, VERSION is {files['VERSION']!r}")


QUESTIONS = [
    "Write a haiku about rust on an old bicycle.",
    "Name three uses of a binary heap, one line each.",
    "What is 2 to the power of 20? Explain in two sentences.",
    "Give a one-paragraph summary of what a TCP handshake does.",
]


def together(port, bodies, stagger=0.0):
    """Send the requests at once (each `stagger` seconds after the previous); returns their results in order."""
    out = [None] * len(bodies)

    def go(i):
        t0 = time.time()
        out[i] = post(port, bodies[i])
        out[i]["wall"] = time.time() - t0

    threads = []
    for i in range(len(bodies)):
        threads.append(threading.Thread(target=go, args=(i,)))
        threads[-1].start()
        time.sleep(stagger)
    for th in threads:
        th.join()
    return out


def parallel(args):
    def body(q, seed, max_tokens=160, **kw):
        return {"messages": [{"role": "user", "content": q}], "reasoning_effort": "none", "seed": seed, "max_tokens": max_tokens,
                "cache_prompt": False, **kw}

    alone = post(args.port, body(QUESTIONS[0], 7))
    t0 = time.time()
    rs = together(args.port, [body(q, 7 + i) for i, q in enumerate(QUESTIONS)])
    wall = time.time() - t0
    for q, r in zip(QUESTIONS, rs):
        t = r["timings"]
        print(f"  {q[:40]!r:44s} {t['predicted_n']:4d} tok at {t['predicted_per_second']:6.1f} tok/s, {t['batch']:.1f} lanes on average, "
              f"queued {t['queue_ms']:.0f} ms, {r['wall']:.1f}s")
    total = sum(r["timings"]["predicted_n"] for r in rs)
    same = rs[0]["choices"][0]["message"]["content"] == alone["choices"][0]["message"]["content"]
    print(f"parallel: 4 requests at once, {total} tokens in {wall:.1f}s = {total / wall:.1f} tok/s in all; "
          f"seeded answer the same as alone: {same}")
    assert same, (alone["choices"][0]["message"]["content"][:200], rs[0]["choices"][0]["message"]["content"][:200])
    for seed in (101, 102, 103, 104):  # more seeds: with one, an equal answer can be luck (it was, until `Chooser.used`)
        a = post(args.port, body(QUESTIONS[0], seed, max_tokens=60))["choices"][0]["message"]["content"]
        b = together(args.port, [body(q, seed + i, max_tokens=60) for i, q in enumerate(QUESTIONS)])[0]["choices"][0]["message"]["content"]
        assert a == b, (seed, a[:200], b[:200])
    print("parallel: four more seeds, each answer the same alone and among three others")
    # decoded together: each shared its passes (a short answer, such as the haiku's ~20 tokens, can finish
    # before the last request joins), and some ran with nearly all four
    batches = [r["timings"]["batch"] for r in rs]
    assert min(batches) > 1.2 and max(batches) > 2.5, ("the requests should have been decoded together", batches)

    filler = " ".join(f"Line {i}: the inventory count for bin {i} is {i * 7 % 113} units." for i in range(700))
    long_q = filler + "\n\nWhich bin has the largest count? Answer with the bin number only."
    rs = together(args.port, [body(QUESTIONS[1], 1, 400), body(QUESTIONS[3], 2, 400), body(long_q, 3, 40)], stagger=0.4)
    for r in rs:
        t = r["timings"]
        print(f"  prompt {t['prompt_n']:6d} tok in {t['prompt_ms'] / 1e3:5.1f}s, {t['predicted_n']:4d} tok at {t['predicted_per_second']:6.1f} tok/s, "
              f"{t['batch']:.1f} lanes on average, {r['wall']:.1f}s")
    print(f"  long prompt's answer: {rs[2]['choices'][0]['message']['content'][:80]!r}")
    assert all(r["timings"]["predicted_n"] > 0 for r in rs)


if __name__ == "__main__":
    main()
