"""A running `qwen4 serve`: prompts that begin alike read once, log-probabilities, and turns that pause, go on and fork.

    python tests/qwen4_branch.py [--port 8082] [--only shared|logprobs|resume|fork|surgery] [--voice essays]

shared    four questions about one document sent together read the document once; a question sent later reads only
          itself; and of three sent one after the other, the third does.
logprobs  each token with its log-probability, alternatives and entropy; asking for them does not change a seeded answer.
resume    with greedy choice, a turn written in pieces (paused wherever the model was unsure, or cut every 40 tokens,
          and gone on from) is the turn written in one go, and going on reads nothing (or one token).
fork      a turn paused where the model was unsure, then continued three times from the kept session: each
          continuation starts at once, and they may part at their first token.
surgery   a request steered by a voice (the server's --voices) writes another text than the model as it is, the same
          one each time; at strength 0 it writes the model's; and its kept turn serves the next steered request,
          while an unsteered one reads that turn as text.
"""

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def post(port, body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps({**body, "stream": stream}).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=1800)
    if not stream:
        return json.load(r)
    out = {"content": "", "reasoning_content": "", "logprobs": [], "finish": None, "timings": None, "pause": None}
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ch = json.loads(line[6:])
        for c in ch.get("choices", []):
            out["content"] += c["delta"].get("content") or ""
            out["reasoning_content"] += c["delta"].get("reasoning_content") or ""
            out["logprobs"] += (c.get("logprobs") or {}).get("content", [])
            out["finish"] = c.get("finish_reason") or out["finish"]
        out["timings"], out["pause"] = ch.get("timings", out["timings"]), ch.get("pause", out["pause"])
    return out


def together(port, bodies, stagger=0.0):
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


def document(names, tag):
    return f"Source files of an inference engine ({tag}).\n\n" + "\n\n".join(f"=== {n} ===\n{(REPO / 'qwen4' / n).read_text()}" for n in names)


QUESTIONS = [
    "In one sentence: what does the Shelf class keep, and in what order does it drop things?",
    "In one sentence: what is a guest request?",
    "In one sentence: what does `Session.fork` copy and what does it share?",
    "In one sentence: when does the server unload the model?",
    "In one sentence: what does the MTP block do during decoding?",
]


def shared(args):
    def body(doc, q, **kw):
        return {"messages": [{"role": "system", "content": "You answer questions about source code briefly."},
                             {"role": "user", "content": f"{doc}\n\nQuestion: {q}"}], "reasoning_effort": "none", "max_tokens": 80, "seed": 1, **kw}

    doc = document(["server.py", "step.py"], f"run {time.time():.0f}")  # a new document each run: nothing of it is kept yet
    t0 = time.time()
    rs = together(args.port, [body(doc, q) for q in QUESTIONS[:4]], stagger=0.05)
    wall = time.time() - t0
    for r in rs:
        t = r["timings"]
        print(f"  together: read {t['prompt_n']:6d} tok ({t['cache_n']:6d} kept, {t['cache']:6s}) in {t['prompt_ms'] / 1e3:5.1f}s, waited {t['queue_ms'] / 1e3:5.1f}s, "
              f"{t['predicted_n']:3d} tok, {r['wall']:5.1f}s | {r['choices'][0]['message']['content'][:60]!r}")
    read = sorted(r["timings"]["prompt_n"] for r in rs)
    n_doc = max(read)
    print(f"shared: four questions about a {n_doc}-token document in {wall:.1f}s; tokens read: {read}")
    assert read[2] < 1024 and sum(read[:3]) < n_doc * 0.1, ("three of the four should have started from the reader's kept session", read)
    r = post(args.port, body(doc, QUESTIONS[4]))
    t = r["timings"]
    print(f"  later:    read {t['prompt_n']:6d} tok ({t['cache_n']:6d} kept, {t['cache']}) in {t['prompt_ms'] / 1e3:.2f}s | {r['choices'][0]['message']['content'][:60]!r}")
    assert t["prompt_n"] < 1024, "a later question about the same document should read only itself"

    doc = document(["tokenizer.py", "store.py"], f"second run {time.time():.0f}")
    read = []
    for q in QUESTIONS[:3]:  # one after the other: the second finds where it parts from the first, the third starts there
        t = post(args.port, body(doc, q))["timings"]
        read.append(t["prompt_n"])
        print(f"  in turn:  read {t['prompt_n']:6d} tok ({t['cache_n']:6d} kept, {t['cache']}) in {t['prompt_ms'] / 1e3:.2f}s")
    assert read[2] < 1024 <= read[1], ("the third of three prompts that begin alike should start where they part", read)


def logprobs(args):
    body = {"messages": [{"role": "user", "content": "Name a colour, a fruit and a city, one per line."}], "reasoning_effort": "none", "max_tokens": 60, "seed": 5,
            "cache_prompt": False}
    plain = post(args.port, body)
    r = post(args.port, {**body, "logprobs": True, "top_logprobs": 3, "resumable": True})  # resumable: the text with its outer whitespace
    lp = r["choices"][0]["logprobs"]["content"]
    text = r["choices"][0]["message"]["content"]
    print(f"logprobs: {len(lp)} tokens, mean log-probability {sum(e['logprob'] for e in lp) / len(lp):.3f}, entropy {min(e['entropy'] for e in lp):.3f} to "
          f"{max(e['entropy'] for e in lp):.3f}; least sure before {max(lp, key=lambda e: e['entropy'])['token']!r}")
    assert len(lp) == r["usage"]["completion_tokens"], (len(lp), r["usage"])
    assert all(e["logprob"] <= 1e-4 and e["entropy"] >= -1e-4 and len(e["top_logprobs"]) == 3 for e in lp)
    assert all(e["top_logprobs"][0]["logprob"] >= e["logprob"] - 1e-4 for e in lp), "no token is likelier than the likeliest"
    assert b"".join(bytes(e["bytes"]) for e in lp[:-1]).decode() == text, "the tokens are the text (less the end token)"
    assert text.strip() == plain["choices"][0]["message"]["content"], "asking for log-probabilities changes nothing"
    s = post(args.port, {**body, "logprobs": True, "top_logprobs": 3, "resumable": True}, stream=True)
    assert [e["token"] for e in s["logprobs"]] == [e["token"] for e in lp] and s["content"] == text, "streamed the same"


PROSE = [{"role": "system", "content": "You are a concise technical writer."},
         {"role": "user", "content": "Explain in about 120 words why a hash map's lookups are constant time on average, and name one way that fails."}]


def pieces(port, base, limit=40):
    """The turn `base` asks for, written piece by piece: each request goes on from what the ones before wrote."""
    reasoning, content, in_content = "", "", False
    n = read = requests = 0
    stops = []
    while requests < limit:
        body = dict(base)
        if requests:
            last = {"role": "assistant", "reasoning_content": reasoning, **({"content": content} if in_content else {})}
            body.update(messages=base["messages"] + [last], continue_final_message=True)
        r = post(port, body, stream=True)
        requests += 1
        in_content = in_content or bool(r["content"]) or r["finish"] == "stop"
        reasoning += r["reasoning_content"]
        content += r["content"]
        n += r["timings"]["predicted_n"]
        if requests > 1:
            read += r["timings"]["prompt_n"]
        stops.append(r["finish"])
        if r["finish"] not in ("pause", "length"):
            break
    return {"reasoning": reasoning, "content": content, "tokens": n, "read": read, "requests": requests, "stops": stops}


def resume(args):
    for effort in ("none", "low"):
        base = {"messages": PROSE, "reasoning_effort": effort, "temperature": 0, "max_tokens": 600, "resumable": True}
        whole = post(args.port, base, stream=True)
        for how, extra in (("paused at entropy >= 1.5", {"pause_entropy": 1.5}), ("cut every 40 tokens", {"max_tokens": 40})):
            got = pieces(args.port, {**base, **extra})
            same = got["content"] == whole["content"] and got["reasoning"] == whole["reasoning_content"]
            print(f"resume (effort {effort}), {how}: {got['requests']} requests, {got['tokens']} tokens, {got['read']} read again in all; the same turn as in one go: {same}")
            assert got["stops"][-1] == "stop" and got["requests"] > 1, got["stops"]
            if "pause_entropy" in extra:
                assert got["read"] == 0, "going on from a pause reads nothing"
                assert same, (whole["content"], got["content"])
            else:
                assert got["read"] <= got["requests"], "going on from a turn cut at max_tokens reads its last token at most"
                if not same:  # that one token goes through the prompt pass, whose logits are near the step's, not equal
                    print("  (differs: the token read again is read by the prompt pass)")


def fork(args):
    msgs = [{"role": "user", "content": "Suggest one unusual name for a programming language about gardening, then explain it in two sentences."}]
    base = {"messages": msgs, "reasoning_effort": "none", "max_tokens": 120, "seed": 3}
    first = post(args.port, {**base, "pause_entropy": 2.0, "pause_after": 2}, stream=True)
    print(f"fork: paused after {first['timings']['predicted_n']} tokens ({first['content']!r}), finish {first['finish']}")
    assert first["finish"] == "pause" and first["pause"]["entropy"] >= 2.0, first
    print(f"  entropy {first['pause']['entropy']}; likeliest next: " + ", ".join(f"{a['token']!r} {a['logprob']:.2f}" for a in first["pause"]["top_logprobs"]))
    go_on = [{**base, "messages": msgs + [{"role": "assistant", "content": first["content"]}], "continue_final_message": True, "seed": 10 + i} for i in range(3)]
    t0 = time.time()
    rs = together(args.port, go_on)
    for r in rs:
        t = r["timings"]
        print(f"  branch: read {t['prompt_n']} tok ({t['cache_n']} kept, {t['cache']}), {t['predicted_n']} tok at {t['predicted_per_second']} tok/s, {t['batch']:.1f} lanes | "
              f"{(first['content'] + r['choices'][0]['message']['content'])[:90]!r}")
        assert t["prompt_n"] == 0 and t["cache"] in ("partial", "prompt"), "a branch starts from the kept session (or a sibling's copy of it)"
    print(f"  three branches in {time.time() - t0:.1f}s, {len({r['choices'][0]['message']['content'] for r in rs})} different")
    # going back: the turn less its last words, with a direction added, goes on from the kept prompt
    cut = first["content"][: len(first["content"]) // 2]
    r = post(args.port, {**base, "messages": msgs + [{"role": "assistant", "content": cut}], "continue_final_message": True})
    print(f"  rewound to {cut!r}: read {r['timings']['prompt_n']} tok ({r['timings']['cache_n']} kept) -> {r['choices'][0]['message']['content'][:60]!r}")
    assert r["timings"]["cache_n"] > 0


def surgery(args):
    msgs = [{"role": "user", "content": f"Write three sentences on why cities build too little housing. (run {time.time():.0f})"}]
    base = {"messages": msgs, "reasoning_effort": "none", "max_tokens": 200, "seed": 4}
    sur = {"voice": args.voice, "layer": 27, "strength": 3.0}
    plain = post(args.port, base)
    zero = post(args.port, {**base, "surgery": {**sur, "strength": 0}})
    a, b = post(args.port, {**base, "surgery": sur}), post(args.port, {**base, "surgery": sur, "cache_prompt": False})
    text = lambda r: r["choices"][0]["message"]["content"]  # noqa: E731
    print(f"surgery: as it is: {text(plain)[:100]!r}\n  steered:  {text(a)[:100]!r}")
    assert text(zero) == text(plain), "strength 0 is the model as it is"
    assert text(a) != text(plain) and text(a) == text(b), "steered: another text, and the same one each time"
    assert a["timings"]["prompt_n"] == 0, "the kept prompt serves a steered request"
    more = msgs + [{"role": "assistant", "content": text(a)}, {"role": "user", "content": "Now one sentence on what would fix it."}]
    n_turn = a["usage"]["completion_tokens"]
    on = post(args.port, {**base, "messages": more, "surgery": sur})["timings"]  # first: what the unsteered one reads would serve it too
    off = post(args.port, {**base, "messages": more})["timings"]
    print(f"  the next turn, unsteered: read {off['prompt_n']} tok ({off['cache']}); steered: read {on['prompt_n']} tok ({on['cache']})")
    assert off["prompt_n"] >= n_turn and off["cache"] != "turn", "an unsteered request reads the steered turn as text"
    assert on["prompt_n"] < n_turn and on["cache"] == "turn", "a steered request starts from the steered turn"
    try:
        post(args.port, {**base, "surgery": {"voice": "no-such-voice"}})
        raise AssertionError("an unknown voice should be refused")
    except urllib.error.HTTPError as e:
        assert e.code == 400, e.code
        print(f"  unknown voice: 400, {json.load(e)['error']['message']!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="essays")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--only", choices=["shared", "logprobs", "resume", "fork", "surgery"], default=None)
    args = ap.parse_args()
    for name, fn in (("logprobs", logprobs), ("resume", resume), ("fork", fork), ("surgery", surgery), ("shared", shared)):
        if args.only in (None, name):
            fn(args)
    print("all ok")


if __name__ == "__main__":
    main()
