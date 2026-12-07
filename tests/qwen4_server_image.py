"""Images through the server: `image_url` parts with data: URLs, the kept turn reused, POST /unload.

    qwen4 serve --port 8092 --idle-unload 20 &        (with the vision encoder: --mmproj, or the default place)
    python tests/qwen4_server_image.py --port 8092
"""

import argparse
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_image import picture  # noqa: E402


def call(port: int, path: str, body: dict | None = None, method: str | None = None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method=method or ("POST" if body is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def data_url(rgb) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8092)
    args = ap.parse_args()
    failures = 0

    def check(what: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        print(f"  {'ok' if ok else 'FAILED'}  {what}  {detail}", flush=True)

    def chat(messages, **kw):
        t0 = time.perf_counter()
        status, d = call(args.port, "/v1/chat/completions", {"messages": messages, "reasoning_effort": "none", "temperature": 0, "max_tokens": 80, **kw})
        return status, d, time.perf_counter() - t0

    ask = "Answer in one short sentence: what is written at the top, what shape is on the left and what colour is it, and what is on the right?"
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(picture())}}, {"type": "text", "text": ask}]}]
    status, d, dt = chat(msgs)
    text = d["choices"][0]["message"]["content"] if status == 200 else json.dumps(d)
    u = d.get("usage", {})
    low = text.lower()
    check("an image is read", status == 200 and "4271" in text and "red" in low and "blue" in low, f"{text!r}; {u.get('prompt_tokens')} prompt tokens, {dt:.1f}s")

    msgs += [{"role": "assistant", "content": text},
             {"role": "user", "content": [{"type": "text", "text": "And in this one? Same three things, one short sentence."},
                                          {"type": "image_url", "image_url": {"url": data_url(picture(swap=True))}}]}]
    status, d, dt = chat(msgs)
    text2 = d["choices"][0]["message"]["content"] if status == 200 else json.dumps(d)
    cached = (d.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    check("a second image, on the kept turn", status == 200 and "9053" in text2 and cached >= u.get("prompt_tokens", 1 << 30),
          f"{text2!r}; {cached} of {d.get('usage', {}).get('prompt_tokens')} prompt tokens cached, {dt:.1f}s")

    status, d, dt = chat(msgs)
    cached = (d.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    check("the same prompt again is all cached", status == 200 and cached == d["usage"]["prompt_tokens"], f"{cached} cached, {dt:.1f}s")

    status, d, _ = chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}])
    check("a remote image is refused", status == 400, str(d)[:90])
    status, d, _ = chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
    check("bad image bytes are refused", status == 400, str(d)[:90])

    # an image anywhere but the last message is encoded twice (the head pass re-meets it): it must register once,
    # or prefill gets the same rows at one place twice and the splice fails the shape assert (2026-12-07)
    hist = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(picture())}},
                                         {"type": "text", "text": ask}]},
            {"role": "assistant", "content": "4271, a red circle and a blue square."},
            {"role": "user", "content": "Thanks!"}]
    status, d, dt = chat(hist)
    text = d["choices"][0]["message"]["content"] if status == 200 else json.dumps(d)
    check("an image in an earlier message", status == 200 and text.strip(), f"{text!r}; {dt:.1f}s")

    twice = hist[:-1] + [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(picture())}},
                                                      {"type": "text", "text": "And here?"}]},
                         {"role": "assistant", "content": "The same picture."},
                         {"role": "user", "content": "Both of them?"}]
    status, d, dt = chat(twice)
    check("the same image at two places", status == 200, f"{d['choices'][0]['message']['content']!r}" if status == 200 else str(d)[:90])

    status, d, dt = chat(twice)
    cached = (d.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    check("an image history is kept and reused", status == 200 and cached >= (d.get("usage", {}).get("prompt_tokens", 1) // 2),
          f"{cached} of {d.get('usage', {}).get('prompt_tokens')} prompt tokens cached, {dt:.1f}s")

    status, d = call(args.port, "/unload", {})
    if status == 409:
        print("  (the server does not unload: start it with --idle-unload to test POST /unload)")
    else:
        t0 = time.perf_counter()
        state = None
        while time.perf_counter() - t0 < 60:
            state = call(args.port, "/health")[1].get("state")
            if state == "unloaded":
                break
            time.sleep(0.5)
        check("POST /unload drops the model", status == 200 and state == "unloaded", f"{state} after {time.perf_counter() - t0:.1f}s")
        status, d, dt = chat([{"role": "user", "content": "Say hi."}], max_tokens=8)
        check("and the next request loads it again", status == 200, f"{dt:.1f}s")
    print("FAILED" if failures else "all ok")


if __name__ == "__main__":
    main()
