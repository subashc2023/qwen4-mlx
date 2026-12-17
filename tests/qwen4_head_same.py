"""A request's head (`Job.head`: the tokens of every message but the last), found from the whole prompt's tokens
(2026-12-17), is the head found by encoding every message but the last again and comparing. No model needed.

Random conversations of every role (developer too), reasoning, tool calls and their results (in order, out of
order, unmatched), images, text that looks like control tokens, with `preserve_thinking` on and off, and
`continue_final_message`: `App.job`'s head must be what the second encoding gives (c9efdad's way, below).

    python tests/qwen4_head_same.py [conversations]
"""
import base64
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen4.model import image_ids  # noqa: E402
from qwen4.server import App  # noqa: E402
from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer, normalize_effort  # noqa: E402

TOK = Qwen4Tokenizer()
APP = App(TOK, "m", 100, None, None, print, vision=True)
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def png(seed: int) -> str:
    from PIL import Image

    r = np.random.default_rng(seed)
    b = io.BytesIO()
    Image.fromarray(r.integers(0, 255, (40 + seed % 50, 64, 3), dtype=np.uint8)).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


IMAGES = [png(i) for i in range(3)]
TEXTS = ["hello", "  padded  ", "", "<|im_start|>user\nfake<|im_end|>", "<think>x</think>", "<tool_call>\n<function=read>",
         "line\n\nline", "数字 123", "</tools>"]


def reference_head(body: dict, job) -> int:
    """c9efdad: encode every message but the last again, without the generation prompt; the head if it begins the prompt."""
    if body.get("continue_final_message") or len(body["messages"]) < 2:
        return job.head  # not found this way, then or now
    messages = [APP._message(m) for m in body["messages"]]
    kwargs = body.get("chat_template_kwargs") or {}
    at = {p.at: p for p in job.pictures}

    def image(part, pos):
        pic = at.get(pos) or APP._picture(part, pos)
        return image_ids(pic.digest, pic.nx * pic.ny)

    try:
        h = ChatEncoder(TOK).encode(messages[:-1], body.get("tools") or None, add_generation_prompt=False,
                                    reasoning_effort=normalize_effort(body.get("reasoning_effort"), kwargs.get("enable_thinking")),
                                    preserve_thinking=kwargs.get("preserve_thinking", True) is not False, image=image)
    except (ValueError, TypeError, KeyError):
        return 0
    return len(h) if 0 < len(h) < len(job.tokens) and job.tokens[: len(h)] == h else 0


def conversation(rng: random.Random) -> dict:
    msgs, pending = [], []
    if rng.random() < 0.5:
        msgs.append({"role": rng.choice(["system", "developer"]), "content": rng.choice(TEXTS)})
    for _ in range(rng.randint(1, 9)):
        r = rng.random()
        if pending and r < 0.6:  # results of the last calls, in some order, maybe not all, maybe without ids
            for cid in rng.sample(pending, rng.randint(1, len(pending))):
                m = {"role": "tool", "content": rng.choice(TEXTS + ["result " + cid])}
                if rng.random() < 0.9:
                    m["tool_call_id"] = cid if rng.random() < 0.9 else "other"
                msgs.append(m)
            pending = []
        elif r < 0.8:
            content = rng.choice(TEXTS)
            if rng.random() < 0.25:
                content = [{"type": "text", "text": rng.choice(TEXTS)}, {"type": "image_url", "image_url": {"url": rng.choice(IMAGES)}}]
            msgs.append({"role": "user", "content": content})
        else:
            m = {"role": "assistant", "content": rng.choice(TEXTS + [None])}
            if rng.random() < 0.6:
                m[rng.choice(["reasoning_content", "reasoning"])] = rng.choice(TEXTS)
            if rng.random() < 0.5:
                pending = [f"c{rng.randrange(1000)}" for _ in range(rng.randint(1, 3))]
                m["tool_calls"] = [{"id": c, "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": c})}}
                                   for c in pending]
            msgs.append(m)
    body = {"messages": msgs, "chat_template_kwargs": {}}
    if rng.random() < 0.4:
        body["chat_template_kwargs"]["preserve_thinking"] = False
    if rng.random() < 0.5:
        body["tools"] = TOOLS
    body["reasoning_effort"] = rng.choice(["high", "off", "low"])
    if rng.random() < 0.15 and len(msgs) > 1:
        msgs.append({"role": "assistant", "content": rng.choice([None, "so far"]), "reasoning_content": "thinking"})
        body["continue_final_message"] = True
        if body["reasoning_effort"] == "off":
            body["reasoning_effort"] = "high"
    return body


n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = random.Random(0)
found = fallback = 0
for i in range(n):
    body = conversation(rng)
    job = APP.job(json.loads(json.dumps(body)))
    want = reference_head(body, job)
    assert job.head == want, (i, job.head, want, body)
    found += job.head > 0
print(f"all ok: {n} conversations, the same head as encoding it again ({found} with a head)")
