"""Tokenizer and chat encoding for Qwen4.

The protocol is the official encoder's (`encoding_qwen4.py` in the model repository), rewritten here: a
conversation renders to segments, scaffolding (where control tokens are recognised) and data (message
text, tool schemas and arguments, where they are not, so a message cannot inject a control token), and
each segment is tokenized on its own with tiktoken. The Jinja template in the repository is for other
ecosystems and can give different ids; this is the encoding the model was trained on.

    <|im_start|>system\nReasoning effort is set to high.[\n\n# Tools ...]<|im_end|>\n     (always first)
    <|im_start|>system\n...<|im_end|>\n                                                    (the client's own, if any)
    <|im_start|>user\n...<|im_end|>\n
    <|im_start|>assistant\n<think>reasoning</think>content<tool_call>\n<function=f>\n...</tool_call><|im_end|>\n
    <|im_start|>tool\n...\n<|im_end|>\n
    <|im_start|>assistant\n<think>                         (generation prompt; "</think>" too when effort is off)
"""

from __future__ import annotations

import base64
import codecs
import copy
import json
import re
from pathlib import Path

import tiktoken

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "qwen4"

IM_START, IM_END, ENDOFTEXT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END = "<|vision_start|>", "<|vision_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"

PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
N_SPECIAL = 276  # 248044 base tokens + 276 special/reserved = 248320

EFFORTS = ("xhigh", "high", "low", "off")
# OpenAI-style reasoning_effort values onto the model's four levels
EFFORT_ALIASES = {"none": "off", "minimal": "off", "off": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


class Qwen4Tokenizer:
    def __init__(self, assets: Path | str = ASSETS):
        assets = Path(assets)
        ranks = {}
        for line in (assets / "tiktoken.model").read_bytes().splitlines():
            if line:
                tok, rank = line.split()
                ranks[base64.b64decode(tok)] = int(rank)
        names = {int(k): v["content"] for k, v in json.loads((assets / "tokenizer_config.json").read_text())["added_tokens_decoder"].items()}
        first = len(ranks)
        self.special = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + N_SPECIAL)}
        self.enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=self.special)
        assert self.enc.n_vocab == 248320, self.enc.n_vocab
        self.im_start, self.im_end, self.eot = self.special[IM_START], self.special[IM_END], self.special[ENDOFTEXT]
        self.think_o, self.think_c = self.special[THINK_O], self.special[THINK_C]
        self.tool_o, self.tool_c = self.special[TOOL_CALL_O], self.special[TOOL_CALL_C]
        self.stop_ids = (self.im_end, self.eot)

    def encode(self, text: str, special: bool = False) -> list[int]:
        """special=True recognises control-token strings (scaffolding); False encodes them as plain text (data)."""
        if special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)

    def token_bytes(self, i: int) -> bytes:
        return self.enc.decode_single_token_bytes(i)


# --------------------------------------------------------------------------- chat encoding


def normalize_effort(reasoning_effort: str | None = None, enable_thinking: bool | None = None) -> str:
    """The official (enable_thinking, reasoning_effort) mapping, with OpenAI's effort names accepted too."""
    effort = None if reasoning_effort is None else EFFORT_ALIASES.get(str(reasoning_effort).lower())
    if reasoning_effort is not None and effort is None:
        raise ValueError(f"unsupported reasoning_effort {reasoning_effort!r}; expected one of {sorted(EFFORT_ALIASES)}")
    if enable_thinking is None:
        return effort or "high"
    if enable_thinking:
        if effort == "off":
            raise ValueError("enable_thinking=true conflicts with reasoning_effort off")
        return effort or "high"
    if effort not in (None, "off"):
        raise ValueError(f"enable_thinking=false conflicts with reasoning_effort {effort}")
    return "off"


class ChatEncoder:
    def __init__(self, tok: Qwen4Tokenizer):
        self.tok = tok
        self._image = None

    def encode(self, messages: list[dict], tools: list[dict] | None = None, *, add_generation_prompt: bool = True,
               reasoning_effort: str | None = None, enable_thinking: bool | None = None, preserve_thinking: bool = True,
               image=None) -> list[int]:
        """image: called for each image part of a message as image(part, at) -> the ids of its rows, which go
        between <|vision_start|> and <|vision_end|> from index `at` of the result on (`model.image_ids`; the caller
        keeps the rows). Without it a message with an image is refused."""
        self._image = image
        effort = normalize_effort(reasoning_effort, enable_thinking)
        msgs = self._normalize(messages, preserve_thinking)
        tools_n = self._tools(tools)
        out: list[int] = []
        msgs.insert(0, {"role": "system", "content": f"Reasoning effort is set to {effort}."})
        for i, m in enumerate(msgs):
            role = m["role"]
            if role == "system":
                self._system(out, m, tools_n if i == 0 else None)
            elif role == "user":
                self._sp(out, f"{IM_START}user\n")
                self._content(out, m.get("content"))
                self._sp(out, f"{IM_END}\n")
            elif role == "assistant":
                self._assistant(out, m)
            else:
                self._sp(out, f"{IM_START}tool\n")
                self._content(out, m.get("content"))
                self._sp(out, f"\n{IM_END}\n")
        if add_generation_prompt:
            self._sp(out, f"{IM_START}assistant\n")
            self._sp(out, THINK_O)
            if effort == "off":
                self._sp(out, THINK_C)
        return out

    def assistant_turn(self, reasoning: str | None, content: str | None, tool_calls: list[dict] | None) -> list[int]:
        """The tokens a finished assistant turn renders to in history, from after "<|im_start|>assistant\\n" to its final "\\n"."""
        out: list[int] = []
        self._assistant(out, {"role": "assistant", "reasoning_content": reasoning, "content": content, "tool_calls": tool_calls}, header=False)
        return out

    # --- pieces ---------------------------------------------------------------

    def _sp(self, out, text):
        if text:
            out.extend(self.tok.encode(text, special=True))

    def _dt(self, out, text):
        if text:
            out.extend(self.tok.encode(text, special=False))

    def _system(self, out, m, tools_n):
        self._sp(out, f"{IM_START}system\n")
        n0 = len(out)
        self._content(out, m.get("content"))
        if tools_n:
            if len(out) > n0:
                self._sp(out, "\n\n")
            self._sp(out, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
            for t in tools_n:
                self._dt(out, json.dumps(t, ensure_ascii=False))
                self._sp(out, "\n")
            self._sp(out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")
            self._sp(out, f"{TOOL_CALL_O}\n")
            self._dt(out, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
            self._sp(out, TOOL_CALL_C)
        self._sp(out, f"{IM_END}\n")

    def _assistant(self, out, m, header: bool = True):
        if header:
            self._sp(out, f"{IM_START}assistant\n")
        parts = self._parts(m.get("content"))
        # outer whitespace of the content is canonicalised (a re-encoded history must give the same tokens)
        for i in range(len(parts)):
            if parts[i]:
                parts[i] = parts[i].lstrip()
                if parts[i]:
                    break
        for i in reversed(range(len(parts))):
            if parts[i]:
                parts[i] = parts[i].rstrip()
                if parts[i]:
                    break
        self._sp(out, THINK_O)
        self._dt(out, _reasoning_text(m.get("reasoning_content")).strip())
        self._sp(out, THINK_C)
        for p in parts:
            self._dt(out, p)
        for tc in m.get("tool_calls") or []:
            name, args = _tc_fields(tc)
            body = ["<function=", name, ">\n"]
            for k, v in _arguments(args):
                body += ["<parameter=", _as_text(k), ">\n", _as_text(v), "\n</parameter>\n"]
            body.append("</function>\n")
            self._sp(out, f"{TOOL_CALL_O}\n")
            self._dt(out, "".join(body))
            self._sp(out, TOOL_CALL_C)
        self._sp(out, IM_END)
        self._sp(out, "\n")

    def _content(self, out, content):
        for p in self._parts(content, images=True):
            if isinstance(p, str):
                self._dt(out, p)
            elif self._image is None:
                raise ValueError("this server reads no images (it has no vision encoder: --mmproj)")
            else:
                self._sp(out, VISION_START)
                out.extend(self._image(p, len(out)))
                self._sp(out, VISION_END)

    @staticmethod
    def _parts(content, images: bool = False) -> list:
        """The text parts of a message's content; with `images`, its image parts too (as they came), in place."""
        if content is None:
            return []
        if isinstance(content, str):
            return [content]
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif images and p.get("type") in ("image", "image_url"):
                    parts.append(p)
                else:
                    raise ValueError(f"unsupported content part type {p.get('type')!r} (text{' and images' if images else ''} only)")
            return parts
        return [_as_text(content)]

    @staticmethod
    def _tools(tools) -> list[dict]:
        out = []
        for t in tools or []:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec {t!r}")
        return out

    @staticmethod
    def _normalize(messages: list[dict], preserve_thinking: bool) -> list[dict]:
        msgs = copy.deepcopy(messages)
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m.get("role") not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"unsupported message role {m.get('role')!r}")
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m.pop("reasoning")
        if not preserve_thinking:
            last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
            for i, m in enumerate(msgs):
                if i < last_user and m["role"] == "assistant":
                    m["reasoning_content"] = None
        return _reorder_tool_results(msgs)


def _reasoning_text(r) -> str:
    if r is None:
        return ""
    if isinstance(r, str):
        return r
    if isinstance(r, list):
        return "".join(p if isinstance(p, str) else (p.get("text", "") if isinstance(p, dict) and p.get("type") in (None, "text") else _as_text(p)) for p in r)
    return _as_text(r)


def _as_text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _tc_fields(tc: dict):
    if isinstance(tc.get("function"), dict):
        return tc["function"].get("name", ""), tc["function"].get("arguments")
    return tc.get("name", ""), tc.get("arguments")


def _arguments(args) -> list[tuple]:
    """OpenAI's JSON-string arguments (or a dict) as ordered (name, value) pairs; unparseable text is kept whole."""
    if args is None:
        return []
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return []
        try:
            args = json.loads(s)
        except json.JSONDecodeError:
            return [("", args)]
    if isinstance(args, dict):
        return list(args.items())
    if isinstance(args, list):
        return [kv for item in args if isinstance(item, dict) for kv in item.items()]
    return [("", args)]


def _reorder_tool_results(msgs: list[dict]) -> list[dict]:
    """Each run of tool messages in the order of the assistant's tool_calls, when every one is matched by tool_call_id."""
    out, ids, i = [], {}, 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] == "assistant":
            ids = {}
            for pos, tc in enumerate(m.get("tool_calls") or [], start=1):
                if isinstance(tc, dict) and tc.get("id") is not None:
                    ids.setdefault(str(tc["id"]), pos)
        if m["role"] != "tool":
            out.append(m)
            i += 1
            continue
        run = []
        while i < len(msgs) and msgs[i]["role"] == "tool":
            cid = msgs[i].get("tool_call_id", msgs[i].get("id"))
            run.append((ids.get(str(cid)) if cid is not None else None, len(run), msgs[i]))
            i += 1
        if any(p is None for p, _, _ in run):
            out.extend(m for _, _, m in run)
        else:
            out.extend(m for _, _, m in sorted(run, key=lambda r: (r[0], r[1])))
    return out


# --------------------------------------------------------------------------- reading the model's turn

_PARAM_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)
_FUNC_RE = re.compile(r"^\r?\n?<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n?$", re.DOTALL)


def parse_tool_call(text: str) -> dict | None:
    """The text between <tool_call> and </tool_call> -> {"name", "arguments" (dict)}, or None if malformed."""
    m = _FUNC_RE.match(text)
    if m is None:
        return None
    args = {}
    for p in _PARAM_RE.finditer(m.group("body")):
        try:
            args[p.group("key")] = json.loads(p.group("value"))
        except (json.JSONDecodeError, ValueError):
            args[p.group("key")] = p.group("value")
    return {"name": m.group("name"), "arguments": args}


class ResponseParser:
    """Turns the generated tokens of one assistant turn into events, as they arrive:

        ("reasoning", text), ("content", text), ("tool_call", {"name", "arguments"}), ("tool_call_text", raw)

    The turn starts inside the think block (the prompt ends with <think>), or after it when effort is off.
    A tool call is reported whole when its closing token arrives; one that does not parse is passed on as
    content (raw), so nothing the model wrote is lost.
    """

    def __init__(self, tok: Qwen4Tokenizer, thinking: bool):
        self.tok = tok
        self.state = "reasoning" if thinking else "content"
        self.utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.tool_buf: list[str] = []
        self.reasoning: list[str] = []
        self.content: list[str] = []
        self.tool_calls: list[dict] = []
        self.done = False

    def feed(self, token: int) -> list[tuple]:
        tok = self.tok
        if self.done:
            return []
        if token in tok.stop_ids:
            self.done = True
            return self._flush()
        if token == tok.think_c and self.state == "reasoning":
            ev = self._flush()
            self.state = "content"
            return ev
        if token == tok.tool_o and self.state != "tool":
            ev = self._flush()
            self.state = "tool"
            self.tool_buf = []
            return ev
        if token == tok.tool_c and self.state == "tool":
            text = "".join(self.tool_buf) + self.utf8.decode(b"", final=True)
            self.utf8.reset()
            self.state = "content"
            call = parse_tool_call(text)
            if call is None:
                raw = f"{TOOL_CALL_O}{text}{TOOL_CALL_C}"
                self.content.append(raw)
                return [("content", raw)]
            self.tool_calls.append(call)
            return [("tool_call", call)]
        text = self.utf8.decode(tok.token_bytes(token))
        if not text:
            return []
        if self.state == "tool":
            self.tool_buf.append(text)
            return []
        (self.reasoning if self.state == "reasoning" else self.content).append(text)
        return [(self.state, text)]

    def _flush(self) -> list[tuple]:
        text = self.utf8.decode(b"", final=True)
        self.utf8.reset()
        if not text:
            return []
        if self.state == "tool":
            self.tool_buf.append(text)
            return []
        (self.reasoning if self.state == "reasoning" else self.content).append(text)
        return [(self.state, text)]

    def finish(self) -> list[tuple]:
        """At the end of generation (a stop token or the length limit): whatever is still buffered."""
        ev = self._flush()
        if self.state == "tool" and self.tool_buf:  # an unfinished call: keep its text as content
            raw = TOOL_CALL_O + "".join(self.tool_buf)
            self.content.append(raw)
            self.tool_buf = []
            ev.append(("content", raw))
        self.state = "content"
        return ev
