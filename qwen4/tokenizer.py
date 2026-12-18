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
import math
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
_FUNC_HEAD_RE = re.compile(r"^\r?\n?<function=(?P<name>.*?)>\r?\n", re.DOTALL)
_PARAM_HEAD_ANY_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n", re.DOTALL)
_PARAM_HEAD_NL_RE = re.compile(r"\r?\n<parameter=(?P<key>.*?)>\r?\n", re.DOTALL)
_PARAM_END_RE = re.compile(r"\r?\n</parameter>")
_PARAM_END_TARGETS = ("\r\n</parameter>", "\n</parameter>")


def _tail_match_len(s: str) -> int:
    """Longest suffix of `s` that is a prefix of `\\r\\n</parameter>` or `\\n</parameter>`."""
    n = len(s)
    best = 0
    for target in _PARAM_END_TARGETS:
        for k in range(min(n, len(target) - 1), best, -1):
            if s.endswith(target[:k]):
                best = k
                break
    return best


def tool_params(tools) -> dict[str, dict]:
    """The request's tools as {function name: its `parameters` schema}, which says how each argument is to be read."""
    out = {}
    for t in ChatEncoder._tools(tools):
        f = t["function"]
        if isinstance(f, dict) and isinstance(f.get("name"), str):
            out[f["name"]] = f["parameters"] if isinstance(f.get("parameters"), dict) else {}
    return out


def _kind(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "integer" if isinstance(v, int) or v.is_integer() else "number"
    return "string" if isinstance(v, str) else "array" if isinstance(v, list) else "object"


def _deref(ref: str, root):
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        return None
    for part in ref[2:].split("/"):
        root = root.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(root, dict) else None
    return root


def _kinds(schema, root, seen: tuple = ()) -> set[str] | None:
    """The JSON types a schema admits ("number" stands beside "integer", never for it); None when it does not say."""
    if not isinstance(schema, dict) or len(seen) > 16:
        return None
    said = []
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in seen:  # a schema that refers to itself says nothing here
            return None
        said.append(_kinds(_deref(ref, root), root, seen + (ref,)))
    seen = seen + (None,)
    t = schema.get("type")
    if isinstance(t, (str, list)):
        said.append({x for x in ([t] if isinstance(t, str) else t) if isinstance(x, str)})
    if "const" in schema:
        said.append({_kind(schema["const"])})
    if isinstance(schema.get("enum"), list):
        said.append({_kind(v) for v in schema["enum"]})
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list) and schema[key]:
            parts = [_kinds(sub, root, seen) for sub in schema[key]]
            said.append(None if None in parts else set().union(*parts))
    if isinstance(schema.get("allOf"), list):
        said += [_kinds(sub, root, seen) for sub in schema["allOf"]]
    said = [k | {"integer"} if "number" in k else k for k in said if k is not None]
    if not said:
        return None
    kinds = set.intersection(*said)
    if schema.get("nullable") is True:
        kinds.add("null")
    return kinds or None


def _finite(s: str) -> float:
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(s)
    return v


def _no_constant(s: str):
    raise ValueError(s)


def _json(text: str):
    """Strict JSON: NaN, Infinity and numbers too large for a float are not values (a client's parser refuses them)."""
    return json.loads(text, parse_float=_finite, parse_constant=_no_constant)


_MISS = object()


def _fit(v, kinds: set[str]):
    """`v` as a value of one of `kinds`, or _MISS. Strings are never taken from here: a string argument is its text."""
    k = _kind(v)
    if k == "string" or k not in kinds:
        return _MISS
    return int(v) if k == "integer" and "number" not in kinds else v


def _loose(text: str, kinds: set[str]):
    """What a model writes for a value that is not JSON as it stands: True, None, a number in quotes."""
    s = text.strip()
    if len(s) > 1 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    if "boolean" in kinds and s.lower() in ("true", "false"):
        return s.lower() == "true"
    if "null" in kinds and s.lower() in ("null", "none"):
        return None
    if kinds & {"integer", "number"}:
        try:
            return _fit(_finite(s) if any(c in s for c in ".eE") else int(s), kinds)
        except ValueError:
            pass
    return _MISS


def _argument(text: str, schema, root):
    """One parameter's text as its value, read the way the tool's schema types it.

    A string is the text itself, whatever it looks like (file contents that are JSON, "42", "true", a quoted
    word). Other types are decoded as JSON; where the schema allows a string too, text that is not a value of
    the other types stays text. Without a schema the text is decoded if it is JSON, as before."""
    kinds = _kinds(schema, root)
    if kinds == {"string"}:
        return text
    try:
        v = _json(text)
    except (ValueError, RecursionError):
        v = _MISS
    if kinds is None:
        return text if v is _MISS else v
    got = _MISS if v is _MISS else _fit(v, kinds)
    if got is not _MISS or "string" in kinds:
        return text if got is _MISS else got
    got = _loose(text, kinds)
    if got is not _MISS:
        return got
    return text if v is _MISS or isinstance(v, str) else v  # not what the schema asks for: the client's check will say so


def parse_tool_call(text: str, params: dict[str, dict] | None = None) -> dict | None:
    """The text between <tool_call> and </tool_call> -> {"name", "arguments" (dict)}, or None if malformed.

    params: `tool_params(tools)` of the request; each argument is read as its parameter's type (`_argument`)."""
    m = _FUNC_RE.match(text)
    if m is None:
        return None
    root = (params or {}).get(m.group("name"))
    props = root.get("properties") if isinstance(root, dict) else None
    extra = root.get("additionalProperties") if isinstance(root, dict) else None
    args = {}
    for p in _PARAM_RE.finditer(m.group("body")):
        key = p.group("key")
        schema = props.get(key, extra) if isinstance(props, dict) else extra
        args[key] = _argument(p.group("value"), schema, root)
    return {"name": m.group("name"), "arguments": args}


class ResponseParser:
    """Turns the generated tokens of one assistant turn into events, as they arrive:

        ("reasoning", text), ("content", text), ("tool_call", {"name", "arguments"})

    When `stream_tools=True`, tool calls emit incremental events instead of buffering until `</tool_call>`:
        ("tool_call_start", {"index", "name"})
        ("tool_call_delta", {"index", "delta"})
        ("tool_call_end",   {"index", "call", "raw"?})

    The turn starts inside the think block (the prompt ends with <think>), or after it when effort is off.
    A call that does not parse is passed on as content (raw), so nothing the model wrote is lost. `tools`
    (the request's) type the arguments of a call.
    """

    def __init__(self, tok: Qwen4Tokenizer, thinking: bool, tools: list[dict] | None = None, stream_tools: bool = False):
        self.tok = tok
        self.params = tool_params(tools)
        self.stream_tools = stream_tools
        self.state = "reasoning" if thinking else "content"
        self.utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.tool_buf: list[str] = []
        self.reasoning: list[str] = []
        self.content: list[str] = []
        self.tool_calls: list[dict] = []
        self.done = False
        self._tc_next_idx = 0
        self._tc_reset()

    def _tc_reset(self) -> None:
        self._tc_sub = "func_head"
        self._tc_scan = ""
        self._tc_idx = 0
        self._tc_started = False
        self._tc_args_started = False
        self._tc_need_nl = False
        self._tc_name = ""
        self._tc_root = None
        self._tc_props = None
        self._tc_extra = None
        self._tc_pkey = ""
        self._tc_pschema = None
        self._tc_pbuf: list[str] = []
        self._tc_args: dict = {}

    def _tc_step(self) -> list[tuple]:
        """Advance incremental tool-call parsing over `self._tc_scan`."""
        ev: list[tuple] = []
        while self._tc_scan:
            if self._tc_sub == "func_head":
                m = _FUNC_HEAD_RE.match(self._tc_scan)
                if m is None:
                    break
                self._tc_name = m.group("name")
                self._tc_root = self.params.get(self._tc_name)
                self._tc_props = self._tc_root.get("properties") if isinstance(self._tc_root, dict) else None
                self._tc_extra = self._tc_root.get("additionalProperties") if isinstance(self._tc_root, dict) else None
                self._tc_scan = self._tc_scan[m.end() :]
                self._tc_sub = "param_gap"
                self._tc_started = True
                self._tc_idx = self._tc_next_idx
                self._tc_next_idx += 1
                self._tc_need_nl = False
                ev.append(("tool_call_start", {"index": self._tc_idx, "name": self._tc_name}))
            elif self._tc_sub == "param_gap":
                pat = _PARAM_HEAD_NL_RE if self._tc_need_nl else _PARAM_HEAD_ANY_RE
                pm = pat.search(self._tc_scan)
                if pm is None:
                    break
                key = pm.group("key")
                schema = self._tc_props.get(key, self._tc_extra) if isinstance(self._tc_props, dict) else self._tc_extra
                self._tc_pkey = key
                self._tc_pschema = schema
                self._tc_scan = self._tc_scan[pm.end() :]
                if _kinds(schema, self._tc_root) == {"string"}:
                    prefix = ", " if self._tc_args_started else "{"
                    self._tc_args_started = True
                    self._tc_pbuf = []
                    self._tc_sub = "param_str"
                    ev.append(("tool_call_delta", {"index": self._tc_idx, "delta": f"{prefix}{json.dumps(key, ensure_ascii=False)}: \""}))
                else:
                    self._tc_sub = "param_val"
            elif self._tc_sub == "param_str":
                em = _PARAM_END_RE.search(self._tc_scan)
                if em is not None:
                    tail = self._tc_scan[: em.start()]
                    if tail:
                        self._tc_pbuf.append(tail)
                        ev.append(("tool_call_delta", {"index": self._tc_idx, "delta": json.dumps(tail, ensure_ascii=False)[1:-1]}))
                    ev.append(("tool_call_delta", {"index": self._tc_idx, "delta": '"'}))
                    self._tc_args[self._tc_pkey] = "".join(self._tc_pbuf)
                    self._tc_pbuf = []
                    self._tc_scan = self._tc_scan[em.end() :]
                    self._tc_need_nl = True
                    self._tc_sub = "param_gap"
                else:
                    safe = len(self._tc_scan) - _tail_match_len(self._tc_scan)
                    if safe > 0:
                        chunk = self._tc_scan[:safe]
                        self._tc_scan = self._tc_scan[safe:]
                        self._tc_pbuf.append(chunk)
                        ev.append(("tool_call_delta", {"index": self._tc_idx, "delta": json.dumps(chunk, ensure_ascii=False)[1:-1]}))
                    break
            elif self._tc_sub == "param_val":
                em = _PARAM_END_RE.search(self._tc_scan)
                if em is None:
                    break
                raw_val = self._tc_scan[: em.start()]
                val = _argument(raw_val, self._tc_pschema, self._tc_root)
                self._tc_args[self._tc_pkey] = val
                prefix = ", " if self._tc_args_started else "{"
                self._tc_args_started = True
                delta = f"{prefix}{json.dumps(self._tc_pkey, ensure_ascii=False)}: {json.dumps(val, ensure_ascii=False)}"
                ev.append(("tool_call_delta", {"index": self._tc_idx, "delta": delta}))
                self._tc_scan = self._tc_scan[em.end() :]
                self._tc_need_nl = True
                self._tc_sub = "param_gap"
            else:
                break
        return ev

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
            if self.stream_tools:
                self._tc_reset()
            return ev
        if token == tok.tool_c and self.state == "tool":
            rem = self.utf8.decode(b"", final=True)
            self.utf8.reset()
            ev: list[tuple] = []
            if rem:
                self.tool_buf.append(rem)
                if self.stream_tools:
                    self._tc_scan += rem
            if self.stream_tools:
                ev.extend(self._tc_step())
            text = "".join(self.tool_buf)
            self.tool_buf = []
            self.state = "content"
            call = parse_tool_call(text, self.params)
            if not self.stream_tools:
                if call is None:
                    raw = f"{TOOL_CALL_O}{text}{TOOL_CALL_C}"
                    self.content.append(raw)
                    return [("content", raw)]
                self.tool_calls.append(call)
                return [("tool_call", call)]
            started = self._tc_started
            ok = call is not None and started and self._tc_sub == "param_gap" and self._tc_args == call["arguments"]
            idx = self._tc_idx
            args_started = self._tc_args_started
            self._tc_reset()
            if ok:
                ev.append(("tool_call_delta", {"index": idx, "delta": "}" if args_started else "{}"}))
                self.tool_calls.append(call)
                ev.append(("tool_call_end", {"index": idx, "call": call}))
                return ev
            raw = f"{TOOL_CALL_O}{text}{TOOL_CALL_C}"
            self.content.append(raw)
            if not started:
                ev.append(("content", raw))
            else:
                ev.append(("tool_call_end", {"index": idx, "call": None, "raw": raw}))
            return ev
        text = self.utf8.decode(tok.token_bytes(token))
        if not text:
            return []
        if self.state == "tool":
            self.tool_buf.append(text)
            if self.stream_tools:
                self._tc_scan += text
                return self._tc_step()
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
            if self.stream_tools:
                self._tc_scan += text
                return self._tc_step()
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
            if self.stream_tools and self._tc_started:
                ev.append(("tool_call_end", {"index": self._tc_idx, "call": None, "raw": raw}))
                self._tc_reset()
            else:
                ev.append(("content", raw))
                self._tc_reset()
        self.state = "content"
        return ev
