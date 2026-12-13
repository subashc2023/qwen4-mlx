"""Tool-call arguments are read as the tool's schema types them (qwen4/tokenizer.py); no model needed.

A parameter's value is plain text in the model's turn. A string parameter is that text, whatever it looks
like (a JSON file's contents, "42", "true"); other types are decoded. Checked: one value against one schema,
whole calls, and the round trip a server relies on: arguments -> the turn's tokens -> the parser -> the same
arguments, which render to the same tokens (so the session of a finished turn can be kept).

    python tests/qwen4_tools.py
"""

import json

from qwen4.tokenizer import ChatEncoder, Qwen4Tokenizer, ResponseParser, _argument, parse_tool_call, tool_params

FAILS = []
S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}
PACKAGE = '{\n  "name": "demo",\n  "version": "1.0.0",\n  "private": true,\n  "scripts": {"test": "node test.js"}\n}\n'


def same(a, b) -> bool:
    """Equal and of the same types all the way down (1 is not 1.0 is not True)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def check(name, got, want) -> None:
    ok = same(got, want)
    if not ok:
        FAILS.append(name)
        print(f"  BAD {name}: got {got!r} ({type(got).__name__}), want {want!r} ({type(want).__name__})")


def values() -> None:
    root = {"$defs": {"Mode": {"type": "string", "enum": ["fast", "exact"]}, "Count": {"anyOf": [I, {"type": "null"}]},
                      "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}] * 12 + [S]}, "Tree": {"type": "object", "properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}}}}
    cases = [
        # a string is its text
        (S, "42", "42"), (S, "true", "true"), (S, "null", "null"), (S, "3.0", "3.0"), (S, '"quoted"', '"quoted"'),
        (S, PACKAGE, PACKAGE), (S, "[1, 2]", "[1, 2]"), (S, "NaN", "NaN"), (S, "", ""), (S, "  padded \n", "  padded \n"),
        ({"type": "string", "enum": ["1", "2"]}, "1", "1"), ({"const": "true"}, "true", "true"), ({"enum": ["on", "off"]}, "on", "on"),
        ({"$ref": "#/$defs/Mode"}, "fast", "fast"), ({"allOf": [S, {"minLength": 1}]}, "7", "7"),
        # numbers, booleans, null
        (I, "42", 42), (I, "-7", -7), (I, "3.0", 3), (I, "1e3", 1000), (I, '"5"', 5), (I, "+5", 5), (I, " 12 ", 12),
        (N, "42", 42), (N, "2.5", 2.5), (N, "3.0", 3.0), (N, "'2.5'", 2.5), (N, ".5", 0.5),
        (B, "true", True), (B, "false", False), (B, "True", True), (B, '"false"', False),
        ({"type": "null"}, "null", None), ({"type": "null"}, "None", None),
        ({"enum": [1, 2, 3]}, "2", 2), ({"type": "integer", "nullable": True}, "null", None), ({"$ref": "#/$defs/Count"}, "9", 9),
        # objects and arrays
        ({"type": "object"}, '{"a": 1, "b": [true, null]}', {"a": 1, "b": [True, None]}),
        ({"type": "array", "items": S}, '["1", "x"]', ["1", "x"]), ({"type": "array"}, "[]", []),
        # where a string is allowed beside other types, text that is not one of them stays text
        ({"type": ["string", "null"]}, "null", None), ({"type": ["string", "null"]}, "nothing", "nothing"),
        ({"type": ["string", "null"]}, "42", "42"), ({"type": ["string", "null"]}, '"x"', '"x"'),
        ({"anyOf": [S, {"type": "array", "items": S}]}, '["a", "b"]', ["a", "b"]), ({"anyOf": [S, {"type": "array", "items": S}]}, "a b", "a b"),
        ({"anyOf": [S, {"type": "array", "items": S}]}, "{}", "{}"), ({"oneOf": [S, N]}, "42", 42), ({"oneOf": [S, N]}, "4 2", "4 2"),
        # not what the schema asks for: handed on for the client's own check to refuse
        (I, "many", "many"), (I, "2.5", 2.5), (N, "NaN", "NaN"), (N, "1e999", "1e999"), (B, "yes", "yes"),
        ({"type": "array"}, '{"a": 1}', {"a": 1}), ({"type": "object"}, "{'a': 1}", "{'a': 1}"),
        # no type given: JSON when it is JSON, as before
        (None, "42", 42), ({}, "true", True), ({"description": "anything"}, "plain", "plain"), (None, '{"a": 1}', {"a": 1}),
        (None, "NaN", "NaN"), (None, "Infinity", "Infinity"), ({"$ref": "#/$defs/Missing"}, "42", 42), ({"$ref": "elsewhere.json"}, "x", "x"),
        ({"$ref": "#/$defs/Loop"}, "42", 42), (None, "[" * 100_000, "[" * 100_000), ({"$ref": "#/$defs/Tree"}, '{"kids": [{"kids": []}]}', {"kids": [{"kids": []}]}),
    ]
    for schema, text, want in cases:
        check(f"{json.dumps(schema)} <- {text!r}", _argument(text, schema, root), want)
    print(f"values: {len(cases)} cases")


TOOLS = [
    {"type": "function", "function": {"name": "write", "description": "Write a file.", "parameters": {
        "type": "object", "properties": {"path": S, "content": S}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Replace text in a file.", "parameters": {
        "type": "object", "properties": {"path": S, "oldText": S, "newText": S, "all": B}, "required": ["path", "oldText", "newText"]}}},
    {"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {
        "type": "object", "properties": {"path": S, "offset": N, "limit": I}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a command.", "parameters": {
        "type": "object", "properties": {"command": S, "timeout": N, "env": {"type": "object", "additionalProperties": S}}, "required": ["command"]}}},
    {"name": "todo", "description": "Replace the task list.", "parameters": {  # the flat form the encoder also takes
        "type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {"text": S, "done": B}}},
            "mode": {"$ref": "#/$defs/Mode"}, "note": {"anyOf": [S, {"type": "null"}]}},
        "$defs": {"Mode": {"type": "string", "enum": ["replace", "append"]}}}},
    {"type": "function", "function": {"name": "tags", "description": "Set free-form tags.", "parameters": {"type": "object", "additionalProperties": S}}},
    {"type": "function", "function": {"name": "ping", "description": "No schema at all."}},
]

# (name, arguments): what a client must receive
CALLS = [
    ("write", {"path": "package.json", "content": PACKAGE}),
    ("write", {"path": "VERSION", "content": "42"}),
    ("write", {"path": "flag.txt", "content": "true"}),
    ("write", {"path": "empty.txt", "content": ""}),
    ("write", {"path": "data.json", "content": '[1, 2, 3]'}),
    ("write", {"path": "notes.md", "content": "# Notes\n\n- one\n- two\n"}),
    ("write", {"path": "null.txt", "content": "null"}),
    ("edit", {"path": "config.py", "oldText": "DEBUG = True", "newText": "DEBUG = False", "all": True}),
    ("edit", {"path": "config.json", "oldText": '"1.0.0"', "newText": '"1.0.1"'}),
    ("edit", {"path": "limits.py", "oldText": "100", "newText": "250", "all": False}),
    ("edit", {"path": "a.py", "oldText": "x = 1\n", "newText": "x = 2\n"}),
    ("read", {"path": "main.py"}),
    ("read", {"path": "main.py", "offset": 120, "limit": 40}),
    ("read", {"path": "2024", "offset": 1.5}),
    ("bash", {"command": "ls -la", "timeout": 30}),
    ("bash", {"command": "echo 123", "env": {"N": "5", "DEBUG": "true"}}),
    ("bash", {"command": "1"}),
    ("todo", {"items": [{"text": "read the file", "done": True}, {"text": "42", "done": False}], "mode": "append", "note": None}),
    ("todo", {"items": [], "mode": "replace", "note": "null and void"}),
    ("tags", {"build": "7", "ok": "true", "who": "me"}),
    ("ping", {"count": 3, "label": "x"}),
    ("unknown_tool", {"a": [1, 2], "b": "text"}),
]


def body(name, args) -> str:
    """A call as the model writes it, between <tool_call> and </tool_call>."""
    text = lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return f"\n<function={name}>\n" + "".join(f"<parameter={k}>\n{text(v)}\n</parameter>\n" for k, v in args.items()) + "</function>\n"


def calls() -> None:
    params = tool_params(TOOLS)
    assert set(params) == {"write", "edit", "read", "bash", "todo", "tags", "ping"}, params.keys()
    wrong_before = 0
    for name, args in CALLS:
        got = parse_tool_call(body(name, args), params)
        check(f"{name} {args}", got, {"name": name, "arguments": args})
        json.dumps(got["arguments"], allow_nan=False)
        wrong_before += not same(parse_tool_call(body(name, args))["arguments"], args)
    check("loose booleans", parse_tool_call(body("edit", {"path": "a", "oldText": "b", "newText": "c", "all": "True"}), params)["arguments"]["all"], True)
    check("malformed", parse_tool_call("<function=write>", params), None)
    print(f"calls: {len(CALLS)} calls; read without the tools, {wrong_before} of them had an argument of the wrong type")


def round_trip() -> None:
    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    kept = 0
    for thinking in (True, False):
        for i in range(0, len(CALLS), 2):
            pair = CALLS[i:i + 2]  # two calls in a turn
            sent = [{"function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for n, a in pair]  # as a client sends them back
            turn = enc.assistant_turn("Let me look." if thinking else None, "On it.", sent)
            parser = ResponseParser(tok, thinking, TOOLS)
            for t in turn[1 if thinking else 2:]:  # the prompt already holds "<think>", and "</think>" with thinking off
                parser.feed(t)
            parser.finish()
            assert parser.done, "the turn must end at <|im_end|>"
            check(f"round trip {[n for n, _ in pair]}", [(c["name"], c["arguments"]) for c in parser.tool_calls], pair)
            again = enc.assistant_turn("".join(parser.reasoning), "".join(parser.content),
                                       [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in parser.tool_calls])
            if again == turn:
                kept += 1
            else:
                FAILS.append(f"tokens {[n for n, _ in pair]}")
                print(f"  BAD the parsed turn renders to other tokens: {[n for n, _ in pair]}")
    print(f"round trip: {kept} turns give back their own tokens")


if __name__ == "__main__":
    values()
    calls()
    round_trip()
    if FAILS:
        raise SystemExit(f"{len(FAILS)} failed")
    print("all ok")
