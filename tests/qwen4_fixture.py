"""Record greedy continuations and top-10 log-probs from llama.cpp's llama-server, for tests/qwen4_parity.py.

Start the server on the same GGUF first, e.g.
    llama-server -m <...-00001-of-00002.gguf> -ngl 999 -fa on -ot per_layer_token_embd=CPU -c 16384 --port 8090
then
    python tests/qwen4_fixture.py [--port 8090]
"""

import argparse
import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "fixtures" / "qwen4_llamacpp.json"


def chat(user: str, effort: str = "off", system: str = "") -> str:
    sys_text = (system + "\n\n" if system else "") + f"Reasoning effort is set to {effort}."
    return f"<|im_start|>system\n{sys_text}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


LONG = " ".join(
    f"Item {i}: the {c} box holds {n} marbles."
    for i, (c, n) in enumerate(zip(["red", "blue", "green", "amber", "white", "black", "pink", "teal"] * 60, range(3, 3 + 480)))
)

PROMPTS = {
    "short_answer": chat("Explain in two sentences why the sky is blue."),
    "thinking": chat("What is 17 * 23?", effort="high"),
    "code": chat("Write a Python function that returns the nth Fibonacci number."),
    "raw_text": "The history of the printing press begins in",
    # past 2,051 tokens: the sparse-attention selection is no longer everything
    "long_context": chat(f"{LONG}\nHow many marbles does the box in Item 7 hold, and what colour is it?"),
}


def post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("-n", type=int, default=40)
    args = ap.parse_args()
    OUT.parent.mkdir(exist_ok=True)
    result = {}
    for name, prompt in PROMPTS.items():
        ids = post(args.port, "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
        d = post(args.port, "/completion", {
            "prompt": ids, "n_predict": args.n, "temperature": 0, "n_probs": 10, "cache_prompt": False,
            "post_sampling_probs": False, "samplers": ["top_k"], "top_k": 1, "seed": 1,
        })
        steps = d["completion_probabilities"]
        result[name] = {
            "prompt": prompt,
            "prompt_ids": ids,
            "response": d["content"],
            "steps": [{"id": s["id"], "logprob": s["logprob"], "top": [[t["id"], t["logprob"]] for t in s["top_logprobs"]]} for s in steps],
            "tok_per_s": d["timings"]["predicted_per_second"],
            "prompt_tok_per_s": d["timings"]["prompt_per_second"],
        }
        print(f"{name}: prompt {len(ids)} tok, {len(steps)} steps, {result[name]['tok_per_s']:.1f} tok/s: {d['content'][:70]!r}")
    OUT.write_text(json.dumps(result, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
