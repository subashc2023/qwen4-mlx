"""Record llama.cpp's greedy answer and top-10 log-probs for prompts with an image, for tests/qwen4_image.py --ref.

Start llama-server on the same GGUF with the vision encoder first, e.g.
    LLAMA_MEDIA_MARKER="<__media__>" llama-server -m <...-00001-of-00002.gguf> --mmproj <mmproj-F16.gguf> -ngl 999 -fa on -ot per_layer_token_embd=CPU -c 16384 --port 8090
write the pictures (`python tests/qwen4_image.py --save DIR` draws them; any PNG does), then
    python tests/qwen4_image_fixture.py DIR/a.png [more.png ...] [--port 8090]

The prompt is the chat form with the server's media marker where the image goes (mtmd puts <|vision_start|> and
<|vision_end|> around it itself).
"""

import argparse
import base64
import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "fixtures" / "qwen4_llamacpp_image.json"
ASK = "Answer in one short sentence: what is written at the top, what shape is on the left and what colour is it, and what is on the right?"


def post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--ask", default=ASK)
    ap.add_argument("--marker", default="<__media__>")
    args = ap.parse_args()
    result = {}
    for path in args.images:
        data = Path(path).read_bytes()
        prompt = (f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{args.marker}{args.ask}<|im_end|>\n"
                  "<|im_start|>assistant\n<think></think>")
        d = post(args.port, "/completion", {
            "prompt": {"prompt_string": prompt, "multimodal_data": [base64.b64encode(data).decode()]}, "n_predict": args.n, "temperature": 0,
            "n_probs": 10, "cache_prompt": False, "post_sampling_probs": False, "samplers": ["top_k"], "top_k": 1, "seed": 1,
        })
        steps = d["completion_probabilities"]
        result[Path(path).name] = {
            "ask": args.ask, "png": base64.b64encode(data).decode(), "response": d["content"], "prompt_tokens": d.get("tokens_evaluated"),
            "steps": [{"id": s["id"], "logprob": s["logprob"], "top": [[t["id"], t["logprob"]] for t in s["top_logprobs"]]} for s in steps],
        }
        print(f"{path}: prompt {d.get('tokens_evaluated')} tok, {len(steps)} steps: {d['content'][:100]!r}")
    OUT.write_text(json.dumps(result, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
