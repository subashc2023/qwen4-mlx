"""`qwen4` command line.

    qwen4 serve [--port 8082] [--no-q8] [--gguf PATH] ...  OpenAI-compatible server (qwen4/server.py)
    qwen4 chat  [--no-q8] [--effort high] [--gguf PATH]    talk to the model in the terminal
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

DEFAULT_GGUF_DIR = Path.home() / "models" / "qwen4" / "gguf" / "UD-Q8_K_XL"
KV = ("f16", "f32", "q8", "q4")  # --kv
DEFAULT_MTP_DIR = Path.home() / "models" / "qwen4" / "gguf" / "MTP"
DEFAULT_MMPROJ_DIR = Path.home() / "models" / "qwen4" / "gguf" / "mmproj"


def kv_dtype(name: str):
    """The key/value cache's dtype for a --kv name (`Stepper(kv_dtype=)`)."""
    import mlx.core as mx

    return {"f16": mx.float16, "f32": mx.float32, "q8": mx.int8, "q4": mx.uint8}[name]


def engram_arg(args):
    """--engram as `Qwen4.from_gguf` takes it."""
    e = getattr(args, "engram", "auto")
    return None if e == "own" else e


def find_gguf() -> Path:
    found = sorted(DEFAULT_GGUF_DIR.glob("*-00001-of-*.gguf")) or sorted(DEFAULT_GGUF_DIR.glob("*.gguf"))
    if not found:
        raise SystemExit(f"qwen4: no GGUF in {DEFAULT_GGUF_DIR}; pass --gguf")
    return found[0]


def find_mtp() -> Path | None:
    found = sorted(DEFAULT_MTP_DIR.glob("*.gguf"))
    return found[0] if found else None


def find_mmproj() -> Path | None:
    found = sorted(DEFAULT_MMPROJ_DIR.glob("*.gguf"))
    return found[0] if found else None


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gguf", type=Path, help=f"the model's first GGUF file (default: the one in {DEFAULT_GGUF_DIR})")
    p.add_argument("--q8", action=argparse.BooleanOptionalAction, default=True,
                   help="hold the BF16 matrices at Q8_0 (default): faster decoding, close to the checkpoint but not equal (KL ~1e-2); "
                        "--no-q8 for the checkpoint's own BF16")
    p.add_argument("--fast-read", action=argparse.BooleanOptionalAction, default=False,
                   help="read prompts with reduced-precision matrix products (float16 inputs to the 8-bit ones, TF32 for the rest, "
                        "and tiled float16 attention): about 2.5-3x faster reading, the same generation speed, answers "
                        "slightly further from the exact pass (KL mean 3-4e-3 against 2e-3; Q8_0 itself costs ~1e-2)")
    p.add_argument("--kv", choices=KV, default="f16", help="the attention key/value cache: f16 (default, as llama.cpp), f32 (exact), "
                   "q8 (8 bits an element: about half of f16's memory), or q4 (4-bit affine: ~41%% less memory than q8 for long contexts)")
    p.add_argument("--engram", default="auto",
                   help="the file of the n-gram table (default: the BF16 table in the engram/ folder beside the GGUF's, "
                        "*engram-BF16*.gguf*, read from disk like the GGUF's own, so at no cost in memory or speed; "
                        "`own` for the table the GGUF comes with)")
    p.add_argument("--mtp", type=Path, default=None, help=f"the MTP drafter GGUF (default: the one in {DEFAULT_MTP_DIR}, if any)")
    p.add_argument("--no-mtp", action="store_true", help="decode without drafting")
    p.add_argument("--dflash", nargs="?", const="auto", default=None, metavar="PATH",
                   help="use DFlash2 block drafting instead of MTP (default directory: ~/models/qwen4/dflash2)")
    p.add_argument("--dflash-q8", action=argparse.BooleanOptionalAction, default=True,
                   help="hold DFlash2 projections as Q8_0 (~0.5 GB, ~2.5 ms/block; --no-dflash-q8 for BF16)")
    p.add_argument("--dflash-sure", type=float, default=0.5, metavar="P",
                   help="DFlash2 cumulative confidence cutoff in [0, 1] (default 0.5; 0 drafts all --draft slots)")
    p.add_argument("--lora", type=Path, default=None,
                   help="a LoRA adapter on the attention projections (PEFT's adapter_model.safetensors, or its directory), merged in as the model loads (qwen4/lora.py)")
    p.add_argument("--lora-scale", type=float, default=1.0, help="times the adapter's own scale (default 1; 0: the base model)")
    p.add_argument("--draft", type=int, default=None, help="tokens drafted per pass while one conversation is decoding (default 2 for MTP, 7 for DFlash2)")
    p.add_argument("--draft-vocab", type=int, default=98_304,
                   help="the MTP block guesses only among token ids below this (default 98304: 99.7%% of the model's own answers; "
                        "its head reads 40%% of the output matrix); 0 for all ids. Output is the same either way")


def load_lora(args):
    """The `--lora` adapter, read anew at each load (None without one)."""
    if getattr(args, "lora", None) is None:
        return None
    from .lora import Lora

    return Lora(args.lora, args.lora_scale)


def _resolve(args) -> None:
    args.gguf = args.gguf or find_gguf()
    if getattr(args, "dflash", None) is not None:
        from .dflash import DEFAULT_DIR, find as find_dflash

        if args.mtp is not None:
            raise SystemExit("qwen4: pass either --dflash or --mtp, not both")
        if not (0.0 <= args.dflash_sure <= 1.0):
            raise SystemExit(f"qwen4: --dflash-sure must be in [0, 1], got {args.dflash_sure}")
        if args.dflash == "auto":
            p = find_dflash()
            if p is None:
                raise SystemExit(f"qwen4: no DFlash2 weights found at {DEFAULT_DIR}")
            args.dflash = p
        else:
            args.dflash = Path(args.dflash)
            if not (args.dflash / "model.safetensors").exists():
                raise SystemExit(f"qwen4: no model.safetensors in {args.dflash}")
        args.mtp = None
        if args.draft is None:
            args.draft = 7
    else:
        args.mtp = None if args.no_mtp else (args.mtp or find_mtp())
        if args.draft is None:
            args.draft = 2
    if getattr(args, "lora", None) is not None and getattr(args, "lora_dir", None) is not None:
        raise SystemExit("qwen4: pass either --lora (static merge) or --lora-dir (runtime adapters), not both")
    if getattr(args, "image_min_rows", None) is not None and not (1 <= args.image_min_rows <= args.image_rows):
        raise SystemExit(f"qwen4: --image-min-rows ({args.image_min_rows}) must be in [1, --image-rows ({args.image_rows})]")
    if hasattr(args, "mmproj"):
        args.mmproj = None if args.no_vision else (args.mmproj or find_mmproj())


def chat(args) -> None:
    import mlx.core as mx

    from .model import Qwen4
    from .server import SAMPLING_DIRECT, SAMPLING_THINKING, sample
    from .step import Decoder, Session, Stepper
    from .tokenizer import ChatEncoder, Qwen4Tokenizer, ResponseParser, normalize_effort

    tok = Qwen4Tokenizer()
    enc = ChatEncoder(tok)
    effort = normalize_effort(args.effort)
    t0 = time.perf_counter()
    model = Qwen4.from_gguf(str(args.gguf), dense_q8=args.q8, mtp_path=str(args.mtp) if args.mtp else None, lora=load_lora(args), engram=engram_arg(args))
    dflash_model = None
    if args.dflash is not None:
        from .dflash import DFlash2

        dflash_model = DFlash2(args.dflash, q8=args.dflash_q8)
    stepper = Stepper(model, kv_dtype=kv_dtype(args.kv), fast_read=args.fast_read, dflash=dflash_model, dflash_sure=args.dflash_sure)
    stepper.set_draft_vocab(args.draft_vocab)
    print(f"loaded in {time.perf_counter() - t0:.1f}s; effort {effort}. Empty line to quit.", file=sys.stderr)
    messages = [{"role": "system", "content": args.system}] if args.system else []
    sampling = SAMPLING_THINKING if effort != "off" else SAMPLING_DIRECT
    if args.temperature is not None:
        sampling.temperature = args.temperature
    key = mx.random.key(args.seed)
    while True:
        try:
            user = input("\n> ")
        except EOFError:
            break
        if not user.strip():
            break
        messages.append({"role": "user", "content": user})
        ids = enc.encode(messages, reasoning_effort=effort)
        sess = Session(stepper)
        t1 = time.perf_counter()
        logits = sess.prefill(ids)
        t2 = time.perf_counter()
        parser = ResponseParser(tok, effort != "off")
        n = 0
        mode = None

        def choose(lg):
            nonlocal key
            picks = []
            for row in range(lg.shape[0]):
                key, sub = mx.random.split(key)
                picks.append(sample(lg[row], sampling, sub))
            return mx.stack(picks)

        dec = Decoder(sess, choose, args.draft if (args.mtp or dflash_model is not None) else 0, tok.stop_ids)
        for t in dec.tokens(logits):
            n += 1
            for kind, val in parser.feed(t):
                if kind != mode:
                    print("\n\033[2m[thinking]\033[0m\n" if kind == "reasoning" else "\n" if mode else "", end="")
                    mode = kind
                text = val if isinstance(val, str) else f"[tool call {val}]"
                print(f"\033[2m{text}\033[0m" if kind == "reasoning" else text, end="", flush=True)
            if t in tok.stop_ids or n >= args.max_tokens:
                break
        t3 = time.perf_counter()
        drafts = f", {dec.accepted}/{dec.drafted} drafts kept" if dec.drafted else ""
        print(f"\n\033[2m[{len(ids)} prompt tok in {t2 - t1:.1f}s, {n} tok at {n / (t3 - t2):.1f} tok/s{drafts}]\033[0m", file=sys.stderr)
        messages.append({"role": "assistant", "reasoning_content": "".join(parser.reasoning), "content": "".join(parser.content)})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="qwen4", description="From-scratch MLX inference for Qwen4-35B-A3B")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="OpenAI-compatible server on 127.0.0.1")
    _common(s)
    s.add_argument("--port", type=int, default=8082)
    s.add_argument("--model-id", default="qwen4-35b-a3b")
    s.add_argument("--max-tokens", type=int, default=32768, help="completion limit when a request gives none")
    s.add_argument("--effort", default=None, help="reasoning effort when a request gives none: off, low, high (default), xhigh")
    s.add_argument("--api-key", default=None)
    s.add_argument("--cache-entries", type=int, default=16, help="kept sessions for prefix reuse")
    s.add_argument("--cache-gb", type=float, default=8.0, help="memory for kept sessions")
    s.add_argument("--parallel", type=int, default=4, help="requests decoded together; more wait in arrival order (default 4)")
    s.add_argument("--memory-gb", type=float, default=72.0,
                   help="past this much MLX memory, kept sessions are dropped and new requests wait for one in flight to finish (default 72)")
    s.add_argument("--idle-unload", type=float, default=None, metavar="MINUTES",
                   help="load the model on the first request and drop it after this many minutes with nothing in flight or waiting")
    s.add_argument("--idle-trim", type=float, default=5.0, metavar="SECONDS",
                   help="after this many seconds with nothing in flight or waiting, return MLX's buffer cache to the system; the model stays (default 5; negative: never)")
    s.add_argument("--cache-dir", type=Path, default=None, help="keep sessions on disk here too, found again by prefix after an unload or restart")
    s.add_argument("--cache-dir-gb", type=float, default=64.0, help="disk budget of --cache-dir (default 64)")
    s.add_argument("--cache-dir-min-tokens", type=int, default=2048, help="only sessions this long, and this much past the nearest stored one, are written")
    s.add_argument("--mmproj", type=Path, default=None, help=f"the vision encoder GGUF, for images in messages (default: the one in {DEFAULT_MMPROJ_DIR}, if any)")
    s.add_argument("--no-vision", action="store_true", help="refuse images")
    s.add_argument("--image-rows", type=int, default=4096,
                   help="most rows (tokens) an image may take; a larger one is scaled down (default 4096: 2,048 x 2,048 pixels, llama.cpp's limit)")
    s.add_argument("--image-min-rows", type=int, default=8,
                   help="fewest rows (tokens) an image takes; a smaller one is scaled up (default 8, llama.cpp's)")
    s.add_argument("--cache-dir-on-unload", action="store_true", help="write the kept sessions only as the model is dropped, not after every prompt")
    s.add_argument("--voices", type=Path, default=Path.home() / ".config" / "qwen4" / "voices",
                   help="where a request's `surgery.voice` names a .npz (scripts/qwen4_calibrate.py); default ~/.config/qwen4/voices")
    s.add_argument("--lora-dir", type=Path, default=None,
                   help="directory of PEFT LoRA adapter subdirs (<dir>/<name>/adapter_model.safetensors) for hot-swappable per-request runtime LoRA")
    s.add_argument("--guest-port", type=int, default=None, help="a second listener for guests (Director): host requests go first, guests keep sessions of their own")
    s.add_argument("--guest-parallel", type=int, default=2, help="most guest requests in flight (default 2)")
    s.add_argument("--guest-cache-gb", type=float, default=8.0, help="memory for the guests' kept sessions (default 8)")
    s.add_argument("--pool-port", type=int, default=None, help="a listener for a second class of guests (a pool of workers): its own limit and kept sessions, after host requests")
    s.add_argument("--pool-parallel", type=int, default=4, help="most pool requests in flight (default 4)")
    s.add_argument("--pool-cache-gb", type=float, default=None, help="memory for the pool's kept sessions (default: --guest-cache-gb)")
    s.add_argument("--quiet", action="store_true")

    c = sub.add_parser("chat", help="talk to the model in the terminal")
    _common(c)
    c.add_argument("--effort", default="high")
    c.add_argument("--system", default=None)
    c.add_argument("--temperature", type=float, default=None)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--max-tokens", type=int, default=8192)

    args = ap.parse_args(argv)
    _resolve(args)
    if args.cmd == "serve":
        from .server import serve

        serve(args)
    else:
        chat(args)


if __name__ == "__main__":
    main()
