# qwen4-mlx

A from-scratch inference engine for **Qwen4-35B-A3B** on Apple silicon, written in Python and custom Metal kernels on [MLX](https://github.com/ml-explore/mlx). It reads the 8-bit GGUF directly, drafts with the model's own MTP block, decodes several conversations in one pass, and serves an OpenAI-compatible API for coding agents and their subagents. About 7,400 lines.

On one M5 Max laptop chip with 128 GB:

- **130 tok/s** for one conversation, and **about 200 tok/s in total** for 4–6 at once (short contexts).
- **A decode pass takes 16 ms at short context and 17–20 ms from 108k to 573k tokens.** Across runs, one conversation generated at 70–100 tok/s between 396k and 573k.
- **Follow-up turns read only the new tokens**, whatever the length of the conversation.
- **Batching and drafting do not change the output**: a request's logits are bit-identical alone and decoded with others, and greedy output is the same with and without drafts.

## Results

Apple M5 Max, 128 GB; `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q8_K_XL`. The engine holds the file's BF16 matrices at Q8_0 unless marked BF16 (see [Exactness](#exactness)). Timings vary by 10–40% with other load on the machine; these are typical figures.

The drafting figures were measured with the MTP drafter released with the model, one draft a pass. Qwen updated the drafter on 2026-12-07, and the download below now fetches that one; the default is now two drafts a pass for a conversation decoding alone. The tables have not been remeasured with it; draft depth has (2026-12-13, six prompts of 256 tokens, greedy): 92 tok/s without drafts, then 131, 140 and 135 for one, two and three drafts a pass ([engine notes](qwen4/README.md#drafting-mtp-depth-and-dflash2-an-experiment)).

### One conversation

| | this engine | llama.cpp (same GGUF, Metal) |
|---|---|---|
| Generation, no drafting, BF16 as in the file | **80 tok/s** | 68.5 tok/s |
| Generation, no drafting, default (Q8_0) | **100 tok/s** | – |
| Generation, MTP drafting, one draft a pass | **130–133 tok/s** | not measured |
| Prompt reading, default | 1,350 tok/s at 4k, 1,180 at 64k | 2,040 tok/s (512 tokens) |
| Prompt reading, `--fast-read` | 2,550 tok/s (prompts of 8–20k) | |

### Long context

One conversation over source code, drafting on, `--fast-read`:

| context | generating | reading ~26k new tokens |
|---|---|---|
| short | 130–133 tok/s | 2,550 tok/s (whole prompts of 8–20k) |
| 371–421k | 99–100 tok/s | 1,230–1,330 tok/s |
| 495–573k | 79–98 tok/s | 1,080–1,110 tok/s |

The reading figures at 371k and beyond are from before `--fast-read` put float16 inputs into the 8-bit products (2026-12-14), which made it 1.20x faster on prompts of 8–20k and 1.15x at 32–98k of context ([engine notes](qwen4/README.md#not-done-yet)); they have not been remeasured.

Those are the better runs. Another series from 396k to 522k generated at 70–86 tok/s and read at 991–1,161, and a real coding-agent session (sampling, short answers, other work on the machine) went from 105–116 tok/s at 16–146k to 82 at 412–463k, with dips; the [engine notes](qwen4/README.md#a-long-conversation-through-pi) have it turn by turn.

A conversation takes about 30 KB a token (15 GB at 495k) on top of 39 GB for the model. The long test turns peaked at 58 GB. With `--kv q8` the attention cache is held at 8 bits and a token takes about 16 KB, at no measurable loss ([engine notes](qwen4/README.md#an-8-bit-attention-cache)); these tables were measured with the default, float16.

### Several at once

Total tok/s over all requests, short contexts:

| requests at once | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| the decoder alone, greedy, drafting on | 138 | 181 | 205 | **211** | – | – |
| through the HTTP server, 500-token replies | 103 | 134 | – | 166 | **182** | **192** |

A separate run of six workers on the server's pool port measured about 207 tok/s in total, with the first token of an interactive request in 0.09 s meanwhile.

### What has not been measured

- **1M tokens.** The model's window is 1,048,576 tokens and the server accepts that much, but the longest context measured is 573k. By the per-token figure above, 1M would take about 30 GB of cache.
- **Several long conversations at once.** The ~200 tok/s totals are at short context. Attention runs separately for each conversation, so long ones should cost more than this table shows.
- **Other machines.** Everything here is from one M5 Max with 128 GB.

## Where the speed comes from

**The whole token is one graph of custom Metal kernels.** About 11 dispatches a layer, with norms and residual adds folded into the projections, and weights read in place in the form the engine holds them (BF16 or Q8_0 blocks). The projections run at ~540 GB/s, which is as fast as this machine reads memory.

**Batched decoding is close to the memory limit.** Each token reads its own 8 experts in each of 40 layers: 1.07 GB, or 2.0 ms at 540 GB/s. In a batched pass an extra token costs about 2.3 ms, within ~15% of that. This is why the total levels off near 200 tok/s. Reading each expert once for all the tokens that picked it was tried and dropped: unrelated conversations share too few experts.

**Context is cheap to carry.** 30 of the 40 layers are linear attention with a fixed-size state. The other 10 are sparse: each token attends to 2,048 selected tokens however long the context is. Keeping a pass nearly flat then came down to the engine:

- *Caches written in place.* A stray reference once made every pass copy the attention buffers, ~10 GB at 400k. Fixing it took three turns at 361–411k from 22, 14 and 15 tok/s to 97, 68 and 71.
- *Conversations share buffers.* A kept turn, a snapshot and a continuation stand on the same memory, and only a fork that diverges gets a copy. A follow-up turn copies nothing.
- *A selection kernel.* While reading a prompt, every token scores every block of the context and keeps the best 512. `top_blocks` bounds the cut from a sample, marks candidates in one pass and picks among those: 0.55 s → 0.17 s per 2,048-token chunk at 500k, with exactly the same picks.

Reading does still slow with context, to roughly half its short-context speed at 500k, because that scoring grows with length.

**Drafting with the model's own MTP block.** For a conversation decoding alone it drafts two tokens (`--draft` sets how many), and the main model checks them along with the current token in a single three-token pass. Several conversations together draft one each. With the original drafter and one draft, 79–93% were kept; the updated one is mainly better at the second and third. The server stops drafting above 3 concurrent requests, where checking drafts costs more than it saves.

A second drafter is in the tree as an experiment: DFlash2 (`qwen4/dflash.py`), a five-layer model that guesses seven tokens in one pass from the main model's residuals. Its output is identical to plain decoding and it guesses about 4 tokens a pass, but each checked guess reads its own experts, so on this machine it is level with the MTP block (145 against 143 tok/s greedy, 121 against 125 sampled): ahead on maths, edits and JSON, behind on prose. The server does not use it.

The [engine notes](qwen4/README.md) have every measurement with its conditions, and [MODEL.md](qwen4/MODEL.md) describes the architecture (hyper-connections, Gated DeltaNet, sparse attention, the n-gram table, MTP) as worked out from the GGUF and llama.cpp's implementation.

## Exactness

- Against llama.cpp on the same file, the top token agrees on 198 of 200 teacher-forced steps; both misses are near-ties.
- A request's logits are bit-identical alone and batched. Greedy output is identical with and without drafting, and with sampling every token is drawn from the main model's own distribution.
- **The default is not the exact checkpoint.** Holding the BF16 matrices at Q8_0 is 13–25% faster and moves the output distribution by a KL of ~1e-2. `--no-q8` runs the file's own matrices.
- **The n-gram table is read at BF16 when its file is there.** The quant comes with the table at Q8_0, which alone moves the output by a KL of 2.8e-3. The table stays on disk in either form, so unsloth's BF16 copy (41 GB, the `engram/` download below) costs disk and nothing else: memory and speed are the same. Without it the engine reads the quant's own table and says so. The results above were measured with the Q8_0 table.
- `--fast-read` reads prompts at reduced precision (mean KL 3.1e-3 against the exact pass's 1.8e-3). It is off by default.
- `--kv q8` holds the attention cache at 8 bits instead of float16. Over 30,000 tokens of text the next-token loss is +0.0008 ± 0.0007 nats against a float32 cache. It is off by default.

## Run it

You need an Apple silicon Mac with room for 39 GB of weights plus context, Python 3.11+, and 66 GB of disk (107 GB with the BF16 n-gram table). It has only been run on an M5 Max with 128 GB.

```bash
git clone https://github.com/subashc2023/qwen4-mlx && cd qwen4-mlx
python3 -m venv .venv && .venv/bin/pip install -e .     # -e: the tokenizer files are read from the checkout

# weights: the model and n-gram table (62 GB), the MTP drafter (2 GB), the vision encoder (0.9 GB, optional)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q8_K_XL/*" --local-dir ~/models/qwen4/gguf
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir ~/models/qwen4/gguf
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir ~/models/qwen4/gguf/mmproj
# the n-gram table at BF16 (41 GB, optional but recommended: see Exactness)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "engram/*BF16*" --local-dir ~/models/qwen4/gguf

.venv/bin/qwen4 chat
.venv/bin/qwen4 serve --port 8080 --fast-read           # http://127.0.0.1:8080/v1
```

For a coding agent with subagents, give the workers their own port, so they cannot crowd out the main conversation:

```bash
.venv/bin/qwen4 serve --port 8080 --fast-read --parallel 8 --pool-port 8085 --pool-parallel 6 --cache-gb 16
```

The server does streaming, tool calls, reasoning, images, prefix reuse, sessions on disk and loading on demand. It also does stop strings, presence and frequency penalties, and logprobs; it does not do `response_format` or video. `scripts/qwen4pi` runs the [Pi coding agent](https://pi.dev) on it in one command.

## Reproduce the numbers

Each script's docstring says what it checks. They load the model themselves (about 40 GB), so stop the server first.

```bash
G=~/models/qwen4/gguf/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
.venv/bin/python tests/qwen4_mtp.py $G --q8          # one conversation, with and without drafting
.venv/bin/python tests/qwen4_batch.py --q8           # several at once: bit-identical to alone, and how fast
.venv/bin/python tests/qwen4_prompt_speed.py $G      # prompt reading
.venv/bin/python tests/qwen4_parity.py $G            # against llama.cpp's recorded log-probs
.venv/bin/python tests/qwen4_kv8.py $G               # the 8-bit attention cache beside float16 and float32
.venv/bin/python tests/qwen4_engram.py --gguf $G     # the BF16 n-gram table beside the quant's Q8_0 one
.venv/bin/python tests/qwen4_dflash.py $G speed      # DFlash2 beside MTP (weights: see the engine notes)

# long context: read 495k tokens of a llama.cpp checkout once (~7 min, 37 GB on disk), then time turns from there
.venv/bin/python tests/qwen4_long_base.py --text path/to/llama.cpp
.venv/bin/python tests/qwen4_long_turn.py --at 500000 --turns 3
```

## Credits and license

The model is by the Qwen team and the GGUF by Unsloth. [llama.cpp](https://github.com/ggml-org/llama.cpp) was the reference for the architecture and for checking the output.

Apache-2.0. The files in `assets/qwen4` come from the model's repository, under the license there.
