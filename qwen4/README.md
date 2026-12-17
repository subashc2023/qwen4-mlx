# Engine notes

The working notes behind the [main README](../README.md): how to run each part, every measurement with its conditions, what was tried and dropped. `MODEL.md` describes the model as taken apart; this file is about the engine.

```
qwen4 serve --port 8080 [--parallel 4] [--no-q8] [--no-mtp]  # the server (Pi: provider "qwen4", or scripts/qwen4pi)
qwen4 serve --idle-unload 20 --cache-dir ~/.cache/qwen4 --cache-dir-on-unload --guest-port 8081   # on demand
qwen4 chat  [--effort high|low|off|xhigh]                    # talk to it in a terminal
```

It reads images too (below), with the vision encoder file in `~/models/qwen4/gguf/mmproj/`.

Weights are looked for in `~/models/qwen4/gguf/UD-Q8_K_XL/` (the two-file GGUF; the 22 GB n-gram table stays on disk and is read 16 rows a token) and the drafter in `~/models/qwen4/gguf/MTP/`. Loading takes 4–8 s and 39 GB.

## Pi

`scripts/qwen4pi` runs the [Pi coding agent](https://pi.dev) on this server in one command: it starts the server if none is up on port 8080, runs `pi --model qwen4/qwen4-35b-a3b` with whatever arguments it was given, and stops the server when the last such session exits (`--keep` leaves it up, `--stop` stops it, `--status` reports it; log in `~/.local/state/qwen4/serve.log`). Link it onto your PATH, under either name or both:

```
ln -s "$PWD/scripts/qwen4pi" ~/.local/bin/qwen4pi
ln -s "$PWD/scripts/qwen4pi" ~/.local/bin/qwenpi
```

From cold, the first answer takes about 15 s: 5 s to load, 9 s to read Pi's ~8k-token system prompt. A later session reuses that prompt, so it starts answering in a fraction of a second. The server it starts keeps 16 GB of sessions in 32 entries (`QWEN4_CACHE_GB` sets another budget), and `QWEN4_BF16=1` starts it with `--no-q8`. Pi has to know the model, in `~/.pi/agent/models.json` (the model's trained context is 1M tokens):

```json
"qwen4": {
  "name": "Qwen4 (local)", "baseUrl": "http://127.0.0.1:8080/v1", "api": "openai-completions", "apiKey": "local",
  "models": [{"id": "qwen4-35b-a3b", "name": "Qwen4 35B-A3B (local MLX)", "reasoning": true,
              "thinkingLevelMap": {"off": "none", "xhigh": "xhigh"}, "input": ["text"],
              "contextWindow": 1048576, "maxTokens": 32768,
              "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}]
}
```

With that window Pi compacts by itself only near 1M. The longest context measured here is 573k tokens (below); a smaller `contextWindow` makes Pi compact earlier.

The model writes each argument of a tool call as plain text, and the server reads it the way the tool's schema types it (`tokenizer.parse_tool_call`). A string argument is the text as written, so a `write` whose file content is JSON, `42` or `true` arrives as a string; numbers, booleans, arrays and objects are decoded, and where a schema allows a string beside other types, text that is not one of the others stays text. A parameter without a type is decoded when it is JSON. `tests/qwen4_tools.py` checks this without the model, `tests/qwen4_server.py --only typed` with it.

`stop` (a string or up to 16) ends the answer before the first one found in its content; the reasoning and tool calls are not searched, and content that could be the start of one is held back until the next text settles it. `presence_penalty` and `frequency_penalty` (-2 to 2) count the answer's own tokens, reasoning included, not the prompt's; drafting still gives the tokens plain steps would (a drafted row is penalized for the drafts before it, which are the picks when it is kept), and a request without them is decoded exactly as before. `tests/qwen4_request_fields.py` checks both without the model, `tests/qwen4_server.py --only fields` with it.

## Images

With llama.cpp's vision encoder file for the model (`mmproj-F16.gguf`, 0.9 GB, looked for in `~/models/qwen4/gguf/mmproj/`; `--mmproj FILE`, `--no-vision`) a message may hold images: `image_url` parts with a `data:` URL (PNG, JPEG, anything Pillow reads; nothing is fetched from the network). `vision.py` is the encoder in MLX, a 27-layer ViT and a merger, loaded at the first image (0.2 s, 1.8 GB).

- An image is resized so both sides are multiples of 32 and takes one token per 32 × 32 pixels, at most `--image-rows` (default 4,096: 2,048 × 2,048 pixels, llama.cpp's limit; a larger image is scaled down). A 640 × 416 picture is 260 tokens, a 1,512 × 982 screenshot 1,457.
- Encoding takes 0.13–0.26 s for a small picture, 1.2 s for that screenshot and 6.3 s at the limit (llama.cpp's on the CPU: 5–8 s for a small one); the rows are then read like any tokens. Encoded images are kept by content, so a conversation's images are not encoded again.
- Kept sessions work as for text: an image's rows have ids of their own in the token list, picked by a hash of its pixels, so a prompt continues a kept one exactly when its text and images are the same. Sessions on disk hold where their images are.
- The sizes are llama.cpp's and the resized pixels are the same bytes; the encoder's rows agree with llama.cpp's to 1.1% (llama.cpp's own with flash attention on and off: 1.8%). Transparent parts are put on white and EXIF orientation is applied, which llama.cpp does not do.
- What the model does with them (`tests/qwen4_image.py`, `tests/qwen4_server_image.py`): it reads the text in a drawn picture and says which shape is on which side, for one image and for a second in a later turn. Against llama.cpp on the same pictures (the two drawn ones are in `tests/fixtures`) the top token is the same at 14–16 of 16 steps; log-probs differ by 0.6–1.1 on average, where llama.cpp differs from itself by 0.7–2.0 when its encoder runs on the CPU instead of the GPU, and text gives 0.2–0.3: answers to images hang on the last digits of the encoder's rows.
- Not done: video, and the MTP block reads the image token's embedding for an image row rather than the row (drafts only; 15 of 15 kept after two images).

`POST /unload` drops the model at once (when nothing is in flight) instead of after `--idle-unload` minutes.

## On demand, guests and worker pools, sessions on disk

- `--idle-unload MINUTES`: the server listens without the model, the first request loads it (about 5 s; requests wait meanwhile), and after that many minutes with nothing in flight or waiting the model, its kept sessions and its traced steps are dropped (MLX holds 0.0 MB after). `/health` says `unloaded` / `unloading` (200), `loading` (503) or `ready` (200).
- `--idle-trim SECONDS` (default 5): once nothing has been in flight or waiting that long, MLX's buffer cache (freed buffers it keeps for reuse, 10-20 GB after a busy spell) goes back to the system; the model and its kept sessions stay. Negative turns it off. `tests/qwen4_idle_trim.py` checks it.
- `--cache-dir DIR` (`--cache-dir-gb`, `--cache-dir-min-tokens`): sessions written to disk with `store.py` (only the context's rows; ~29 KB a token, 210 MB at 4.8k tokens, written and read in a few hundredths of a second from the page cache), found again by prefix after an unload or a restart. With `--cache-dir-on-unload` they are written only as the model is dropped, and when the server is stopped (SIGTERM, a restart) with the model loaded: the host's conversations where they stand.
- `--guest-port PORT` (`--guest-parallel`, default 2; `--guest-cache-gb`, default 8): a second listener for another client. Guests start only after every waiting host request and while fewer than N are in flight, keep sessions on a shelf of their own (never the host's, never on disk), and are dropped first when memory is short.
- `--pool-port PORT` (`--pool-parallel`, default 4): a second class of guests with its own limit and kept sessions, for a coding agent's subagents: they cannot take the guests' slots, nor the guests theirs, and the host still goes first. `--parallel` has to cover them all (for 6 workers, 2 guests and 2 lanes left for the host: `--pool-parallel 6 --guest-parallel 2 --parallel 10`).
- `--memory-gb` (default 72): past it kept sessions are dropped, guests' first, and new requests wait for one in flight to finish.

`tests/qwen4_on_demand.py` checks this over HTTP (all but the pool port).

## Speed

M5 Max, 128 GB, one conversation, dense matrices at Q8_0 (the default) unless marked BF16 (`--no-q8`). Timings on this machine vary by 10–40% with other load; these are typical figures.

| | this engine | llama.cpp (same GGUF, Metal) |
|---|---|---|
| Generation, MTP drafting (the original drafter, one draft a pass), short context | **130–133 tok/s** (code 133, prose 130; 79–93% of drafts kept); BF16 110–117 | – |
| Generation, MTP drafting, long context | 99–100 tok/s at 396–421k, 79–98 at 521–573k (source code; a pass 17–20 ms from 108k to 573k, 16 ms short: `tests/qwen4_long_turn.py`); the first pass after a prompt is 0.02–0.3 s | – |
| Prompt reading at long context (`--fast-read`, ~26k new tokens on a kept conversation) | 1,230–1,330 tok/s at 371–396k, 1,080–1,110 at 495–548k | – |
| Generation without drafting, short context | 100 tok/s (70 at 400k); BF16 80 | 68.5 tok/s |
| Through the server and Pi (sampling, thinking on) | 99–114 tok/s at 16k; see the long conversation below | – |
| Prompt reading, real text, up to 64k | 1,350 tok/s at 4k, 1,180 at 64k (a 64k prompt in 55 s) | 2,040 tok/s (512 tokens) |
| Prompt reading, 120k | 690 tok/s on average (measured before the expert rows below) | – |
| Follow-up turns (prefix reuse) | the new tokens only (0.1–0.2 s for a Pi tool round) | – |
| Several requests at once (`--parallel 4`, drafting on) | 2 together: 181 tok/s in all (90 each); 4: 211 (53 each) | – |

Several requests are decoded together, each with its own drafts (`tests/qwen4_batch.py [--q8]`):

| lanes | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| drafting on, tok/s in all | 138 | 181 | 205 | 211 | – | – |
| drafting off, tok/s in all | 98 | 147 | 175 | 189 | – | – |
| BF16, drafting on | 113 | 156 | 188 | 197–204 | 205 | 181 |
| BF16, drafting off | 79 | 124 | 152 | 162–171 | 189 | 207 |

The total levels off near 200 tok/s because each token in a pass reads its own 8 experts: 1.07 GB, 2.0 ms at the ~540 GB/s this machine reads, and a pass of 4 sessions × 2 tokens takes about 2.3 ms more per row than one session's (measured, 2026-12-04), so the batched pass is within ~15% of what memory allows. Two ways around it were measured and dropped: reading each expert once for all the tokens of a pass that picked it (unrelated conversations share few experts: +5% at 6 lanes, −2% at 1–2), and 8×8 simdgroup-matrix tiles for the projections and the output head (7× faster than the matrix-vector kernels in isolated chains at 8 tokens, no faster inside the real pass). That is the decoder in a test process, with greedy choice and four short prompts. Through the server with 500-token replies (2026-12-06) the totals are lower, and drafting stops paying sooner:

| requests at once, through the server | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| drafting up to 6 lanes, tok/s in all | 104 | 137 | 159 | 157 | – |
| never drafting | 91 | 126 | 164 | 181 | – |
| drafting up to 3 lanes (the default) | 103 | 134 | 166 | 182 | 192 |

So the server drafts only while at most 3 decode together (`QWEN4_DRAFT_LANES` overrides it). Six workers on the pool port measured ~207 tok/s in all that day, with the host's first token in 0.09 s. All of these are at short context; several long conversations decoded together have not been benchmarked.

A prompt being read takes turns with the lanes: after each 2,048-token chunk they decode for as long as the chunk took (a 14.5k prompt read in 17 s while two others decoded at 22–39 tok/s).

### A long conversation through Pi

One Pi session on the server (2026-12-05, with `--fast-read`, the shared buffers and the block picker below), each turn reading two ~13k-token files and answering in a line, from 16k to 513k tokens, then compacting and one more turn. Every request reused the one before from the server's kept sessions (only the new tokens read):

| context | 16k | 42k | 96k | 146k | 200k | 256k | 310k | 361k | 412k | 463k | after compacting (28k) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reading the new ~25k tokens, tok/s | 2,174 | 1,908 | 1,622 | 1,458 | 1,327 | 1,177 | 732 | 1,160 | 1,111 | 1,038 | 1,431 |
| generating ~140 tokens, tok/s | 105 | 116 | 114 | 105 | 53 | 95 | 97 | 92 | 82 | 82 | 105 |
| a turn (two requests), s | 13 | 15 | 18 | 19 | 25 | 26 | 39 | 25 | 26 | 28 | 12 |

The server held 39–54 GB throughout (peak 72 GB). The two low figures (310k reading, 200k generating) and the last two turns, at 488k and 513k (323 and 360 tok/s reading, 21 and 57 generating), were other work on the machine, 8 GB of swap in use at the end: the same turns from a saved 371k conversation with the machine quiet (`tests/qwen4_long_turn.py --at 384000 --turns 6`) read at 1,111, 1,161, 1,117, 1,075, 991 and 1,028 tok/s from 396k to 522k and generated at 70–86 tok/s, peak 58 GB. Compacting at 513k took 94 s: Pi summarises from a digest of the conversation, not the conversation (two requests of 28k and 3k tokens, 2,800 and 2,500 tokens written).

The table as it was a day earlier, before the fixes this section describes:

| context | 16k | 42k | 96k | 146k | 200k | 256k | 310k | 361k | 412k | after compacting (26k) |
|---|---|---|---|---|---|---|---|---|---|---|
| reading the new ~25k tokens, tok/s | 1,120 | 1,053 | 839 | 758 | 729 | 697 | 640 | 617 | 631 | 1,033 |
| generating (a short request at that context), tok/s | 99 | 90 | 65 | 60 | 47 | 41 | 34 | 34 | 29 | 114 |
| a turn (two requests), s | 23 | 28 | 35 | 37 | 46 | 47 | 53 | 50 | 95 | 16 |

Until 2026-12-05 every decode pass copied the trunk's attention buffers instead of writing them in place (~10 GB a pass at 400k), so generation fell with context, 99 → 29 tok/s in the older table. With that fixed a pass takes 17 ms at 361–411k, as at 16k. The same kind of turns (two files read, a few sentences written) at 361k, 387k and 411k, from a saved 337k conversation in one process run as the server is (`tests/qwen4_long_turn.py`), generated at 97, 68 and 71 tok/s against 22, 14 and 15 before, and peaked at 65 GB against 76.5. The two lower ones include a first pass of ~0.4 s: the server's snapshot at the end of the prompt shares the buffers, so the first write copied them once. Now the snapshot stands on the same buffers and nothing is copied: on a busy machine, main against that change run in turn twice, those three turns generated at 78, 58, 39 and 48, 56, 47 tok/s before (first pass 0.3–1.0 s, peak 65.3 GB) and at 93, 65, 79 and 90, 68, 73 after (first pass 0.03–0.35 s, peak 55.2 GB, memory flat through a turn). A kept session's small states were also slices of a prompt chunk's activations, which kept those alive (67 MB a recurrent layer, ~2 GB a kept prompt snapshot, counted by no limit); they are copies of their own now.

Reading falls with context (1,120 → 630 tok/s in the older table): each prompt token scores every block of the cache to choose its 512, 0.07 s of a 2,048-token chunk at 32k and 1.1 s of ~3.3 s at 400k as it was then. Of that 1.1 s the products were 0.15 s; the rest was three passes over them to sum the heads, and MLX's `argpartition`, which sorts each whole row. Two kernels now do those (`head_scores`, one pass; `top_blocks`, the 512th largest by histograms of the scores' bits, then the picks written in order), with the same picks, so the same logits bit for bit: 0.45 s a chunk at 400k, and the reads of those three turns at 361k, 387k and 411k went from 728, 663 and 648 tok/s to 879, 836 and 805. The stall seen in this conversation after a long read past ~380k (35–50 s at 386k and 412k, with the server near 77 GB) did not recur in that one process; there, before the fix, the first passes after a read took 0.2–0.5 s each while fresh ~10 GB copies were allocated, and the fix does away with those. Each kept conversation is ~30 KB a token (15 GB at 495k, more with its buffers' room to grow). Until 2026-12-05 the shelf did not keep a session larger than its limit, so past ~430–520k with `--cache-gb 16` every turn would have read the conversation again from its start (8 minutes at 500k); now the session just kept stays even if it alone is over the limit (the others go, and `--memory-gb` still holds).

Picking the 512 blocks was the larger part of that selection and grew faster than the context (0.11 s a chunk at 128k, 0.55 s at 500k): four passes over each token's scores by 32 GPU threads a token. `top_blocks` now takes a bound for each token from ~4,096 of its scores, marks the blocks at or above it in one pass with a thread per 32 blocks, and picks among the marked ones (~1,000 of 125,000), going over a whole row only where the bound came out too high: the same picks (so the same logits), 0.17 s at 500k. Old and new kernel in turn, chunk by chunk, on saved conversations (`tests/qwen4_long_base.py`): a 2,048-token chunk 1.57 → 1.51 s at 108k, 1.76 → 1.67 s at 238k, 1.90 → 1.75 s at 371k, 2.23 → 1.84 s at 495k (917 → 1,111 tok/s). From the 495k conversation three more turns of ~26k tokens through the engine (`tests/qwen4_long_turn.py --at 500000 --turns 3`, to 573k) read at 1,078–1,112 tok/s and generated at 79–98 tok/s, with 54 GB in use throughout (peak 58 GB). What is left of a chunk at 500k (~1.65 s on a quiet machine, ~1.1 s at 108k): the products of each token with every block and the sum over heads 0.40 s, picking 0.17 s, the attention itself 0.34 s, the experts 0.49 s, the recurrent layers 0.29 s.

Tests at long context start from a saved conversation instead of reading one: `python tests/qwen4_long_base.py` reads 495k tokens of source files once (7 minutes) and saves the session at 108k, 238k, 371k and 495k in `~/.cache/qwen4-long-base` (37 GB); `long_base.load(stepper, 384_000)` then takes 0.4–1.9 s. Compacting at 412k took 122 s in all: Pi summarised from a 22k-token digest of the conversation, not the whole of it.

## An 8-bit attention cache

`--kv q8` holds the attention keys and values at 8 bits an element where the default holds float16: each 256-element vector is int8 codes with a float16 scale for every 32 of them (GGML's Q8_0 block). The raw indexer keys beside them, which are read only once more (when their block of four is complete and its pooled key is made), go to float16 from float32. A token of context then takes 15.8 KB of buffers in place of 28.9 KB: 7.9 GB for a 500k-token conversation instead of 14.4, so a shelf (`--cache-gb`) holds nearly twice the context, and session files shrink alike. The default stays float16.

- **Read as it lies.** The attention kernels of both passes (`K.attn`, `K.attn_many`) gather a token's selected rows and multiply each block of codes by its scale inside the dot product; nothing is expanded to floats but the dense read of a short context (MLX's attention up to 2,048 tokens, or to 24k with `--fast-read`). The decode step writes the form in the kernel that norms and rotates the keys (`K.attn_prep`), the prompt pass with MLX ops (`K.kv8`); the two write the same bytes (`tests/qwen4_kernels.py`).
- **Quality** (`tests/qwen4_kv8.py`, Q8 matrices as the server holds them). Over 30,000 tokens of this repository's sources read through the prompt pass, the loss on the next token is 0.5944 nats against the float32 cache's 0.5936: +0.0008 ± 0.0007, where float16 is -0.0002 ± 0.0005. KL from the float32 cache on the fixtures' continuations: median 3e-5 (float16 1e-6), mean 5e-3 (float16 1e-3), the top token the same at 194 of 195; after 120k tokens, median 3e-5 and mean 4e-3 for both. The means are near-ties tipping one way or the other, as any change of rounding tips them (the Q8 matrices are ~1e-2 from the checkpoint).
- **Speed.** A decode pass costs the same: 10.9 against 10.8 ms after a short prompt, 11.8 against 11.8 at 30k, 12.7 against 12.5 at 120k. Reading is 1% slower with `--fast-read` (1,526 against 1,540 tok/s over 120k tokens) and 1-7% slower without it (three runs over 30k tokens; the machine's own spread between runs is as large).
- **Exactness within the form.** Verifying several tokens and keeping some is bit-identical to stepping them (`tests/qwen4_verify.py <gguf> q8`), and drafting gives the tokens plain decoding gives (`tests/qwen4_mtp.py --q8 --kv q8`). The two passes agree less closely with each other than under float16: they write the same bytes for the same floats, but their floats differ in the last bits, and a value at a rounding edge then lands a whole step apart. After an 8k prompt the top token is the same at 24 of 24 steps and its log-prob differs by 9e-4 on average, against 4e-6 under float16 (`tests/qwen4_step.py --q8 --kv q8`).
- **Through the server.** `tests/qwen4_server.py` against `qwen4 serve --kv q8`: turns kept and found again, tool calls, four requests at once.
- **Session files.** A `q8` server takes in the float16 files a server already has in `--cache-dir`: their rows are put in the 8-bit form as they load (KL 5e-5 from the session they were saved from, over 32 tokens), and it writes its own at 8 bits. A float cache refuses an 8-bit file.

Left in the buffers: the raw indexer keys are still 2.8 KB of the 15.8 KB, and all but the last block's are dead weight; keeping only the unfinished block's keys in each session would take them out (a change to the step's state and to the session files).

## Drafting: MTP depth, and DFlash2 (an experiment)

**MTP depth, measured again on 2026-12-13.** The drafter file in `~/models/qwen4/gguf/MTP/` is Unsloth's refresh of 2026-12-07 (sha256 `09ee7bbe...7cf6`, the file the repository serves today); its guesses are kept as Unsloth reports for the refresh (0.84 / 0.67 / 0.54 for guesses 1 / 2 / 3 here, 0.85 / 0.68 / 0.54 there). Six prompts (code, prose, an edit, maths and a plan with thinking, JSON), 256 tokens, Q8 matrices, the depths taking turns:

| guesses a pass | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| greedy, tok/s | 92 | 131 | **140** | 135 | 123 |
| sampled as the server samples, tok/s | 87 | 112 | **118** | 110 | 103 |
| tokens a pass (greedy) | 1.00 | 1.87 | 2.59 | 3.07 | 3.41 |
| ms a pass (greedy) | 10.9 | 14.3 | 18.5 | 22.6 | 27.8 |

Two stays the default: a third guess is kept 54% of the time and costs 4.1 ms (the block's pass and the main model's extra row), which is what it saves.

**The drafter guesses among the first 98,304 ids** (2026-12-16, `Stepper.set_draft_vocab`, `--draft-vocab`, 0 for all). Each draft step read the whole 0.54 GB output matrix (~1 ms at the ~550 GB/s an M5 Max reads); BPE ids come roughly by frequency, and ids below 98,304 cover 99.7% of the model's own answers (below 65,536, 97.4%), so the block's head reads 40% of the matrix: ~1.2 ms less a pass at two guesses. Output is the same (the main model checks every guess; a rarer token is never guessed, so slightly fewer guesses are kept). Twelve prompts (code reviews and prose), the heads taking turns, greedy output the same in all: drafts kept 0.566 (all ids), 0.552 (98,304), 0.540 (65,536); ms a pass 38.7, 38.9, 37.2, which is noise: the machine was under heavy load (passes 35-50 ms against 18). Estimated on a quiet 18.5 ms pass: 6% less time a pass, 1.3% fewer tokens a pass, about +5% tok/s. Not measured quiet.

**DFlash2** (`qwen4/dflash.py`; `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0, 395M weights in `~/models/qwen4/dflash2/`: `hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/qwen4/dflash2`) guesses seven tokens in one pass of a five-layer model that reads the main model's residuals after layers 19, 23, 27, 31 and 35 instead of the text. The forward pass follows SGLang's serving code and SpecForge's trainer; `tests/qwen4_dflash.py - check` compares it with the maths written out plainly (1e-4 apart on random input).

- **The tap.** Neither code base says how Qwen4's four residual streams become the one vector a tap is. Measured (`tests/qwen4_dflash.py <gguf> taps`: tokens a pass along the model's own greedy answers to the six prompts, all seven guesses checked): what the next layer reads of the streams, normed, gated and averaged (`Qwen4.hc_mix` with layer k+1's mixer), 4.01; the normed streams' mean without the gate 3.88; the last mixer's read 2.92; the plain mean 2.79; one stream 1.5-2.1; the right recipe a layer early or late 2.3. By prompt 5.1-5.7 on code, an edit, maths and JSON and 2.7 on prose and a plan, as the model card has it (4.9 on code sets, 3.0 on chat). The decode step has that read already (it is the next layer's input), so the taps cost it nothing.
- **Exact.** The main model checks [token, guesses] as it checks MTP's, and guesses are kept while they equal its own draws: greedy output is identical to plain decoding (asserted in the test), sampled tokens are drawn from the main model's distribution.
- **Speed** (`tests/qwen4_dflash.py <gguf> speed`, the same prompts, drafters taking turns). Checking all seven guesses is slow here, because every checked row reads its own experts (2.3 ms): 108 tok/s against MTP's 143. Guesses are kept 0.81 / 0.59 / 0.47 / 0.37 / 0.31 / 0.25 / 0.19 of the time, so the loop stops the block where the selector's running confidence (the product of its probabilities for the guesses so far) falls under a bound:

| greedy | tok/s | tokens a pass | guesses checked | kept | ms a pass |
|---|---|---|---|---|---|
| MTP, 2 guesses | 142.8 | 2.59 | 2.00 | 79% | 18.2 |
| DFlash2, all 7 | 107.5 | 3.89 | 7.00 | 42% | 36.2 |
| DFlash2, confidence > 0.3 | 142.8 | 3.67 | 3.71 | 72% | 25.7 |
| DFlash2, confidence > 0.5 | 144.6 | 3.33 | 2.78 | 84% | 23.0 |
| DFlash2, confidence > 0.7 | 136.6 | 2.89 | 2.08 | 91% | 21.1 |

| tok/s, MTP 2 / DFlash2 > 0.5 | code | prose | edit | maths | plan | JSON | all |
|---|---|---|---|---|---|---|---|
| greedy | 159 / 168 | 131 / 121 | 154 / 168 | 154 / 175 | 126 / 111 | 140 / 152 | 143 / 145 |
| sampled | 132 / 126 | 113 / 101 | 136 / 142 | 132 / 150 | 108 / 91 | 137 / 143 | 125 / 121 |

  So it works, and on this machine it is level with the refreshed MTP block over the mix: 4-14% ahead on maths, edits and JSON, about level on code, 8-16% behind on prose and plans. Its own pass is 4.9 ms of a 23 ms pass: 2.5 for the five layers (BF16 matrices through the engine's kernels; 4.3 with MLX's float32 products, which made the first form 0.90x of MTP), 1.9 to read the main model's output matrix once more for the seven slots, the rest the top sixteen, the selector and the new context rows. MTP's first two guesses are better (0.87 and 0.71) and cost 1.1 and 2 ms.
- **Not wired into the server.** `Stepper.taps`, `dflash.Drafting` and the loop in the test are the whole of it. What would pay is choosing the drafter by what is being written: taking the better of the two per prompt above gives about 151 tok/s greedy and 130 sampled over this mix (+6% and +3%). Left out: rejection sampling against the selector's own probabilities (SGLang's block verification, which keeps more guesses when sampling), several conversations at once, images (positions are rows here).

## Exactness

- The decode step equals the batched pass to float rounding (`tests/qwen4_step.py --kv f32`: ~1e-5 in log-prob), and verifying several tokens then keeping some is bit-identical to stepping them one by one (`tests/qwen4_verify.py`). Drafting therefore never changes which tokens come out: with greedy choice the output is identical with and without it (`tests/qwen4_mtp.py`), and with sampling every token is drawn from the main model's own distribution.
- Against llama.cpp on the same file: the top token agrees on 198 of 200 teacher-forced steps (both misses near-ties); log-probs of the top token within 0.002–0.03 (`tests/qwen4_parity.py`).
- A request's logits are bit-identical alone and decoded with others (`tests/qwen4_batch.py`; through the server, a seeded answer is the same alone and among three others, `tests/qwen4_server.py`).
- The prompt pass against the decode step, on what the model writes after a prompt (`tests/qwen4_prompt_exact.py`: four prompts of 3.5–13k tokens, 340 answer positions): KL median 4.5e-6, top token the same at 339 of 340. Inside a user's message the two differ more, at near-ties that say nothing about the answer (before a number in a list this model puts 0.6–0.9 on `<|endoftext|>`, as llama.cpp does).
- The key/value cache is float16, as llama.cpp's (KL from a float32 cache 1.3e-4). The dense BF16 matrices are held at Q8_0 by default: 13–25% faster, KL ~1e-2 from the checkpoint (`tests/qwen4_kld.py`); `--no-q8` runs the checkpoint's own. Batching and drafting stay exact either way (`tests/qwen4_batch.py --q8`, `tests/qwen4_mtp.py --q8`).
- The n-gram table (the "engram", `per_layer_token_embd.weight`) is read at BF16, as in the checkpoint, whenever its file is there (2026-12-14): `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` of unsloth's repository (41.0 GB; `hf download unsloth/Qwen4-35B-A3B-GGUF --include "engram/*BF16*" --local-dir ~/models/qwen4/gguf`), beside the quant's folder (`model.find_engram`; `--engram FILE` names another, `--engram own` the quant's). The quant comes with the table at Q8_0 (a row 0.0053 of its size from the BF16 row, median of 3,000 rows, as unsloth's README has it), and that alone costs a KL of 2.8e-3 from the checkpoint over the fixtures (p99 5.5e-2, top token 193/195; `tests/qwen4_kld.py`), a sixth of what the Q8_0 matrices cost, and on the answer to a 4k prompt a median of 5.5e-3 (`tests/qwen4_engram.py`). The BF16 table costs nothing but disk: the table stays on disk in either form and a token reads sixteen rows of it (a 2,048-token chunk's 32,768 rows: 1.3 ms warm from BF16, 1.8 from Q8_0), and decoding runs at the same speed with either. Without the file the quant's own table is read and the engine says so (a line on stderr, and "n-gram table NOT BF16" when the server loads). Sessions kept on disk are named for the table (`q8+ngram-bf16`), so ones read with the Q8_0 table are not continued under the BF16 one. The comparison with llama.cpp above reads the quant's own table, as llama.cpp did. The figures elsewhere in these notes dated before 2026-12-14 were measured with the Q8_0 table.

## How it is built

- **Decode step** (`step.py`, `kernels_step.py`): the whole token as one traced graph (`mx.compile`) of custom Metal kernels, about 11 dispatches a layer: the hyper-connection mixer in two (RMS norm folded in), each projection in one (the residual add folded into the output projections), the linear-attention core (conv, norms, recurrence, output gate) in one threadgroup per head, and the MoE as router, routing, gate/up and down. Weights are read as stored (BF16 bits, Q8_0 blocks); the projections run at the ~540 GB/s this machine reads memory at.
- **One cache for both passes** (`model.Cache`): attention buffers with room to grow, updated in place (MLX reuses an array's memory when it has a single owner; until 2026-12-05 a decode pass copied them, ~10 GB a pass at 400k, because `verify_many` left a reference to them in a loop variable, and `tests/qwen4_in_place.py` now checks that neither a pass nor a prompt chunk does), so prompts and generated tokens extend the same state. Sessions forked from one another stand on the same buffers (`model.Shared`): a conversation only appends, so one session writes them from its position on and the others (kept snapshots, earlier turns) read their own rows; a session that cannot write them (another is ahead of it on them) gets a copy of its rows when it first writes. So the server's kept copies of a conversation cost their small states (~0.1 GB each), and a request that goes on from a kept turn copies nothing (`tests/qwen4_shared.py`; until 2026-12-05 a fork's first write copied the buffers whole, twice a request: at its first prompt chunk and at its first decode pass, ~13 GB each at 400k).
- **Prompt pass** (`model.py`): batched MLX ops in float32, the elementwise stretches compiled; the n-gram table's rows (~32k a 2,048-token chunk, from the 22 GB table mapped from disk) read by 32 threads after their pages are asked for (`ple_hint`, below), and the next chunk's while the GPU runs the current one; attention for prompts is plain causal attention while every block is kept (up to 2,051 tokens), then a kernel that reads each token's 2,048 selected keys (`attn_many`) instead of masking all of them. The experts' products go through MLX's `gather_qmm` with each (token, expert) row copied into expert order first: read in place through `lhs_indices` it takes a row-by-row path 3× slower (a 2,048-token chunk's gate: 11.1 against 3.5 ms), and the copy made prompts 1.4–1.5× faster, as exact as before (`tests/qwen4_prompt_speed.py`).
- **MTP drafting** (`Session.draft`, `Decoder`): the model's own next-token block drafts two tokens per pass while one conversation is decoding (`--draft`; one each when several are), and the main model checks [token, drafts] in one pass, whose recurrent states are kept per token so a rejected draft leaves no trace.
- **Several conversations at once** (`step.verify_many`, `draft_many`, `advance`): the lanes' tokens are the rows of one pass. Projections, MoE and output head run once over all rows; the parts holding a conversation's own state (the linear-attention recurrence, attention over its cache, the n-gram convolution) run per lane on its rows. Each lane keeps its own buffers, of whatever size, and a lane joining or leaving costs a retrace of 10–20 ms the first time that shape is seen.
- **Server** (`server.py`): up to `--parallel` requests in flight (default 4), decoded together; prompts read a chunk at a time, the shortest remaining first, taking turns with decoding; past `--memory-gb` kept sessions are dropped and new requests wait. The wire format Pi speaks (reasoning as `reasoning_content`, whole tool calls, llama.cpp-style timings), the official chat encoding (`tokenizer.py`, tiktoken), and kept sessions for prefix reuse: at the end of each prompt, before each prompt's last message (every Pi session and subagent starts with the same ~8k tokens), and at the end of a turn when the client will send it back unchanged.

- **The n-gram table's pages** (`Qwen4.ple_hint`, 2026-12-16). The BF16 table is 41 GB and mostly not in the page cache (0.8% of it was, on a machine that had served all day), so a row is usually a disk read, and a decode pass reads 48 (16 for each of [token, guess, guess]). Read one after another they took 4.7 ms; now the rows' pages are first asked for with `madvise(MADV_WILLNEED)`, which has the system read them together: 0.5 ms (a cached row costs ~1.5 µs more). A prompt chunk's ~32k rows took 850 ms with 32 threads and 195 ms after the hint. A lane's next token is known before the drafter runs, so its rows are asked for then. In one process, arms taking turns over 16 prompts, the fetch in a decode pass went from 4.4 to 1.0 ms (median), tokens identical; whole passes could not be compared on that busy machine (35–90 ms where 18 is usual).
- **One wait a pass for the GPU, not four** (2026-12-16). The chained MTP guesses are evaluated once, together, not after the first; the picks from the main model's distributions are made in the same evaluation as the pass that gives them (`verify_many(..., choose)`). What stays is the wait for the guesses, whose n-gram rows are hashed on the CPU. Each wait costs ~0.25 ms; not measurable on a busy machine.
- **Room for a prompt at once** (`Session.reserve`, 2026-12-16). The server makes room in the attention buffers for the whole prompt and the first 4,096 tokens of the answer before its first chunk, instead of growing them by a quarter chunk by chunk (from nothing to 500k, ~28 copies of everything, the old buffers left in MLX's buffer cache or held by kept sessions that stand on them).
- **An expert read once for the rows that share it** (`experts_gate_up_once`, `experts_down_combine_once`, 2026-12-16). Consecutive tokens pick many of the same experts: of a [token, guess, guess] pass's 24 picks a layer, about 71% are different experts. The gate and up products now read such an expert's rows once for every row that picked it. The threadgroup of its first pick does them all; one SIMD vote over the picks finds which those are, and the other threadgroups return. The down product puts one weight row's tokens side by side, so a shared expert's second read comes from cache. Each row's sums take the same steps in the same order: bit-identical at 1 to 12 rows and any amount of sharing (checked). They are used at 3 to 5 rows a pass (`K.ONCE_ROWS`). There they took 2–8% less time: 3 rows 0.93–0.98x, 4 rows 0.92x. That was one layer's expert kernels on random weights, picks shared as in real answers, arms taking turns on a busy machine. At 1 and 2 rows they are slower (little to share, and the vote costs), and at 9 rows the first pick's threadgroup has too much to do (1.14x). The GPU's cache already caught much of the repeated reading, so the gain is well under the 29% of bytes saved at 3 rows: about 0.2 ms of a pass, estimated, not measured on the whole pass.

- **The n-gram rows hashed with numpy** (`Qwen4.ple_rows_of`, 2026-12-16). The rows were hashed token by token in Python, and a decode step handed over the whole conversation, which was scanned for image ids each time: 1.5–2.6 ms a lane a pass at 400k tokens, about a tenth of a pass, and 10–46 ms a 2,048-token chunk on the main thread before the chunk's GPU work starts. Now only the last two tokens before the new ones are looked at, and the hash is a few array operations: 0.02 ms at 400k, 0.15 ms a chunk. The rows are the same (`tests/qwen4_cache_value.py` checks them against the old loop on random token lists with end-of-text tokens and images).
- **What the server keeps when its shelf is full** (`Shelf.evict_one`, 2026-12-16). Kept sessions were dropped least recently used first. In one server's log, a coding agent's pool workers asked about one 139k-token document five at a time: each started from the kept head, each held its own 4 GB copy of the head's rows (only one session may write the head's buffers), and each kept its prompt with that copy, so four of them filled the 16 GB shelf and pushed the head out: five times in that burst the next question read 139k tokens again, 77–94 s each. Now the least recently used session that is cheap to have again goes first (no more than 4,096 tokens past another kept session it extends: a prompt on a kept head, an earlier turn of a kept conversation), and only then the least recently used of all, so a head nobody uses still goes. Replaying that burst, the head is lost on 25 of 30 questions evicting by age and on none now (`tests/qwen4_cache_value.py`). The request line in the log now says which listener a request came in on (`guest`, `pool`; the shelves are per class) and how long it waited when that was a second or more.

## Not done yet

Faster prompt reading. `--fast-read` (off by default) reads prompts with MLX's products in TF32 (their float32 inputs cut to 10 mantissa bits; the setting in force when the graph runs is what counts, so `Session.prefill` scopes it), up to 24k of context the attention in float16 through MLX's kernel with a mask of the selected keys, and since 2026-12-14 the 8-bit products on float16 inputs (next paragraph; the figures in this one are from before that). Decoding runs our own kernels and is unchanged at 130 tok/s. With the Q8_0 matrices, four prompts of 5–13k tokens read at 2,040–2,110 tok/s against 1,055 (TF32 alone 1,720–1,790), and two 12k messages on a 337k conversation at 1,130 against 780. Against the decode step reading the same prompts (`tests/qwen4_prompt_exact.py --q8 --forms rows rows+tf32`): KL mean 4.6e-3 against the exact pass's 1.8e-3, top token the same at 333 against 335 of 340; at 337k (TF32 alone there), 7.3e-3 against 5.1e-3 and 188 against 186 of 192. Both are below what Q8_0 itself costs (~1e-2). No part of the pass is the sensitive one: TF32 in the experts alone, the mixers alone, either attention alone or the n-gram block alone each moved the mean to 3.7–5.7e-3, so a mix buys nothing. With TF32 a 2,048-token chunk at 16k takes ~1.1 s: the experts 0.32 (their products run at ~9 T multiply-adds a second), attention 0.28, the recurrent layers 0.23, the mixers 0.18. Past 32k the block selection grows (0.45 s of a ~2.5 s chunk at 400k, 0.15 s of it the float32 products of each token with every block). llama.cpp reads 512-token prompts at 2,040 tok/s, multiplying in float16. Sampling inside the traced step. Video.

Float16 into the 8-bit products (2026-12-14, `Stepper.read_x16`, part of `--fast-read`). MLX runs an 8-bit product on the GPU's matrix units when its input is float16, with or without TF32, and faster than the TF32 float32 product: 2,048 rows through an [8192, 2048] Q8_0 matrix take 5.26 ms exact, 1.60 ms in TF32 and 1.10 ms from float16; a chunk's 16,384 expert rows through [512, 2048] take 2.96, 1.08 and 0.78 ms (each timed alone). The float16 product is also the nearer one: 3.5e-4 of the product's size from the exact one, against TF32's 7e-4 (bfloat16 inputs are slower and further, 1.7e-3). Cast in and out around each product, that gave the pass only 3%: every cast is one more pass over a chunk's tensors, and the products are less than half of a chunk (a 2,048-token chunk at 16k takes ~930 ms; its pieces evaluated one by one take 1,260: attention ~250, the experts' products ~310 and ~130 around them, the mixers ~225 of which products ~85, the recurrent layers ~260 of which products ~120 and the delta rule ~85). So the results stay float16 from a product to the next fused stretch, which reads them as float32 and writes float16 for the product after it (`_hc_norm16`, `_hc_mix16`, `_conv_silu16`, `_norm_gate16`, `_silu_mul16` in `model.py`); the experts' rows are copied into expert order and back as float16, half the bytes. The head's products stay float32.

| `--fast-read`, tok/s | float32 products (before) | float16 products |
|---|---|---|
| four prompts of 8–20k tokens (`tests/qwen4_prompt_exact.py --q8`) | 2,130 | **2,548** (1.20x) |
| 8,192 new tokens at 32k / 65k / 98k of context | 1,790 / 1,677 / 1,587 | 2,059 / 1,935 / 1,807 (1.15x) |

Against the decode step on those four prompts (340 answer positions): KL mean 3.1e-3 against 4.0e-3 before (median 3.6e-5 against 6.0e-5; the exact pass 1.8e-3 and 1.9e-5), top token the same at 337 against 338 of 340 (the exact pass 337). The exact pass (no `--fast-read`) and fast reading with `read_x16` off give the bytes they gave before. Float16 ends at 65,504; over ordinary and junk prompts (random ids, base64, one token 6,000 times, digits, Chinese, special tokens) the largest input of a product was 2,000 (the experts' down product on base64) and the largest result 420. Should a chunk leave the range all the same, its residuals are not finite (`Cache.finite`), and `Session.prefill` reads it again from where it began with float32 products (`tests/qwen4_read_f16.py` forces one: the session then equals, bit for bit, one that read that chunk in float32 from the start).

MLX 0.33 (main as of 2026-12-14, MLX's own CI wheels) against the 0.32.5 release, the engine unchanged: the same tokens, decoding the same (a pass after 8k 10.6–10.8 against 10.9–12.3 ms; with drafting, code 145–154 against 149–150 tok/s and prose 125–127 against 123–125), reading 1–3% lower, within what two runs differ by. Its new int8 path for 8-bit products needs groups of 64 values and half-precision inputs, so Q8_0's groups of 32 never take it; its fused `mx.fast.gated_delta_update` runs the recurrent layers' delta rule in 2.30 ms a 2,048-token chunk against 2.39 ms for our kernel (the same numbers to 2.5e-7), nothing to gain; mlx-lm's Qwen4 work (attention over the picked rows only, the head sum fused, block keys cached) is what `attn_many`, `head_scores` and the pooled keys already do.
