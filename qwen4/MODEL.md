# Qwen4-35B-A3B, taken apart

What the forward pass does, as read from the GGUF header (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q8_K_XL`) and llama.cpp's implementation (`src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.cpp`, `ggml-cpu/ops.cpp`, at commit `66f43d5`, 2026-12-04). The official repository ships no modeling code: it needs an unreleased transformers (5.26.0.dev0). The vision encoder is not described here (`vision.py`); what an image changes in the text model is, under Images.

Shapes are written numpy-style, `[out, in]` for weights. `d = 2048`, `hc = 4`.

## Files

| file | what | size |
|---|---|---|
| `UD-Q8_K_XL/...-00001-of-00002.gguf` | everything but the n-gram table: 40 layers, the MTP block (as layer 40), embeddings, head | 40.5 GB |
| `UD-Q8_K_XL/...-00002-of-00002.gguf` | `per_layer_token_embd.weight` only, the n-gram table, Q8_0 `[160003584, 128]` | 21.8 GB |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | the MTP block again, at Q8_0 (the main file has it in BF16) | 2.0 GB |
| `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` | the n-gram table again, BF16 as in the checkpoint (unsloth's `engram/` folder); read in place of the Q8_0 one whenever it is there (`model.find_engram`) | 41.0 GB |

Types in the main file: routed experts Q8_0 (34.2 GB), `token_embd`/`output` Q8_0, the hyper-connection down/inject matrices Q8_0, almost every other matrix BF16, norms and router F32. MTP layer 40 is BF16 throughout in the main file.

Q8_0 is blocks of 32 int8 with one f16 scale: `w = d*q`. That is MLX's 8-bit affine format exactly, with `scale = d` and `bias = -128*d` on `q + 128`.

## Per token

```
x0 = token_embd[t]                                     # [d]
R  = [x0, x0, x0, x0]                                  # residual: hc=4 streams, [4, d]
for layer i in 0..39:
    if i == 1: R = ple(R, n-gram rows of t)            # n-gram block, only layer 1
    y, w = hc_mix(R, attn)                             # [d], [4]
    y = linear_attn(y) if i % 4 != 3 else sparse_attn(y)
    R = R + 2*sigmoid(w)[:, None] * y                  # each stream adds y with its own weight
    y, w = hc_mix(R, ffn)
    y = moe(y)
    R = R + 2*sigmoid(w)[:, None] * y
h = hc_mix(R, output_hc)  (no inject)                  # the final mixer is the output norm
logits = output.weight @ h
```

### hc_mix (hyper-connection mixer)

Weights per use: `norm [4*d]` (folded to `1 + w` already), `down_inject [256 + 4, 4*d]`, `up [4*d, 256]`.

```
xn = rms_norm(R, per stream, eps 1e-6) * norm.reshape(4, d)      # [4, d]; flatten to [4d]
lo, inj = (down_inject @ xn) / 4  → split 256 | 4
gate = up @ silu(lo)                                              # [4d]
y = mean over streams of (xn * sigmoid(gate))                    # [d]
return y, inj
```

The final mixer (`output_hc_*`) has no inject rows (`down [256, 4d]`).

### Linear attention (Gated DeltaNet), 30 layers (i % 4 != 3)

`attn_qkv_gate [12288, d]` gives `qkv [8192] | z [4096]`; `ssm_beta_alpha [64, d]` gives `beta [32] | alpha [32]`.

```
qkv = causal depthwise conv1d (kernel 4, weight ssm_conv1d [8192, 4]) over [3 previous qkv | this one], then silu
q, k = qkv[0:2048], qkv[2048:4096]   → 16 heads of 128;  v = qkv[4096:8192] → 32 heads of 128
q, k = l2_norm per head (eps 1e-6)
beta = sigmoid(beta)
g = softplus(alpha + ssm_dt.bias) * ssm_a        # ssm_a is already -exp(A_log)
for value head h (key head h % 16, tiled in the GGUF layout, not grouped):
    S = S * exp(g[h])                            # S [128 k, 128 v], float32
    delta = (v[h] - S^T k) * beta[h]
    S = S + outer(k, delta)
    o[h] = (S^T q) / sqrt(128)
o = rms_norm(o, per head, weight ssm_norm [128]) * sigmoid(z)     # sigmoid, not silu as in Qwen3.5
out = ssm_out [d, 4096] @ o
```

State per layer: conv tail `3 × 8192` and `S` `32 × 128 × 128` float32 (2 MB). 30 layers: 63 MB per conversation, whatever its length.

### Sparse attention (QSA), 10 layers (i % 4 == 3)

```
qg = attn_q [8192, d] @ y    → per head [q 256 | gate 256], 16 heads (interleaved per head)
q = rms_norm(q, per head, attn_q_norm);  k = rms_norm(attn_k @ y, attn_k_norm) (2 heads); v = attn_v @ y (2 heads)
rope q, k: first 64 dims of each head, NEOX pairing (i, i+32), base 1e7
           (IMRoPE with sections [11, 11, 10]: a position has three parts, time, height and width, and pair i is
            turned by part i % 3, pairs 30 and 31 by time and height. For text all three are the running count; see Images)
attend (GQA 16/2, scale 1/16) over the selected cache cells
out = attn_output [d, 4096] @ (attn * sigmoid(gate))
```

Selection (the indexer), per token at rank r in its sequence:

- Cached tokens form blocks of 4 in order. A block is a candidate when complete at or before r: `floor((r+1)/4)` candidates.
- Indexer keys: `k_raw = indexer.k_proj [128, d] @ y`, cached raw. A block's key is `rope(rms_norm(mean of its 4 raw keys, indexer.k_norm), position of its first member)`.
- Indexer query: `indexer.q_proj [512, d] @ y` → 4 heads of 128, `rms_norm(indexer.q_norm)`, rope at the token's position.
- Score of a block: `sum over heads of relu(q_h · K_block) / sqrt(128)`.
- Keep the top 512 blocks (2048 tokens), plus the `(r+1) % 4` tokens of the token's own unfinished block (itself included).
- With up to 512 candidates, every block is kept: up to 2,051 tokens of context this is ordinary causal attention.

### Images

An image enters as rows of the model's width in place of token embeddings, between `<|vision_start|>` and `<|vision_end|>`: the vision encoder's output (`vision.py`; llama.cpp's "mmproj" file), one row per 32 × 32 pixels, row-major. What else changes for those rows:

- Positions. With the running count at t when the image starts, its row at (y, x) stands at (time t, height t + y, width t + x), and the count goes on from t + max(rows across, rows down) after it, not from t + the number of rows. So after an image a token's position is below its place in the cache (`Cache.shift`), and block keys, which are rotated to their first member's position, take that member's three parts.
- The n-gram embedding hashes an image row as the token `<|image_pad|>` (248056, `ple.image_token_id`), and the MTP block reads that token's embedding for it.
- Blocks of 4 are by cache order as ever; nothing else in the selection knows about images.

Cache per layer and token: K and V `2 × 256` each, plus the raw indexer key 128 (and the pooled key per block). 10 layers: about 23 KB per token in f16, 23 GB at 1M tokens.

### MoE, every layer

```
p = softmax(ffn_gate_inp [256, d] @ y); top 8; weights renormalised to sum 1
out = sum_e w_e * down_e(silu(gate_e(y)) * up_e(y))          # experts [512, d] / [d, 512], Q8_0
    + sigmoid(ffn_gate_inp_shexp · y) * shared(y)             # shared expert, same shape, BF16
```

### The n-gram block (PLE), layer 1 only

Hashing, per token at position p, with `ctx = [t_p, t_(p-1), t_(p-2)]`. Walking back, an EOS (248044) or a missing token ends the window, and that slot and every older one read as EOS; the token's own EOS does not cut it:

```
for n in (2, 3):
    mixed = XOR over j < n of (ctx[j] * mult[j])        # uint64, wrapping; mult = [23703573157769, 20109073645365, 8052911324071]
    for g in 0..7: row[(n-2)*8 + g] = mixed % vocab[h] + offset[h]     # 16 heads, ranges in the header
e = concat of the 16 table rows                          # [16 * 128 = 2048]
```

Block, with `R` the residual `[4, d]`:

```
key   = rms_norm(ple_key [4d, 2048] @ e, per stream) * ple_norm_key     # [4, d]
query = rms_norm(R, per stream) * ple_norm_query
s = (key · query per stream) / sqrt(d);  gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))    # [4]
value = ple_value [d, 2048] @ e                                          # [d]
gated = gate[:, None] * value                                            # [4, d]
c = rms_norm(gated, per stream) * ple_norm_conv    → flatten [4d]
conv = silu(depthwise causal conv over tokens, kernel 4, dilation 3, weight ple_conv1d [4d, 4]) of c
       # taps at t, t-3, t-6, t-9: a 9-token history per conversation
R = R + gated + conv
```

Each token reads 16 rows of 136 bytes from the table, so the table can stay memory-mapped on disk.

### MTP (drafter), layer 40

```
R = eh_proj [d, 2d] @ concat(rms_norm(embed(next token), enorm), rms_norm(R_trunk, per stream, hnorm))   # per stream → [4, d]
one sparse-attention layer + MoE, with hyper-connections as above (its own cache)
logits = output @ hc_mix(R, nextn.hc_head_*)
```

`R_trunk` is the trunk's 4-stream residual after layer 39, before the final mixer. The drafter's output residual feeds the next draft step.

Positions (llama.cpp's `common/speculative.cpp`, "pair (h_p, x_{p+1}) at MTP pos p+1"): the block reads the trunk's residual at position p with the token at p + 1, at position p + 1, so its own attention cache starts at position 1. Its cells form the indexer's blocks of 4 in order from there (cache row r holds position r + 1, and a block is rotated to its first member's position), and the whole prompt goes through it too, a step behind the trunk. Its weights are in the main file (layer 40, BF16) and, at Q8_0, in the separate drafter file, which this engine uses.

## What reading one token costs

At Q8_K_XL, per decoded token: experts 8 × 3 × 512 × 2048 × 1.0625 B × 40 layers ≈ 1.07 GB; everything else ≈ 4.0 GB of BF16 (`attn_qkv_gate` alone is 1.5 GB). About 5.1 GB a token, so a ceiling of 100–110 tok/s at ~550 GB/s. With the dense matrices read at 8 bits (the engine's default), about 3.2 GB.

## Chat format

`<|im_start|>role\n...<|im_end|>\n`; the system turn carries `Reasoning effort is set to <level>.` (`xhigh`, `high` default, `low`, `off`). End tokens 248046 (`<|im_end|>`) and 248044. The reference encoder is `encoding_qwen4.py` (tiktoken); the Jinja template is for compatibility and can give different ids. Sampling: thinking `temp 1.0, top_p 0.95, top_k 20`; no thinking `temp 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`.
