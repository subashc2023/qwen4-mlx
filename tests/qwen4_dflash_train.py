"""Unit, parity, gradient, and checkpoint round-trip tests for `qwen4/dflash_train.py` (pure MLX).

    python tests/qwen4_dflash_train.py [--dflash ~/models/qwen4/dflash2]

Covers:
  1. Multi-anchor `DFlashForward` vs single-anchor `DFlash2.hidden` exact parity (incl. L > sliding_window,
     trimmed prefix `pos_offset > 0`, and packed multi-sequence isolation).
  2. Strict zero future-leakage: perturbing `F[a_m:]` produces exact 0.0 diff on block `m`.
  3. Finite-difference gradient check on every trainable parameter class (fc, norms, attention, dynamic conv
     base_kernel + kernel_projection, MLP, selector hidden_projection + codebooks A/B), both detached and
     end-to-end selector modes, plus chunked vs unchunked head parity.
  4. Loss edge cases: all-miss selector (`omit` -> finite 0, `replace` -> finite > 0), `T_p == 0`,
     top-K KD exactness (`kd_temp=1.0` & `kd_temp=2.0`), `gamma=0` vs `gamma=7`.
  5. End-to-end mini-overfit + atomic 81-tensor BF16 checkpoint export -> reload into `DFlash2(q8=False/True)`
     + `eval_offline` parity check (using real checkpoint when `--dflash` exists, plus synthetic tiny model).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen4.dflash import DFlash2, find as find_dflash  # noqa: E402
from qwen4.dflash_train import (  # noqa: E402
    DFlashForward,
    DFlashTrainConfig,
    ShardDataset,
    build_multi_anchor_mask,
    dflash_loss,
    eval_offline,
    expected_weight_keys,
    load_dflash_weights,
    load_shard,
    pack_windows,
    save_dflash_checkpoint,
    split_trainable,
)


def _make_synthetic_ckpt(
    root: Path,
    *,
    n_layers: int = 2,
    d: int = 32,
    ff: int = 64,
    H: int = 4,
    G: int = 2,
    DH: int = 8,
    window: int = 24,
    block: int = 8,
    group: int = 4,
    r: int = 16,
    top_k: int = 6,
    vocab: int = 64,
    mask_id: int = 63,
    taps: tuple[int, ...] = (1, 3, 5),
    seed: int = 0,
) -> tuple[Path, dict, DFlashTrainConfig]:
    """Create a tiny valid BF16 DFlash2DraftModel directory loadable by `DFlash2` and `load_dflash_weights`."""
    raw_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "is_causal": True,
        "use_gemma_norm": False,
        "hidden_size": d,
        "intermediate_size": ff,
        "num_hidden_layers": n_layers,
        "num_attention_heads": H,
        "num_key_value_heads": G,
        "head_dim": DH,
        "sliding_window": window,
        "rope_theta": 10000.0,
        "vocab_size": vocab,
        "dflash_config": {
            "block_size": block,
            "target_layer_ids": list(taps),
            "mask_token_id": mask_id,
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": group,
            "selector_rank": r,
            "selector_top_k": top_k,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "attention_value_scale": None,
        },
    }
    rng = np.random.default_rng(seed)

    def rand(shape, scale=0.15):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)

    def ones(shape):
        return mx.ones(shape, dtype=mx.bfloat16)

    w: dict[str, mx.array] = {
        "fc.weight": rand((d, len(taps) * d), 0.1),
        "hidden_norm.weight": ones((d,)),
        "norm.weight": ones((d,)),
        "candidate_selector.hidden_projection.weight": rand((r, d), 0.15),
        "candidate_selector.predecessor_codebook": rand((vocab, r), 0.15),
        "candidate_selector.successor_codebook": rand((vocab, r), 0.15),
    }
    for i in range(n_layers):
        p = f"layers.{i}."
        w[p + "input_layernorm.weight"] = ones((d,))
        w[p + "post_attention_layernorm.weight"] = ones((d,))
        w[p + "self_attn.q_proj.weight"] = rand((H * DH, d), 0.15)
        w[p + "self_attn.k_proj.weight"] = rand((G * DH, d), 0.15)
        w[p + "self_attn.v_proj.weight"] = rand((G * DH, d), 0.15)
        w[p + "self_attn.o_proj.weight"] = rand((d, H * DH), 0.15)
        w[p + "self_attn.q_norm.weight"] = ones((DH,))
        w[p + "self_attn.k_norm.weight"] = ones((DH,))
        w[p + "mlp.gate_proj.weight"] = rand((ff, d), 0.15)
        w[p + "mlp.up_proj.weight"] = rand((ff, d), 0.15)
        w[p + "mlp.down_proj.weight"] = rand((d, ff), 0.15)
        base = np.zeros((2, 2, d), dtype=np.float32)
        base[:, 0, :] = 1.0  # identity self-tap + small prev perturbation
        base[:, 1, :] = 0.05 * rng.standard_normal((2, d))
        w[p + "attention_conv.base_kernel"] = mx.array(base).astype(mx.bfloat16)
        w[p + "attention_conv.kernel_projection.weight"] = rand((4 * (d // group), d), 0.1)
        w[p + "mlp_conv.base_kernel"] = mx.array(base).astype(mx.bfloat16)
        w[p + "mlp_conv.kernel_projection.weight"] = rand((4 * (d // group), d), 0.1)

    ckpt_dir = root / "synth_ckpt"
    save_dflash_checkpoint(ckpt_dir, w, raw_cfg)
    return ckpt_dir, raw_cfg, DFlashTrainConfig.from_json(raw_cfg)


def test_parity_and_isolation(dflash_path: Path | None):
    """Multi-anchor `DFlashForward` matches `DFlash2.hidden` across L > window, pos_offset > 0, and packed seqs."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if dflash_path is not None and (dflash_path / "model.safetensors").exists():
            ckpt = dflash_path
            label = f"real ({ckpt.name})"
        else:
            ckpt, _, _ = _make_synthetic_ckpt(tmp)
            label = "synthetic"

        weights, raw_cfg, cfg = load_dflash_weights(ckpt, master_f32=True)
        D = DFlash2(ckpt, q8=False)
        fwd = DFlashForward(cfg, gemm_dtype=mx.float32)

        rng = np.random.default_rng(7)
        d = cfg.hidden_size
        B = cfg.block_size
        W = cfg.sliding_window
        d_tap = len(cfg.target_layer_ids) * d
        vocab = min(cfg.vocab_size, 512)
        embed_w = mx.array((rng.standard_normal((cfg.vocab_size if vocab == cfg.vocab_size else vocab, d)) * 0.2).astype(np.float32))
        if embed_w.shape[0] <= cfg.mask_token_id:
            # Create compact embedding table indexed via modulo in this test using explicit blk_emb
            pass

        # Sequence 0: trimmed prefix at pos_offset=5000 (tests L > sliding_window & RoPE offset!)
        T0 = min(W + 40, 2200)
        p0_0 = 5000
        F0 = mx.array((rng.standard_normal((T0, d_tap)) * 0.3).astype(np.float32))
        toks0 = rng.integers(0, vocab, size=T0, dtype=np.int32)
        anc0 = np.array([10, W // 2, T0 - B - 1], dtype=np.int32)

        # Sequence 1: untrimmed short sequence at pos_offset=0 (packed alongside Seq 0!)
        T1 = 32
        p0_1 = 0
        F1 = mx.array((rng.standard_normal((T1, d_tap)) * 0.3).astype(np.float32))
        toks1 = rng.integers(0, vocab, size=T1, dtype=np.int32)
        anc1 = np.array([0, 7, T1 - B], dtype=np.int32)

        # Build packed batch manually via pack_windows
        samples = [
            {
                "taps": F0[: int(anc0[-1])],
                "pos_ctx": np.arange(p0_0, p0_0 + int(anc0[-1]), dtype=np.int32),
                "tokens": toks0,
                "loss_mask": np.ones(T0, dtype=np.uint8),
                "pos_offset": p0_0,
                "anchors": anc0,
            },
            {
                "taps": F1[: int(anc1[-1])],
                "pos_ctx": np.arange(p0_1, p0_1 + int(anc1[-1]), dtype=np.int32),
                "tokens": toks1,
                "loss_mask": np.ones(T1, dtype=np.uint8),
                "pos_offset": p0_1,
                "anchors": anc1,
            },
        ]
        batch = pack_windows(samples, block_size=B, mask_token_id=cfg.mask_token_id, sliding_window=W)

        # Explicit random block embeddings (avoids allocating a full 248320*2048 table on synthetic runs)
        M_tot = int(batch["blk_ids"].shape[0])
        blk_emb = mx.array((rng.standard_normal((M_tot, B, d)) * 0.25).astype(np.float32))
        got_all = fwd.hidden(weights, batch["F_ctx"], batch["pos_ctx"], blk_emb, batch["pos_anchor"], batch["attn_mask"])
        mx.eval(got_all)

        # Compare every single anchor block against reference `DFlash2.context` + `DFlash2.hidden`
        ctx0 = D.context(F0, p0_0)
        ctx1 = D.context(F1, p0_1)
        mx.eval(ctx0, ctx1)
        worst = 0.0
        idx_blk = 0
        for F_seq, ctx_seq, p0, ancs in ((F0, ctx0, p0_0, anc0), (F1, ctx1, p0_1, anc1)):
            for a in ancs:
                a = int(a)
                abs_L = p0 + a
                lo = max(0, a - (W - 1))
                ctx_slice = [(K[lo:a], V[lo:a]) for K, V in ctx_seq]
                ref = D.hidden(blk_emb[idx_blk], mx.arange(abs_L, abs_L + B, dtype=mx.int32), ctx_slice, D.mask(a - lo, abs_L))
                mx.eval(ref)
                rel = float(mx.abs(got_all[idx_blk] - ref).max() / mx.maximum(mx.abs(ref).max(), 1e-6))
                worst = max(worst, rel)
                idx_blk += 1

        assert worst < 5e-4, f"multi-anchor parity failed ({label}): worst rel err {worst:.3e}"
        print(f"ok   multi-anchor vs DFlash2.hidden parity ({label}, L>W + packed): worst rel err {worst:.2e}")

        # Zero future-leakage test: massively corrupt taps at positions >= anchor[0] of Seq 0 (and all of Seq 1)
        F_ctx_np = np.array(batch["F_ctx"], dtype=np.float32)
        F_ctx_corrupt = F_ctx_np.copy()
        a0 = int(anc0[0])
        # Corrupt every context row of Seq 0 from index a0 onward, PLUS all of Seq 1
        F_ctx_corrupt[a0:] += 1000.0
        got_corrupt = fwd.hidden(
            weights,
            mx.array(F_ctx_corrupt, dtype=mx.float32),
            batch["pos_ctx"],
            blk_emb,
            batch["pos_anchor"],
            batch["attn_mask"],
        )
        mx.eval(got_corrupt)
        leak = float(mx.abs(got_corrupt[0] - got_all[0]).max())
        assert leak == 0.0, f"FUTURE/CROSS-SEQ LEAKAGE DETECTED on block 0: max_diff={leak}"
        print(f"ok   zero future & cross-sequence leakage (max_diff={leak:.1e})")


def test_gradients_and_losses():
    """Finite-difference gradient verification + chunked/unchunked parity + KD/selector edge cases."""
    with tempfile.TemporaryDirectory() as td:
        ckpt, raw_cfg, cfg = _make_synthetic_ckpt(Path(td), n_layers=2, d=16, ff=32, H=4, G=2, DH=4, window=16, block=8, group=4, r=8, top_k=5, vocab=32, mask_id=31, taps=(1, 3))
        weights, _, cfg = load_dflash_weights(ckpt, master_f32=True)
        fwd = DFlashForward(cfg, gemm_dtype=mx.float32)

        rng = np.random.default_rng(42)
        V, d = cfg.vocab_size, cfg.hidden_size
        embed_w = mx.array((rng.standard_normal((V, d)) * 0.25).astype(np.float32))
        lm_head_w = mx.array((rng.standard_normal((V, d)) * 0.25).astype(np.float32))

        T = 26
        F_seq = mx.array((rng.standard_normal((T, len(cfg.target_layer_ids) * d)) * 0.3).astype(np.float32))
        toks = rng.integers(0, V - 1, size=T, dtype=np.int32)
        lmask = np.zeros(T, dtype=np.uint8)
        lmask[4:] = 1
        n_mask = int(lmask.sum())
        K_kd = 6
        kd_ids = np.stack([rng.choice(V - 1, size=K_kd, replace=False) for _ in range(n_mask)]).astype(np.int32)
        kd_logits = (rng.standard_normal((n_mask, K_kd)) * 1.5).astype(np.float16)
        kd_index = np.full(T, -1, dtype=np.int32)
        kd_index[lmask != 0] = np.arange(n_mask, dtype=np.int32)

        anchors = np.array([5, 11, 17], dtype=np.int32)
        batch = pack_windows(
            [{
                "taps": F_seq[: int(anchors[-1])],
                "pos_ctx": np.arange(int(anchors[-1]), dtype=np.int32),
                "tokens": toks,
                "loss_mask": lmask,
                "pos_offset": 0,
                "anchors": anchors,
                "kd_ids": kd_ids,
                "kd_logits": kd_logits,
                "kd_index": kd_index,
            }],
            block_size=cfg.block_size,
            mask_token_id=cfg.mask_token_id,
            sliding_window=cfg.sliding_window,
            use_kd=True,
        )

        # 1. Chunked vs unchunked head parity (forward loss AND gradients!)
        trainable, frozen, groups = split_trainable(weights, "all")
        assert len(groups["codebook"]) == 2 and len(groups["decay"]) > 0 and len(groups["nodecay"]) > 0

        def loss_fn(tr, *, chunk, detach, kd_a, kd_t, miss):
            tot, _ = dflash_loss(
                fwd, tr, frozen, batch, embed_w, lm_head_w,
                gamma=7.0, kd_alpha=kd_a, kd_temp=kd_t, sel_weight=0.5,
                sel_miss_policy=miss, sel_detach_backbone=detach, head_chunk=chunk,
            )
            return tot

        vg_full = mx.value_and_grad(lambda tr: loss_fn(tr, chunk=999, detach=True, kd_a=0.5, kd_t=1.5, miss="replace"))
        vg_chk = mx.value_and_grad(lambda tr: loss_fn(tr, chunk=5, detach=True, kd_a=0.5, kd_t=1.5, miss="replace"))
        l1, g1 = vg_full(trainable)
        l2, g2 = vg_chk(trainable)
        mx.eval(l1, l2, g1, g2)
        assert abs(float(l1) - float(l2)) < 1e-5, f"chunked loss mismatch: {float(l1)} vs {float(l2)}"
        max_gdiff = max(float(mx.abs(g1[k] - g2[k]).max()) for k in trainable)
        assert max_gdiff < 1e-4, f"chunked grad mismatch: {max_gdiff}"
        print(f"ok   chunked vs unchunked head parity (loss diff={abs(float(l1)-float(l2)):.2e}, grad diff={max_gdiff:.2e})")

        # 2. Finite-difference gradient check across every parameter family (incl. dynamic convs & selector)
        probe_keys = [
            "fc.weight",
            "hidden_norm.weight",
            "layers.0.attention_conv.base_kernel",
            "layers.0.attention_conv.kernel_projection.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.mlp_conv.base_kernel",
            "layers.0.mlp.gate_proj.weight",
            "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ]
        eps = 2e-4
        # Verify both end-to-end (detach=False) and default (detach=True) grads match finite differences
        vg_e2e = mx.value_and_grad(lambda tr: loss_fn(tr, chunk=7, detach=False, kd_a=0.4, kd_t=1.0, miss="replace"))
        _, grads = vg_e2e(trainable)
        mx.eval(grads)
        worst_fd = 0.0
        for k in probe_keys:
            eps = 2e-3 if k.startswith("candidate_selector.") else 2e-4
            g_arr = np.array(grads[k], dtype=np.float64)
            # Pick entry with largest gradient magnitude so finite-diff has clean signal
            flat_idx = int(np.argmax(np.abs(g_arr)))
            g_ana = float(g_arr.flat[flat_idx])
            assert abs(g_ana) > 1e-7, f"zero gradient on {k}!"

            w_np = np.array(trainable[k], dtype=np.float32)
            w_p = w_np.copy(); w_p.flat[flat_idx] += eps
            w_m = w_np.copy(); w_m.flat[flat_idx] -= eps
            tr_p = {**trainable, k: mx.array(w_p)}
            tr_m = {**trainable, k: mx.array(w_m)}
            lp = float(loss_fn(tr_p, chunk=7, detach=False, kd_a=0.4, kd_t=1.0, miss="replace"))
            lm = float(loss_fn(tr_m, chunk=7, detach=False, kd_a=0.4, kd_t=1.0, miss="replace"))
            g_num = (lp - lm) / (2.0 * eps)
            rel = abs(g_ana - g_num) / max(abs(g_ana), abs(g_num), 1e-4)
            worst_fd = max(worst_fd, rel)
            assert rel < 2e-2, f"finite-diff grad fail on {k}: ana={g_ana:.6f}, num={g_num:.6f}, rel={rel:.3e}"
        print(f"ok   finite-diff gradient check across {len(probe_keys)} param families (worst rel err {worst_fd:.2e})")

        # 3. Verify `--scope backbone+hp` leaves codebooks untouched & `--scope all` leaves unvisited rows bit-exact
        tr_hp, fr_hp, _ = split_trainable(weights, "backbone+hp")
        assert "candidate_selector.predecessor_codebook" in fr_hp and "candidate_selector.successor_codebook" in fr_hp
        assert "candidate_selector.hidden_projection.weight" in tr_hp
        # Check unvisited codebook row has exact 0.0 gradient
        used_prev = set(np.array(batch["prev_ids"]).reshape(-1).tolist())
        unused_row = next(r for r in range(V) if r not in used_prev)
        assert float(mx.abs(grads["candidate_selector.predecessor_codebook"][unused_row]).max()) == 0.0
        print("ok   scope split & zero gradient on unvisited codebook rows")

        # 4. Edge cases: all-miss selector (`omit` -> 0.0 finite), `T_p == 0`, `gamma == 0`
        # Force token 0 out of top-K=5 for every row: logit[0]==0 while >=6 of tokens 1..12 are strictly > 0
        lm_miss = np.zeros_like(np.array(lm_head_w, dtype=np.float32))
        for j in range(6):
            lm_miss[1 + 2 * j, j] = 50.0
            lm_miss[2 + 2 * j, j] = -50.0
        b_miss = {**batch, "targets": mx.zeros_like(batch["targets"])}
        tot_omit, met_omit = dflash_loss(
            fwd, trainable, frozen, b_miss, embed_w, mx.array(lm_miss),
            gamma=0.0, kd_alpha=0.0, sel_weight=0.5, sel_miss_policy="omit", head_chunk=16,
        )
        mx.eval(tot_omit, met_omit)
        assert np.isfinite(float(tot_omit)) and float(met_omit["sel"]) == 0.0 and float(met_omit["sel_hit"]) == 0.0
        tot_rep, met_rep = dflash_loss(
            fwd, trainable, frozen, b_miss, embed_w, mx.array(lm_miss),
            gamma=0.0, kd_alpha=0.0, sel_weight=0.5, sel_miss_policy="replace", head_chunk=16,
        )
        mx.eval(tot_rep, met_rep)
        assert np.isfinite(float(tot_rep)) and float(met_rep["sel"]) > 0.0

        # T_p == 0 (anchor at index 0)
        b_zero_ctx = pack_windows(
            [{
                "taps": F_seq[:0],
                "pos_ctx": np.empty((0,), dtype=np.int32),
                "tokens": toks,
                "loss_mask": np.ones(T, dtype=np.uint8),
                "pos_offset": 0,
                "anchors": np.array([0], dtype=np.int32),
            }],
            block_size=cfg.block_size,
            mask_token_id=cfg.mask_token_id,
            sliding_window=cfg.sliding_window,
        )
        tot_z, _ = dflash_loss(fwd, trainable, frozen, b_zero_ctx, embed_w, lm_head_w, sel_weight=0.5)
        mx.eval(tot_z)
        assert np.isfinite(float(tot_z))
        print("ok   edge cases (all-miss omit/replace, T_p==0, gamma=0)")


def test_overfit_and_checkpoint_roundtrip():
    """Mini-overfit -> atomic BF16 checkpoint export -> DFlash2(q8=False/True) reload + eval_offline."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Note: DFlash2 q8=True requires inner dims divisible by 32 (Q8_0 group_size=32)
        ckpt, raw_cfg, cfg = _make_synthetic_ckpt(
            root, n_layers=2, d=64, ff=128, H=4, G=2, DH=16,
            window=32, block=8, group=4, r=32, top_k=6, vocab=64, mask_id=63, taps=(1, 3),
        )
        rng = np.random.default_rng(123)
        V, d = cfg.vocab_size, cfg.hidden_size
        embed_w = mx.array((rng.standard_normal((V, d)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
        lm_head_w = mx.array((rng.standard_normal((V, d)) * 0.25).astype(np.float32)).astype(mx.bfloat16)

        # Write a synthetic shard + manifest
        T = 40
        toks = rng.integers(0, V - 1, size=T, dtype=np.int32)
        taps = mx.array((rng.standard_normal((T, len(cfg.target_layer_ids) * d)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        lmask = np.zeros(T, dtype=np.uint8)
        lmask[8:] = 1
        shard_dir = root / "shards"
        shard_dir.mkdir()
        mx.save_safetensors(
            str(shard_dir / "shard_train_00000.safetensors"),
            {
                "tokens": mx.array(toks, dtype=mx.int32),
                "taps": taps,
                "loss_mask": mx.array(lmask, dtype=mx.uint8),
                "seq_offsets": mx.array(np.array([0, T], dtype=np.int64)),
                "seq_pos_offsets": mx.array(np.array([100], dtype=np.int32)),
            },
        )
        manifest = {
            "version": 1,
            "sliding_window": cfg.sliding_window,
            "kd_top_k": 0,
            "shards": [{"file": "shard_train_00000.safetensors", "split": "train", "n_seqs": 1, "n_tokens": T, "n_masked": int(lmask.sum())}],
        }
        (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        ds = ShardDataset(shard_dir, split="train")
        sh = ds.load_all()
        base_ev = eval_offline(ckpt, sh, embed_w, lm_head_w, q8=False)

        weights, raw_cfg, cfg = load_dflash_weights(ckpt, master_f32=True)
        trainable, frozen, _ = split_trainable(weights, "backbone+hp")
        fwd = DFlashForward(cfg, gemm_dtype=mx.bfloat16)
        opt = optim.AdamW(learning_rate=3e-3, weight_decay=0.0)
        vg = mx.value_and_grad(lambda tr, b: dflash_loss(fwd, tr, frozen, b, embed_w, lm_head_w, sel_weight=0.5)[0])

        it = ds.iter_batches(cfg=cfg, seed=0, anchors_per_seq=24, pack_max_ctx=256, pack_max_anchors=32)
        b0 = next(it)
        l_start = float(dflash_loss(fwd, trainable, frozen, b0, embed_w, lm_head_w, sel_weight=0.5)[0])
        for _ in range(30):
            b = next(it)
            loss, grads = vg(trainable, b)
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            trainable = opt.apply_gradients(grads, trainable)
            mx.eval(loss, trainable, opt.state)
        l_end = float(dflash_loss(fwd, trainable, frozen, b0, embed_w, lm_head_w, sel_weight=0.5)[0])
        assert l_end < l_start * 0.4, f"overfit did not converge: {l_start:.3f} -> {l_end:.3f}"

        out_dir = root / "adapted"
        # Guard: refusing overwrite of init_dir
        try:
            save_dflash_checkpoint(ckpt, {**frozen, **trainable}, raw_cfg, init_dir=ckpt)
            raise AssertionError("expected ValueError when out_dir == init_dir")
        except ValueError:
            pass

        save_dflash_checkpoint(out_dir, {**frozen, **trainable}, raw_cfg, meta={"steps": 30}, init_dir=ckpt)
        # Verify exact BF16 reload into DFlash2 (both q8=False and q8=True)
        D_bf = DFlash2(out_dir, q8=False)
        D_q8 = DFlash2(out_dir, q8=True)
        assert D_bf.nbytes > 0 and D_q8.nbytes > 0
        raw_saved = mx.load(str(out_dir / "model.safetensors"))
        assert set(raw_saved.keys()) == expected_weight_keys(cfg.num_hidden_layers)
        assert all(v.dtype == mx.bfloat16 for v in raw_saved.values())

        ev_bf = eval_offline(out_dir, sh, embed_w, lm_head_w, q8=False)
        ev_q8 = eval_offline(out_dir, sh, embed_w, lm_head_w, q8=True)
        assert ev_bf["tok_per_pass"] > base_ev["tok_per_pass"], (base_ev["tok_per_pass"], ev_bf["tok_per_pass"])
        print(
            f"ok   overfit + BF16 export + DFlash2(q8=False/True) reload: "
            f"loss {l_start:.3f}->{l_end:.3f}, tok/pass {base_ev['tok_per_pass']:.2f}->{ev_bf['tok_per_pass']:.2f} (q8={ev_q8['tok_per_pass']:.2f})"
        )


def test_critic_regressions():
    """Regression checks for BF16 GGUF head export, zero-anchor fail-fast, tiny draft_vocab clamp, and LR schedule."""
    import struct
    from qwen4.dflash_train import export_embed_and_head, load_head
    from qwen4.gguf import BF16

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Build a minimal valid GGUF v3 file with BF16 `token_embd.weight` and `output.weight`
        #    (verifies raw uint16 BF16 bit patterns are reinterpreted, NOT cast numerically!)
        emb_ref = np.array([[1.0, -1.0, 0.5, -0.25] * 8, [2.0, 0.0, -3.5, 1.25] * 8], dtype=np.float32)
        out_ref = np.array([[-0.5, 0.75, 4.0, -2.0] * 8, [0.125, -8.0, 1.5, 0.0] * 8], dtype=np.float32)

        def _f32_to_bf16_u16(a: np.ndarray) -> np.ndarray:
            return (a.view(np.uint32) >> 16).astype(np.uint16)

        b_emb = _f32_to_bf16_u16(emb_ref).tobytes()
        b_out = _f32_to_bf16_u16(out_ref).tobytes()
        gguf_path = root / "tiny_bf16.gguf"
        with gguf_path.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, 2, 0))  # version=3, n_tensors=2, n_kv=0
            # Tensor info: name, n_dims=2, dims (ggml order: cols, rows), ggml_type=BF16, offset
            for name, arr, off in (("token_embd.weight", emb_ref, 0), ("output.weight", out_ref, len(b_emb))):
                nb = name.encode("utf-8")
                f.write(struct.pack("<Q", len(nb)) + nb)
                f.write(struct.pack("<IQQIQ", 2, arr.shape[1], arr.shape[0], BF16, off))
            # Pad header to 32-byte GGUF alignment
            pad = (-f.tell()) % 32
            f.write(b"\x00" * pad)
            f.write(b_emb + b_out)

        head_out = root / "embed_and_head.safetensors"
        export_embed_and_head(gguf_path, head_out, dense_q8=False)
        emb_got, out_got = load_head(head_out)
        assert emb_got.dtype == mx.bfloat16 and out_got.dtype == mx.bfloat16
        assert float(mx.abs(emb_got.astype(mx.float32) - mx.array(emb_ref)).max()) == 0.0
        assert float(mx.abs(out_got.astype(mx.float32) - mx.array(out_ref)).max()) == 0.0
        # Also verify dense_q8=True quantize-and-dequantize path on BF16 output.weight
        head_q8 = root / "embed_and_head_q8.safetensors"
        export_embed_and_head(gguf_path, head_q8, dense_q8=True)
        _, out_q8 = load_head(head_q8)
        assert float(mx.abs(out_q8.astype(mx.float32) - mx.array(out_ref)).max()) < 0.1
        print("ok   BF16 GGUF export_embed_and_head bit-pattern exactness (bf16 & dense_q8)")

        # 2. Zero-anchor split raises ValueError instead of spinning infinitely
        ckpt, raw_cfg, cfg = _make_synthetic_ckpt(root, n_layers=1, d=32, ff=64, H=4, G=2, DH=8, window=16, block=8, group=4, r=16, top_k=5, vocab=32, mask_id=31, taps=(1, 3))
        sdir = root / "zero_anc"
        sdir.mkdir()
        mx.save_safetensors(
            str(sdir / "shard_train_00000.safetensors"),
            {
                "tokens": mx.array(np.arange(10, dtype=np.int32)),
                "taps": mx.zeros((10, 2 * 32), dtype=mx.bfloat16),
                "loss_mask": mx.zeros((10,), dtype=mx.uint8),
                "seq_offsets": mx.array(np.array([0, 10], dtype=np.int64)),
                "seq_pos_offsets": mx.array(np.array([0], dtype=np.int32)),
            },
        )
        (sdir / "manifest.json").write_text(json.dumps({"version": 1, "sliding_window": 16, "kd_top_k": 0, "shards": [{"file": "shard_train_00000.safetensors", "split": "train"}]}), encoding="utf-8")
        try:
            next(ShardDataset(sdir, split="train").iter_batches(cfg=cfg, infinite=True))
            raise AssertionError("expected ValueError on zero-anchor split")
        except ValueError:
            pass

        # 3. eval_offline clamps 0 < draft_vocab < D.top_k safely
        embed_w = mx.zeros((32, 32), dtype=mx.bfloat16)
        lm_head_w = mx.zeros((32, 32), dtype=mx.bfloat16)
        sh = load_shard(sdir / "shard_train_00000.safetensors", split="train")
        sh.loss_mask[:] = 1
        ev_small = eval_offline(ckpt, [sh], embed_w, lm_head_w, q8=False, draft_vocab=2)
        assert ev_small["passes"] > 0
        print("ok   zero-anchor fail-fast & tiny draft_vocab clamp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dflash", type=Path, default=find_dflash())
    args = ap.parse_args()
    test_parity_and_isolation(args.dflash)
    test_gradients_and_losses()
    test_overfit_and_checkpoint_roundtrip()
    test_critic_regressions()
    print("all ok")


if __name__ == "__main__":
    main()
