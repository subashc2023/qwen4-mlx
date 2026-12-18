"""Tests for Track 3 REAP saliency profiling, live GGUF router-mask simulation, and portable BF16 carving.

- Pure-MLX tests (`Tap(..., reap=True)`, `Surgery.from_expert_mask`, `K.route` `-inf` tie-breaking) run
  standalone in both the monorepo and `qwen4-mlx`.
- Portable streaming carver tests (`scripts/qwen4_reap_carve.py`) run when present in the monorepo,
  including a subprocess zero-MLX import verification.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from qwen4 import kernels_step as K  # noqa: E402
from qwen4 import step as step_mod  # noqa: E402
from qwen4.model import Config, Dense, Q8, Qwen4, Weights, _silu_mul, quantize_q8  # noqa: E402
from qwen4.surgery import Surgery, Tap  # noqa: E402


def _mini_cfg() -> Config:
    return Config(
        n_layer=2,
        d=512,
        hc=4,
        hc_rank=256,
        n_vocab=256,
        lin_k_heads=2,
        lin_v_heads=4,
        lin_dim=128,
        conv_kernel=4,
        n_head=8,
        n_kv_head=2,
        head_dim=64,
        rope_dims=64,
        rope_base=10000.0,
        idx_heads=2,
        idx_dim=64,
        idx_top_k=16,
        kpool=4,
        n_expert=256,
        n_expert_used=8,
        ple_layer=0,
        ple_ngram=3,
        ple_heads_per_ngram=2,
        ple_conv_kernel=4,
        ple_dim=128,
        ple_eos=0,
        ple_image=1,
        ple_mult=[1000003, 1000033, 1000037],
        ple_offsets=[0, 64, 128, 192],
        ple_vocab=[64, 64, 64, 64],
        recurrent=[True, False],
    )


def _make_model(cfg: Config, seed: int = 3) -> Qwen4:
    rng = np.random.default_rng(seed)
    d, hc, hcr = cfg.d, cfg.hc, cfg.hc_rank

    def bf(shape, s=0.08):
        return Dense(mx.array((rng.standard_normal(shape) * s).astype(np.float32), dtype=mx.bfloat16))

    def q8_3d(shape, s=0.06):
        return quantize_q8(mx.array((rng.standard_normal(shape) * s).astype(np.float32), dtype=mx.bfloat16))

    def q8_2d(shape, s=0.05):
        return quantize_q8(mx.array((rng.standard_normal(shape) * s).astype(np.float32), dtype=mx.bfloat16))

    out_hc = {"norm": mx.ones((hc, d)), "down": q8_2d((hcr + hc, hc * d), 0.02), "up": bf((hc * d, hcr), 0.02)}
    nqkv = 2 * cfg.lin_k_heads * cfg.lin_dim + cfg.lin_v_heads * cfg.lin_dim
    nvo = cfg.lin_v_heads * cfg.lin_dim
    moe_ff = 512
    layers = []
    for i in range(cfg.n_layer):
        L: dict = {}
        for part in ("attn", "ffn"):
            L[f"hc_{part}"] = {"norm": mx.ones((hc, d)), "down": q8_2d((hcr + hc, hc * d), 0.02), "up": bf((hc * d, hcr), 0.02)}
        if cfg.recurrent[i]:
            L["attn_qkv_gate"] = bf((nqkv + nvo, d), 0.03)
            L["ssm_beta_alpha"] = bf((2 * cfg.lin_v_heads, d), 0.03)
            L["ssm_conv1d"] = mx.array((rng.standard_normal((nqkv, cfg.conv_kernel)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
            L["ssm_dt"] = mx.zeros((cfg.lin_v_heads,))
            L["ssm_a"] = -mx.ones((cfg.lin_v_heads,)) * 0.5
            L["ssm_norm"] = mx.ones((cfg.lin_dim,))
            L["ssm_out"] = bf((d, nvo), 0.03)
        else:
            L["attn_q"] = bf((cfg.n_head * 2 * cfg.head_dim, d), 0.03)
            L["attn_k"] = bf((cfg.n_kv_head * cfg.head_dim, d), 0.03)
            L["attn_v"] = bf((cfg.n_kv_head * cfg.head_dim, d), 0.03)
            L["attn_q_norm"] = mx.ones((cfg.head_dim,))
            L["attn_k_norm"] = mx.ones((cfg.head_dim,))
            L["attn_output"] = bf((d, cfg.n_head * cfg.head_dim), 0.03)
            L["indexer.q_proj"] = bf((cfg.idx_heads * cfg.idx_dim, d), 0.03)
            L["indexer.k_proj"] = bf((cfg.idx_dim, d), 0.03)
            L["indexer.q_norm"] = mx.ones((cfg.idx_dim,))
            L["indexer.k_norm"] = mx.ones((cfg.idx_dim,))
        if i == cfg.ple_layer:
            ep_in = 2 * cfg.ple_heads_per_ngram * cfg.ple_dim
            L["ple_key"] = bf((hc * d, ep_in), 0.03)
            L["ple_value"] = bf((d, ep_in), 0.03)
            for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                L[k] = mx.ones((hc, d))
            L["ple_conv1d"] = mx.array((rng.standard_normal((hc * d, cfg.ple_conv_kernel)) * 0.03).astype(np.float32))
        L["router"] = mx.array((rng.standard_normal((cfg.n_expert, d)) * 0.1).astype(np.float32))
        L["sh_gate_inp"] = mx.array((rng.standard_normal((d,)) * 0.03).astype(np.float32))
        L["exp_gate"] = q8_3d((cfg.n_expert, moe_ff, d), 0.02)
        L["exp_up"] = q8_3d((cfg.n_expert, moe_ff, d), 0.02)
        L["exp_down"] = q8_3d((cfg.n_expert, d, moe_ff), 0.02)
        L["sh_gate"] = bf((moe_ff, d), 0.03)
        L["sh_up"] = bf((moe_ff, d), 0.03)
        L["sh_down"] = bf((d, moe_ff), 0.03)
        layers.append(L)

    ple_f = (rng.standard_normal((256, cfg.ple_dim)) * 0.1).astype(np.float32)
    ple_u16 = (ple_f.view(np.uint32) >> 16).astype(np.uint16)
    w = Weights.__new__(Weights)
    w.cfg = cfg
    w.tok_embd = quantize_q8(mx.array((rng.standard_normal((cfg.n_vocab, d)) * 0.1).astype(np.float32), dtype=mx.bfloat16))
    w.output = bf((cfg.n_vocab, d), 0.1)
    w.out_hc = out_hc
    w.layers = layers
    w.ple_table = ple_u16
    w.ple_form = "bf16"
    w.ple_map = None
    w.ple_off = 0
    w.ple_row_bytes = cfg.ple_dim * 2
    w.dense_q8 = False
    w.lora_tag = None
    w._files = []
    m = Qwen4(w)
    m.ple_hint = lambda rows: None  # type: ignore[method-assign]
    return m


def _ref_reap_layer(m: Qwen4, L: dict, x: mx.array, skip: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference per-expert loop computing exact REAP saliency, activation norm sum, and selection count."""
    c = m.cfg
    T, k = x.shape[0], c.n_expert_used
    probs = mx.softmax(x @ L["router"].T, axis=-1)
    idx = mx.argpartition(-probs, k - 1, axis=-1)[:, :k]
    w = mx.take_along_axis(probs, idx, axis=-1)
    w = w / w.sum(-1, keepdims=True)

    # Dequantize expert weights to exact float32 for reference check
    def dq(Wq: Q8):
        return mx.dequantize(Wq.w, Wq.scales, Wq.biases, group_size=32, bits=8).astype(mx.float32)

    Wg, Wu, Wd = dq(L["exp_gate"]), dq(L["exp_up"]), dq(L["exp_down"])
    mx.eval(idx, w, Wg, Wu, Wd, x)
    idx_np = np.asarray(idx)
    w_np = np.asarray(w, dtype=np.float64)
    reap_sum = np.zeros(c.n_expert, dtype=np.float64)
    norm_sum = np.zeros(c.n_expert, dtype=np.float64)
    count = np.zeros(c.n_expert, dtype=np.int64)
    for t in range(skip, T):
        xt = x[t : t + 1]
        for j in range(k):
            e = int(idx_np[t, j])
            h = _silu_mul(xt @ Wg[e].T, xt @ Wu[e].T)
            y = h @ Wd[e].T
            nrm = float(mx.sqrt((y * y).sum()).item())
            reap_sum[e] += w_np[t, j] * nrm
            norm_sum[e] += nrm
            count[e] += 1
    return reap_sum, norm_sum, count


def test_reap_tap_exactness() -> None:
    import qwen4.model as model_mod

    cfg = _mini_cfg()
    m = _make_model(cfg, seed=11)
    rng = np.random.default_rng(12)

    # Exercise all 3 moe branches: (T=5 -> sort=False), (T=12 -> sort=True f32), (T=12 + _x16=True)
    for label, T, use_x16, tol in (("f32_nosort", 5, False, 1e-3), ("f32_sort", 12, False, 1e-3), ("x16_sort", 12, True, 2e-2)):
        x = mx.array((rng.standard_normal((T, cfg.d)) * 0.5).astype(np.float32))
        tap = Tap(cfg, skip=2, reap=True)
        was = model_mod._x16
        model_mod._x16 = use_x16
        try:
            for i, L in enumerate(m.w.layers):
                m.moe(
                    L,
                    x,
                    tap=lambda p, k, i=i: tap.router(i, p, k),
                    reap_tap=lambda n, w, idx, i=i: tap.expert_norms(i, n, w, idx),
                )
                tap.residual(i, mx.zeros((T, cfg.hc, cfg.d)))
            tap.end(T)
        finally:
            model_mod._x16 = was
        st = tap.stats()
        assert st["n"] == T - 2
        for i, L in enumerate(m.w.layers):
            ref_r, ref_n, ref_c = _ref_reap_layer(m, L, x, skip=2)
            assert np.array_equal(st["count"][i], ref_c), f"{label} layer {i} count mismatch"
            rel_r = np.max(np.abs(st["reap_sum"][i] - ref_r)) / max(np.max(np.abs(ref_r)), 1e-8)
            rel_n = np.max(np.abs(st["norm_sum"][i] - ref_n)) / max(np.max(np.abs(ref_n)), 1e-8)
            assert rel_r < tol and rel_n < tol, f"{label} layer {i} rel_r={rel_r:.2e} rel_n={rel_n:.2e}"
    print("ok   REAP Tap exactness across f32_nosort, f32_sort, and x16_sort paths")


def test_live_prune_mask_and_route_underflow() -> None:
    cfg = _mini_cfg()
    m = _make_model(cfg, seed=21)
    st = step_mod.Stepper(m, kv_dtype=mx.float32)

    # Keep only 32 of 256 experts per layer
    rng = np.random.default_rng(22)
    keep_mask = np.zeros((cfg.n_layer, cfg.n_expert), dtype=bool)
    for i in range(cfg.n_layer):
        keep_mask[i, rng.choice(cfg.n_expert, size=32, replace=False)] = True

    surg = Surgery.from_expert_mask(keep_mask, min_keep=8, apply_prefill=True)
    assert np.all(surg.router[:, cfg.n_expert] == 0.0)

    # Verify min_keep validation
    bad_mask = np.zeros((cfg.n_layer, cfg.n_expert), dtype=bool)
    bad_mask[:, :4] = True
    try:
        Surgery.from_expert_mask(bad_mask, min_keep=8)
        raise AssertionError("from_expert_mask accepted mask with < min_keep experts")
    except ValueError:
        pass

    # Verify prefill & decode produce identical logits under apply_prefill=True, and never select pruned experts!
    prompt = [5, 11, 19, 23, 31, 41, 47]
    s_full = step_mod.Session(st)
    s_full.surgery = surg
    tap = Tap(cfg, skip=0, reap=True)
    m.tap = tap
    try:
        lg_full = s_full.prefill(prompt)
    finally:
        m.tap = None
    assert int(tap.count[~keep_mask].sum()) == 0, "pruned expert was selected during prefill!"
    assert int(tap.count[keep_mask].sum()) == cfg.n_layer * len(prompt) * cfg.n_expert_used

    s_split = step_mod.Session(st)
    s_split.surgery = surg
    s_split.prefill(prompt[:-2])
    lg_step = s_split.step(prompt[-2:])[-1]
    mx.eval(lg_full, lg_step)
    max_diff = float(mx.abs(lg_full - lg_step).max().item())
    assert max_diff < 1e-3, f"prefill vs step mismatch under prune mask: {max_diff:.2e}"

    # Verify K.route never selects -inf experts even when kept experts underflow exp(lg - max) to 0.0!
    lg = np.full((2, 257), -np.inf, dtype=np.float32)
    kept = [200, 205, 210, 215, 220, 225, 230, 235, 240]  # high indices > 0..7!
    lg[:, kept[0]] = 200.0  # forces exp(other - 200) == 0.0 for all other kept experts
    for idx_k in kept[1:]:
        lg[:, idx_k] = -10.0  # finite, but exp(-210) == 0.0 in float32!
    lg[:, 256] = 0.0
    ids, wts, shg = K.route(mx.array(lg), 8)
    mx.eval(ids, wts, shg)
    picked = set(np.asarray(ids).reshape(-1).tolist())
    assert picked.issubset(set(kept)), f"K.route picked -inf pruned experts under underflow: {picked - set(kept)}"
    assert mx.isfinite(wts).all().item() and abs(float(shg[0].item()) - 0.5) < 1e-6
    print("ok   Surgery.from_expert_mask prefill/decode parity & K.route -inf underflow safety")


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], meta: dict | None = None) -> None:
    header = {}
    cursor = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + len(raw)]}
        cursor += len(raw)
    if meta:
        header["__metadata__"] = meta
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for _, _, raw in tensors.values():
            f.write(raw)


def _bf16_bytes(arr_u16: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr_u16, dtype=np.uint16).tobytes()


def test_portable_bf16_carver() -> None:
    script = REPO / "scripts" / "qwen4_reap_carve.py"
    if not script.is_file():
        return

    # 1. Verify 100% pure Python stdlib importability (zero mlx, numpy, torch, safetensors)!
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, importlib.util; "
            "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; sys.modules['numpy'] = None; "
            "sys.modules['torch'] = None; sys.modules['safetensors'] = None; "
            f"sp = importlib.util.spec_from_file_location('carve', {str(script)!r}); "
            "m = importlib.util.module_from_spec(sp); sys.modules['carve'] = m; sp.loader.exec_module(m); assert hasattr(m, 'carve')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert chk.returncode == 0

    spec = importlib.util.spec_from_file_location("_qwen4_reap_carve", script)
    carve_mod = importlib.util.module_from_spec(spec)
    sys.modules["_qwen4_reap_carve"] = carve_mod
    spec.loader.exec_module(carve_mod)

    orig_E, new_E, L, d, ff = 16, 10, 2, 8, 6
    keep = {"0": [0, 2, 3, 5, 7, 8, 10, 12, 13, 15], "1": [1, 2, 4, 5, 6, 9, 11, 12, 14, 15]}
    plan = {
        "version": 1,
        "metric": "reap",
        "mode": "uniform",
        "n_layer": L,
        "orig_num_experts": orig_E,
        "new_num_experts": new_E,
        "num_experts_per_tok": 4,
        "keep_ratio": new_E / orig_E,
        "keep_indices": keep,
    }

    rng = np.random.default_rng(99)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        plan_path = td_p / "reap_plan.json"
        plan_path.write_text(json.dumps(plan))

        # --- Case A: Multi-shard stacked 3D BF16 + Engram + MTP ---
        src_a = td_p / "src_stacked"
        src_a.mkdir()
        out_a = td_p / "out_stacked"
        cfg_a = {
            "model_type": "qwen4_moe",
            "text_config": {"num_experts": orig_E, "mtp_num_hidden_layers": 1, "mtp": {"num_hidden_layers": 1}},
        }
        (src_a / "config.json").write_text(json.dumps(cfg_a))
        (src_a / "tokenizer.json").write_text("{}")

        raw_t: dict[str, np.ndarray] = {}
        shard1, shard2 = {}, {}
        emb = rng.integers(0, 65535, size=(32, d), dtype=np.uint16)
        engram = rng.integers(0, 65535, size=(64, 4), dtype=np.uint16)
        mtp_w = rng.integers(0, 65535, size=(orig_E, d), dtype=np.uint16)
        raw_t["model.language_model.embed_tokens.weight"] = emb
        shard1["model.language_model.embed_tokens.weight"] = ("BF16", [32, d], _bf16_bytes(emb))
        shard1["model.language_model.per_layer_token_embd.weight"] = ("BF16", [64, 4], _bf16_bytes(engram))
        shard2["mtp.layers.0.mlp.gate.weight"] = ("BF16", [orig_E, d], _bf16_bytes(mtp_w))
        for i, tgt in ((0, shard1), (1, shard2)):
            for suf, shp in (
                ("mlp.gate.weight", (orig_E, d)),
                ("mlp.experts.gate_up_proj", (orig_E, 2 * ff, d)),
                ("mlp.experts.down_proj", (orig_E, d, ff)),
                ("mlp.shared_expert.gate_proj.weight", (ff, d)),
            ):
                k = f"model.language_model.layers.{i}.{suf}"
                arr = rng.integers(0, 65535, size=shp, dtype=np.uint16)
                raw_t[k] = arr
                tgt[k] = ("BF16", list(shp), _bf16_bytes(arr))

        _write_safetensors(src_a / "model-00001-of-00002.safetensors", shard1)
        _write_safetensors(src_a / "model-00002-of-00002.safetensors", shard2)
        wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
        (src_a / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))

        dry = carve_mod.carve(src_a, plan_path, out_a, skip_engram=True, skip_mtp=True, dry_run=True)
        assert not out_a.exists() and dry["dst_shards"] == 2 and dry["engram_dropped_gb"] >= 0

        res = carve_mod.carve(src_a, plan_path, out_a, skip_engram=True, skip_mtp=True, verify=True)
        assert res["verified"]["shards"] == 2
        new_cfg = json.loads((out_a / "config.json").read_text())
        assert new_cfg["text_config"]["num_experts"] == new_E
        assert new_cfg["text_config"]["mtp_num_hidden_layers"] == 0 and "mtp" not in new_cfg["text_config"]
        assert (out_a / "tokenizer.json").is_file()

        # Verify bit-exact BF16 bytes for every kept expert row!
        out_idx = json.loads((out_a / "model.safetensors.index.json").read_text())
        assert "model.language_model.per_layer_token_embd.weight" not in out_idx["weight_map"]
        assert "mtp.layers.0.mlp.gate.weight" not in out_idx["weight_map"]
        for i in range(L):
            for suf in ("mlp.gate.weight", "mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
                k = f"model.language_model.layers.{i}.{suf}"
                sp = out_a / out_idx["weight_map"][k]
                hdr, _, ds, _ = carve_mod.read_safetensors_header(sp)
                a, b = hdr[k]["data_offsets"]
                with open(sp, "rb") as f:
                    f.seek(ds + a)
                    got = np.frombuffer(f.read(b - a), dtype=np.uint16).reshape(hdr[k]["shape"])
                expect = raw_t[k][keep[str(i)]]
                assert np.array_equal(got, expect), f"bit mismatch on {k}"

        # Case B: Single-shard per-expert 2D BF16 + plan-in-out + stale index cleanup (P1 #9, P2 #12)
        src_b = td_p / "src_2d"
        src_b.mkdir()
        out_b = td_p / "out_2d"
        out_b.mkdir()
        (out_b / "model.safetensors.index.json").write_text('{"stale": true}')
        plan_in_out = out_b / "reap_plan.json"
        plan_in_out.write_text(json.dumps(plan))
        (src_b / "config.json").write_text(json.dumps({"num_experts": orig_E}))
        s2d = {}
        raw2d: dict[str, np.ndarray] = {}
        for i in range(L):
            gk = f"model.layers.{i}.mlp.gate.weight"
            ga = rng.integers(0, 65535, size=(orig_E, d), dtype=np.uint16)
            raw2d[gk] = ga
            s2d[gk] = ("BF16", [orig_E, d], _bf16_bytes(ga))
            for e in range(orig_E):
                for proj, shp in (("gate_proj", (ff, d)), ("up_proj", (ff, d)), ("down_proj", (d, ff))):
                    ek = f"model.layers.{i}.mlp.experts.{e}.{proj}.weight"
                    ea = rng.integers(0, 65535, size=shp, dtype=np.uint16)
                    raw2d[ek] = ea
                    s2d[ek] = ("BF16", list(shp), _bf16_bytes(ea))
        _write_safetensors(src_b / "model.safetensors", s2d)

        res_b = carve_mod.carve(src_b, plan_in_out, out_b, verify=True)
        assert res_b["verified"]["shards"] == 1
        assert not (out_b / "model.safetensors.index.json").exists(), "stale index not removed on 1-shard collapse"
        hdr_b, _, ds_b, _ = carve_mod.read_safetensors_header(out_b / "model.safetensors")
        for i in range(L):
            for new_e, old_e in enumerate(keep[str(i)]):
                dst_k = f"model.layers.{i}.mlp.experts.{new_e}.down_proj.weight"
                src_k = f"model.layers.{i}.mlp.experts.{old_e}.down_proj.weight"
                a, b = hdr_b[dst_k]["data_offsets"]
                with open(out_b / "model.safetensors", "rb") as f:
                    f.seek(ds_b + a)
                    got = np.frombuffer(f.read(b - a), dtype=np.uint16).reshape(hdr_b[dst_k]["shape"])
                assert np.array_equal(got, raw2d[src_k]), f"2D renumber mismatch {dst_k} <- {src_k}"
            assert f"model.layers.{i}.mlp.experts.{new_E}.down_proj.weight" not in hdr_b

        # Case C: Truncated source shard must fail loudly before writing output (P0 #3)
        src_trunc = td_p / "src_trunc"
        src_trunc.mkdir()
        raw_ok = (src_b / "model.safetensors").read_bytes()
        (src_trunc / "model.safetensors").write_bytes(raw_ok[:-8])
        try:
            carve_mod.carve(src_trunc, plan_path, td_p / "out_trunc", verify=False)
            raise AssertionError("truncated source shard was not rejected")
        except ValueError:
            pass
    print("ok   portable zero-MLX streaming BF16 carver (stacked 3D + per-expert 2D + Engram/MTP drop + --verify + truncation guard)")


def main() -> None:
    test_reap_tap_exactness()
    test_live_prune_mask_and_route_underflow()
    test_portable_bf16_carver()
    print("all ok")


if __name__ == "__main__":
    main()
