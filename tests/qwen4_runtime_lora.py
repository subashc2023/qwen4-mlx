"""Tests for Track 3 runtime unmerged LoRA, strict prefix-cache isolation, multi-adapter server API, and >2k windowing.

Runs fast with a synthetic Qwen4 model by default; pass `--gguf PATH --lora PATH` to also verify
static-merged vs runtime-unmerged KL on real 35B weights.
"""

from __future__ import annotations

import argparse
import http.client
import json
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from qwen4 import lora as lora_mod  # noqa: E402
from qwen4 import server as srv_mod  # noqa: E402
from qwen4 import step as step_mod  # noqa: E402
from qwen4 import store as store_mod  # noqa: E402
from qwen4.model import Config, Dense, Q8, Qwen4, Weights, quantize_q8  # noqa: E402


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


def _rand_bf(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
    return (rng.standard_normal(shape).astype(np.float32) * scale)


def _as_bf(arr: np.ndarray) -> mx.array:
    return mx.array(arr, dtype=mx.bfloat16)


def _make_raw_weights(cfg: Config, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d, hc, hcr = cfg.d, cfg.hc, cfg.hc_rank
    raw = {
        "tok_embd": _rand_bf(rng, (cfg.n_vocab, d), 0.1),
        "output": _rand_bf(rng, (cfg.n_vocab, d), 0.1),
        "out_hc": {
            "norm": np.ones((hc, d), dtype=np.float32),
            "down": _rand_bf(rng, (hcr + hc, hc * d), 0.05),
            "up": _rand_bf(rng, (hc * d, hcr), 0.05),
        },
        "ple_table": (rng.standard_normal((256, cfg.ple_dim)).astype(np.float32) * 0.1),
        "layers": [],
    }
    nqkv = 2 * cfg.lin_k_heads * cfg.lin_dim + cfg.lin_v_heads * cfg.lin_dim
    nvo = cfg.lin_v_heads * cfg.lin_dim
    moe_ff = 512
    for i in range(cfg.n_layer):
        L: dict = {}
        for part in ("attn", "ffn"):
            L[f"hc_{part}"] = {
                "norm": np.ones((hc, d), dtype=np.float32),
                "down": _rand_bf(rng, (hcr + hc, hc * d), 0.02),
                "up": _rand_bf(rng, (hc * d, hcr), 0.02),
            }
        if cfg.recurrent[i]:
            L["attn_qkv_gate"] = _rand_bf(rng, (nqkv + nvo, d), 0.03)
            L["ssm_beta_alpha"] = _rand_bf(rng, (2 * cfg.lin_v_heads, d), 0.03)
            L["ssm_conv1d"] = _rand_bf(rng, (nqkv, cfg.conv_kernel), 0.08)
            L["ssm_dt"] = np.zeros(cfg.lin_v_heads, dtype=np.float32)
            L["ssm_a"] = -np.ones(cfg.lin_v_heads, dtype=np.float32) * 0.5
            L["ssm_norm"] = np.ones(cfg.lin_dim, dtype=np.float32)
            L["ssm_out"] = _rand_bf(rng, (d, nvo), 0.03)
        else:
            L["attn_q"] = _rand_bf(rng, (cfg.n_head * 2 * cfg.head_dim, d), 0.03)
            L["attn_k"] = _rand_bf(rng, (cfg.n_kv_head * cfg.head_dim, d), 0.03)
            L["attn_v"] = _rand_bf(rng, (cfg.n_kv_head * cfg.head_dim, d), 0.03)
            L["attn_q_norm"] = np.ones(cfg.head_dim, dtype=np.float32)
            L["attn_k_norm"] = np.ones(cfg.head_dim, dtype=np.float32)
            L["attn_output"] = _rand_bf(rng, (d, cfg.n_head * cfg.head_dim), 0.03)
            L["indexer.q_proj"] = _rand_bf(rng, (cfg.idx_heads * cfg.idx_dim, d), 0.03)
            L["indexer.k_proj"] = _rand_bf(rng, (cfg.idx_dim, d), 0.03)
            L["indexer.q_norm"] = np.ones(cfg.idx_dim, dtype=np.float32)
            L["indexer.k_norm"] = np.ones(cfg.idx_dim, dtype=np.float32)
        if i == cfg.ple_layer:
            ep_in = 2 * cfg.ple_heads_per_ngram * cfg.ple_dim
            L["ple_key"] = _rand_bf(rng, (hc * d, ep_in), 0.03)
            L["ple_value"] = _rand_bf(rng, (d, ep_in), 0.03)
            L["ple_norm_key"] = np.ones((hc, d), dtype=np.float32)
            L["ple_norm_query"] = np.ones((hc, d), dtype=np.float32)
            L["ple_norm_conv"] = np.ones((hc, d), dtype=np.float32)
            L["ple_conv1d"] = _rand_bf(rng, (hc * d, cfg.ple_conv_kernel), 0.03)
        L["router"] = _rand_bf(rng, (cfg.n_expert, d), 0.08)
        L["sh_gate_inp"] = _rand_bf(rng, (d,), 0.03)
        L["exp_gate"] = _rand_bf(rng, (cfg.n_expert, moe_ff, d), 0.02)
        L["exp_up"] = _rand_bf(rng, (cfg.n_expert, moe_ff, d), 0.02)
        L["exp_down"] = _rand_bf(rng, (cfg.n_expert, d, moe_ff), 0.02)
        L["sh_gate"] = _rand_bf(rng, (moe_ff, d), 0.03)
        L["sh_up"] = _rand_bf(rng, (moe_ff, d), 0.03)
        L["sh_down"] = _rand_bf(rng, (d, moe_ff), 0.03)
        raw["layers"].append(L)
    return raw


def _build_model(cfg: Config, raw: dict, dense_q8: bool = False, static_lora: lora_mod.Lora | None = None) -> Qwen4:
    def mat(arr: np.ndarray, gguf_name: str | None = None, can_q8: bool = True):
        a = arr
        if static_lora is not None and gguf_name is not None and gguf_name in static_lora.targets and static_lora.scale:
            A, B = static_lora.factors(gguf_name, cfg=cfg)
            delta = np.float32(static_lora.scale) * (B @ A)
            if gguf_name.endswith("attn_qkv_gate.weight"):
                delta = np.concatenate([delta, np.zeros((a.shape[0] - delta.shape[0], delta.shape[1]), dtype=np.float32)])
            a = a + delta
        w = _as_bf(a)
        return quantize_q8(w) if (dense_q8 and can_q8 and w.shape[-1] % 32 == 0) else Dense(w)

    def q8_3d(arr: np.ndarray) -> Q8:
        return quantize_q8(_as_bf(arr))

    out_hc = {
        "norm": mx.array(raw["out_hc"]["norm"]),
        "down": quantize_q8(_as_bf(raw["out_hc"]["down"])),
        "up": Dense(_as_bf(raw["out_hc"]["up"])),
    }
    layers = []
    for i, L in enumerate(raw["layers"]):
        D: dict = {}
        for part in ("attn", "ffn"):
            D[f"hc_{part}"] = {
                "norm": mx.array(L[f"hc_{part}"]["norm"]),
                "down": quantize_q8(_as_bf(L[f"hc_{part}"]["down"])),
                "up": Dense(_as_bf(L[f"hc_{part}"]["up"])),
            }
        if cfg.recurrent[i]:
            D["attn_qkv_gate"] = mat(L["attn_qkv_gate"], f"blk.{i}.attn_qkv_gate.weight")
            D["ssm_beta_alpha"] = Dense(_as_bf(L["ssm_beta_alpha"]))
            D["ssm_conv1d"] = _as_bf(L["ssm_conv1d"])
            D["ssm_dt"] = mx.array(L["ssm_dt"])
            D["ssm_a"] = mx.array(L["ssm_a"])
            D["ssm_norm"] = mx.array(L["ssm_norm"])
            D["ssm_out"] = mat(L["ssm_out"], f"blk.{i}.ssm_out.weight")
        else:
            for k in ("attn_q", "attn_k", "attn_v", "attn_output"):
                D[k] = mat(L[k], f"blk.{i}.{k}.weight")
            for k in ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"):
                D[k] = mx.array(L[k])
            for k in ("indexer.q_proj", "indexer.k_proj"):
                D[k] = Dense(_as_bf(L[k]))
        if i == cfg.ple_layer:
            D["ple_key"] = Dense(_as_bf(L["ple_key"]))
            D["ple_value"] = Dense(_as_bf(L["ple_value"]))
            for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                D[k] = mx.array(L[k])
            D["ple_conv1d"] = mx.array(L["ple_conv1d"])
        D["router"] = mx.array(L["router"])
        D["sh_gate_inp"] = mx.array(L["sh_gate_inp"])
        D["exp_gate"] = q8_3d(L["exp_gate"])
        D["exp_up"] = q8_3d(L["exp_up"])
        D["exp_down"] = q8_3d(L["exp_down"])
        D["sh_gate"] = mat(L["sh_gate"])
        D["sh_up"] = mat(L["sh_up"])
        D["sh_down"] = mat(L["sh_down"])
        layers.append(D)

    ple_u16 = (raw["ple_table"].astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    w = Weights.__new__(Weights)
    w.cfg = cfg
    w.tok_embd = quantize_q8(_as_bf(raw["tok_embd"]))
    w.output = mat(raw["output"], can_q8=dense_q8)
    w.out_hc = out_hc
    w.layers = layers
    w.ple_table = ple_u16
    w.ple_form = "bf16"
    w.ple_map = None
    w.ple_off = 0
    w.ple_row_bytes = cfg.ple_dim * 2
    w.dense_q8 = dense_q8
    w.lora_tag = None if (static_lora is None or not static_lora.scale) else static_lora.tag
    w._files = []
    m = Qwen4(w)
    # In-memory ple_table needs no madvise syscall
    m.ple_hint = lambda rows: None  # type: ignore[method-assign]
    return m


def _write_adapter(
    dst: Path,
    cfg: Config,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 1,
    dtype: str = "F32",
) -> Path:
    rng = np.random.default_rng(seed)
    d = cfg.d
    nqkv = 2 * cfg.lin_k_heads * cfg.lin_dim + cfg.lin_v_heads * cfg.lin_dim
    nvo = cfg.lin_v_heads * cfg.lin_dim
    nq = cfg.n_head * 2 * cfg.head_dim
    nkv = cfg.n_kv_head * cfg.head_dim
    no = cfg.n_head * cfg.head_dim
    factors = {}
    for i in range(cfg.n_layer):
        if cfg.recurrent[i]:
            factors[f"blk.{i}.attn_qkv_gate.weight"] = (
                rng.standard_normal((rank, d)).astype(np.float32) * 0.1,
                rng.standard_normal((nqkv, rank)).astype(np.float32) * 0.1,
            )
            factors[f"blk.{i}.ssm_out.weight"] = (
                rng.standard_normal((rank, nvo)).astype(np.float32) * 0.1,
                rng.standard_normal((d, rank)).astype(np.float32) * 0.1,
            )
        else:
            for k, out_d, in_d in (
                ("attn_q", nq, d),
                ("attn_k", nkv, d),
                ("attn_v", nkv, d),
                ("attn_output", d, no),
            ):
                factors[f"blk.{i}.{k}.weight"] = (
                    rng.standard_normal((rank, in_d)).astype(np.float32) * 0.1,
                    rng.standard_normal((out_d, rank)).astype(np.float32) * 0.1,
                )
    if dtype == "F32":
        return lora_mod.save(dst, factors, alpha=alpha, cfg=cfg)
    # Write BF16 or F16 PEFT safetensors directly to test multi-dtype Lora._tensor
    dst.mkdir(parents=True, exist_ok=True)
    kinds = {v: k for k, v in lora_mod.TARGETS.items()}
    head, blobs, at = {}, [], 0
    vh = (cfg.lin_v_heads, cfg.lin_k_heads, cfg.lin_dim)
    for name in sorted(factors):
        _, i, kind, _ = name.split(".")
        A, B = lora_mod._to_checkpoint(name, *factors[name], *vh)
        for part, x in (("lora_A", A), ("lora_B", B)):
            if dtype == "BF16":
                b = np.ascontiguousarray((x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)).tobytes()
            elif dtype == "F16":
                b = np.ascontiguousarray(x.astype(np.float16)).tobytes()
            else:
                raise ValueError(dtype)
            head[f"{lora_mod.PREFIX}{i}.{kinds[kind]}.{part}.weight"] = {
                "dtype": dtype,
                "shape": list(x.shape),
                "data_offsets": [at, at + len(b)],
            }
            blobs.append(b)
            at += len(b)
    h = json.dumps(head, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(dst / "adapter_model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)
    (dst / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": alpha}) + "\n")
    return dst


def _kl(p_logits: mx.array, q_logits: mx.array) -> float:
    lp = p_logits - mx.logsumexp(p_logits, axis=-1, keepdims=True)
    lq = q_logits - mx.logsumexp(q_logits, axis=-1, keepdims=True)
    return float((mx.exp(lp) * (lp - lq)).sum(axis=-1).mean().item())


def test_runtime_vs_merged_and_compile_reuse() -> None:
    cfg = _mini_cfg()
    raw = _make_raw_weights(cfg, seed=7)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_a = _write_adapter(td_p / "adapter_a", cfg, rank=8, alpha=16.0, seed=11, dtype="F32")
        p_b = _write_adapter(td_p / "adapter_b", cfg, rank=8, alpha=16.0, seed=22, dtype="BF16")
        p_c = _write_adapter(td_p / "adapter_c", cfg, rank=4, alpha=8.0, seed=33, dtype="F16")

        lora_a = lora_mod.Lora(p_a, scale=1.0)
        lora_b = lora_mod.Lora(p_b, scale=1.0)
        lora_c = lora_mod.Lora(p_c, scale=1.0)
        lora_zero = lora_mod.Lora(p_a, scale=0.0)

        for dense_q8 in (False, True):
            m_base = _build_model(cfg, raw, dense_q8=dense_q8)
            m_merged = _build_model(cfg, raw, dense_q8=dense_q8, static_lora=lora_a)
            st_base = step_mod.Stepper(m_base, kv_dtype=mx.float32)
            st_merged = step_mod.Stepper(m_merged, kv_dtype=mx.float32)

            rt_a = lora_mod.RuntimeLora.from_lora(lora_a, cfg, name="a")
            rt_b = lora_mod.RuntimeLora.from_lora(lora_b, cfg, name="b")
            rt_c = lora_mod.RuntimeLora.from_lora(lora_c, cfg, name="c")
            rt_z = lora_mod.RuntimeLora.from_lora(lora_zero, cfg, name="zero")
            assert rt_z.packed is None and rt_z.tag is None and rt_z.rank == 0

            prompt = [3, 17, 42, 9, 88, 5, 21, 63, 14, 99, 7, 12]
            step_toks = [19, 27, 51]

            # Prefill parity (float32)
            s_m = step_mod.Session(st_merged)
            s_r = step_mod.Session(st_base)
            s_r.lora = rt_a
            s_0 = step_mod.Session(st_base)
            s_z = step_mod.Session(st_base)
            s_z.lora = rt_z

            lg_m = s_m.prefill(prompt)
            lg_r = s_r.prefill(prompt)
            lg_0 = s_0.prefill(prompt)
            lg_z = s_z.prefill(prompt)
            mx.eval(lg_m, lg_r, lg_0, lg_z)

            # Base vs adapted actually changed logits meaningfully
            assert float(mx.abs(lg_m - lg_0).max().item()) > 1e-2, "adapter had negligible effect"
            # scale=0 bit-exact to base
            assert float(mx.abs(lg_z - lg_0).max().item()) == 0.0, "scale=0 diverged from base"
            # Runtime vs merged parity (prefill)
            kl_pre = _kl(lg_m, lg_r)
            tol_kl = 5e-4 if dense_q8 else 5e-5
            assert kl_pre < tol_kl, f"prefill KL={kl_pre:.2e} (q8={dense_q8})"

            # Decode parity (compiled Stepper + K.out_combine 2*sigmoid(inj) gating!)
            dl_m = s_m.step(step_toks)
            dl_r = s_r.step(step_toks)
            mx.eval(dl_m, dl_r)
            kl_dec = _kl(dl_m, dl_r)
            assert kl_dec < tol_kl, f"decode KL={kl_dec:.2e} (q8={dense_q8})"

            # Zero recompilation when switching same-rank adapters (rt_a -> rt_b)!
            fns_after_a = len(st_base._fns)
            s_b = step_mod.Session(st_base)
            s_b.lora = rt_b
            s_b.prefill(prompt)
            lg_b = s_b.step(step_toks)
            mx.eval(lg_b)
            assert len(st_base._fns) == fns_after_a, f"same-rank switch recompiled: {fns_after_a} -> {len(st_base._fns)}"
            assert float(mx.abs(lg_b - dl_r).max().item()) > 1e-2, "adapter B gave identical logits to adapter A"

            # Different rank compiles once and runs cleanly (also verifies F16 adapter loading)
            s_c = step_mod.Session(st_base)
            s_c.lora = rt_c
            s_c.prefill(prompt)
            lg_c = s_c.step(step_toks)
            mx.eval(lg_c)
            assert mx.isfinite(lg_c).all().item()

            # verify_many rejects mixed adapters BEFORE mutating caches (P1 #4 regression)
            try:
                step_mod.verify_many([s_r, s_b], [[4], [5]])
                raise AssertionError("verify_many allowed mixed adapters")
            except ValueError:
                pass
            # Both sessions must still be usable after mixed-batch rejection!
            lg_r_after = s_r.step([4])
            lg_b_after = s_b.step([5])
            mx.eval(lg_r_after, lg_b_after)
            assert mx.isfinite(lg_r_after).all().item() and mx.isfinite(lg_b_after).all().item()

            # _x16 prefill parity check (T >= 64 triggers _x16)
            if not dense_q8:
                long_p = [((i * 13 + 5) % 120) + 2 for i in range(72)]
                st_base.read_x16 = True
                st_merged.read_x16 = True
                sx_m = step_mod.Session(st_merged)
                sx_r = step_mod.Session(st_base)
                sx_r.lora = rt_a
                lx_m = sx_m.prefill(long_p)
                lx_r = sx_r.prefill(long_p)
                mx.eval(lx_m, lx_r)
                assert _kl(lx_m, lx_r) < 1e-4, f"x16 prefill KL={_kl(lx_m, lx_r):.2e}"
    print("ok   RuntimeLora vs static merged parity (BF16, Q8_0, F16, _x16, prefill + decode + 0-recompile switch)")


def test_cache_and_disk_isolation() -> None:
    cfg = _mini_cfg()
    raw = _make_raw_weights(cfg, seed=19)
    m = _build_model(cfg, raw, dense_q8=False)
    st = step_mod.Stepper(m, kv_dtype=mx.float16)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rt_a = lora_mod.RuntimeLora.from_lora(lora_mod.Lora(_write_adapter(td_p / "a", cfg, rank=4, seed=1)), cfg, name="a")
        rt_b = lora_mod.RuntimeLora.from_lora(lora_mod.Lora(_write_adapter(td_p / "b", cfg, rank=4, seed=2)), cfg, name="b")

        toks = list(range(3, 43))
        toks_ext = toks + [44, 45]

        s0 = step_mod.Session(st)
        lg0 = s0.prefill(toks)
        sa = step_mod.Session(st)
        sa.lora = rt_a
        lga = sa.prefill(toks)
        sb = step_mod.Session(st)
        sb.lora = rt_b
        lgb = sb.prefill(toks)
        mx.eval(lg0, lga, lgb)

        # Shelf isolation
        shelf = srv_mod.Shelf(16, 1 << 30)
        shelf.put("prompt", toks, s0, lg0, mark=None, adapter_tag=None)
        shelf.put("prompt", toks, sa, lga, mark=None, adapter_tag=rt_a.tag)
        shelf.put("prompt", toks, sb, lgb, mark=None, adapter_tag=rt_b.tag)

        assert shelf.best(toks_ext, adapter_tag=None).adapter_tag is None
        assert shelf.best(toks_ext, adapter_tag=rt_a.tag).adapter_tag == rt_a.tag
        assert shelf.best(toks_ext, adapter_tag=rt_b.tag).adapter_tag == rt_b.tag
        assert shelf.best(toks_ext, adapter_tag="nonexistent") is None
        assert shelf.longest(np.asarray(toks_ext, dtype=np.int32), adapter_tag="nonexistent") == 0
        assert shelf.shared(np.asarray(toks_ext, dtype=np.int32), adapter_tag="nonexistent") == 0

        # purge_adapter removes only adapter A
        assert shelf.purge_adapter(rt_a.tag) == 1
        assert shelf.best(toks_ext, adapter_tag=rt_a.tag) is None
        assert shelf.best(toks_ext, adapter_tag=None) is not None
        assert shelf.best(toks_ext, adapter_tag=rt_b.tag) is not None

        # Store + DiskCache isolation
        cache_dir = td_p / "disk"
        dc = srv_mod.DiskCache(st, cache_dir, max_bytes=1 << 30, min_tokens=4)
        assert dc.wants(toks, s0.nbytes(), adapter_tag=None)
        assert dc.put(s0, lg0)
        assert dc.wants(toks, sa.nbytes(), adapter_tag=rt_a.tag)
        assert dc.put(sa, lga)
        assert len(dc.items) == 2

        k0 = dc.best(np.asarray(toks_ext, dtype=np.int32), adapter_tag=None)
        ka = dc.best(np.asarray(toks_ext, dtype=np.int32), adapter_tag=rt_a.tag)
        kb = dc.best(np.asarray(toks_ext, dtype=np.int32), adapter_tag=rt_b.tag)
        assert k0 is not None and ka is not None and k0 != ka and kb is None

        # Cross-adapter store.load must reject
        try:
            store_mod.load(st, dc.path(ka), lora=None)
            raise AssertionError("store.load accepted adapted file as base")
        except ValueError:
            pass
        try:
            store_mod.load(st, dc.path(ka), lora=rt_b)
            raise AssertionError("store.load accepted adapter A file as adapter B")
        except ValueError:
            pass
        loaded_a = store_mod.load(st, dc.path(ka), lora=rt_a)
        assert loaded_a.session.lora is rt_a

        # Reloading DiskCache from disk preserves per-adapter tags
        dc2 = srv_mod.DiskCache(st, cache_dir, max_bytes=1 << 30, min_tokens=4)
        assert len(dc2.items) == 2
        assert dc2.best(np.asarray(toks_ext, dtype=np.int32), adapter_tag=rt_a.tag) == ka
        assert dc2.best(np.asarray(toks_ext, dtype=np.int32), adapter_tag=None) == k0
    print("ok   strict Shelf, store.py, and DiskCache isolation per runtime adapter")


def test_registry_and_http_admin_and_routing() -> None:
    cfg = _mini_cfg()
    raw = _make_raw_weights(cfg, seed=29)
    m = _build_model(cfg, raw, dense_q8=False)
    st = step_mod.Stepper(m, kv_dtype=mx.float16)

    class _DummyTok:
        im_start = 10
        im_end = 11
        think_c = 12
        tool_o = 13
        tool_c = 14
        stop_ids = (11,)

        def encode(self, s: str, special: bool = False) -> list[int]:
            return [((b % 100) + 15) for b in s.encode("utf-8")[:16]] or [20]

        def token_bytes(self, i: int) -> bytes:
            return b"x"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        lora_root = td_p / "loras"
        _write_adapter(lora_root / "alpha", cfg, rank=4, seed=5)
        _write_adapter(lora_root / "beta", cfg, rank=4, seed=6)
        extra_dir = _write_adapter(td_p / "gamma", cfg, rank=4, seed=7)

        # Path traversal guard
        reg = lora_mod.LoraRegistry(root=lora_root)
        try:
            reg.validate_spec("bad", "../gamma")
            raise AssertionError("relative path escape not rejected")
        except ValueError:
            pass

        app = srv_mod.App(_DummyTok(), "qwen4-test", 32, "off", "secret", lambda s: None, lora_dir=lora_root)
        app.loras.register_dir(lora_root)
        app.loras.materialize_all(cfg)
        engine = srv_mod.Engine(st, _DummyTok(), app.inbox, log=lambda s: None, n_draft=0, parallel=4,
                                loras=app.loras, ctl=app.ctl, model_id=app.model_id)
        app.engine = engine
        app.state = "ready"

        host_srv = srv_mod.Server(("127.0.0.1", 0), srv_mod.Handler)
        host_srv.app = app
        guest_srv = srv_mod.Server(("127.0.0.1", 0), srv_mod.Handler)
        guest_srv.app = app
        guest_srv.guest = True
        threading.Thread(target=host_srv.serve_forever, daemon=True).start()
        threading.Thread(target=guest_srv.serve_forever, daemon=True).start()

        def req(port: int, method: str, path: str, body: dict | None = None, auth: bool = True) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            hdrs = {"Authorization": "Bearer secret"} if auth else {}
            data = None
            if body is not None:
                data = json.dumps(body).encode()
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, data, hdrs)
            r = conn.getresponse()
            raw_b = r.read()
            conn.close()
            return r.status, json.loads(raw_b) if raw_b else {}

        client_err: list[BaseException] = []

        def run_client() -> None:
            try:
                hp = host_srv.server_address[1]
                gp = guest_srv.server_address[1]

                # GET /v1/models lists base + alpha + beta
                sc, obj = req(hp, "GET", "/v1/models")
                assert sc == 200
                mids = [x["id"] for x in obj["data"]]
                assert mids == ["qwen4-test", "qwen4-test:alpha", "qwen4-test:beta"], mids

                # Guest rejected on admin endpoints
                assert req(gp, "GET", "/v1/loras")[0] == 403
                assert req(gp, "POST", "/v1/loras/load", {"name": "g", "path": str(extra_dir)})[0] == 403
                assert req(gp, "DELETE", "/v1/loras/alpha")[0] == 403

                # Auth required
                assert req(hp, "GET", "/v1/loras", auth=False)[0] == 401

                # GET /v1/loras
                sc, obj = req(hp, "GET", "/v1/loras")
                assert sc == 200 and len(obj["data"]) == 2 and all(x["loaded"] for x in obj["data"])

                # POST /v1/loras/load (new + 409 duplicate + replace)
                sc, obj = req(hp, "POST", "/v1/loras/load", {"name": "gamma", "path": str(extra_dir), "scale": 0.5})
                assert sc == 200 and obj["name"] == "gamma" and obj["loaded"] is True and obj["scale"] == 0.5
                assert req(hp, "POST", "/v1/loras/load", {"name": "gamma", "path": str(extra_dir)})[0] == 409
                sc, obj = req(hp, "POST", "/v1/loras/load", {"name": "gamma", "path": str(extra_dir), "scale": 1.0, "replace": True})
                assert sc == 200 and obj["scale"] == 1.0

                # Per-request resolve_lora (model syntax, explicit lora field, conflict, unknown)
                assert app.resolve_lora({"model": "qwen4-test"})[:3] == (None, None, None)
                assert app.resolve_lora({"model": "gpt-4"})[:3] == (None, None, None)
                n, tag, rt, rmod = app.resolve_lora({"model": "qwen4-test:alpha"})
                assert n == "alpha" and tag is not None and rt is not None and rmod == "qwen4-test:alpha"
                assert app.resolve_lora({"lora": "beta"})[0] == "beta"
                assert app.resolve_lora({"model": "qwen4-test:alpha", "lora": "alpha"})[0] == "alpha"
                try:
                    app.resolve_lora({"model": "qwen4-test:alpha", "lora": "beta"})
                    raise AssertionError("conflict not rejected")
                except srv_mod.BadRequest:
                    pass
                try:
                    app.resolve_lora({"model": "qwen4-test:missing"})
                    raise AssertionError("unknown adapter not rejected")
                except srv_mod.BadRequest:
                    pass

                # Engine._round mixed-adapter batch partitioning: submit 3 concurrent jobs (base, alpha, beta)
                base_tokens = [20, 21, 22, 23, 24, 25]
                jobs = []
                for sel in ({"model": "qwen4-test"}, {"model": "qwen4-test:alpha"}, {"lora": "beta"}):
                    nm, tg, rto, rmod = app.resolve_lora(sel)
                    j = srv_mod.Job(base_tokens, srv_mod.Sampling(0.0, 1.0, 1, 0.0), 4, 0, False, True)
                    j.adapter_name, j.adapter_tag, j.lora, j.response_model = nm, tg, rto, rmod
                    j.stop_id = 11
                    jobs.append(j)
                    app.inbox.put(j)
                for j in jobs:
                    done = None
                    deadline = time.time() + 15
                    while time.time() < deadline:
                        ev = j.out.get(timeout=5)
                        if ev[0] == "error":
                            raise AssertionError(f"job failed: {ev}")
                        if ev[0] == "done":
                            done = ev[1]
                            break
                    assert done is not None and done["completion_tokens"] >= 1

                # POST /v1/loras/load rejects NaN scale, truncated safetensors, and r=0 cleanly with 400 (P1 #5)
                conn = http.client.HTTPConnection("127.0.0.1", hp, timeout=10)
                raw_nan = ('{"name":"nanx","path":' + json.dumps(str(extra_dir)) + ',"scale":NaN}').encode()
                conn.request("POST", "/v1/loras/load", raw_nan, {"Authorization": "Bearer secret", "Content-Type": "application/json"})
                assert conn.getresponse().status == 400
                conn.close()

                trunc_sf = td_p / "trunc.safetensors"
                trunc_sf.write_bytes(b"123")
                assert req(hp, "POST", "/v1/loras/load", {"name": "trunc", "path": str(trunc_sf)})[0] == 400

                r0_dir = td_p / "r0_bad"
                _write_adapter(r0_dir, cfg, rank=4, seed=9)
                (r0_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 0, "lora_alpha": 8}))
                assert req(hp, "POST", "/v1/loras/load", {"name": "r0", "path": str(r0_dir)})[0] == 400

                # On-demand Engine._begin materialization for spec installed while engine was None (P0 #2)
                spec_lazy, _ = app.loras.validate_spec("lazy_a", extra_dir, scale=1.0)
                app.loras.install(spec_lazy, runtime=None, replace=True)
                nm_l, tg_l, rt_l, rmod_l = app.resolve_lora({"model": "qwen4-test:lazy_a"})
                assert nm_l == "lazy_a" and rt_l is None
                j_lazy = srv_mod.Job(base_tokens, srv_mod.Sampling(0.0, 1.0, 1, 0.0), 2, 0, False, True)
                j_lazy.adapter_name, j_lazy.adapter_tag, j_lazy.lora, j_lazy.response_model = nm_l, tg_l, rt_l, rmod_l
                j_lazy.stop_id = 11
                app.inbox.put(j_lazy)
                while True:
                    ev = j_lazy.out.get(timeout=5)
                    if ev[0] == "error":
                        raise AssertionError(f"on-demand materialize failed: {ev}")
                    if ev[0] == "done":
                        break
                assert app.loras.get("lazy_a") is not None

                # DELETE /v1/loras/alpha purges its kept sessions from shelf!
                assert any(e.adapter_tag == app.loras.get_spec("alpha").tag for e in engine.shelf.items.values())
                sc, res = req(hp, "DELETE", "/v1/loras/alpha")
                assert sc == 200 and res["deleted"] == "alpha" and res["purged_sessions"] >= 1
                assert req(hp, "DELETE", "/v1/loras/alpha")[0] == 404
            except BaseException as e:
                client_err.append(e)
            finally:
                engine.stop()

        cli_th = threading.Thread(target=run_client, daemon=True)
        cli_th.start()
        try:
            engine.run()
            cli_th.join(timeout=10)
            if client_err:
                raise client_err[0]
            # Idle-unload persistence: drop_weights keeps specs, materialize_all restores MLX weights,
            # skips a broken adapter without crashing, and refreshes spec.tag on in-place file update (P1 #6)
            app.loras.drop_weights()
            assert app.loras.get("beta") is None and app.loras.get_spec("beta") is not None
            old_beta_tag = app.loras.get_spec("beta").tag
            _write_adapter(lora_root / "beta", cfg, rank=4, seed=99)  # mutate on disk while unloaded
            bad_spec = lora_mod.LoraSpec("broken", td_p / "missing.safetensors", 1.0, 1.0, 4, 1, "deadbeef0000", 0)
            app.loras.install(bad_spec, runtime=None, replace=True)
            logged: list[str] = []
            app.loras.materialize_all(cfg, log=logged.append)
            assert app.loras.get("beta") is not None and app.loras.get_spec("beta").tag == app.loras.get("beta").tag
            assert app.loras.get("beta").tag != old_beta_tag
            assert app.loras.get("broken") is None and any("broken" in s for s in logged)
        finally:
            host_srv.shutdown()
            host_srv.server_close()
            guest_srv.shutdown()
            guest_srv.server_close()
            engine.close()
    print("ok   LoraRegistry, host/guest HTTP admin API, mixed-adapter Engine batching & unload persistence")


def test_long_conversation_windowing() -> None:
    script = REPO / "scripts" / "qwen4_lora_train.py"
    if not script.is_file():
        return
    import importlib.util

    spec = importlib.util.spec_from_file_location("_qwen4_lora_train", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Case 1: prompt fits, reply extends well past T -> every reply token scored exactly once
    ids = list(range(1000, 1250))  # len 250
    first = 40  # reply indices 40..249 (210 tokens)
    wins, disp = mod.window_conversation(ids, first, T=100, long_policy="window", stride=50)
    assert disp == "windowed"
    scored = []
    for w_ids, w_first in wins:
        assert len(w_ids) <= 100 and 1 <= w_first < len(w_ids)
        scored.extend(w_ids[w_first:])
    assert scored == ids[first:], f"scored {len(scored)} vs expected {len(ids) - first}"

    # Case 2: prompt alone exceeds T (e.g. 180-tok prompt + 70-tok reply at T=100)
    ids2 = list(range(2000, 2250))
    first2 = 180
    wins2, disp2 = mod.window_conversation(ids2, first2, T=100, long_policy="window", stride=40)
    assert disp2 == "windowed"
    scored2 = [tok for w_ids, w_first in wins2 for tok in w_ids[w_first:]]
    assert scored2 == ids2[first2:], "prompt>T windowing missed or duplicated reply tokens"

    # Case 3: truncate & skip policies + first=0 clamping (P2 #13)
    wt, dt = mod.window_conversation(ids, first, T=100, long_policy="truncate")
    assert dt == "truncated" and wt == [(ids[:100], first)]
    ws, ds = mod.window_conversation(ids, first, T=100, long_policy="skip")
    assert ds == "skipped" and ws == []
    w0, d0 = mod.window_conversation(ids[:50], 0, T=100, long_policy="window")
    assert d0 == "fit" and w0 == [(ids[:50], 1)]
    print("ok   >2k conversation windowing (exact 1x reply coverage, prompt>T, truncate/skip)")


def test_real_gguf(gguf: Path, lora_path: Path, q8: bool) -> None:
    from qwen4.tokenizer import Qwen4Tokenizer

    tok = Qwen4Tokenizer()
    la = lora_mod.Lora(lora_path, scale=1.0)
    m_base = Qwen4.from_gguf(str(gguf), dense_q8=q8)
    rt = lora_mod.RuntimeLora.from_lora(la, m_base.cfg, name="real")
    st_base = step_mod.Stepper(m_base, kv_dtype=mx.float16)
    prompt = tok.encode("The quick brown fox jumps over the lazy dog and explains neural networks.")
    s_r = step_mod.Session(st_base)
    s_r.lora = rt
    lg_r = s_r.prefill(prompt)
    dl_r = s_r.step(tok.encode(" In detail,"))
    mx.eval(lg_r, dl_r)
    m_base.close()
    del st_base, s_r, m_base

    m_merged = Qwen4.from_gguf(str(gguf), dense_q8=q8, lora=lora_mod.Lora(lora_path, scale=1.0))
    st_m = step_mod.Stepper(m_merged, kv_dtype=mx.float16)
    s_m = step_mod.Session(st_m)
    lg_m = s_m.prefill(prompt)
    dl_m = s_m.step(tok.encode(" In detail,"))
    mx.eval(lg_m, dl_m)
    m_merged.close()

    kl_pre, kl_dec = _kl(lg_m, lg_r), _kl(dl_m, dl_r)
    assert kl_pre < 5e-4 and kl_dec < 5e-4, (kl_pre, kl_dec)
    print(f"ok   real GGUF RuntimeLora vs static merged (q8={q8}): prefill KL={kl_pre:.2e}, decode KL={kl_dec:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--q8", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    test_runtime_vs_merged_and_compile_reuse()
    test_cache_and_disk_isolation()
    test_registry_and_http_admin_and_routing()
    test_long_conversation_windowing()
    if args.gguf and args.lora:
        test_real_gguf(args.gguf, args.lora, args.q8)
    print("all ok")


if __name__ == "__main__":
    main()
