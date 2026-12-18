"""From-scratch MLX inference for Qwen4-35B-A3B."""

from __future__ import annotations

_MLX_READY = False


def _apply_exact_matmul(exact: bool) -> None:
    import mlx.core as mx

    mx.config.update("MLX_ENABLE_TF32", 0 if exact else 1)


def _apply_limit_memory(cache_gb: float, fraction: float) -> None:
    import mlx.core as mx

    total = mx.device_info()["memory_size"]
    mx.set_memory_limit(int(total * fraction))
    mx.set_cache_limit(int(cache_gb * 2**30))


def init_mlx() -> None:
    """Apply MLX exact-matmul and memory-limit guardrails once on first MLX import."""
    global _MLX_READY
    if _MLX_READY:
        return
    _MLX_READY = True
    _apply_exact_matmul(True)
    _apply_limit_memory(16.0, 0.75)


# Recent Apple GPUs multiply float32 matrices at about half precision unless told otherwise
# (relative error ~8e-4 instead of ~2e-6), enough to change which experts a MoE router picks.
def set_exact_matmul(exact: bool = True) -> None:
    init_mlx()
    _apply_exact_matmul(exact)


def limit_memory(cache_gb: float = 16.0, fraction: float = 0.75) -> None:
    """Cap MLX's free-buffer cache and its memory guideline."""
    init_mlx()
    _apply_limit_memory(cache_gb, fraction)


__all__ = ["init_mlx", "limit_memory", "set_exact_matmul"]
