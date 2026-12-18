"""From-scratch MLX inference for Qwen4-35B-A3B."""

import mlx.core as mx

# Recent Apple GPUs multiply float32 matrices at about half precision unless told otherwise
# (relative error ~8e-4 instead of ~2e-6), enough to change which experts a MoE router picks.
def set_exact_matmul(exact: bool = True) -> None:
    mx.config.update("MLX_ENABLE_TF32", 0 if exact else 1)


set_exact_matmul(True)


def limit_memory(cache_gb: float = 16.0, fraction: float = 0.75) -> None:
    """Cap MLX's free-buffer cache and its memory guideline."""
    total = mx.device_info()["memory_size"]
    mx.set_memory_limit(int(total * fraction))
    mx.set_cache_limit(int(cache_gb * 2**30))


limit_memory()
