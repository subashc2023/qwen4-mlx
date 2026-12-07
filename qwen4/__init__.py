"""From-scratch MLX inference for Qwen4-35B-A3B."""

import mlx.core as mx

# Recent Apple GPUs multiply float32 matrices at about half precision unless told otherwise,
# (relative error ~8e-4 instead of ~2e-6), enough to change which experts a MoE router picks.
mx.config.update("MLX_ENABLE_TF32", 0)


def limit_memory(cache_gb: float = 16.0, fraction: float = 0.75) -> None:
    """Cap MLX's free-buffer cache and its memory guideline. (MLX keeps every buffer it frees, up to a limit that defaults
    to well into swap; buffers of ever-changing size, as in a growing context, then grow the process until the machine stalls.)"""
    total = mx.device_info()["memory_size"]
    mx.set_memory_limit(int(total * fraction))
    mx.set_cache_limit(int(cache_gb * 2**30))


limit_memory()
