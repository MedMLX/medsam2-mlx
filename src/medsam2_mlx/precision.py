"""Precision tier helpers and weight casting for MedSAM2."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from medmlx_core.precision_tiers import (
    PRECISIONS,
    Precision,
    cast_visual_input,
    check_matmul_precision,
    copy_layer,
    parse_precision,
    precision_layers,
    request_precision,
)
from medmlx_core.typing import MlxRuntime

from medsam2_mlx._runtime import import_mlx

if TYPE_CHECKING:
    from mlx import nn as mlx_nn
    from mlx.core import array

    from medsam2_mlx._ops import Conv2d

# MLX Steel FlashAttention head dims that compute softmax in FP32 internally on BF16 inputs.
_METAL_SDPA_FP32_SOFTMAX_DIMS = frozenset({64, 96, 128})


def prepare_runtime(precision: Precision = "source-fp32") -> MlxRuntime:
    """Validate ``precision``, initialize Metal MLX with cache cap, and verify matmul mode."""
    parsed = parse_precision(precision)
    request_precision(parsed)
    mx = import_mlx()
    check_matmul_precision(parsed, mx)
    return mx


def convert_linear_precision(layer: mlx_nn.Linear, precision: Precision) -> mlx_nn.Linear:
    """Apply ``precision`` to an ``mlx.nn.Linear`` layer without changing parameter paths."""
    from medsam2_mlx._runtime import nn

    mx = import_mlx()
    parsed = parse_precision(precision)
    if parsed != "fast-bf16":
        if layer.weight.dtype != mx.float32:
            layer.weight = layer.weight.astype(mx.float32)
        if "bias" in layer.state and layer.bias.dtype != mx.float32:
            layer.bias = layer.bias.astype(mx.float32)
        return layer
    autocast_linear = cast("type[mlx_nn.Linear]", precision_layers(nn, mx=mx).linear)
    converted = layer if isinstance(layer, autocast_linear) else copy_layer(layer, autocast_linear)
    if converted.weight.dtype != mx.bfloat16:
        converted.weight = converted.weight.astype(mx.bfloat16)
    if "bias" in converted.state and converted.bias.dtype != mx.bfloat16:
        converted.bias = converted.bias.astype(mx.bfloat16)
    return converted


def convert_conv2d_precision(layer: Conv2d, precision: Precision) -> None:
    """Apply ``precision`` in place to a ``Conv2d`` layer and clear its NHWC weight cache."""
    mx = import_mlx()
    target = mx.bfloat16 if parse_precision(precision) == "fast-bf16" else mx.float32
    if layer.weight.dtype != target:
        layer.weight = layer.weight.astype(target)
    if layer.bias.dtype != target:
        layer.bias = layer.bias.astype(target)
    layer.invalidate_cache()


def weight_fingerprint(module: mlx_nn.Module) -> tuple[int, ...]:
    """Return a deterministic tuple of parameter array object IDs for compile-cache invalidation."""
    ids: list[int] = []
    stack: list[object] = [module.parameters()]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            mapping = cast("dict[str, object]", item)
            for key in sorted(mapping, reverse=True):
                stack.append(mapping[key])
        elif isinstance(item, list):
            for value in reversed(cast("list[object]", item)):
                stack.append(value)
        else:
            ids.append(id(item))
    return tuple(ids)


def sdpa_fp32_softmax(q: array, k: array, v: array, *, scale: float) -> array:
    """Scaled dot-product attention keeping softmax accumulation in FP32.

    For FP32 inputs, delegates directly to ``mx.fast.scaled_dot_product_attention``.
    For BF16 inputs, uses Metal Steel FlashAttention on head dimensions whose kernel
    accumulates softmax in FP32 (64, 96, 128), and falls back to BF16 QK^T/PV with
    ``mx.softmax(..., precise=True)`` on other head dimensions (e.g. 256 in memory
    attention or 16 in reduced test graphs).
    """
    mx = import_mlx()
    if q.dtype == mx.float32 or q.shape[-1] in _METAL_SDPA_FP32_SOFTMAX_DIMS:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    q_scaled = (q.astype(mx.float32) * scale).astype(q.dtype)
    scores = q_scaled @ mx.swapaxes(k, -1, -2)
    probs = mx.softmax(scores, axis=-1, precise=True)
    return probs @ v


__all__ = [
    "PRECISIONS",
    "Precision",
    "cast_visual_input",
    "check_matmul_precision",
    "convert_conv2d_precision",
    "convert_linear_precision",
    "parse_precision",
    "prepare_runtime",
    "request_precision",
    "sdpa_fp32_softmax",
    "weight_fingerprint",
]
