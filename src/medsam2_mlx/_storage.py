"""Lossless native restoration of tagged host spatial-memory payloads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from medsam2_mlx._runtime import as_mx, import_mlx
from medsam2_mlx._types import MemoryTensor, PackedBFloat16

if TYPE_CHECKING:
    from mlx.core import array


def native_memory(value: MemoryTensor) -> array:
    """Restore BF16 bits or reuse/import an ordinary native/host memory tensor."""
    if isinstance(value, PackedBFloat16):
        mx = import_mlx()
        return mx.array(value.bits).view(mx.bfloat16)
    return as_mx(value)
