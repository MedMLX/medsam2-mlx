"""Small network-operation parity against independent CPU Torch behavior."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest

from medsam2_mlx._ops import (
    Conv2d,
    fill_small_holes_fp32,
    interpolate_bilinear,
    positive_fp32_mask,
)
from medsam2_mlx._runtime import mx
from medsam2_mlx._types import BoolArray
from medsam2_mlx.mlx_model import resize_mask
from tests.real_images import xray_planes
from tests.reference_types import FloatArray, TorchRuntime

if TYPE_CHECKING:
    from mlx.core import array
    from torch import Tensor


def test_positive_fp32_mask_matches_numpy_including_subnormals() -> None:
    """Preserve NumPy foreground decisions for FP32 boundary bit patterns on Metal."""
    bits = np.array(
        [
            0x00000000, 0x80000000,  # Signed zeros.
            0x00000001, 0x007FFFFF, 0x80000001, 0x807FFFFF,  # Subnormals.
            0x00800000, 0x80800000, 0x3F800000, 0xBF800000,
            0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
            0x7F800001, 0xFF800001, 0x7FC00000, 0xFFC00000,  # NaNs.
        ],
        dtype=np.uint32,
    )
    values = bits.view(np.float32)
    # Transfer integer bits so constructing the test input cannot flush subnormals.
    actual = cast(BoolArray, np.asarray(positive_fp32_mask(mx.array(bits).view(mx.float32))))
    with np.errstate(invalid="ignore"):
        expected = values > 0.0
    assert actual.dtype == np.bool_
    assert actual.itemsize == 1
    np.testing.assert_array_equal(actual, expected)


class TorchConvolution(Protocol):
    def conv2d(self, input: Tensor, weight: Tensor, bias: Tensor, *, padding: int) -> Tensor:
        """Apply the Torch oracle convolution with the requested padding."""
        ...


@pytest.mark.parametrize("padding", [0, 1])
def test_pointwise_convolution_padding_matches_torch(padding: int) -> None:
    """Compare pointwise convolution with and without padding to Torch."""
    torch = cast(TorchRuntime, pytest.importorskip("torch"))
    functional = cast(TorchConvolution, torch.nn.functional)
    image = xray_planes((1, 2, 2, 2))
    weights = np.array([[[[2]], [[-1]]], [[[1]], [[3]]]], dtype=np.float32)
    bias = np.array([0.5, -0.5], dtype=np.float32)
    expected = functional.conv2d(
        torch.from_numpy(image), torch.from_numpy(weights), torch.from_numpy(bias), padding=padding
    ).numpy()
    convolution = Conv2d(2, 2, 1, padding=padding)
    convolution.weight = mx.array(weights)
    convolution.bias = mx.array(bias)
    actual = convolution(mx.array(image))
    mx.eval(actual)
    np.testing.assert_allclose(cast(FloatArray, np.asarray(actual)), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("shape", "target", "dtype"),
    [
        ((2, 3, 13, 17), (31, 29), np.float32),
        ((2, 3, 13, 17), (5, 8), np.float32),
        ((1, 2, 1, 7), (11, 3), np.float32),
        ((1, 2, 9, 1), (3, 15), np.float32),
        ((1, 2, 1, 1), (7, 5), np.float32),
        ((1, 2, 9, 7), (1, 1), np.float32),
        ((1, 2, 9, 7), (9, 7), np.float32),
        ((2, 3, 4, 5, 7), (11, 3), np.float32),
        ((13, 17), (31, 29), np.float32),
        # Low-precision mask values retain the existing FP32 coefficient promotion.
        ((1, 2, 7, 9), (17, 11), np.float16),
        ((1, 2, 9, 7), (9, 7), np.float16),
    ],
)
def test_bilinear_geometry_and_strided_planes_match_torch(
    shape: tuple[int, ...], target: tuple[int, int], dtype: type[np.floating]
) -> None:
    """Cover half-pixel boundaries, singleton axes, FP16 input and independently resized planes."""
    torch = cast(TorchRuntime, pytest.importorskip("torch"))
    image = xray_planes(shape).astype(dtype)
    source = torch.nn.functional.interpolate(
        torch.from_numpy(image.astype(np.float32).reshape(-1, 1, *shape[-2:])),
        size=target, mode="bilinear", align_corners=False, antialias=False,
    ).numpy().reshape(*shape[:-2], *target)
    # The model hands interpolation views as well as dense arrays. Transpose a
    # materialized reverse-layout copy so the kernel must handle a strided input.
    axes = (*range(len(shape) - 2), len(shape) - 1, len(shape) - 2)
    value = mx.transpose(mx.array(image.swapaxes(-1, -2).copy()), axes)
    actual = interpolate_bilinear(value, target)
    mx.eval(actual)
    assert actual.dtype == mx.float32
    np.testing.assert_allclose(
        cast(FloatArray, np.asarray(actual)), source, atol=3e-6, rtol=2e-6,
    )


@pytest.mark.parametrize("shape,target", [((1, 1, 13, 17), (31, 29)), ((1, 1, 64, 64), (16, 16))])
def test_mask_antialias_resize_matches_torch(
    shape: tuple[int, ...], target: tuple[int, int]
) -> None:
    """Compare antialiased mask resizing with the Torch reference."""
    torch = cast(TorchRuntime, pytest.importorskip("torch"))
    image = xray_planes(shape)
    source = torch.nn.functional.interpolate(
        torch.from_numpy(image), size=target, mode="bilinear", align_corners=False, antialias=True
    ).numpy()
    result = resize_mask(mx.array(image), target, antialias=True)
    mx.eval(result)
    np.testing.assert_allclose(cast(FloatArray, np.asarray(result)), source, atol=2e-6, rtol=2e-6)


def _reference_fill_small_holes(scores: FloatArray, max_area: int) -> FloatArray:
    """Reference 8-connected background hole fill (score <= 0) matching fill_small_holes_fp32."""
    out = scores.copy()
    flat = out.reshape(-1, scores.shape[-2], scores.shape[-1])
    height, width = scores.shape[-2:]
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for plane in flat:
        visited = np.zeros((height, width), dtype=np.bool_)
        for r0 in range(height):
            for c0 in range(width):
                if visited[r0, c0] or not (plane[r0, c0] <= 0.0):
                    continue
                queue: deque[tuple[int, int]] = deque([(r0, c0)])
                visited[r0, c0] = True
                component: list[tuple[int, int]] = []
                while queue:
                    r, c = queue.popleft()
                    component.append((r, c))
                    for dr, dc in neighbors:
                        nr, nc = r + dr, c + dc
                        if (
                            0 <= nr < height
                            and 0 <= nc < width
                            and not visited[nr, nc]
                            and plane[nr, nc] <= 0.0
                        ):
                            visited[nr, nc] = True
                            queue.append((nr, nc))
                if len(component) <= max_area:
                    for r, c in component:
                        plane[r, c] = np.float32(0.1)
    return out


@pytest.mark.parametrize("max_area", [1, 3, 4])
def test_fill_small_holes_fp32_matches_reference_across_strided_and_special_planes(
    max_area: int,
) -> None:
    """Direct Metal hole-fill test covering 8-connectivity, max_area, strides, and NaNs."""
    plane0 = np.full((6, 6), 1.0, dtype=np.float32)
    plane0[1, 1] = 0.0
    plane0[2, 2] = -0.0  # Diagonal 8-connected pair of area 2.
    plane0[4, 3:5] = -2.0
    plane0[3, 4] = -1e-40  # Negative subnormal inside 3-cell hole.
    plane1 = np.full((6, 6), 2.0, dtype=np.float32)
    plane1[1:3, 1:3] = 0.0  # 2x2 block = area 4.
    plane1[0, 5] = np.nan
    plane1[5, 0] = -np.inf
    planes = np.stack([plane0, plane1], axis=0)[None]
    # Strided view (transposed HW, then restored via transpose on MLX side).
    value = mx.transpose(mx.array(planes.swapaxes(-1, -2).copy()), (0, 1, 3, 2))
    actual = cast(FloatArray, np.asarray(fill_small_holes_fp32(value, max_area)))
    expected = _reference_fill_small_holes(planes, max_area)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[valid], expected[valid])


def test_conv2d_caches_nhwc_transpose_and_invalidates_on_weight_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conv2d.nhwc avoids re-transposing unchanged weights and keeps parameters clean."""
    from medsam2_mlx import _ops

    conv = Conv2d(4, 6, kernel_size=3, padding=1)
    assert set(conv.parameters()) == {"weight", "bias"}

    transposes = 0
    real_transpose = cast("Callable[[array, tuple[int, ...]], array]", _ops.mx.transpose)

    def spy_transpose(arr: array, axes: tuple[int, ...]) -> array:
        nonlocal transposes
        transposes += 1
        return real_transpose(arr, axes)

    monkeypatch.setattr(_ops.mx, "transpose", spy_transpose)
    x = mx.ones((1, 8, 8, 4), dtype=mx.float32)
    y1 = conv.nhwc(x)
    y2 = conv.nhwc(x)
    mx.eval(y1, y2)
    assert transposes == 1
    arr1 = cast(FloatArray, np.asarray(y1))
    arr2 = cast(FloatArray, np.asarray(y2))
    np.testing.assert_allclose(arr1, arr2, atol=1e-6)

    conv.weight = mx.ones_like(conv.weight) * 0.25
    y3 = conv.nhwc(x)
    mx.eval(y3)
    assert transposes == 2
    arr3 = cast(FloatArray, np.asarray(y3))
    assert not np.allclose(arr1, arr3)
