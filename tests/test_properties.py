"""Property tests for FP32 bit-pattern thresholding parity on Metal."""

from __future__ import annotations

from typing import cast

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from medsam2_mlx._ops import positive_fp32_mask
from medsam2_mlx._runtime import mx
from medsam2_mlx._types import BoolArray, HostArray

_BOUNDARY_INT32_BITS = st.sampled_from([
    0x00000000, -0x80000000,  # +0.0, -0.0
    0x00000001, 0x007FFFFF, -0x7FFFFFFF, -0x7F800001,  # subnormals
    0x00800000, -0x7F800000, 0x3F800000, -0x40800000,  # min normal, +-1.0
    0x7F7FFFFF, -0x00800001, 0x7F800000, -0x00800000,  # max finite, +-inf
    0x7F800001, 0x7FC00000, -0x007FFFFF, -0x00400000,  # NaNs
])
_ANY_INT32_BITS = st.one_of(_BOUNDARY_INT32_BITS, st.integers(-(2**31), 2**31 - 1))


@settings(max_examples=60)
@given(
    bits=hnp.arrays(
        np.int32,
        shape=st.tuples(st.integers(1, 3), st.integers(1, 8), st.integers(1, 8)),
        elements=_ANY_INT32_BITS,
    )
)
def test_positive_fp32_mask_bit_pattern_parity(bits: HostArray) -> None:
    """Match NumPy FP32 ``> 0`` bit-for-bit across all int32 bit patterns, subnormals included."""
    bits_u32 = np.asarray(bits, dtype=np.int32).view(np.uint32)
    with np.errstate(invalid="ignore"):
        expected = bits_u32.view(np.float32) > 0.0
    actual_mx = positive_fp32_mask(mx.array(bits_u32).view(mx.float32))
    mx.eval(actual_mx)
    actual = cast(BoolArray, np.asarray(actual_mx))
    assert actual.dtype == np.bool_
    assert actual.itemsize == 1
    np.testing.assert_array_equal(actual, expected)
