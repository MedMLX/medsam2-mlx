"""Property tests for prompt guards, FP32 bit thresholds, atomic publish, and uint16 labels."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import cast

import medmlx_core.weights as core_weights
import nibabel as _nib
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import output_targets, publish

from medsam2_mlx import medmlx
from medsam2_mlx._ops import positive_fp32_mask
from medsam2_mlx._runtime import mx
from medsam2_mlx._types import BoolArray, HostArray, NiftiRuntime, RunnerArguments

nib: NiftiRuntime = cast(NiftiRuntime, _nib)


@pytest.fixture(scope="module")
def tiny_nifti(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one minimal 2D NIfTI slice for ingress property tests."""
    path = tmp_path_factory.mktemp("prop-nifti") / "slice.nii.gz"
    image = nib.Nifti1Image(np.arange(16, dtype=np.uint8).reshape(4, 4), np.eye(4))
    nib.save(image, path)
    return path


def _forbid_weights(_model_id: str) -> Path:
    raise AssertionError("weights were requested before input validation finished")


# --- 007c85c: box + clear_old_points=False rejected before loading weights ------------


@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    obj_id=st.integers(1, 65535),
    box=st.tuples(*(st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False),) * 4),
    points=st.lists(
        st.tuples(
            st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False),
            st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False),
        ),
        max_size=3,
    ),
)
def test_box_keeping_old_points_rejected_before_weights(
    tmp_path: Path,
    tiny_nifti: Path,
    monkeypatch: pytest.MonkeyPatch,
    obj_id: int,
    box: tuple[float, float, float, float],
    points: list[tuple[float, float]],
) -> None:
    """Reject any box prompt with ``clear_old_points=False`` before requesting weights."""
    monkeypatch.setattr(core_weights, "weights_dir", _forbid_weights)
    entry: dict[str, object] = {
        "obj_id": obj_id,
        "box_xyxy_pixels": list(box),
        "clear_old_points": False,
    }
    if points:
        entry["points_xy_pixels"] = [list(pt) for pt in points]
        entry["point_labels"] = [1] * len(points)
    args = cast(
        RunnerArguments,
        {
            "image_path": tiny_nifti,
            "output_dir": tmp_path / "out",
            "prompts": [entry],
        },
    )
    with pytest.raises(InvalidInputError, match="clear_old_points"):
        medmlx.run(**args)


# --- fd4176e: int32/uint32 bit-pattern subnormal threshold parity ---------------------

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


# --- d481a85 / c5a6c43: atomic publish & rollback -------------------------------------


def _snapshot(directory: Path) -> dict[Path, tuple[str, bytes | str]]:
    state: dict[Path, tuple[str, bytes | str]] = {}
    for entry in sorted(directory.iterdir()):
        if entry.is_symlink():
            state[entry] = ("symlink", os.readlink(entry))
        elif entry.is_file():
            state[entry] = ("file", entry.read_bytes())
        else:
            state[entry] = ("other", "")
    return state


@settings(max_examples=50)
@given(
    prior_mask=st.one_of(st.none(), st.binary(min_size=1, max_size=32), st.just("symlink")),
    prior_preview=st.one_of(st.none(), st.binary(min_size=1, max_size=32), st.just("symlink")),
    write_preview=st.booleans(),
    new_mask=st.binary(min_size=1, max_size=64),
    new_preview=st.binary(min_size=1, max_size=64),
    fail_stage=st.sampled_from(["none", "write", "replace_mask", "replace_preview", "unlink"]),
)
def test_atomic_publish_commits_or_restores_exact_state(
    prior_mask: bytes | str | None,
    prior_preview: bytes | str | None,
    write_preview: bool,
    new_mask: bytes,
    new_preview: bytes,
    fail_stage: str,
) -> None:
    """Atomic publication either commits all targets/removals or restores pre-call state."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        out_dir = Path(tmp)
        mask_path = out_dir / medmlx.MASK_NAME
        preview_path = out_dir / medmlx.PREVIEW_NAME
        dangling_target = out_dir.parent / "missing-target"
        for path, spec in ((mask_path, prior_mask), (preview_path, prior_preview)):
            if spec == "symlink":
                path.symlink_to(dangling_target)
            elif isinstance(spec, bytes):
                path.write_bytes(spec)
        before = _snapshot(out_dir)

        writes: dict[Path, Callable[[Path], object]] = {
            mask_path: lambda p: p.write_bytes(new_mask),
        }
        if write_preview:
            writes[preview_path] = lambda p: p.write_bytes(new_preview)
        remove = () if write_preview else (preview_path,)

        real_replace = os.replace
        real_unlink = Path.unlink

        def guarded_replace(src: Path, dst: Path) -> None:
            if (fail_stage == "replace_mask" and Path(dst) == mask_path) or (
                fail_stage == "replace_preview" and Path(dst) == preview_path
            ):
                if ".medmlx-staging-" not in str(src):
                    raise OSError("injected replace failure")
                # Fail only on the forward commit, not during rollback.
                if "backup-" not in str(src):
                    raise OSError("injected replace failure")
            real_replace(src, dst)

        def guarded_unlink(self: Path, missing_ok: bool = False) -> None:
            if fail_stage == "unlink" and self == preview_path:
                raise OSError("injected unlink failure")
            real_unlink(self, missing_ok=missing_ok)

        if fail_stage == "write":
            writes[mask_path] = lambda _p: (_ for _ in ()).throw(OSError("injected write failure"))
        if fail_stage in {"replace_mask", "replace_preview"}:
            mp.setattr("medmlx_core.files.os.replace", guarded_replace)
        if fail_stage == "unlink":
            mp.setattr(Path, "unlink", guarded_unlink)

        will_fail = (
            fail_stage == "write"
            or fail_stage == "replace_mask"
            or (fail_stage == "replace_preview" and write_preview)
            or (fail_stage == "unlink" and not write_preview and prior_preview is not None)
        )
        if will_fail:
            with pytest.raises(OSError, match="injected"):
                publish(writes, remove=remove)
            assert _snapshot(out_dir) == before
        else:
            publish(writes, remove=remove)
            assert mask_path.read_bytes() == new_mask
            if write_preview:
                assert preview_path.read_bytes() == new_preview
            else:
                assert not preview_path.exists() and not preview_path.is_symlink()
        assert not list(out_dir.glob(".medmlx-staging-*"))


@settings(max_examples=30)
@given(is_symlink=st.booleans(), name=st.sampled_from([medmlx.MASK_NAME, medmlx.PREVIEW_NAME]))
def test_output_targets_rejects_existing_or_dangling_without_overwrite(
    is_symlink: bool, name: str
) -> None:
    """``output_targets(..., overwrite=False)`` rejects existing files and dangling symlinks."""
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        target = out_dir / name
        if is_symlink:
            target.symlink_to(out_dir / "missing")
        else:
            target.write_bytes(b"old")
        with pytest.raises(InvalidInputError, match="overwrite"):
            output_targets(
                out_dir, {"mask": medmlx.MASK_NAME, "preview": medmlx.PREVIEW_NAME}, overwrite=False
            )


# --- 9afc1c9: uint16 label range guard ------------------------------------------------


@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    bad_id=st.one_of(st.integers(-1_000_000, 0), st.integers(65536, 1_000_000)),
    via_prompts=st.booleans(),
)
def test_out_of_uint16_range_obj_id_rejected_before_weights(
    tmp_path: Path,
    tiny_nifti: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_id: int,
    via_prompts: bool,
) -> None:
    """Reject ``obj_id`` outside 1..65535 for both prompt styles before loading weights."""
    monkeypatch.setattr(core_weights, "weights_dir", _forbid_weights)
    args: dict[str, object] = {"image_path": tiny_nifti, "output_dir": tmp_path / "out"}
    if via_prompts:
        args["prompts"] = [{"obj_id": bad_id, "box_xyxy_pixels": [0, 0, 2, 2]}]
    else:
        args["obj_id"] = bad_id
        args["box_xyxy_pixels"] = [0, 0, 2, 2]
    with pytest.raises(InvalidInputError, match="uint16"):
        medmlx.run(**cast(RunnerArguments, args))


@settings(max_examples=50)
@given(
    obj_ids=st.lists(st.integers(1, 65535), min_size=1, max_size=5, unique=True),
    frame_idx=st.integers(0, 3),
    masks=st.data(),
)
def test_merge_result_preserves_exact_uint16_labels(
    obj_ids: list[int], frame_idx: int, masks: st.DataObject
) -> None:
    """Stamping valid ``obj_id`` values preserves exact uint16 labels without wraparound."""
    mask_stack = masks.draw(
        hnp.arrays(np.bool_, shape=(len(obj_ids), 4, 4))
    )
    volume = np.zeros((4, 4, 4), dtype=np.uint16)
    result = medmlx.MaskResult(
        frame_idx=frame_idx, obj_ids=tuple(obj_ids), masks=cast(BoolArray, mask_stack)
    )
    medmlx.merge_result(volume, result)
    expected = np.zeros((4, 4), dtype=np.uint16)
    for oid, m in zip(obj_ids, mask_stack, strict=True):
        expected[m] = oid
    np.testing.assert_array_equal(volume[frame_idx], expected)
    for other in range(4):
        if other != frame_idx:
            assert not volume[other].any()
