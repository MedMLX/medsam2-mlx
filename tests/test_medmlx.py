"""MedMLX runner: upstream-reference parity, weights admission and argument rejection.

References were recorded from the pinned upstream Torch implementation; the recorder
is not part of this repository.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

import medmlx_core.weights as core_weights
import nibabel as nib
import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import validate_outputs
from medmlx_core.testing import assert_provider_outputs
from nibabel.nifti1 import Nifti1Image
from nibabel.nifti2 import Nifti2Image
from PIL import Image

from medsam2_mlx import medmlx
from medsam2_mlx._inputs import load_frame_folder, read_nifti
from medsam2_mlx._types import (
    HostArray,
    NumericArray,
    PromptedRunArguments,
    RunnerArguments,
    RunnerPredictor,
    RunnerResult,
)
from tests.real_images import xray_planes
from tests.reference_cases import REFERENCE_PLATFORM, UPSTREAM_REVISION
from tests.runner_cases import (
    FAKE_RUNS,
    NETWORK_RUNS,
    VOLUMES,
    RunnerCase,
    prepare_inputs,
    reference_path,
    write_seeded_weights,
    write_volume,
)


def test_frame_folder_orders_numeric_stems_then_falls_back_to_names(tmp_path: Path) -> None:
    for index in (10, 2, 1):
        Image.new("L", (8, 8), color=index).save(tmp_path / f"{index}.jpg", quality=100)
    np.testing.assert_array_equal(load_frame_folder(tmp_path)[:, 0, 0], [1, 2, 10])

    (tmp_path / "2.jpg").rename(tmp_path / "frame.jpeg")
    np.testing.assert_array_equal(load_frame_folder(tmp_path)[:, 0, 0], [1, 10, 2])


@pytest.mark.parametrize("bounds", [[0], [0, True], [-1, 0], [2, 1], [1, 2]])
def test_slice_range_rejected_by_check_and_run(tmp_path: Path, bounds: list[int]) -> None:
    path = tmp_path / "scan.nii"
    nib.save(Nifti1Image(np.arange(192, dtype=np.uint8).reshape(8, 8, 3), np.eye(4)), path)
    with pytest.raises(InvalidInputError, match="slice_range"):
        medmlx.validate_arguments(image_path=path, box_xyxy_pixels=[1, 1, 5, 5], slice_range=bounds)
    with pytest.raises(InvalidInputError, match="slice_range"):
        medmlx.run(
            image_path=path, output_dir=tmp_path, box_xyxy_pixels=[1, 1, 5, 5], slice_range=bounds,
            weights_path=tmp_path,
        )


def test_output_cannot_replace_seed_mask(tmp_path: Path) -> None:
    scan = tmp_path / "scan.nii"
    seed = tmp_path / "mask.nii.gz"
    data = np.arange(64, dtype=np.uint8).reshape(8, 8, 1)
    nib.save(Nifti1Image(data, np.eye(4)), scan)
    nib.save(Nifti1Image((data > 32).astype(np.uint8), np.eye(4)), seed)
    with pytest.raises(InvalidInputError, match="replace input"):
        medmlx.run(
            image_path=scan, output_dir=tmp_path, prompt_mask_path=seed, overwrite=True,
            weights_path=tmp_path,
        )


@pytest.fixture(scope="module")
def reference() -> dict[str, HostArray]:
    """Load runner fixtures and verify their recorded source revision and platform."""
    with np.load(reference_path("runner_reference.npz"), allow_pickle=False) as data:
        assert data["recorded_platform"].item() == REFERENCE_PLATFORM
        assert data["upstream_revision"].item() == UPSTREAM_REVISION
        assert data["ct_source"].item() == "HCC-TACE-Seg HCC_063 contrast CT"
        assert data["xray_source"].item() == "Wikimedia Commons normal PA chest radiograph"
        return {key: data[key] for key in data.files}


def _arguments(run: RunnerCase, volume: Path, mask: Path | None) -> PromptedRunArguments:
    """Translate one runner case into run arguments; several objects go through ``prompts``."""
    prompt: dict[str, object] = {"frame_index": run["frame"], "obj_id": run.get("obj_id", 1)}
    if "box" in run:
        prompt["box_xyxy_pixels"] = list(run["box"])
    if "points_xy" in run:
        prompt["points_xy_pixels"] = [list(point) for point in run["points_xy"]]
        prompt["point_labels"] = list(run.get("point_labels", ()))
    if mask is not None:
        prompt["prompt_mask_path"] = str(mask)
    arguments: dict[str, object] = {"image_path": str(volume), "propagation": run["propagation"]}
    if "slice_range" in run:
        arguments["slice_range"] = list(run["slice_range"])
    extra = [
        {
            "frame_index": run["frame"],
            "obj_id": item["obj_id"],
            "box_xyxy_pixels": list(item["box"]),
        }
        for item in run.get("extra_objects", ())
    ]
    if extra:
        arguments["prompts"] = [prompt, *extra]
    else:
        arguments.update(prompt)
    return cast(PromptedRunArguments, arguments)


def _check_outputs(
    result: RunnerResult, volume: Path, output_dir: Path, expected: dict[str, HostArray]
) -> None:
    """Compare the written label volume and overlay with the recorded upstream case."""
    outputs = result["outputs"]
    roles = {"mask", "preview"} if expected["masks"].shape[0] == 1 else {"mask"}
    for path in outputs.values():
        assert Path(path).parent == output_dir.resolve()
    # The shared NIfTI mask fixture requires 3D. Compare both slices and volumes
    # to their original grids and recorded labels below.
    _, artifacts = assert_provider_outputs(result, roles=roles)
    assert artifacts["mask"]["kind"] == "label_map"
    assert artifacts["mask"]["coordinate_space"] == "image_physical"
    assert artifacts["mask"].get("grid_of") == "image_path"
    object_ids = result["details"]["object_ids"]
    assert artifacts["mask"].get("labels") == [
        {"value": value, "name": f"object {value}"} for value in object_ids
    ]
    assert ("preview" in artifacts) == ("preview" in outputs)
    source = nib.load(volume)
    labels = nib.load(outputs["mask"])
    assert isinstance(source, (Nifti1Image, Nifti2Image))
    assert isinstance(labels, (Nifti1Image, Nifti2Image))
    assert labels.shape == source.shape
    assert source.affine is not None and labels.affine is not None
    assert np.array_equal(labels.affine, source.affine)
    assert labels.get_data_dtype() == np.uint16
    data = np.asanyarray(labels.dataobj)
    assert data.dtype == np.uint16
    assert np.isin(data, [0, *object_ids]).all()
    # The upstream label volume is in SimpleITK (z, y, x) order.
    assert np.array_equal(data.T.reshape(expected["masks"].shape), expected["masks"])
    # The CT example's mask overlay; point prompts also draw markers, so skip those.
    if "preview" in outputs and not any(
        p["points_xy_pixels"] for p in result["details"]["prompts"]
    ):
        _, stack = medmlx.load_image_stack(volume)
        base = np.repeat(stack[0, :, :, None], 3, axis=2).astype(np.float32)
        selected = cast(NumericArray, expected["masks"])[0] > 0
        base[selected] = 0.5 * base[selected] + 0.5 * np.array([251, 252, 30])
        with Image.open(outputs["preview"]) as overlay:
            assert np.array_equal(np.asarray(overlay), np.clip(base, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("name", list(VOLUMES))
def test_nifti_stacks_match_upstream_ct_reader(
    tmp_path: Path, reference: dict[str, HostArray], name: str
) -> None:
    """Compare NIfTI stack loading with the recorded source reader."""
    _, stack = medmlx.load_image_stack(write_volume(tmp_path, name))
    expected = reference[f"stack/{name}"]
    assert stack.dtype == expected.dtype == np.uint8
    assert np.array_equal(stack, expected)


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize("dtype", [np.int32, np.float64])
def test_scaled_nifti_preserves_file_order_and_reader_rounding(
    tmp_path: Path, suffix: str, dtype: type[np.int32] | type[np.float64]
) -> None:
    """Check a partial final block and values outside float32's exact integer range."""
    path = tmp_path / f"scaled{suffix}"
    values = np.arange(17 * 256 * 257, dtype=dtype).reshape(17, 256, 257) + 2**24
    image = Nifti1Image(values, np.eye(4))
    image.header.set_slope_inter(0.75, -1.25)
    nib.save(image, path)
    out_type = np.float64 if dtype is np.float64 else np.float32
    expected = (values.astype(out_type).astype(np.float64) * 0.75 - 1.25).astype(out_type)

    _, actual = medmlx.read_nifti(path)

    np.testing.assert_array_equal(actual, expected.T, strict=True)


def test_short_gzip_payload_is_rejected(tmp_path: Path) -> None:
    """A valid gzip stream can still end in the middle of the voxel payload."""
    path = tmp_path / "short.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((3, 5, 7), dtype=np.int16), np.eye(4)), path)
    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes())[:-1]))
    with pytest.raises(InvalidInputError, match="Unreadable MedSAM2 NIfTI"):
        medmlx.read_nifti(path)


def test_swapped_float64_scaling_preserves_precision(tmp_path: Path) -> None:
    """Stored byte order must not affect the reader's float64 scaling."""
    path = tmp_path / "swapped.nii.gz"
    values = np.arange(24, dtype=np.float64).reshape(2, 3, 4) + 2**24
    header = nib.Nifti1Image(values, np.eye(4)).header.as_byteswapped()
    image = nib.Nifti1Image(values, np.eye(4), header)
    image.header.set_slope_inter(0.75, -1.25)
    nib.save(image, path)
    _, actual = medmlx.read_nifti(path)
    np.testing.assert_array_equal(actual, values.T * 0.75 - 1.25, strict=True)


@pytest.mark.parametrize("window", [None, (-200.0, 300.0)])
def test_gzip_checksum_is_required_after_last_voxel(
    tmp_path: Path, window: tuple[float, float] | None
) -> None:
    """Both the full and windowed readers must validate the compressed stream."""
    path = tmp_path / "damaged.nii.gz"
    values = np.zeros((256, 256, 5), dtype=np.int16)
    nib.save(nib.Nifti1Image(values, np.eye(4)), path)
    data = bytearray(path.read_bytes())
    data[-8] ^= 1
    path.write_bytes(data)
    with pytest.raises(InvalidInputError, match="Unreadable MedSAM2 NIfTI"):
        medmlx.load_image_stack(path, hu_window=window)


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("window", [(-8.0, 96.0), (-8.0, 280.0), (-900.0, 650.0), (480.0, 500.0)])
def test_windowed_gzip_preserves_one_scale(
    tmp_path: Path,
    dtype: type[np.int16] | type[np.uint16] | type[np.float32] | type[np.float64],
    window: tuple[float, float],
) -> None:
    """Cover early, late, absent and coincident extrema across multiple reads."""
    path = tmp_path / "windowed.nii.gz"
    values = np.linspace(-64, 300, 11 * 256 * 257, dtype=dtype).reshape(11, 256, 257)
    values[:, 0, 0] = 99.0
    nib.save(nib.Nifti1Image(values.T, np.eye(4)), path)
    expected = medmlx.ensure_uint8_stack(values, hu_window=window)

    _, actual = medmlx.load_image_stack(path, hu_window=window)

    np.testing.assert_array_equal(actual, expected, strict=True)


def test_windowed_gzip_checks_late_voxels_and_short_reads(tmp_path: Path) -> None:
    """The first block covers the window, but the last voxel is still required."""
    path = tmp_path / "trailing.nii.gz"
    values = np.zeros((5, 256, 257), dtype=np.float32)
    values[0, 0, :2] = (-300.0, 600.0)
    values[-1, -1, -1] = np.nan
    nib.save(nib.Nifti1Image(values.T, np.eye(4)), path)
    with pytest.raises(InvalidInputError, match="voxels must be finite"):
        medmlx.load_image_stack(path, hu_window=(-200.0, 300.0))

    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes())[:-1]))
    with pytest.raises(InvalidInputError, match="Unreadable MedSAM2 NIfTI"):
        medmlx.load_image_stack(path, hu_window=(-200.0, 300.0))


def test_integer_stack_preserves_narrow_intensity_window() -> None:
    """Normalize the present voxels when a finite window clips just above zero."""
    values = np.array([[0, 1]], dtype=np.int16)
    upper = float(np.nextafter(0.0, 1.0))

    stack = medmlx.ensure_uint8_stack(values, hu_window=(-1.0, upper))

    np.testing.assert_array_equal(stack, np.array([[[0, 255]]], dtype=np.uint8), strict=True)


def test_float_stack_uses_one_scale_across_slices() -> None:
    """Keep identical intensities equal when extrema lie in different slices."""
    values = np.linspace(-300, 600, 5 * 512**2, dtype=np.float32).reshape(5, 512, 512)
    values[:, 0, 0] = 1.25
    values.flags.writeable = False
    window = (-200.0, 300.0)
    clipped = np.clip(values, *window)
    expected = ((clipped + 200.0) / 500.0 * 255.0).astype(np.uint8)

    actual = medmlx.ensure_uint8_stack(values, hu_window=window)

    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_intensities_are_rejected_before_clipping(value: float) -> None:
    """A finite CT window must not hide invalid input voxels."""
    values = np.array([[0.0, value, 1.0]], dtype=np.float64)
    with pytest.raises(InvalidInputError, match="finite"):
        medmlx.ensure_uint8_stack(values, hu_window=(-200.0, 300.0))


def test_preprocessing_matches_upstream_ct(reference: dict[str, HostArray]) -> None:
    """Compare CT frame preprocessing with the recorded source result."""
    prepared = medmlx.prepare_medsam2_images(reference["stack/slice2d"])
    assert prepared.dtype == np.float32 and prepared.shape == (1, 3, 512, 512)
    assert np.array_equal(prepared, reference["prepared/slice2d"])


@pytest.fixture(scope="module")
def seeded_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write seeded small-network weights for runner comparisons."""
    folder = tmp_path_factory.mktemp("weights")
    write_seeded_weights(folder / medmlx.CHECKPOINT_NAME)
    return folder


@pytest.mark.parametrize("name", list(FAKE_RUNS) + list(NETWORK_RUNS))
@pytest.mark.parametrize("postprocessing", [False, True], ids=["raw", "post"])
def test_run_with_seeded_network_matches_upstream(
    tmp_path: Path,
    seeded_weights: Path,
    name: str,
    postprocessing: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare seeded runner results with recorded upstream cases."""
    fixture = reference_path("runner_run.npz")
    prefix = f"{'post' if postprocessing else 'raw'}/{name}/"
    with np.load(fixture, allow_pickle=False) as data:
        assert data["recorded_platform"].item() == REFERENCE_PLATFORM
        assert data["upstream_revision"].item() == UPSTREAM_REVISION
        assert data["ct_source"].item() == "HCC-TACE-Seg HCC_063 contrast CT"
        assert data["xray_source"].item() == "Wikimedia Commons normal PA chest radiograph"
        expected = {
            key.removeprefix(prefix): data[key] for key in data.files if key.startswith(prefix)
        }
    run = {**FAKE_RUNS, **NETWORK_RUNS}[name]
    volume, mask = prepare_inputs(tmp_path / "inputs", run)
    output_dir = tmp_path / "out"
    original = medmlx.mask_result
    observed: list[tuple[int, HostArray]] = []

    def capture(index: int, ids: Sequence[int], logits: HostArray) -> medmlx.MaskResult:
        """Record native predictor construction for the seeded runner."""
        observed.append((index, np.asarray(logits).copy()))
        return original(index, ids, logits)

    monkeypatch.setattr(medmlx, "mask_result", capture)
    result = medmlx.run(
        **_arguments(run, volume, mask),
        weights_path=seeded_weights,
        output_dir=output_dir,
        apply_postprocessing=postprocessing,
    )
    _check_outputs(result, volume, output_dir, expected)
    assert np.array_equal([index for index, _ in observed], expected["frame_order"])
    for (_, masks), scores in zip(observed, expected["logits"], strict=True):
        assert masks.dtype == np.bool_
        assert masks.itemsize == 1
        np.testing.assert_array_equal(masks[0], scores > 0)



def test_loaded_model_matches_upstream_across_images(
    tmp_path: Path, seeded_weights: Path
) -> None:
    """One loaded network reproduces several recorded upstream cases in turn."""
    names = ["ct3_box_both", "slice2d_points", "ct3_two_objects_forward"]
    with np.load(reference_path("runner_run.npz"), allow_pickle=False) as data:
        expected = {
            name: {
                key.removeprefix(f"post/{name}/"): data[key]
                for key in data.files
                if key.startswith(f"post/{name}/")
            }
            for name in names
        }
    with medmlx.load_model(weights_path=seeded_weights) as model:
        for name in names:
            run = NETWORK_RUNS[name]
            volume, mask = prepare_inputs(tmp_path / name, run)
            output_dir = tmp_path / name / "out"
            result = model.run(**_arguments(run, volume, mask), output_dir=output_dir)
            _check_outputs(result, volume, output_dir, expected[name])
    with pytest.raises(RuntimeError, match="closed"):
        model.run(image_path=tmp_path / names[0], output_dir=tmp_path / "again")

def test_multiframe_run_removes_prior_preview(
    tmp_path: Path, seeded_weights: Path
) -> None:
    run = FAKE_RUNS["both"]
    volume, mask = prepare_inputs(tmp_path / "inputs", run)
    output = tmp_path / "out"
    output.mkdir()
    overlay = output / medmlx.PREVIEW_NAME
    overlay.write_bytes(b"overlay from a prior single-frame run")

    result = medmlx.run(
        **_arguments(run, volume, mask),
        weights_path=seeded_weights, output_dir=output, overwrite=True,
    )

    assert set(result["outputs"]) == {"mask"}
    assert not overlay.exists()

    # An NPZ stack has no affine of its own, so its mask is in pixel space with no source grid.
    stack = tmp_path / "stack.npz"
    np.savez(stack, imgs=np.full((24, 24), 100, np.uint8))
    npz_result = medmlx.run(
        image_path=stack, box_xyxy_pixels=[2, 3, 20, 15],
        weights_path=seeded_weights, output_dir=tmp_path / "npz-out",
    )
    _, artifacts = validate_outputs(cast("dict[str, object]", npz_result))
    assert artifacts["mask"]["coordinate_space"] == "pixel"
    assert artifacts["mask"].get("grid_of") is None
    assert artifacts["mask"].get("labels") == [{"value": 1, "name": "object 1"}]
    assert artifacts["preview"]["kind"] == "preview"


def test_mask_grid_allows_float32_rounding_but_not_a_shift(tmp_path: Path) -> None:
    """A mask saved from a qform-only scan rounds its affine; a moved mask is rejected."""
    cos, sin = np.cos(0.2), np.sin(0.2)
    affine = np.array([
        [0.7 * cos, -0.7 * sin, 0, -123.4], [0.7 * sin, 0.7 * cos, 0, -98.7],
        [0, 0, 1.25, 45.6], [0, 0, 0, 1],
    ])
    scan = Nifti1Image(np.zeros((8, 8, 4), np.int16), affine)
    scan.set_qform(affine, code=1)
    scan.set_sform(None, code=0)
    nib.save(scan, tmp_path / "scan.nii.gz")
    source, _ = read_nifti(tmp_path / "scan.nii.gz")
    assert source.affine is not None
    seed = np.zeros((8, 8, 4), np.uint8)
    seed[2:5, 3:6, 1] = 1
    for name, shift_mm in (("aligned", 0.0), ("moved", 0.01)):
        grid = source.affine.copy()
        grid[0, 3] += shift_mm
        nib.save(Nifti1Image(seed, grid), tmp_path / f"{name}.nii.gz")
    aligned, _ = read_nifti(tmp_path / "aligned.nii.gz")
    assert aligned.affine is not None
    assert not np.array_equal(aligned.affine, source.affine)

    mask = medmlx.load_source_aligned_mask(
        tmp_path / "aligned.nii.gz", tmp_path / "scan.nii.gz", source, (4, 8, 8), 1
    )
    assert np.array_equal(mask, seed[..., 1].T)
    with pytest.raises(InvalidInputError, match="affine/grid does not match"):
        medmlx.load_source_aligned_mask(
            tmp_path / "moved.nii.gz", tmp_path / "scan.nii.gz", source, (4, 8, 8), 1
        )


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param("MedSAM2_CTLesion.pt", id="unconverted"),
        pytest.param("wrong.safetensors", id="wrong-keys"),
        pytest.param("corrupt.safetensors", id="corrupt"),
    ],
)
def test_mismatched_weights_raise_asset_not_ready(tmp_path: Path, weights: str) -> None:
    """Reject unconverted, corrupt or wrong-inventory weights as unavailable assets."""
    (tmp_path / "MedSAM2_CTLesion.pt").write_bytes(b"torch checkpoint")
    if weights == "wrong.safetensors":
        from medsam2_mlx._runtime import import_mlx

        mx = import_mlx()
        mx.save_safetensors(str(tmp_path / weights), {"x": mx.zeros((2,))})
    (tmp_path / "corrupt.safetensors").write_bytes(b"\x00" * 16)
    with pytest.raises(AssetNotReadyError):
        medmlx.run(
            image_path=write_volume(tmp_path, "slice2d"),
            weights_path=tmp_path,
            checkpoint_name=weights,
            output_dir=tmp_path / "out",
            box_xyxy_pixels=[2, 3, 20, 15],
        )


def test_checkpoint_name_checked_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse a checkpoint_name path or a nondefault name without weights_path before download."""
    def download(_model_id: str) -> Path:
        """Fail if the runner asks for weights before checking its arguments."""
        pytest.fail("weights were requested before the arguments were checked")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    volume = write_volume(tmp_path, "slice2d")
    with pytest.raises(InvalidInputError, match="checkpoint_name"):
        medmlx.run(
            image_path=volume,
            output_dir=tmp_path / "out",
            box_xyxy_pixels=[2, 3, 20, 15],
            checkpoint_name="sub/MedSAM2_latest.safetensors",
        )
    with pytest.raises(InvalidInputError, match="checkpoint_name"):
        medmlx.load_model(checkpoint_name="MedSAM2_latest.safetensors")


@pytest.mark.parametrize(
    "problem",
    [
        "bad-suffix",
        "out-of-range",
        "non-bool",
        "zero-stop",
        "existing-output",
        "dangling-output",
        "object-id-nonpositive",
        "object-id-overflow",
        "prompt-object-id-nonpositive",
        "prompt-object-id-overflow",
        "prompt-unknown-key",
        "prompt-box-keeps-points",
    ],
)
def test_invalid_arguments_are_rejected_before_downloading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Each category of bad argument fails before the weights are requested."""

    def download(_model_id: str) -> Path:
        """Fail if the runner asks for weights before checking its arguments."""
        pytest.fail("weights were requested before the arguments were checked")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    output = tmp_path / "out"
    arguments: dict[str, object] = {
        "image_path": write_volume(tmp_path, "slice2d"),
        "output_dir": output,
        "box_xyxy_pixels": [2, 3, 20, 15],
    }
    if problem == "bad-suffix":
        arguments["image_path"] = tmp_path / "slice.png"
        (tmp_path / "slice.png").write_text("not an image", encoding="utf-8")
    elif problem == "out-of-range":
        arguments["frame_index"] = 1
    elif problem == "non-bool":
        arguments["overwrite"] = "yes"
    elif problem == "zero-stop":
        arguments["stop_after_empty"] = 0
    elif problem == "object-id-nonpositive":
        arguments["obj_id"] = 0
    elif problem == "object-id-overflow":
        arguments["obj_id"] = 65536
    elif problem == "prompt-object-id-nonpositive":
        arguments.pop("box_xyxy_pixels")
        arguments["prompts"] = [{"obj_id": 0, "box_xyxy_pixels": [2, 3, 20, 15]}]
    elif problem == "prompt-object-id-overflow":
        arguments.pop("box_xyxy_pixels")
        arguments["prompts"] = [{"obj_id": 65536, "box_xyxy_pixels": [2, 3, 20, 15]}]
    elif problem == "prompt-unknown-key":
        # The pre-rename key; frame 0 is valid, so only the unknown-key check can reject it.
        arguments.pop("box_xyxy_pixels")
        arguments["prompts"] = [{"obj_id": 1, "frame_idx": 0, "box_xyxy_pixels": [2, 3, 20, 15]}]
    elif problem == "prompt-box-keeps-points":
        # The predictor rejects this pairing only after the weights load.
        arguments.pop("box_xyxy_pixels")
        arguments["prompts"] = [
            {"obj_id": 1, "box_xyxy_pixels": [2, 3, 20, 15], "clear_old_points": False}
        ]
    else:
        output.mkdir()
        mask_path = output / medmlx.MASK_NAME
        if problem == "dangling-output":
            mask_path.symlink_to(tmp_path / "missing.nii.gz")
        else:
            mask_path.write_bytes(b"previous")
    with pytest.raises(InvalidInputError):
        medmlx.run(**cast(RunnerArguments, arguments))


class _ScriptedPredictor:
    """Yields one-object masks whose foreground follows ``occupied``; counts frames produced."""

    def __init__(self, occupied: Sequence[bool]) -> None:
        """Store the per-frame foreground pattern."""
        self.occupied = occupied
        self.produced = 0

    def propagate_in_video(
        self,
        inference_state: None,
        start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None,
        reverse: bool = False,
    ) -> Iterator[tuple[int, list[int], HostArray]]:
        """Yield ``(frame, ids, logits)`` lazily, as the predictor's generator does."""
        for index, present in enumerate(self.occupied):
            self.produced += 1
            yield index, [1], np.full((1, 1, 2, 2), 1.0 if present else -1.0, np.float32)


@pytest.mark.parametrize(("stop", "produced"), [(None, 8), (2, 6), (3, 8)])
def test_stop_after_empty_ends_tracking_after_consecutive_empty_frames(
    stop: int | None, produced: int
) -> None:
    """Tracking stops after ``stop`` consecutive empty frames and computes no later frames."""
    predictor = _ScriptedPredictor([True, True, False, True, False, False, True, True])
    session = medmlx.Session(
        predictor=cast("RunnerPredictor[None]", predictor),
        inference_state=None,
        image_stack=(xray_planes((8, 2, 2)) * np.float32(255)).astype(np.uint8),
    )
    results = session.propagate(stop_after_empty=stop)
    assert predictor.produced == produced
    assert [result.frame_idx for result in results] == list(range(produced))


def test_uppercase_nifti_and_npz_spacing_validation(tmp_path: Path) -> None:
    """Case-insensitive NIfTI suffixes load; invalid or oversized NPZ spacing is rejected."""
    upper_path = tmp_path / "SCAN.NII.GZ"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 2), dtype=np.int16), np.eye(4)), upper_path)
    _, stack = medmlx.load_image_stack(upper_path)
    assert stack.shape == (2, 4, 4)

    for bad_spacing in (
        np.array([1.0, 1.0, 2.0, 3.0], dtype=np.float32),
        np.array([1.0, 0.0, 2.0], dtype=np.float32),
        np.array([1.0, float("nan"), 2.0], dtype=np.float32),
        np.array([True, True, True]),
    ):
        npz_path = tmp_path / "bad.npz"
        np.savez(npz_path, imgs=np.zeros((2, 4, 4), dtype=np.uint8), spacing=bad_spacing)
        with pytest.raises(InvalidInputError, match="spacing"):
            medmlx.load_npz_stack(npz_path)
