"""Input loading (NIfTI, RECIST NPZ, JPEG frames), intensity normalization, and overlays."""

from __future__ import annotations

import gzip
import math
import zlib
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, cast

import nibabel as nib
import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.geometry import same_grid
from nibabel.arrayproxy import ArrayProxy
from nibabel.filebasedimages import ImageFileError
from nibabel.nifti1 import Nifti1Image
from nibabel.nifti2 import Nifti2Image
from nibabel.spatialimages import HeaderDataError

from medsam2_mlx._types import BoolArray, HostArray, NumericArray
from medsam2_mlx.request import MedSAM2Prompt

type NiftiImage = Nifti1Image | Nifti2Image

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime
    from mlx.core import array
    from PIL.Image import Image as PILImage

_BLOCK_VOXELS = 1 << 18
FRAME_SUFFIXES = (".jpg", ".jpeg")


def is_nifti(path: Path) -> bool:
    """Recognize .nii or .nii.gz input path suffixes."""
    return path.name.lower().endswith(".nii.gz") or path.suffix.lower() == ".nii"


@contextmanager
def _nifti_source(path: Path) -> Generator[NiftiImage]:
    try:
        loaded = nib.load(path)
        if not isinstance(loaded, (Nifti1Image, Nifti2Image)):
            raise InvalidInputError(f"Unreadable MedSAM2 NIfTI {path}: unsupported NIfTI format")
        if loaded.get_data_dtype().kind == "V":
            raise InvalidInputError(f"MedSAM2 NIfTI voxels must be real scalars: {path}")
        yield loaded
    except InvalidInputError:
        raise
    except (
        OSError,
        EOFError,
        ValueError,
        zlib.error,
        ImageFileError,
        HeaderDataError,
    ) as error:
        raise InvalidInputError(f"Unreadable MedSAM2 NIfTI {path}: {error}") from error


@contextmanager
def _gzip_voxels(path: Path, offset: int) -> Generator[gzip.GzipFile]:
    with gzip.open(path, "rb") as stream:
        stream.seek(offset)
        yield stream
        # Reading exactly the voxel count can leave the gzip checksum unchecked.
        while stream.read(1 << 16):
            pass


def _read_block(stream: gzip.GzipFile, raw: NumericArray) -> NumericArray:
    # GzipFile.readinto can allocate a temporary the size of the entire request.
    data = memoryview(raw.T).cast("B")
    chunk_bytes = 1 << 20
    for offset in range(0, len(data), chunk_bytes):
        chunk = data[offset : offset + chunk_bytes]
        if stream.readinto(chunk) != len(chunk):
            raise EOFError("Incomplete NIfTI voxel data")
    return raw


def _windowed_stack(
    path: Path, image: NiftiImage, window: tuple[float, float]
) -> HostArray:
    """Overlap decompression and scaling for unscaled CT."""
    size = prod(image.shape)
    dtype = image.get_data_dtype()
    integer = dtype.kind in "iu"
    table: HostArray | None = None
    block_size = _BLOCK_VOXELS
    output = np.empty(size, np.uint8)
    pending: list[NumericArray] = []
    low, high = np.inf, -np.inf
    written = 0
    if not isinstance(image.dataobj, ArrayProxy):
        raise InvalidInputError(f"MedSAM2 NIfTI must be backed by a voxel array: {path}")
    with (
        _gzip_voxels(path, image.dataobj.offset) as stream,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        def allocate(length: int) -> NumericArray:
            return cast(NumericArray, np.empty(length, dtype=dtype))

        read = pool.submit(_read_block, stream, allocate(min(size, block_size)))
        for start in range(0, size, block_size):
            block = read.result()
            remaining = size - start - block.size
            if remaining:
                read = pool.submit(_read_block, stream, allocate(min(remaining, block_size)))
            if not integer and not np.isfinite(block).all():
                raise InvalidInputError(f"MedSAM2 NIfTI voxels must be finite: {path}")
            pending.append(block)
            # Until both window endpoints occur, a later slice can still change
            # the global scale. Afterwards each new block can be written at once.
            if (low, high) != window:
                ends = np.clip(np.array([block.min(), block.max()], dtype=dtype), *window)
                low, high = min(low, float(ends[0])), max(high, float(ends[1]))
                if remaining and (low, high) != window:
                    continue
                if integer and high > low:
                    table = _intensity_table(block.dtype, window, low, high)
            for values in pending:
                target = output[written : written + values.size]
                if high <= low:
                    target.fill(0)
                elif table is not None:
                    target[:] = table[values.view(np.dtype(f"u{dtype.itemsize}"))]
                else:
                    target[:] = _scale_to_uint8(np.clip(values, *window), low, high)
                written += values.size
            pending.clear()
    return output.reshape(image.shape[::-1])


def read_nifti(path: Path) -> tuple[NiftiImage, NumericArray]:
    """Load a NIfTI image with SimpleITK-compatible scaling for finite real voxels.

    Unlike SimpleITK's replacement of non-finite stored floats with zero, this
    rejects them. It applies ``scl_slope``/``scl_inter`` in double precision to values
    cast to float32 (float64 for float64 files) and returns that type; unscaled data
    keep their stored type. The array is transposed to SimpleITK's ``(z, y, x)`` order
    (a 2D image becomes ``(y, x)``). The voxel grid is not reoriented.

    Raises:
        InvalidInputError: The file is unreadable or contains complex or non-finite voxels.
        MissingDependencyError: nibabel is not installed.
    """
    with _nifti_source(path) as image:
        return image, _voxel_values(path, image)


def _voxel_values(path: Path, image: NiftiImage) -> NumericArray:
    proxy = image.dataobj
    if not isinstance(proxy, ArrayProxy):
        raise InvalidInputError(f"MedSAM2 NIfTI must be backed by a voxel array: {path}")
    if path.suffix.lower() == ".gz" and all(image.shape):
        raw = cast(NumericArray, np.empty(image.shape, dtype=image.get_data_dtype(), order="F"))
        with _gzip_voxels(path, proxy.offset) as stream:
            _read_block(stream, raw)
    else:
        raw = cast(NumericArray, np.asanyarray(proxy.get_unscaled()))
    slope, intercept = float(proxy.slope), float(proxy.inter)
    if np.iscomplexobj(raw):
        raise InvalidInputError(f"MedSAM2 NIfTI voxels must be real: {path}")
    if raw.dtype.kind not in "iub" and not np.isfinite(raw).all():
        raise InvalidInputError(f"MedSAM2 NIfTI voxels must be finite: {path}")
    if slope == 1.0 and intercept == 0.0:
        values = raw
    else:
        float_type = np.float64 if raw.dtype.type is np.float64 else np.float32
        source = raw.ravel(order="F")
        scaled = np.empty(source.size, dtype=float_type)
        # Preserve the reader's two casts, without two volume-sized intermediates.
        with np.errstate(over="ignore", invalid="ignore"):
            block_size = 1 << 20
            for start in range(0, source.size, block_size):
                section = slice(start, start + block_size)
                block = source[section].astype(float_type, copy=False).astype(np.float64)
                block *= slope
                block += intercept
                scaled[section] = block
        values = scaled.reshape(raw.shape, order="F")
        if not np.isfinite(values).all():
            raise InvalidInputError(f"MedSAM2 NIfTI scaling produced non-finite voxels: {path}")
    return values.T


def load_image_stack(
    path: Path, *, hu_window: tuple[float, float] | None = None
) -> tuple[NiftiImage, HostArray]:
    """Load a NIfTI volume or slice as its image and a uint8 ``(D, H, W)`` stack."""
    if not path.is_file():
        raise InvalidInputError(f"Missing MedSAM2 input: {path}")
    if not is_nifti(path):
        raise InvalidInputError(f"MedSAM2 input must be a NIfTI (.nii/.nii.gz) volume: {path}")
    with _nifti_source(path) as image:
        dtype = image.get_data_dtype()
        if (
            hu_window is not None
            and path.suffix.lower() == ".gz"
            and len(image.shape) == 3
            and prod(image.shape) > _BLOCK_VOXELS
            and (dtype.kind == "f" or (dtype.kind in "iu" and dtype.itemsize <= 2))
            and isinstance(image.dataobj, ArrayProxy)
            and image.dataobj.slope == 1.0
            and image.dataobj.inter == 0.0
        ):
            return image, _windowed_stack(path, image, hu_window)
        values = _voxel_values(path, image)
    return image, ensure_uint8_stack(values, hu_window=hu_window)


def load_npz_stack(path: Path) -> tuple[HostArray, tuple[float, float, float] | None]:
    """Load the pinned RECIST NPZ contract's ``imgs`` stack, in ``[0, 256)``."""
    if not path.is_file():
        raise InvalidInputError(f"Missing MedSAM2 input: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            if "imgs" not in data.files:
                raise InvalidInputError(f"MedSAM2 NPZ input {path} is missing an 'imgs' array")
            stack = np.asarray(data["imgs"])
            raw_spacing = np.asarray(data["spacing"]) if "spacing" in data.files else None
    except (OSError, EOFError, ValueError) as error:
        raise InvalidInputError(f"Unreadable MedSAM2 NPZ {path}: {error}") from error
    spacing: tuple[float, float, float] | None = None
    if raw_spacing is not None:
        if raw_spacing.dtype.kind not in "iuf" or raw_spacing.size != 3:
            raise InvalidInputError(f"MedSAM2 NPZ 'spacing' must have 3 values: {path}")
        values = [float(value) for value in raw_spacing.reshape(-1)]
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise InvalidInputError(
                f"MedSAM2 NPZ 'spacing' must contain 3 finite positive values: {path}"
            )
        spacing = (values[0], values[1], values[2])
    if stack.ndim == 2:
        stack = stack[None, :, :]
    elif stack.ndim != 3:
        raise InvalidInputError("MedSAM2 NPZ 'imgs' must be a 2D grayscale image or D,H,W stack")
    if not stack.size:
        raise InvalidInputError("MedSAM2 NPZ 'imgs' must be nonempty")
    if not np.isfinite(stack).all():
        raise InvalidInputError("MedSAM2 NPZ 'imgs' must contain only finite values")
    if float(np.min(stack)) < 0.0 or float(np.max(stack)) >= 256.0:
        raise InvalidInputError(
            "MedSAM2 NPZ 'imgs' must already be in [0, 256), as upstream's RECIST NPZ "
            f"contract requires: {path}"
        )
    return np.clip(np.round(stack), 0, 255).astype(np.uint8), spacing


def load_frame_folder(path: Path) -> HostArray:
    """Load a sorted ``.jpg``/``.jpeg`` directory as a grayscale uint8 ``(D, H, W)`` stack."""
    if not path.is_dir():
        raise InvalidInputError(f"Missing MedSAM2 input: {path}")
    from PIL import Image

    frame_paths = sorted(
        entry
        for entry in path.iterdir()
        if entry.is_file() and entry.suffix.lower() in FRAME_SUFFIXES
    )
    if not frame_paths:
        raise InvalidInputError(f"MedSAM2 frame folder has no .jpg/.jpeg frames: {path}")
    # Stable sort keeps a deterministic name tie-breaker for e.g. 01.jpg and 1.jpg.
    if all(entry.stem.isdecimal() for entry in frame_paths):
        frame_paths.sort(key=lambda entry: int(entry.stem))
    frames: list[HostArray] = []
    shape: tuple[int, int] | None = None
    for frame_path in frame_paths:
        try:
            with Image.open(frame_path) as handle:
                frame = np.asarray(handle.convert("L"), dtype=np.uint8)
        except OSError as error:
            raise InvalidInputError(f"Unreadable MedSAM2 frame {frame_path}: {error}") from error
        if shape is None:
            shape = frame.shape
        elif frame.shape != shape:
            raise InvalidInputError(
                f"MedSAM2 frame folder has mismatched frame sizes {shape} and {frame.shape}: {path}"
            )
        frames.append(frame)
    return np.stack(frames, axis=0)


def placeholder_source(
    stack: HostArray, *, spacing: tuple[float, float, float] | None
) -> NiftiImage:
    """Build a synthetic NIfTI image so non-NIfTI inputs reuse the NIfTI output writer."""
    affine = np.eye(4, dtype=np.float64) if spacing is None else np.diag([*spacing, 1.0])
    return Nifti1Image(stack.T, affine)


def ensure_uint8_stack(
    images: NumericArray, *, hu_window: tuple[float, float] | None = None
) -> HostArray:
    """Normalize a grayscale slice or volume to a uint8 ``(D, H, W)`` stack."""
    array = np.asarray(images)
    if array.ndim == 2:
        stack = array[None, :, :]
    elif array.ndim == 3:
        stack = array
    else:
        raise InvalidInputError("MedSAM2 images must be a 2D grayscale image or D,H,W stack")
    stack = np.asarray(stack)
    if not stack.size:
        raise InvalidInputError("MedSAM2 image stack must be nonempty")
    if np.iscomplexobj(stack):
        raise InvalidInputError("MedSAM2 image stack must contain real values")
    # Clipping is monotone, so the clipped extrema set one scale for the entire volume.
    ends = np.array([np.min(stack), np.max(stack)], dtype=stack.dtype)
    if not np.isfinite(ends).all():
        raise InvalidInputError("MedSAM2 image stack must contain only finite values")
    if hu_window is not None:
        ends = np.clip(ends, *hu_window)
    low, high = float(ends[0]), float(ends[1])
    if high <= low:
        return np.zeros(stack.shape, dtype=np.uint8)
    if stack.dtype.kind in "iu" and stack.dtype.itemsize <= 2:
        table = _intensity_table(stack.dtype, hu_window, low, high)
        return table[stack.view(np.dtype(f"u{stack.dtype.itemsize}"))]

    # Limit temporary floating-point arrays to one million voxels or one large slice.
    depth = max(1, (1 << 20) // (stack.shape[1] * stack.shape[2]))
    result = np.empty(stack.shape, dtype=np.uint8)
    for first in range(0, len(stack), depth):
        section = stack[first : first + depth]
        if hu_window is not None:
            section = np.clip(section, *hu_window)
        result[first : first + depth] = _scale_to_uint8(section, low, high)
    return result


def _scale_to_uint8(values: NumericArray, low: float, high: float) -> HostArray:
    """Min-max scale ``values`` from ``[low, high]`` (``low < high``) to truncated uint8."""
    span = high - low
    if not np.isfinite(span):
        raise InvalidInputError("MedSAM2 intensity range is too large to normalize")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        normalized = values - low
        normalized /= span
    if not np.isfinite(normalized).all():
        raise InvalidInputError("MedSAM2 intensity normalization overflowed")
    normalized *= 255.0
    np.clip(normalized, 0, 255, out=normalized)
    return normalized.astype(np.uint8)


def _intensity_table(
    dtype: np.dtype[np.number],
    hu_window: tuple[float, float] | None,
    low: float,
    high: float,
) -> HostArray:
    """Index by the raw bits of an 8- or 16-bit integer, preserving float64 scaling."""
    unsigned = np.dtype(f"u{dtype.itemsize}")
    values = np.arange(1 << (8 * dtype.itemsize), dtype=unsigned).view(dtype)
    if hu_window is not None:
        values = np.clip(np.clip(values, *hu_window), low, high)
    return _scale_to_uint8(values, low, high)


@cache
def _normalization_table() -> HostArray:
    # Retain upstream's float64 arithmetic with float32 mean/std, then round once.
    """Precompute ImageNet-normalized float32 values for each uint8 intensity."""
    pixels = np.arange(256, dtype=np.float64)[None, :] / 255.0
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32)[:, None]
    std = np.array((0.229, 0.224, 0.225), dtype=np.float32)[:, None]
    return ((pixels - mean) / std).astype(np.float32)


def prepare_medsam2_images(stack: HostArray) -> HostArray:
    """Preprocess a uint8 ``(D, H, W)`` stack into ``(D, 3, 512, 512)`` float32 frames."""
    prepared = np.empty((len(stack), 3, 512, 512), dtype=np.float32)
    for index, frame in enumerate(stack):
        _prepare_frame(frame, out=prepared[index])
    return prepared


def _prepare_frame(frame: HostArray, *, out: HostArray) -> None:
    """Write one uint8 ``(H, W)`` slice into ``out`` as in ``prepare_medsam2_images``."""
    from PIL import Image

    image = Image.fromarray(frame.astype(np.uint8))
    if image.size != (512, 512):
        image = image.resize((512, 512), resample=Image.Resampling.BICUBIC)
    # Uint8 indices are already in range; clip avoids take's exception buffer.
    np.take(_normalization_table(), np.asarray(image), axis=1, out=out, mode="clip")


class PreparedStack:
    """Lazy ``PreparedVideoFrames`` over a uint8 ``(D, H, W)`` stack."""

    def __init__(self, stack: HostArray) -> None:
        """Wrap the uint8 slice stack without copying it."""
        self._stack = stack

    def __len__(self) -> int:
        """Return the number of slices."""
        return len(self._stack)

    def __getitem__(self, index: int, /) -> HostArray:
        """Return slice ``index`` as a finite FP32 (3, 512, 512) model input."""
        prepared = np.empty((3, 512, 512), dtype=np.float32)
        _prepare_frame(self._stack[index], out=prepared)
        return prepared

    def _mlx_frame(self, index: int, mx: MlxRuntime) -> array:
        """Resize on host as uint8 and normalize via a cached (3, 256) Metal LUT."""
        from PIL import Image

        image = Image.fromarray(self._stack[index].astype(np.uint8))
        if image.size != (512, 512):
            image = image.resize((512, 512), resample=Image.Resampling.BICUBIC)
        pixels = mx.array(np.asarray(image, dtype=np.uint8))
        return _mlx_normalization_table(mx)[:, pixels][None]


@cache
def _mlx_normalization_table(mx: MlxRuntime) -> array:
    """Cache the (3, 256) float32 ImageNet normalization table on Metal."""
    table = mx.array(_normalization_table(), dtype=mx.float32)
    mx.eval(table)
    return table


def load_source_aligned_mask(
    mask_path: Path, input_path: Path, source: NiftiImage, shape: tuple[int, ...], frame_idx: int
) -> HostArray:
    """Load a binary NIfTI mask on the input grid whose voxels lie on the seed slice."""
    if not mask_path.is_file():
        raise InvalidInputError(f"Missing MedSAM2 input: {mask_path}")
    if not is_nifti(mask_path):
        raise InvalidInputError(
            "MedSAM2 prompt_mask_path must be a source-aligned NIfTI (.nii/.nii.gz) mask"
        )
    if not is_nifti(input_path):
        raise InvalidInputError("NIfTI mask prompts require a NIfTI input volume")
    mask_image, mask = read_nifti(mask_path)
    if mask.ndim == 2 and len(source.shape) == 2:
        # Match the singleton slice axis added to a 2D input by ensure_uint8_stack.
        mask = mask[None]
    if mask.shape != shape:
        raise InvalidInputError(
            f"MedSAM2 mask shape {mask.shape} does not match source shape {shape}"
        )
    # Saving a qform source's mask rounds its affine to float32, so compare within 1e-5.
    if mask_image.affine is None or source.affine is None or not same_grid(
        mask.shape, np.asarray(mask_image.affine, dtype=np.float64),
        shape, np.asarray(source.affine, dtype=np.float64), atol_mm=1e-5,
    ):
        raise InvalidInputError("MedSAM2 mask affine/grid does not match the source NIfTI volume")
    if not np.all(np.isin(mask, (0, 1))):
        raise InvalidInputError("MedSAM2 mask must be binary with values 0 and 1")
    if np.any(mask[:frame_idx]) or np.any(mask[frame_idx + 1 :]):
        raise InvalidInputError("MedSAM2 mask must contain nonzero voxels only on the seed slice")
    if not np.any(mask[frame_idx]):
        raise InvalidInputError("MedSAM2 mask seed slice must be nonempty")
    return mask[frame_idx].astype(bool, copy=True)


def pil_from_uint8(image: HostArray) -> PILImage:
    """Convert the supplied array to an 8-bit grayscale PIL image."""
    from PIL import Image

    return Image.fromarray(image.astype(np.uint8)).convert("L")


def save_overlay(
    image: PILImage, mask: BoolArray, prompts: Sequence[MedSAM2Prompt], path: Path
) -> None:
    """Save a yellow mask overlay with optional point prompt markers."""
    from PIL import Image

    base = np.asarray(image.convert("RGB")).astype(np.float32)
    overlay = base.copy()
    overlay[mask] = overlay[mask] * 0.5 + np.asarray([251.0, 252.0, 30.0], dtype=np.float64) * 0.5
    output = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    if any(prompt.points_xy for prompt in prompts):
        from PIL import ImageDraw

        width, height = output.size
        draw = ImageDraw.Draw(output)
        for prompt in prompts:
            scale_x, scale_y = (
                (1.0, 1.0) if prompt.normalize_coords else (float(width), float(height))
            )
            for point, label in zip(prompt.points_xy, prompt.point_labels, strict=True):
                x, y = point[0] * scale_x, point[1] * scale_y
                color = (80, 255, 120) if label > 0 else (255, 220, 60)
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=(0, 0, 0))
    output.save(path)
