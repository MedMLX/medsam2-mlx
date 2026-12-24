"""MedMLX declaration and runner for upstream MedSAM2 prompted segmentation.

Frames follow the pinned CT example's bicubic RGB resize and ImageNet normalization.
Prompt and propagation calls follow SAM2VideoPredictorNPZ; each propagation direction
starts from an independently seeded state. NIfTI outputs retain the source grid;
NPZ and frame-folder inputs use a synthetic grid.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MedmlxError,
    ModelExecutionError,
)
from medmlx_core.files import PathLike, output_targets, publish
from medmlx_core.outputs import Artifact, artifact
from medmlx_core.prompts import medsam2_prompt_payload
from medmlx_core.volumes import save_nifti
from medmlx_core.weights import weights_file, weights_revision
from nibabel.nifti2 import Nifti2Image

from medsam2_mlx._inputs import (
    FRAME_SUFFIXES,
    NiftiImage,
    PreparedStack,
    ensure_uint8_stack,
    is_nifti,
    load_frame_folder,
    load_image_stack,
    load_npz_stack,
    load_source_aligned_mask,
    pil_from_uint8,
    placeholder_source,
    prepare_medsam2_images,
    read_nifti,
    save_overlay,
)
from medsam2_mlx._types import (
    BoolArray,
    HostArray,
    NumericArray,
    RunnerPredictor,
    RunnerResult,
    SessionState,
)
from medsam2_mlx.precision import Precision, parse_precision, prepare_runtime
from medsam2_mlx.request import MedSAM2Prompt, MedSAM2RuntimeConfig

if TYPE_CHECKING:
    from medsam2_mlx.sam2_base import MedSAM2Model

__all__ = [
    "CHECKPOINT_NAME",
    "MASK_NAME",
    "MODEL",
    "PREVIEW_NAME",
    "PROPAGATION_MODES",
    "LoadedMedSAM2",
    "MaskResult",
    "Session",
    "create_session",
    "direction_limit",
    "ensure_uint8_stack",
    "load_frame_folder",
    "load_image_stack",
    "load_model",
    "load_npz_stack",
    "load_source_aligned_mask",
    "mask_result",
    "merge_result",
    "prepare_medsam2_images",
    "read_nifti",
    "run",
    "run_prompted_session",
    "save_overlay",
    "validate_slice_range",
]

MODEL: ModelDeclaration = {
    "id": "medsam2",
    "label": "MedSAM2",
    "task": "segmentation",
    "run": "medsam2_mlx.medmlx:run",
    "validate_arguments": "medsam2_mlx.medmlx:validate_arguments",
    "cohort": "medsam2_mlx.medmlx:load_model",
    # Measured MLX peak for one box tracked through 21 slices of a 512x512x147 CT.
    "peak_memory_gb": 1.3,
    "summary": (
        "Box-, point- or mask-prompted segmentation of NIfTI slices or volumes, "
        "RECIST NPZ stacks or JPEG frame folders, with optional forward and/or "
        "reverse propagation."
    ),
    "example_arguments": {
        "image_path": "ct.nii.gz",
        "output_dir": "medsam2_out",
        "box_xyxy_pixels": [100, 120, 180, 200],
        "frame_index": 50,
    },
}

MASK_NAME = "mask.nii.gz"
PREVIEW_NAME = "preview.png"
CHECKPOINT_NAME = "MedSAM2_CTLesion.safetensors"
PROPAGATION_MODES = ("none", "forward", "reverse", "both")
_WEIGHTS_HINT = (
    "Omit weights_path to download MedMLX/medsam2-ct-lesion-mlx, or pass a folder with a "
    "MedSAM2 safetensors checkpoint from https://huggingface.co/MedMLX/medsam2-mlx."
)
_PROMPT_ENTRY_KEYS = frozenset({
    "obj_id", "frame_index", "box_xyxy_pixels", "points_xy_pixels", "point_labels",
    "prompt_mask_path", "clear_old_points", "normalize_coords",
})


# --- Sessions & propagation ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MaskResult:
    """Boolean ``(num_objects, height, width)`` masks for one frame."""

    frame_idx: int
    obj_ids: tuple[int, ...]
    masks: BoolArray


def mask_result(frame_idx: int, obj_ids: Sequence[int], mask_logits: HostArray) -> MaskResult:
    """Accept Boolean predictor masks directly or threshold host logits at zero."""
    values = np.asarray(mask_logits)
    masks = (
        cast(BoolArray, values)
        if values.dtype == np.bool_
        else cast(NumericArray, values) > 0.0
    )
    if masks.ndim == 4:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks[None]
    return MaskResult(
        frame_idx=int(frame_idx),
        obj_ids=tuple(int(value) for value in obj_ids),
        masks=masks,
    )


@dataclass(slots=True)
class Session[StateT]:
    """A predictor's inference state over one uint8 ``(D, H, W)`` stack."""

    predictor: RunnerPredictor[StateT]
    inference_state: StateT
    image_stack: HostArray

    @property
    def num_frames(self) -> int:
        """Return the number of slices in the session stack."""
        return int(self.image_stack.shape[0])

    @property
    def height(self) -> int:
        """Return the height of an original session slice."""
        return int(self.image_stack.shape[1])

    @property
    def width(self) -> int:
        """Return the width of an original session slice."""
        return int(self.image_stack.shape[2])

    def add_prompt(self, prompt: MedSAM2Prompt) -> MaskResult:
        """Send a prompt to the predictor (mask prompts alone, otherwise box and/or points)."""
        if prompt.mask is not None:
            frame_idx, obj_ids, mask_logits = self.predictor.add_new_mask(
                self.inference_state,
                frame_idx=prompt.frame_idx,
                obj_id=prompt.obj_id,
                mask=prompt.mask,
            )
        else:
            frame_idx, obj_ids, mask_logits = self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=prompt.frame_idx,
                obj_id=prompt.obj_id,
                points=np.asarray(prompt.points_xy, dtype=np.float32) if prompt.points_xy else None,
                labels=np.asarray(prompt.point_labels, dtype=np.int32)
                if prompt.point_labels
                else None,
                box=np.asarray(prompt.box_xyxy, dtype=np.float32)
                if prompt.box_xyxy is not None
                else None,
                clear_old_points=prompt.clear_old_points,
                normalize_coords=prompt.normalize_coords,
            )
        return mask_result(frame_idx, obj_ids, mask_logits)

    def propagate(
        self,
        *,
        start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None,
        reverse: bool = False,
        stop_after_empty: int | None = None,
    ) -> list[MaskResult]:
        """Propagate from the prompted frames and return every yielded frame's masks."""
        return list(
            _iter_propagation(
                self,
                start_frame_idx=start_frame_idx,
                max_frame_num_to_track=max_frame_num_to_track,
                reverse=reverse,
                stop_after_empty=stop_after_empty,
            )
        )


def _iter_propagation[StateT](
    session: Session[StateT],
    *,
    start_frame_idx: int | None,
    max_frame_num_to_track: int | None,
    reverse: bool,
    stop_after_empty: int | None,
) -> Iterator[MaskResult]:
    """Yield completed host masks without retaining a direction's results."""
    empty_run = 0
    frames = session.predictor.propagate_in_video(
        session.inference_state,
        start_frame_idx=start_frame_idx,
        max_frame_num_to_track=max_frame_num_to_track,
        reverse=reverse,
    )
    for frame_idx, obj_ids, mask_logits in frames:
        result = mask_result(frame_idx, obj_ids, mask_logits)
        empty_run = 0 if result.masks.any() else empty_run + 1
        yield result
        if stop_after_empty is not None and empty_run >= stop_after_empty:
            break


def create_session[StateT](
    stack: HostArray, predictor: RunnerPredictor[StateT], runtime: MedSAM2RuntimeConfig
) -> Session[StateT]:
    """Initialize the upstream-compatible predictor state over lazily preprocessed frames."""
    inference_state = predictor.init_state(
        PreparedStack(stack),
        int(stack.shape[1]),
        int(stack.shape[2]),
        offload_video_to_cpu=True,
        offload_state_to_cpu=runtime.offload_state_to_cpu,
    )
    return Session(predictor=predictor, inference_state=inference_state, image_stack=stack)


def run_prompted_session[StateT](
    session: Session[StateT],
    *,
    prompt_tuple: tuple[MedSAM2Prompt, ...],
    propagation: Literal["none", "forward", "reverse", "both"],
    max_frame_num_to_track: int | None,
    slice_range: tuple[int, int] | None,
    stop_after_empty: int | None = None,
) -> HostArray:
    """Seed the prompts, propagate, and merge results into one uint16 label volume."""
    mask_volume = np.zeros(session.image_stack.shape, dtype=np.uint16)
    for prompt in prompt_tuple:
        merge_result(mask_volume, session.add_prompt(prompt), slice_range=slice_range)
    start_frame_idx = prompt_tuple[0].frame_idx
    directions = (
        (False, True) if propagation == "both"
        else (False,) if propagation == "forward"
        else (True,) if propagation == "reverse"
        else ()
    )
    for index, reverse in enumerate(directions):
        if index > 0:
            session.predictor.reset_state(session.inference_state)
            for prompt in prompt_tuple:
                session.add_prompt(prompt)
        limit = direction_limit(
            max_frame_num_to_track, slice_range, start_frame_idx, reverse=reverse
        )
        for result in _iter_propagation(
            session,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=limit,
            reverse=reverse,
            stop_after_empty=stop_after_empty,
        ):
            merge_result(mask_volume, result, slice_range=slice_range)
    return mask_volume


def merge_result(
    mask_volume: HostArray, result: MaskResult, *, slice_range: tuple[int, int] | None = None
) -> None:
    """Stamp each object's mask into the uint16 ``(D, H, W)`` label volume."""
    if result.frame_idx < 0 or result.frame_idx >= mask_volume.shape[0]:
        raise ModelExecutionError(f"MedSAM2 result frame out of range: {result.frame_idx}")
    if slice_range is not None and not (slice_range[0] <= result.frame_idx <= slice_range[1]):
        return
    for obj_id, mask in zip(result.obj_ids, result.masks, strict=True):
        mask_volume[result.frame_idx][mask] = int(obj_id)


def validate_slice_range(
    slice_range: tuple[int, int] | None, prompts: tuple[MedSAM2Prompt, ...], depth: int
) -> None:
    """Require prompt frames within the volume and an ordered ``slice_range`` containing them."""
    if any(prompt.frame_idx < 0 or prompt.frame_idx >= depth for prompt in prompts):
        raise InvalidInputError(f"MedSAM2 prompt frame must be within [0, {depth - 1}]")
    if slice_range is None:
        return
    if len(slice_range) != 2:
        raise InvalidInputError("MedSAM2 slice_range must contain exactly (start, end)")
    start, end = slice_range
    if any(type(value) is not int for value in slice_range):
        raise InvalidInputError("MedSAM2 slice_range values must be integer indices")
    if start < 0 or end >= depth or start > end:
        raise InvalidInputError(f"MedSAM2 slice_range must be within [0, {depth - 1}] and ordered")
    if not prompts:
        raise InvalidInputError("MedSAM2 slice_range requires a prompt")
    if any(prompt.frame_idx < start or prompt.frame_idx > end for prompt in prompts):
        raise InvalidInputError("MedSAM2 slice_range must include every prompt frame")


def direction_limit(
    requested: int | None,
    slice_range: tuple[int, int] | None,
    start_frame_idx: int,
    *,
    reverse: bool,
) -> int | None:
    """Frames to track from ``start_frame_idx`` so propagation stops at the ``slice_range`` end."""
    if slice_range is None:
        return requested
    bounded = start_frame_idx - slice_range[0] if reverse else slice_range[1] - start_frame_idx
    return bounded if requested is None else min(requested, bounded)


# --- Runner validation & orchestration -----------------------------------------------


def _require_distinct_outputs(outputs: Sequence[Path], inputs: Sequence[Path]) -> None:
    """Keep source images, prompt masks and weights intact when replacing outputs."""
    if any(
        output.resolve() == source.resolve()
        or (output.exists() and source.exists() and output.samefile(source))
        for output in outputs
        for source in inputs
    ):
        raise InvalidInputError("MedSAM2 outputs must differ from input images, masks and weights")


def _build_predictor(
    runtime: MedSAM2RuntimeConfig, weights: Path, network: MedSAM2Model | None = None
) -> RunnerPredictor[SessionState]:
    """Build the ``sam2.1_hiera_t512`` MLX predictor around ``network`` or ``weights``."""
    from medsam2_mlx.mlx_predictor import build_predictor

    try:
        return build_predictor(
            runtime,
            weights=weights,
            model=network,
            retain_history=False,
            _binary_output=True,
            _prefetch_host_frames=True,
        )
    except (InvalidInputError, OSError, RuntimeError, ValueError) as error:
        raise _weights_error(weights, error) from error


def _load_network(
    weights: Path, apply_postprocessing: bool, precision: Precision
) -> MedSAM2Model:
    """Load converted weights into the ``sam2.1_hiera_t512`` MLX network."""
    from medsam2_mlx.mlx_weights import load_network

    try:
        return load_network(
            weights, apply_postprocessing=apply_postprocessing, precision=precision
        )
    except (InvalidInputError, OSError, RuntimeError, ValueError) as error:
        raise _weights_error(weights, error) from error


def _weights_error(weights: Path, error: Exception) -> AssetNotReadyError:
    """Describe weights that do not load into the pinned graph."""
    return AssetNotReadyError(
        f"MedSAM2 MLX weights {weights} do not match the pinned sam2.1_hiera_t512 "
        f"graph: {error}",
        reason=f"incompatible {weights}",
        hint=_WEIGHTS_HINT,
    )


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise InvalidInputError(f"MedSAM2 {name} must be true or false, got {value!r}")
    return value


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidInputError(f"MedSAM2 {name} must be an integer, got {value!r}")
    return value


def _finite_floats(name: str, value: object, *, length: int | None = None) -> tuple[float, ...]:
    """Parse a fixed-length finite sequence of numeric values (rejecting bools/strings)."""
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise InvalidInputError(f"MedSAM2 {name} must be a sequence of numbers")
    items = cast(Sequence[object], value)
    if length is not None and len(items) != length:
        raise InvalidInputError(f"MedSAM2 {name} must contain exactly {length} values")
    if any(isinstance(item, bool) or not isinstance(item, int | float) for item in items):
        raise InvalidInputError(f"MedSAM2 {name} values must be numbers")
    nums = tuple(float(cast(float, item)) for item in items)
    if not all(np.isfinite(nums)):
        raise InvalidInputError(f"MedSAM2 {name} values must be finite")
    return nums


def _box(value: object) -> tuple[float, float, float, float]:
    return cast(
        tuple[float, float, float, float], _finite_floats("box_xyxy_pixels", value, length=4)
    )


def _slice_range(value: object) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise InvalidInputError("MedSAM2 slice_range must contain exactly (start, end)")
    return cast(tuple[int, int], tuple(cast(Sequence[object], value)))


def _hu_window(value: object) -> tuple[float, float] | None:
    if value is None:
        return None
    lower, upper = _finite_floats("hu_window", value, length=2)
    if lower >= upper:
        raise InvalidInputError("MedSAM2 hu_window must have lower < upper")
    return (lower, upper)


def _points(value: object) -> tuple[tuple[float, float], ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise InvalidInputError("MedSAM2 points_xy_pixels must be a sequence of [x, y] pairs")
    return tuple(
        cast(tuple[float, float], _finite_floats("point coordinates", item, length=2))
        for item in cast(Sequence[object], value)
    )


def _point_labels(value: object) -> tuple[int, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise InvalidInputError("MedSAM2 point_labels must be a sequence of integers")
    return tuple(_require_int("point_labels", item) for item in cast(Sequence[object], value))


@dataclass(frozen=True, slots=True)
class _PromptRequest:
    """One parsed object prompt, before its optional seed mask is loaded."""

    frame_idx: int
    obj_id: int
    box: tuple[float, float, float, float] | None
    points_xy: tuple[tuple[float, float], ...]
    point_labels: tuple[int, ...]
    prompt_mask_path: Path | None
    clear_old_points: bool
    normalize_coords: bool


def _parse_prompt_path(value: object, *, resolve: bool, label: str) -> Path | None:
    """Validate an optional prompt mask path, resolving it only when executing."""
    if value is None:
        return None
    if not isinstance(value, str | Path):
        raise InvalidInputError(f"MedSAM2 {label} must be a path")
    path = Path(value)
    return path.expanduser().resolve() if resolve else path


def _parse_prompt_entry(
    entry: Mapping[str, object], *, default_frame_idx: int, resolve_paths: bool = True
) -> _PromptRequest:
    """Validate one ``prompts`` mapping; ``obj_id`` is required and ``frame_index`` defaults."""
    unknown = sorted(set(entry) - _PROMPT_ENTRY_KEYS)
    if unknown:
        raise InvalidInputError(
            f"MedSAM2 prompts entry has unknown keys {unknown}; "
            f"allowed keys are {sorted(_PROMPT_ENTRY_KEYS)}"
        )
    frame_idx = _require_int("frame_index", entry.get("frame_index", default_frame_idx))
    if "obj_id" not in entry:
        raise InvalidInputError("MedSAM2 each prompts entry requires obj_id")
    obj_id = _require_int("obj_id", entry["obj_id"])
    raw_box = entry.get("box_xyxy_pixels")
    box = None if raw_box is None else _box(raw_box)
    raw_points = entry.get("points_xy_pixels")
    points_xy = () if raw_points is None else _points(raw_points)
    raw_labels = entry.get("point_labels")
    point_labels = () if raw_labels is None else _point_labels(raw_labels)
    prompt_mask_path = _parse_prompt_path(
        entry.get("prompt_mask_path"),
        resolve=resolve_paths,
        label="prompts entry prompt_mask_path",
    )
    if prompt_mask_path is not None and (box is not None or points_xy):
        raise InvalidInputError(
            "MedSAM2 prompts entry prompt_mask_path cannot combine with "
            "box_xyxy_pixels/points_xy_pixels"
        )
    clear_old_points = _require_bool("clear_old_points", entry.get("clear_old_points", True))
    if box is not None and not clear_old_points:
        raise InvalidInputError(
            "MedSAM2 prompts entry box_xyxy_pixels requires clear_old_points=true"
        )
    normalize_coords = _require_bool("normalize_coords", entry.get("normalize_coords", True))
    return _PromptRequest(
        frame_idx=frame_idx,
        obj_id=obj_id,
        box=box,
        points_xy=points_xy,
        point_labels=point_labels,
        prompt_mask_path=prompt_mask_path,
        clear_old_points=clear_old_points,
        normalize_coords=normalize_coords,
    )


def _load_source(
    source_path: Path,
    window: tuple[float, float] | None,
    outputs: tuple[Path, Path],
) -> tuple[NiftiImage, HostArray]:
    """Load NIfTI, RECIST NPZ, or JPEG-folder inputs into a uint8 stack and NIfTI header."""
    if source_path.is_dir():
        if window is not None:
            raise InvalidInputError(
                "MedSAM2 hu_window applies only to NIfTI input, not a frame folder"
            )
        _require_distinct_outputs(
            outputs,
            tuple(
                entry
                for entry in source_path.iterdir()
                if entry.is_file() and entry.suffix.lower() in FRAME_SUFFIXES
            ),
        )
        stack = load_frame_folder(source_path)
        return placeholder_source(stack, spacing=None), stack
    if source_path.suffix.lower() == ".npz":
        if window is not None:
            raise InvalidInputError(
                "MedSAM2 hu_window does not apply to NPZ input already scaled to [0, 255]"
            )
        stack, spacing = load_npz_stack(source_path)
        return placeholder_source(stack, spacing=spacing), stack
    if is_nifti(source_path):
        return load_image_stack(source_path, hu_window=window)
    raise InvalidInputError(
        "MedSAM2 input must be a NIfTI (.nii/.nii.gz) volume, an .npz RECIST "
        f"stack, or a directory of .jpg/.jpeg frames: {source_path}"
    )


def _parse_requests(
    *,
    prompts: Sequence[Mapping[str, object]] | None,
    box_xyxy_pixels: Sequence[float] | None,
    points_xy_pixels: Sequence[Sequence[float]] | None,
    point_labels: Sequence[int] | None,
    prompt_mask_path: str | Path | None,
    frame_index: int,
    obj_id: int,
    resolve_paths: bool = True,
) -> list[_PromptRequest]:
    """Parse either the multi-object ``prompts`` sequence or single-object prompt arguments."""
    if prompts is not None:
        if (
            box_xyxy_pixels is not None
            or points_xy_pixels is not None
            or point_labels is not None
            or prompt_mask_path is not None
            or frame_index != 0
            or obj_id != 1
        ):
            raise InvalidInputError(
                "MedSAM2 prompts replaces box_xyxy_pixels/points_xy_pixels/point_labels/"
                "prompt_mask_path/frame_index/obj_id; use only one prompt style"
            )
        raw_prompts = cast(object, prompts)
        if isinstance(raw_prompts, str | bytes) or not isinstance(raw_prompts, Sequence):
            raise InvalidInputError("MedSAM2 prompts must be a sequence of prompt mappings")
        entries = cast(Sequence[object], raw_prompts)
        if not entries:
            raise InvalidInputError("MedSAM2 prompts must not be empty")
        parsed: list[_PromptRequest] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise InvalidInputError("MedSAM2 each prompts entry must be a mapping")
            parsed.append(
                _parse_prompt_entry(
                    cast(Mapping[str, object], entry),
                    default_frame_idx=0,
                    resolve_paths=resolve_paths,
                )
            )
        return parsed
    if prompt_mask_path is not None and (
        box_xyxy_pixels is not None or points_xy_pixels is not None
    ):
        raise InvalidInputError(
            "MedSAM2 prompt_mask_path cannot combine with box_xyxy_pixels/points_xy_pixels"
        )
    if prompt_mask_path is None and box_xyxy_pixels is None and points_xy_pixels is None:
        raise InvalidInputError(
            "MedSAM2 requires one of box_xyxy_pixels, points_xy_pixels and point_labels, "
            "or prompt_mask_path"
        )
    return [
        _PromptRequest(
            frame_idx=_require_int("frame_index", frame_index),
            obj_id=_require_int("obj_id", obj_id),
            box=None if box_xyxy_pixels is None else _box(box_xyxy_pixels),
            points_xy=() if points_xy_pixels is None else _points(points_xy_pixels),
            point_labels=() if point_labels is None else _point_labels(point_labels),
            prompt_mask_path=_parse_prompt_path(
                prompt_mask_path, resolve=resolve_paths, label="prompt_mask_path"
            ),
            clear_old_points=True,
            normalize_coords=True,
        )
    ]


def _validate_request_group(
    requests: list[_PromptRequest],
    *,
    propagation: Literal["none", "forward", "reverse", "both"],
) -> list[int]:
    """Validate object ID bounds/uniqueness and shared frame index when propagating."""
    object_ids = [request.obj_id for request in requests]
    if any(not 1 <= item_id <= 65535 for item_id in object_ids):
        raise InvalidInputError("MedSAM2 output obj_id values must fit in uint16 (1..65535)")
    if len(set(object_ids)) != len(object_ids):
        raise InvalidInputError("MedSAM2 prompts obj_id values must be unique")
    if propagation != "none" and len({request.frame_idx for request in requests}) > 1:
        raise InvalidInputError(
            "MedSAM2 propagation requires every prompt to share the same frame_index"
        )
    return object_ids


def _build_prompts(
    requests: list[_PromptRequest],
    *,
    source_path: Path,
    source: NiftiImage,
    stack_shape: tuple[int, ...],
    propagation: Literal["none", "forward", "reverse", "both"],
    requested_range: tuple[int, int] | None,
) -> tuple[tuple[MedSAM2Prompt, ...], list[int], Path | None]:
    """Validate object IDs, frame indices, and optional seed masks."""
    object_ids = _validate_request_group(requests, propagation=propagation)
    prompt_list: list[MedSAM2Prompt] = []
    single_prompt_mask_path: Path | None = None
    for request in requests:
        if request.frame_idx < 0 or request.frame_idx >= stack_shape[0]:
            raise InvalidInputError(
                f"MedSAM2 prompt frame must be within [0, {stack_shape[0] - 1}]"
            )
        mask = None
        if request.prompt_mask_path is not None:
            mask = load_source_aligned_mask(
                request.prompt_mask_path, source_path, source, stack_shape, request.frame_idx
            )
            if len(requests) == 1:
                single_prompt_mask_path = request.prompt_mask_path
        prompt_list.append(
            MedSAM2Prompt(
                box_xyxy=request.box,
                points_xy=request.points_xy,
                point_labels=request.point_labels,
                mask=mask,
                frame_idx=request.frame_idx,
                obj_id=request.obj_id,
                clear_old_points=request.clear_old_points,
                normalize_coords=request.normalize_coords,
            )
        )
    prompt_tuple = tuple(prompt_list)
    validate_slice_range(requested_range, prompt_tuple, stack_shape[0])
    return prompt_tuple, object_ids, single_prompt_mask_path


def run(
    *,
    image_path: PathLike,
    weights_path: PathLike | None = None,
    checkpoint_name: str = CHECKPOINT_NAME,
    output_dir: PathLike,
    box_xyxy_pixels: Sequence[float] | None = None,
    points_xy_pixels: Sequence[Sequence[float]] | None = None,
    point_labels: Sequence[int] | None = None,
    prompt_mask_path: str | Path | None = None,
    frame_index: int = 0,
    obj_id: int = 1,
    prompts: Sequence[Mapping[str, object]] | None = None,
    hu_window: Sequence[float] | None = None,
    propagation: Literal["none", "forward", "reverse", "both"] = "none",
    slice_range: Sequence[int] | None = None,
    stop_after_empty: int | None = 8,
    apply_postprocessing: bool = True,
    frame_batch_size: int = 1,
    frame_cache_bytes: int | None = None,
    precision: Precision = "source-fp32",
    overwrite: bool = False,
) -> RunnerResult:
    """Segment one or more objects in a volume or frame stack.

    For one object, supply a box, labeled points, both, or a seed mask.
    Use prompts for multiple objects. On NIfTI input, x and y follow the
    first two stored voxel axes and the frame index follows the third.
    To segment several images with one loaded network, use :func:`load_model`.

    Args:
        image_path: NIfTI volume or slice, RECIST .npz stack or JPEG frame folder.
        weights_path: Model folder. Omit to download the CT lesion checkpoint.
        checkpoint_name: File name within the model folder. A nondefault checkpoint
            requires weights_path.
        output_dir: Directory for mask.nii.gz and, for a single frame, preview.png.
        box_xyxy_pixels: [x_min, y_min, x_max, y_max] in pixels on the prompt frame.
            May be combined with labeled points.
        points_xy_pixels: List of [x, y] pixel coordinates on the prompt frame.
            Supply one point label per coordinate pair.
        point_labels: One integer per point, 1 for foreground or 0 for background.
        prompt_mask_path: Binary NIfTI seed mask matching the input shape and
            affine. Use alone on the selected frame, without a box or points.
        frame_index: Zero-based frame or slice index for the prompt.
        obj_id: Integer label for the object in the output mask, from 1 to 65535.
        prompts: Nonempty list of objects with unique obj_id values. Each entry
            takes its own frame_index (default 0) and box, points or mask using
            the argument names above. Entries also accept clear_old_points and
            normalize_coords, both true by default. Boxes require clear_old_points.
            Omit the single-object arguments, including frame_index and obj_id.
        hu_window: [lower, upper] limits in Hounsfield units for clipping NIfTI
            input before scaling to 8 bits.
        propagation: "none" segments only the prompted frames. Choose "forward",
            "reverse" or "both" to track objects from one shared prompt frame.
        slice_range: Inclusive zero-based [start, end] limits for tracking.
            The range must contain every prompt frame.
        stop_after_empty: Stop each direction after this many consecutive empty
            frames. Use a positive integer or None to disable early stopping.
        apply_postprocessing: Enable the stability fallback, binarized click
            memory and hole filling.
        frame_batch_size: Maximum number of consecutive frames to encode together.
            Must be positive. Memory and cache limits can reduce the batch size.
        frame_cache_bytes: Nonnegative byte limit for cached frame features.
            Zero recomputes features on demand.
        precision: Execution precision tier: "source-fp32" (default), "tf32",
            or "fast-bf16".
        overwrite: Allow replacement of existing outputs.
    """
    parsed_precision = parse_precision(precision)
    frame_batch_size, frame_cache_bytes = _check_frames(frame_batch_size, frame_cache_bytes)
    apply_postprocessing = _check_checkpoint(weights_path, checkpoint_name, apply_postprocessing)
    case = _check_case(
        image_path=image_path,
        output_dir=output_dir,
        box_xyxy_pixels=box_xyxy_pixels,
        points_xy_pixels=points_xy_pixels,
        point_labels=point_labels,
        prompt_mask_path=prompt_mask_path,
        frame_index=frame_index,
        obj_id=obj_id,
        prompts=prompts,
        hu_window=hu_window,
        propagation=propagation,
        slice_range=slice_range,
        stop_after_empty=stop_after_empty,
        overwrite=overwrite,
    )
    mx = prepare_runtime(parsed_precision)
    weights = weights_file("medsam2", weights_path, checkpoint_name)
    _require_distinct_outputs((case.mask_output, case.preview_output), (weights,))
    runtime = MedSAM2RuntimeConfig(
        checkpoint=weights,
        apply_postprocessing=apply_postprocessing,
        frame_batch_size=frame_batch_size,
        frame_cache_bytes=frame_cache_bytes,
        precision=parsed_precision,
    )
    predictor: RunnerPredictor[SessionState] | None = None
    try:
        predictor = _build_predictor(runtime, weights)
        return _segment(case, predictor, runtime, weights)
    finally:
        predictor = None
        gc.collect()
        mx.clear_cache()


class LoadedMedSAM2:
    """The MedSAM2 network loaded once for several images; see :func:`load_model`."""

    def __init__(
        self,
        *,
        weights_path: PathLike | None,
        checkpoint_name: str,
        apply_postprocessing: bool,
        precision: Precision = "source-fp32",
    ) -> None:
        self._precision: Precision = parse_precision(precision)
        self._apply_postprocessing = _check_checkpoint(
            weights_path, checkpoint_name, apply_postprocessing
        )
        self._mx = prepare_runtime(self._precision)
        self._weights = weights_file("medsam2", weights_path, checkpoint_name)
        self._network: MedSAM2Model | None = _load_network(
            self._weights, self._apply_postprocessing, self._precision
        )

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        box_xyxy_pixels: Sequence[float] | None = None,
        points_xy_pixels: Sequence[Sequence[float]] | None = None,
        point_labels: Sequence[int] | None = None,
        prompt_mask_path: str | Path | None = None,
        frame_index: int = 0,
        obj_id: int = 1,
        prompts: Sequence[Mapping[str, object]] | None = None,
        hu_window: Sequence[float] | None = None,
        propagation: Literal["none", "forward", "reverse", "both"] = "none",
        slice_range: Sequence[int] | None = None,
        stop_after_empty: int | None = 8,
        frame_batch_size: int = 1,
        frame_cache_bytes: int | None = None,
        overwrite: bool = False,
    ) -> RunnerResult:
        """Segment one image with the loaded network; arguments and outputs as in :func:`run`."""
        network = self._network
        if network is None:
            raise RuntimeError("This MedSAM2 model is closed")
        frame_batch_size, frame_cache_bytes = _check_frames(frame_batch_size, frame_cache_bytes)
        case = _check_case(
            image_path=image_path,
            output_dir=output_dir,
            box_xyxy_pixels=box_xyxy_pixels,
            points_xy_pixels=points_xy_pixels,
            point_labels=point_labels,
            prompt_mask_path=prompt_mask_path,
            frame_index=frame_index,
            obj_id=obj_id,
            prompts=prompts,
            hu_window=hu_window,
            propagation=propagation,
            slice_range=slice_range,
            stop_after_empty=stop_after_empty,
            overwrite=overwrite,
        )
        _require_distinct_outputs((case.mask_output, case.preview_output), (self._weights,))
        runtime = MedSAM2RuntimeConfig(
            checkpoint=self._weights,
            apply_postprocessing=self._apply_postprocessing,
            frame_batch_size=frame_batch_size,
            frame_cache_bytes=frame_cache_bytes,
            precision=self._precision,
        )
        try:
            # A fresh predictor per image keeps no frame features or memories between images.
            predictor = _build_predictor(runtime, self._weights, network)
            return _segment(case, predictor, runtime, self._weights)
        finally:
            # Freed buffers left in MLX's cache would add to the next image's footprint.
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the network; later calls to :meth:`run` fail."""
        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> LoadedMedSAM2:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def load_model(
    *,
    weights_path: PathLike | None = None,
    checkpoint_name: str = CHECKPOINT_NAME,
    apply_postprocessing: bool = True,
    precision: Precision = "source-fp32",
) -> LoadedMedSAM2:
    """Load the MedSAM2 network once for several images.

    ``weights_path``, ``checkpoint_name``, ``apply_postprocessing`` and ``precision`` select
    the network as in :func:`run`; ``LoadedMedSAM2.run`` takes the per-image arguments
    and writes the same files :func:`run` writes for the same image and prompts.

    Raises:
        InvalidInputError: For an invalid checkpoint name, postprocessing flag, or
            precision tier.
        AssetNotReadyError: If the weights do not match the pinned graph.
    """
    return LoadedMedSAM2(
        weights_path=weights_path,
        checkpoint_name=checkpoint_name,
        apply_postprocessing=apply_postprocessing,
        precision=precision,
    )


def _check_frames(frame_batch_size: int, frame_cache_bytes: int | None) -> tuple[int, int | None]:
    """Return the frame batch size and feature cache limit once both are valid."""
    frame_batch_size = _require_int("frame_batch_size", frame_batch_size)
    if frame_batch_size < 1:
        raise InvalidInputError("frame_batch_size must be a positive integer")
    if frame_cache_bytes is not None:
        frame_cache_bytes = _require_int("frame_cache_bytes", frame_cache_bytes)
        if frame_cache_bytes < 0:
            raise InvalidInputError("frame_cache_bytes must be nonnegative")
    return frame_batch_size, frame_cache_bytes


def _check_checkpoint(
    weights_path: PathLike | None, checkpoint_name: str, apply_postprocessing: bool
) -> bool:
    """Check the checkpoint name and return the postprocessing flag once valid."""
    apply_postprocessing = _require_bool("apply_postprocessing", apply_postprocessing)
    if (
        not isinstance(cast(object, checkpoint_name), str)
        or Path(checkpoint_name).name != checkpoint_name
    ):
        raise InvalidInputError(
            "MedSAM2 checkpoint_name must be a file name inside the model folder"
        )
    if weights_path is None and checkpoint_name != CHECKPOINT_NAME:
        raise InvalidInputError(f"MedSAM2 checkpoint_name {checkpoint_name} needs weights_path")
    return apply_postprocessing


@dataclass(frozen=True)
class _Case:
    """One image's checked source, prompts, tracking options and output paths."""

    source_path: Path
    mask_output: Path
    preview_output: Path
    source: NiftiImage
    stack: HostArray
    prompt_tuple: tuple[MedSAM2Prompt, ...]
    object_ids: list[int]
    single_prompt_mask_path: Path | None
    window: tuple[float, float] | None
    propagation: Literal["none", "forward", "reverse", "both"]
    requested_range: tuple[int, int] | None
    stop_after_empty: int | None


def _check_tracking_options(
    *,
    propagation: Literal["none", "forward", "reverse", "both"],
    slice_range: Sequence[int] | None,
    stop_after_empty: int | None,
    hu_window: Sequence[float] | None,
) -> tuple[tuple[int, int] | None, tuple[float, float] | None]:
    """Validate propagation mode, slice range syntax, early stopping, and HU window."""
    if propagation not in PROPAGATION_MODES:
        raise InvalidInputError(
            f"MedSAM2 propagation must be one of {', '.join(PROPAGATION_MODES)}, "
            f"got {propagation!r}"
        )
    requested_range = _slice_range(slice_range)
    if stop_after_empty is not None and _require_int("stop_after_empty", stop_after_empty) < 1:
        raise InvalidInputError(
            f"MedSAM2 stop_after_empty must be a positive integer, got {stop_after_empty!r}"
        )
    window = _hu_window(hu_window)
    return requested_range, window


def validate_arguments(
    *,
    image_path: PathLike,
    weights_path: PathLike | None = None,
    checkpoint_name: str = CHECKPOINT_NAME,
    box_xyxy_pixels: Sequence[float] | None = None,
    points_xy_pixels: Sequence[Sequence[float]] | None = None,
    point_labels: Sequence[int] | None = None,
    prompt_mask_path: str | Path | None = None,
    frame_index: int = 0,
    obj_id: int = 1,
    prompts: Sequence[Mapping[str, object]] | None = None,
    hu_window: Sequence[float] | None = None,
    propagation: Literal["none", "forward", "reverse", "both"] = "none",
    slice_range: Sequence[int] | None = None,
    stop_after_empty: int | None = 8,
    apply_postprocessing: bool = True,
    frame_batch_size: int = 1,
    frame_cache_bytes: int | None = None,
    precision: Precision = "source-fp32",
    **_: object,
) -> None:
    """Validate bound MedSAM2 arguments without reading files or loading MLX."""
    parse_precision(precision)
    _check_frames(frame_batch_size, frame_cache_bytes)
    _check_checkpoint(weights_path, checkpoint_name, apply_postprocessing)
    requested_range, window = _check_tracking_options(
        propagation=propagation,
        slice_range=slice_range,
        stop_after_empty=stop_after_empty,
        hu_window=hu_window,
    )
    if not isinstance(cast(object, image_path), str | Path):
        raise InvalidInputError("MedSAM2 image_path must be a path")
    if window is not None and Path(image_path).suffix.lower() == ".npz":
        raise InvalidInputError(
            "MedSAM2 hu_window does not apply to NPZ input already scaled to [0, 255]"
        )
    requests = _parse_requests(
        prompts=prompts,
        box_xyxy_pixels=box_xyxy_pixels,
        points_xy_pixels=points_xy_pixels,
        point_labels=point_labels,
        prompt_mask_path=prompt_mask_path,
        frame_index=frame_index,
        obj_id=obj_id,
        resolve_paths=False,
    )
    _validate_request_group(requests, propagation=propagation)
    for request in requests:
        if request.frame_idx < 0:
            raise InvalidInputError("MedSAM2 prompt frame must be nonnegative")
        if request.prompt_mask_path is None:
            MedSAM2Prompt(
                box_xyxy=request.box,
                points_xy=request.points_xy,
                point_labels=request.point_labels,
                mask=None,
                frame_idx=request.frame_idx,
                obj_id=request.obj_id,
                clear_old_points=request.clear_old_points,
                normalize_coords=request.normalize_coords,
            )
        elif request.point_labels:
            raise InvalidInputError("MedSAM2 prompt_mask_path cannot combine with point_labels")
    if requested_range is not None:
        if len(requested_range) != 2:
            raise InvalidInputError("MedSAM2 slice_range must contain exactly (start, end)")
        if any(type(value) is not int for value in requested_range):
            raise InvalidInputError("MedSAM2 slice_range values must be integer indices")
        start, end = requested_range
        if start < 0 or start > end:
            raise InvalidInputError("MedSAM2 slice_range must be nonnegative and ordered")
        if any(request.frame_idx < start or request.frame_idx > end for request in requests):
            raise InvalidInputError("MedSAM2 slice_range must include every prompt frame")


def _check_case(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    box_xyxy_pixels: Sequence[float] | None,
    points_xy_pixels: Sequence[Sequence[float]] | None,
    point_labels: Sequence[int] | None,
    prompt_mask_path: str | Path | None,
    frame_index: int,
    obj_id: int,
    prompts: Sequence[Mapping[str, object]] | None,
    hu_window: Sequence[float] | None,
    propagation: Literal["none", "forward", "reverse", "both"],
    slice_range: Sequence[int] | None,
    stop_after_empty: int | None,
    overwrite: bool,
) -> _Case:
    """Check one image's arguments, read it and build its prompts."""
    requested_range, window = _check_tracking_options(
        propagation=propagation,
        slice_range=slice_range,
        stop_after_empty=stop_after_empty,
        hu_window=hu_window,
    )

    source_path = Path(image_path).expanduser().resolve()
    if not source_path.exists():
        raise InvalidInputError(f"image_path not found: {source_path}")
    targets = output_targets(
        output_dir, {"mask": MASK_NAME, "preview": PREVIEW_NAME},
        overwrite=overwrite, inputs=[source_path],
    )
    mask_output, preview_output = targets["mask"], targets["preview"]
    source, stack = _load_source(source_path, window, (mask_output, preview_output))
    requests = _parse_requests(
        prompts=prompts,
        box_xyxy_pixels=box_xyxy_pixels,
        points_xy_pixels=points_xy_pixels,
        point_labels=point_labels,
        prompt_mask_path=prompt_mask_path,
        frame_index=frame_index,
        obj_id=obj_id,
    )
    _require_distinct_outputs(
        (mask_output, preview_output),
        tuple(
            request.prompt_mask_path for request in requests if request.prompt_mask_path is not None
        ),
    )
    prompt_tuple, object_ids, single_prompt_mask_path = _build_prompts(
        requests,
        source_path=source_path,
        source=source,
        stack_shape=stack.shape,
        propagation=propagation,
        requested_range=requested_range,
    )
    return _Case(
        source_path=source_path,
        mask_output=mask_output,
        preview_output=preview_output,
        source=source,
        stack=stack,
        prompt_tuple=prompt_tuple,
        object_ids=object_ids,
        single_prompt_mask_path=single_prompt_mask_path,
        window=window,
        propagation=propagation,
        requested_range=requested_range,
        stop_after_empty=stop_after_empty,
    )


def _segment(
    case: _Case,
    predictor: RunnerPredictor[SessionState],
    runtime: MedSAM2RuntimeConfig,
    weights: Path,
) -> RunnerResult:
    """Track the prompted objects through one checked image and publish its mask."""
    source, stack, prompt_tuple = case.source, case.stack, case.prompt_tuple
    mask_output, preview_output = case.mask_output, case.preview_output
    try:
        session = create_session(stack, predictor, runtime)
        mask_volume = run_prompted_session(
            session,
            prompt_tuple=prompt_tuple,
            propagation=case.propagation,
            max_frame_num_to_track=None,
            slice_range=case.requested_range,
            stop_after_empty=case.stop_after_empty,
        )
    except MedmlxError:
        raise
    except (RuntimeError, ValueError) as error:
        raise ModelExecutionError(f"medsam2 failed during execution: {error}") from error

    labels = mask_volume.reshape(source.shape[::-1]).T
    image: NiftiImage = (
        Nifti2Image(labels, None, header=source.header)
        if isinstance(source, Nifti2Image)
        else source.__class__(labels, None, header=source.header)
    )
    image.set_data_dtype(np.uint16)
    image.header.set_slope_inter(None, None)
    writes: dict[Path, Callable[[Path], object]] = {
        mask_output: lambda path: save_nifti(image, path)
    }
    if session.num_frames == 1:
        writes[preview_output] = lambda path: save_overlay(
            pil_from_uint8(stack[0]), mask_volume[0] > 0, prompt_tuple, path
        )
    publish(writes, remove=() if preview_output in writes else (preview_output,))
    outputs = {"mask": mask_output.as_posix()}
    if preview_output in writes:
        outputs["preview"] = preview_output.as_posix()
    labelled = np.flatnonzero(mask_volume.reshape(mask_volume.shape[0], -1).any(axis=1))
    from_nifti = not case.source_path.is_dir() and case.source_path.suffix.lower() != ".npz"
    artifacts: dict[str, Artifact] = {
        "mask": artifact(
            kind="label_map",
            coordinate_space="image_physical" if from_nifti else "pixel",
            grid_of="image_path" if from_nifti else None,
            labels=[
                {"value": value, "name": f"object {value}"}
                for value in sorted(case.object_ids)
            ],
        )
    }
    if preview_output in writes:
        artifacts["preview"] = artifact(kind="preview", coordinate_space="pixel")
    return {
        "outputs": outputs,
        "artifacts": artifacts,
        "details": {
            "weights_revision": weights_revision(weights.parent),
            "num_frames": session.num_frames,
            "height": session.height,
            "width": session.width,
            "mask_voxels": int(np.count_nonzero(mask_volume)),
            "frames_with_mask": [int(index) for index in labelled],
            "object_ids": sorted({item.obj_id for item in prompt_tuple}),
            "prompts": [medsam2_prompt_payload(item) for item in prompt_tuple],
            "prompt_mask_path": (
                None
                if case.single_prompt_mask_path is None
                else case.single_prompt_mask_path.as_posix()
            ),
            "hu_window": None if case.window is None else list(case.window),
            "propagation": case.propagation,
            "slice_range": None if case.requested_range is None else list(case.requested_range),
            "stop_after_empty": case.stop_after_empty,
            "postprocessing_applied": runtime.apply_postprocessing,
            "coordinate_space": "image_voxel",
            "output_shape": [int(value) for value in labels.shape],
            "output_dtype": "uint16",
            "output_units": "label_index",
            "precision": runtime.precision,
            "backend": "mlx",
        },
    }
