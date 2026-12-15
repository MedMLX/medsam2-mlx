"""Native MLX MedSAM2 sessions with ``SAM2VideoPredictorNPZ`` prompt semantics."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, overload

if TYPE_CHECKING:
    from mlx.core import array

    from medsam2_mlx.sam2_base import MedSAM2Model
import numpy as np
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.typing import ArrayInput

from medsam2_mlx._frame_cache import FrameFeatureCache
from medsam2_mlx._inputs import PreparedStack
from medsam2_mlx._runtime import as_mx, import_mlx
from medsam2_mlx._storage import native_memory
from medsam2_mlx._types import (
    BoolArray,
    FloatArray,
    FrameOutput,
    HostArray,
    ImageFeatures,
    MemoryTensor,
    PackedBFloat16,
    SessionState,
    Tensor,
)
from medsam2_mlx.mlx_weights import load_network
from medsam2_mlx.precision import parse_precision, prepare_runtime
from medsam2_mlx.request import MedSAM2RuntimeConfig
from medsam2_mlx.video_predictor import SAM2VideoPredictor

__all__ = ["MedSAM2MLXPredictor", "PreparedVideoFrames", "build_predictor"]

# Upstream's fill_hole_area for the NPZ predictor (pixels of the low-resolution mask).
FILL_HOLE_AREA = 8


class PreparedVideoFrames(Protocol):
    """Lazy, host-resident source of normalized frames; execution requires Apple Silicon Metal.

    ``frames[i]`` is a finite FP32 array of shape (3, 512, 512): the i-th slice resized
    to the model input and ImageNet-normalized. Frames are read on demand, one at a time.
    """

    def __len__(self) -> int:
        """Return the number of available preprocessed frames."""
        ...
    def __getitem__(self, index: int, /) -> HostArray:
        """Return one host-resident normalized frame by index."""
        ...


class MedSAM2MLXPredictor(SAM2VideoPredictor):
    """NPZ predictor session with input validation, host outputs, and optional offloading.

    Returned mask logits are host ``np.ndarray`` (objects, 1, height, width) in FP32 at
    the original slice size given to ``init_state``. Foreground is logit > 0, the
    threshold used by ``medmlx.mask_result``. The internal file-runner mode
    exports Boolean foreground masks after resizing instead. Set
    ``inference_state["keep_image_features"] = True`` to cache every visited frame's
    backbone output instead of only the latest and prompted ones
    (faster re-visits, more memory).
    On a one-frame session, a point correction after that frame has been tracked can
    produce nonfinite pointer positions; the predictor raises ``ValueError`` when
    its per-frame output check detects nonfinite values.
    """

    def __init__(
        self,
        model: MedSAM2Model,
        *,
        fill_hole_area: int = 0,
        retain_history: bool = True,
        _binary_output: bool = False,
        _prefetch_host_frames: bool = False,
        frame_batch_size: int = 1,
        frame_cache_bytes: int | None = None,
    ) -> None:
        """Attach a model and configure internal mask export and frame prefetching."""
        super().__init__(model, fill_hole_area=fill_hole_area, retain_history=retain_history)
        if type(frame_batch_size) is not int or frame_batch_size < 1:
            raise ValueError("frame_batch_size must be a positive integer")
        if frame_cache_bytes is not None and (
            type(frame_cache_bytes) is not int or frame_cache_bytes < 0
        ):
            raise ValueError("frame_cache_bytes must be a nonnegative integer")
        self.frame_cache_bytes = frame_cache_bytes
        self.frame_batch_size = frame_batch_size
        self._binary_output = _binary_output
        self._prefetch_host_frames = _prefetch_host_frames

    def init_state(
        self,
        images: HostArray | PreparedVideoFrames,
        height: int,
        width: int,
        *,
        offload_video_to_cpu: bool = False,
        offload_state_to_cpu: bool = False,
        async_loading_frames: bool = False,
        eager_first_frame: bool = False,
    ) -> SessionState:
        """Start a session over preprocessed frames, encoding the first requested frame.

        Args:
            images: FP32 array of shape (D, 3, 512, 512), finite, one preprocessed
                frame per slice (D = slice axis, channels first), or a
                :class:`PreparedVideoFrames` source. A lazy source needs
                ``offload_video_to_cpu=True``.
            height: Original slice height in pixels. Output masks have this height.
            width: Original slice width in pixels. Output masks have this width, and
                pixel prompts are normalized by it.
            offload_video_to_cpu: Keep frames in host memory and move each to the
                device when it is read.
            offload_state_to_cpu: Keep masks and spatial memories in host memory.
            async_loading_frames: Accepted for upstream signature compatibility; it
                is stored in the state and has no effect.
            eager_first_frame: Validate and encode frame zero during initialization.
                The default defers lazy-frame validation until the frame is accessed.

        Raises:
            ValueError: An array stack is empty, non-finite, not FP32, or the wrong
                shape; a lazy source is empty or not offloaded. Lazy frames are
                checked for shape, dtype and finiteness when accessed.
            MissingDependencyError: Not on macOS arm64, or Metal is unavailable.
        """
        mx = import_mlx()
        size = self.image_size
        if isinstance(images, np.ndarray):
            images = cast(HostArray, images)
            if images.ndim != 4 or images.shape[1:] != (3, size, size):
                raise ValueError(f"MedSAM2 MLX images must have shape (D, 3, {size}, {size})")
            if not len(images) or images.dtype != np.float32 or not np.isfinite(images).all():
                raise ValueError("MedSAM2 MLX requires a nonempty finite FP32 image stack")
        elif not len(images) or not offload_video_to_cpu:
            raise ValueError("Lazy MedSAM2 frames require a nonempty host-resident frame source")
        stored = images if offload_video_to_cpu else mx.array(cast(HostArray, images))
        state = super().initialize_session(
            stored,
            height,
            width,
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
            async_loading_frames=async_loading_frames,
            eager_first_frame=False,
        )
        state["keep_image_features"] = False
        if self.frame_cache_bytes is not None:
            state["frame_cache"] = FrameFeatureCache(self.frame_cache_bytes)
        if eager_first_frame:
            self._get_image_feature(state, frame_idx=0, batch_size=1)
        return state

    def _frame(self, inference_state: SessionState, frame_idx: int) -> array:
        """Return frame ``frame_idx`` as a (1, 3, S, S) array; host frames must be finite FP32."""
        mx = import_mlx()
        images = inference_state["images"]
        if type(images) is PreparedStack and self.image_size == 512:
            return images._mlx_frame(frame_idx, mx)
        frame = images[frame_idx]
        if tuple(frame.shape) != (3, self.image_size, self.image_size):
            raise ValueError(
                f"MedSAM2 frames must have shape (3, {self.image_size}, {self.image_size})"
            )
        if isinstance(frame, np.ndarray) and (
            cast(HostArray, frame).dtype != np.float32
            or not np.isfinite(cast(HostArray, frame)).all()
        ):
            raise ValueError("MedSAM2 frames must be finite FP32 arrays")
        return mx.array(cast(Tensor, frame))[None]

    def _get_image_feature(
        self, inference_state: SessionState, frame_idx: int, batch_size: int
    ) -> ImageFeatures:
        """Cache requested frame features and broadcast them for the object batch.

        Without ``keep_image_features`` the cache keeps the requested frame and frames
        that currently carry prompts, and drops the rest, including a prefetched frame
        that was not requested. Prompted frames are revisited by corrections and by
        reseeding after ``reset_state``; features are deterministic, so reuse does not
        change outputs.
        """
        if (bounded := inference_state.get("frame_cache")) is not None:
            backbone = bounded.get(frame_idx)
            if backbone is None:
                backbone = self._encode_frame(inference_state, frame_idx)
                bounded.store({frame_idx: backbone})
            return self._expand_image_feature(backbone, batch_size)
        cache = inference_state["cached_features"]
        backbone = cache.get(frame_idx)
        if backbone is None and (pending := inference_state.get("prefetched_features")):
            backbone = pending.pop(frame_idx, None)
        if backbone is None:
            backbone = self._encode_frame(inference_state, frame_idx)
        if inference_state.get("keep_image_features"):
            cache[frame_idx] = backbone
        else:
            prompted = {
                index
                for inputs in (
                    *inference_state["point_inputs_per_obj"].values(),
                    *inference_state["mask_inputs_per_obj"].values(),
                )
                for index in inputs
            }
            kept = {index: cache[index] for index in prompted if index in cache}
            kept[frame_idx] = backbone
            inference_state["cached_features"] = kept
        return super()._get_image_feature(inference_state, frame_idx, batch_size)

    def _prefetch_image_features(self, state: SessionState, upcoming: range) -> None:
        """Queue contiguous uncached frames from this propagation pass in one encoder call."""
        if not upcoming:
            state.pop("prefetched_features", None)
            return
        cache = state["cached_features"]
        pending = state.get("prefetched_features", {})
        stored = state["consolidated_frame_inds"]
        bounded = state.get("frame_cache")
        count = self.frame_batch_size
        if bounded is not None and bounded.frame_bytes:
            count = min(count, bounded.limit // bounded.frame_bytes)
        if count > 1:
            mx = import_mlx()
            limit = int(mx.device_info()["max_recommended_working_set_size"])
            headroom = max(0, limit - mx.get_active_memory())
            # A completed forward's process-wide peak is a conservative estimate
            # for one more encoder lane. Include free capacity only once. One frame
            # is still read ahead with no headroom, as it is at a batch size of one.
            count = max(1, min(count, headroom // max(1, mx.get_peak_memory())))
        wanted: list[int] = []
        for index in upcoming[:count]:
            if (
                index in cache or index in pending or (bounded is not None and index in bounded)
                or index in stored["cond_frame_outputs"]
                or index in stored["non_cond_frame_outputs"]
            ):
                break
            wanted.append(index)
        if not wanted:
            return
        if len(wanted) == 1:
            state.pop("prefetched_features", None)
            feature = self._encode_frame(state, wanted[0])
            if bounded is None:
                cache[wanted[0]] = feature
            else:
                bounded.store({wanted[0]: feature})
            return
        mx = import_mlx()
        frames = mx.concatenate([self._frame(state, index) for index in wanted], axis=0)
        encoded = self.model.forward_image(frames)
        mx.async_eval(encoded["backbone_fpn"], encoded["vision_pos_enc"])
        group = {
            index: ImageFeatures(
                backbone_fpn=[value[i : i + 1] for value in encoded["backbone_fpn"]],
                vision_pos_enc=[value[i : i + 1] for value in encoded["vision_pos_enc"]],
                vision_features=encoded["vision_features"][i : i + 1],
            )
            for i, index in enumerate(wanted)
        }
        if bounded is None:
            state["prefetched_features"] = group
        else:
            bounded.store(group)

    def _encode_frame(self, inference_state: SessionState, frame_idx: int) -> ImageFeatures:
        """Queue one frame's encoder graph on Metal without waiting for it.

        Evaluating the encoder as its own batch keeps its intermediates out of the
        tracking graph; later frame work waits for it in stream order.
        """
        mx = import_mlx()
        backbone = self._compute_image_feature(inference_state, frame_idx)
        mx.async_eval(backbone["backbone_fpn"], backbone["vision_pos_enc"])
        return backbone

    def _store_tensor(self, inference_state: SessionState, value: Tensor) -> Tensor:
        """Offload state tensors to host memory when the session requests it."""
        if inference_state["offload_state_to_cpu"] and not isinstance(value, np.ndarray):
            mx = import_mlx()
            # BF16 memory is exactly representable in FP32 host arrays.
            return cast(HostArray, np.asarray(value.astype(mx.float32)))
        return value

    def _store_memory(self, inference_state: SessionState, value: array) -> MemoryTensor:
        """Offload spatial memory as tagged, owned BF16 bits without an FP32 expansion."""
        if inference_state["offload_state_to_cpu"]:
            mx = import_mlx()
            return PackedBFloat16(np.array(value.view(mx.uint16), dtype=np.uint16))
        return value

    def _finish_frame(
        self,
        inference_state: SessionState,
        frame: tuple[FrameOutput, array] | None,
        outputs: Sequence[array],
        upcoming: range,
    ) -> None:
        """Evaluate a frame with its outputs and reject nonfinite masks, pointers or memory.

        The frame, its finite checks and ``outputs`` form one Metal batch. For device
        frames and the file runner's own host frames, queue the next frame's
        encoder behind that batch before waiting for the finite checks. A nonfinite
        value raises before the frame is stored or returned.
        """
        mx = import_mlx()
        arrays: list[array] = []
        if frame is not None:
            compact, pred_masks = frame
            arrays = [pred_masks, compact["obj_ptr"], compact["object_score_logits"]]
            if compact["maskmem_features"] is not None:
                arrays.append(native_memory(compact["maskmem_features"]))
        all_finite = (
            mx.all(mx.stack([mx.all(mx.isfinite(value)) for value in arrays]))
            if arrays
            else None
        )
        if all_finite is not None:
            mx.async_eval(*arrays, *outputs, all_finite)
        elif outputs:
            mx.async_eval(*outputs)
        # Validate caller-supplied host frames in the order they are returned.
        if self._prefetch_host_frames or not inference_state["offload_video_to_cpu"]:
            self._prefetch_image_features(inference_state, upcoming)
        if all_finite is not None:
            mx.eval(all_finite)
            if not bool(all_finite.item()):
                raise ValueError("MedSAM2 MLX produced nonfinite output")

    def _prepare_output_tensor(self, masks: array) -> array:
        """Convert resized logits into the caller-requested output tensor on Metal."""
        mx = import_mlx()
        masks = masks.astype(mx.float32)
        if not self._binary_output:
            return masks
        from medsam2_mlx._ops import positive_fp32_mask

        return positive_fp32_mask(masks)

    def _host(self, masks: Tensor) -> FloatArray | BoolArray:
        """Export original-size logits as FP32, or Boolean masks for the file runner.

        Callers have already resized logits and validated model outputs. Threshold
        only here: resizing a binary low-resolution mask changes the foreground.
        """
        mx = import_mlx()
        tensor = as_mx(masks)
        if self._binary_output:
            if tensor.dtype != mx.bool_:
                from medsam2_mlx._ops import positive_fp32_mask

                tensor = positive_fp32_mask(tensor.astype(mx.float32))
        else:
            tensor = tensor.astype(mx.float32)
        mx.eval(tensor)
        return cast(FloatArray | BoolArray, np.asarray(tensor))

    def add_new_points_or_box(
        self,
        inference_state: SessionState,
        frame_idx: int,
        obj_id: int,
        points: ArrayInput | None = None,
        labels: ArrayInput | None = None,
        clear_old_points: bool = True,
        normalize_coords: bool = True,
        box: ArrayInput | None = None,
    ) -> tuple[int, list[int], FloatArray | BoolArray]:
        """Add point or box prompts and return original-size host masks (FP32 by default)."""
        index, ids, masks = super().add_new_points_or_box(
            inference_state,
            frame_idx,
            obj_id,
            points=points,
            labels=labels,
            clear_old_points=clear_old_points,
            normalize_coords=normalize_coords,
            box=box,
        )
        return index, ids, self._host(masks)

    def add_new_mask(
        self, inference_state: SessionState, frame_idx: int, obj_id: int, mask: ArrayInput
    ) -> tuple[int, list[int], FloatArray | BoolArray]:
        """Add a mask prompt and return original-size host masks (FP32 by default)."""
        index, ids, masks = super().add_new_mask(inference_state, frame_idx, obj_id, mask)
        return index, ids, self._host(masks)

    def propagate_in_video(
        self,
        inference_state: SessionState,
        start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None,
        reverse: bool = False,
    ) -> Iterator[tuple[int, list[int], FloatArray | BoolArray]]:
        """Yield tracked frames and original-size host masks in order (FP32 by default)."""
        for index, ids, masks in super().propagate_in_video(
            inference_state,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=reverse,
        ):
            yield index, ids, self._host(masks)

    @overload
    def clear_all_prompts_in_frame(
        self,
        inference_state: SessionState,
        frame_idx: int,
        obj_id: int,
        need_output: Literal[True] = True,
    ) -> tuple[int, list[int], FloatArray | BoolArray]: ...

    @overload
    def clear_all_prompts_in_frame(
        self,
        inference_state: SessionState,
        frame_idx: int,
        obj_id: int,
        need_output: Literal[False],
    ) -> None: ...

    @overload
    def clear_all_prompts_in_frame(
        self, inference_state: SessionState, frame_idx: int, obj_id: int, need_output: bool
    ) -> tuple[int, list[int], FloatArray | BoolArray] | None: ...

    def clear_all_prompts_in_frame(
        self,
        inference_state: SessionState,
        frame_idx: int,
        obj_id: int,
        need_output: bool = True,
    ) -> tuple[int, list[int], FloatArray | BoolArray] | None:
        """Clear one object frame prompt and optionally return updated host masks."""
        result = super().clear_all_prompts_in_frame(
            inference_state, frame_idx, obj_id, need_output=need_output
        )
        if result is None:
            return None
        index, ids, masks = result
        return index, ids, self._host(masks)

    def remove_object(
        self,
        inference_state: SessionState,
        obj_id: int,
        strict: bool = False,
        need_output: bool = True,
    ) -> tuple[list[int], list[tuple[int, FloatArray | BoolArray]]]:
        """Remove an object and return remaining IDs and requested updated host masks."""
        ids, frames = super().remove_object(
            inference_state, obj_id, strict=strict, need_output=need_output
        )
        return ids, [(index, self._host(masks)) for index, masks in frames]


def build_predictor(
    runtime: MedSAM2RuntimeConfig,
    *,
    weights: str | Path | Mapping[str, ArrayInput] | None = None,
    model: MedSAM2Model | None = None,
    retain_history: bool = True,
    _binary_output: bool = False,
    _prefetch_host_frames: bool = False,
) -> MedSAM2MLXPredictor:
    """Build a predictor from converted weights or an already constructed MLX model.

    A given ``model`` is used as is. Otherwise ``weights`` (a ``.safetensors``
    path or state dict) takes precedence over ``runtime.checkpoint``. With
    ``runtime.apply_postprocessing`` the predictor fills holes of up to
    ``FILL_HOLE_AREA`` (8) pixels in the 128 x 128 mask logits.
    ``retain_history=False`` bounds automatic history for one-way batch propagation;
    reset before changing direction or revisiting an earlier frame.
    The internal ``_binary_output`` mode thresholds resized FP32 logits on Metal
    and exports Boolean arrays; the default preserves the public logits API.
    The internal ``_prefetch_host_frames`` mode lets the file runner queue encoding
    ahead for the finite slices it prepares.

    Raises:
        AssetNotReadyError: No weights, checkpoint or model was supplied.
        InvalidInputError: The weights do not match the graph (from ``load_network``).
    """
    parsed = parse_precision(runtime.precision)
    prepare_runtime(parsed)
    if model is None:
        checkpoint = runtime.checkpoint if weights is None else weights
        if checkpoint is None:
            raise AssetNotReadyError(
                "MedSAM2 requires explicit converted weights or a constructed model",
                reason="missing weights",
                hint="Pass weights=... or set MedSAM2RuntimeConfig(checkpoint=...).",
            )
        model = load_network(
            checkpoint,
            apply_postprocessing=runtime.apply_postprocessing,
            precision=parsed,
        )
    elif model.precision != parsed:
        raise InvalidInputError(
            f"MedSAM2 model precision {model.precision!r} does not match "
            f"runtime precision {parsed!r}"
        )
    return MedSAM2MLXPredictor(
        model,
        fill_hole_area=FILL_HOLE_AREA if runtime.apply_postprocessing else 0,
        retain_history=retain_history,
        _binary_output=_binary_output,
        _prefetch_host_frames=_prefetch_host_frames,
        frame_batch_size=runtime.frame_batch_size,
        frame_cache_bytes=runtime.frame_cache_bytes,
    )
