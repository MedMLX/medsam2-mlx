"""Record the full-size MedSAM2 source runner on HCC-TACE CT and chest X-ray crops."""

from __future__ import annotations

import argparse
import ast
import json
import platform
import tempfile
from collections.abc import Callable, Iterator, Mapping
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from torch import Tensor

from tests.record_small_reference import install_cpu_components
from tests.reference_cases import REFERENCE_PLATFORM, UPSTREAM_REVISION
from tests.reference_types import TorchRuntime
from tests.runner_cases import (
    FAKE_RUNS,
    NETWORK_RUNS,
    VOLUMES,
    WEIGHT_SEED,
    RunnerCase,
    prepare_inputs,
    seeded_arrays,
    write_volume,
)
from tests.upstream_reference import import_upstream

type HostArray = npt.NDArray[np.generic]
type NumericArray = npt.NDArray[np.integer | np.floating]
type State = dict[str, object]
type Output = tuple[int, list[int], Tensor]
type Resize = Callable[[HostArray, int], npt.NDArray[np.float64]]
TORCH = cast(TorchRuntime, torch)
CONFIG = "configs/sam2.1_hiera_t512.yaml"
CT_SCRIPT = "medsam2_infer_3D_CT.py"
IMAGE_SIZE = 512
IMAGE_MEAN, IMAGE_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ArchiveWriter(Protocol):
    def __call__(self, path: Path, **arrays: HostArray) -> None: ...


class ImageReader(Protocol):
    def ReadImage(self, path: str) -> object: ...
    def GetArrayFromImage(self, image: object) -> HostArray: ...


class Predictor(Protocol):
    def state_dict(self) -> Mapping[str, Tensor]: ...
    def load_state_dict(self, state_dict: Mapping[str, Tensor], strict: bool = True) -> object: ...
    def init_state(self, images: Tensor, video_height: int, video_width: int) -> State: ...
    def reset_state(self, inference_state: State) -> None: ...
    def add_new_points_or_box(
        self, inference_state: State, frame_idx: int, obj_id: int,
        points: HostArray | None = None, labels: HostArray | None = None,
        box: HostArray | None = None,
    ) -> Output: ...
    def add_new_mask(
        self, inference_state: State, frame_idx: int, obj_id: int, mask: HostArray
    ) -> Output: ...
    def propagate_in_video(
        self, inference_state: State, start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None, reverse: bool = False,
    ) -> Iterator[Output]: ...


class BuilderModule(Protocol):
    def build_sam2_video_predictor_npz(
        self, config_file: str, *, device: str, apply_postprocessing: bool
    ) -> Predictor: ...


def upstream_resize(source: Path) -> Resize:
    """Load the CT script's resize function without running the script."""
    name = "resize_grayscale_to_rgb_and_resize"
    tree = ast.parse((source / CT_SCRIPT).read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    scope: dict[str, object] = {"np": np, "Image": Image}
    exec(compile(tree, CT_SCRIPT, "exec"), scope)
    return cast(Resize, scope[name])


def read_stack(path: Path) -> npt.NDArray[np.uint8]:
    """Read a volume as the CT script does, without its optional intensity window."""
    reader = cast(ImageReader, import_module("SimpleITK"))
    values = cast(NumericArray, reader.GetArrayFromImage(reader.ReadImage(str(path))))
    values = values[None] if values.ndim == 2 else values
    low, high = np.min(values), np.max(values)
    if low == high:  # the script divides by zero here; the runner returns black slices
        return np.zeros(values.shape, dtype=np.uint8)
    return ((values - low) / (high - low) * 255.0).astype(np.uint8)


def prepare(stack: npt.NDArray[np.uint8], resize: Resize) -> Tensor:
    """Resize and normalize frames as the CT script does, then store them as FP32."""
    images = resize(stack, IMAGE_SIZE) / 255.0
    mean, std = (
        np.asarray(values, dtype=np.float32)[:, None, None] for values in (IMAGE_MEAN, IMAGE_STD)
    )
    return TORCH.from_numpy(((images - mean) / std).astype(np.float32))


def build(*, postprocessing: bool) -> Predictor:
    """Build the released configuration on the CPU with the seeded weights."""
    builder = cast(BuilderModule, import_module("sam2.build_sam"))
    model = builder.build_sam2_video_predictor_npz(
        CONFIG, device="cpu", apply_postprocessing=postprocessing
    )
    arrays = seeded_arrays({name: tuple(v.shape) for name, v in model.state_dict().items()})
    model.load_state_dict({k: TORCH.from_numpy(v) for k, v in arrays.items()}, strict=True)
    return model


def add_prompts(model: Predictor, state: State, run: RunnerCase, size: tuple[int, int]
                ) -> Iterator[Output]:
    """Apply a case's prompts in order."""
    frame, obj_id = run["frame"], run.get("obj_id", 1)
    if "mask" in run:
        mask = np.zeros(size, dtype=np.bool_)
        mask[run["mask"]] = True
        yield model.add_new_mask(state, frame, obj_id, mask)
    elif "points_xy" in run:
        yield model.add_new_points_or_box(
            state, frame, obj_id, points=np.array(run["points_xy"], dtype=np.float32),
            labels=np.array(run.get("point_labels", ()), dtype=np.int32),
        )
    elif "box" in run:
        yield model.add_new_points_or_box(
            state, frame, obj_id, box=np.array(run["box"], dtype=np.float32)
        )
    for extra in run.get("extra_objects", ()):
        yield model.add_new_points_or_box(
            state, frame, extra["obj_id"], box=np.array(extra["box"], dtype=np.float32)
        )


def record_run(model: Predictor, run: RunnerCase, stack: npt.NDArray[np.uint8], images: Tensor
               ) -> dict[str, HostArray]:
    """Prompt, track forward, then reset, prompt again and track backward."""
    size = (stack.shape[1], stack.shape[2])
    state = model.init_state(images, *size)
    masks = np.zeros(stack.shape, dtype=np.uint16)
    order: list[int] = []
    logits: list[HostArray] = []
    first, last = run.get("slice_range", (0, stack.shape[0] - 1))

    def keep(output: Output) -> None:
        index, ids, values = output
        scores = values.numpy()
        order.append(index)
        logits.append(scores[0].copy())
        if first <= index <= last:
            for obj_id, score in zip(ids, scores, strict=True):
                masks[index][score[0] > 0] = obj_id

    directions = {"none": (), "forward": (False,), "reverse": (True,), "both": (False, True)}
    for output in add_prompts(model, state, run, size):
        keep(output)
    for number, reverse in enumerate(directions[run["propagation"]]):
        if number:
            model.reset_state(state)
            for output in add_prompts(model, state, run, size):
                keep(output)
        limit = run["frame"] - first if reverse else last - run["frame"]
        for output in model.propagate_in_video(
            state, start_frame_idx=run["frame"],
            max_frame_num_to_track=limit if "slice_range" in run else None, reverse=reverse,
        ):
            keep(output)
    return {
        "masks": masks, "logits": np.stack(logits), "frame_order": np.array(order, dtype=np.int32)
    }


def record(source: Path, output: Path) -> None:
    """Record input preparation and every runner case, raw and with postprocessing."""
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Record MedSAM2 references on macOS arm64")
    TORCH.set_num_threads(4)
    import_upstream(source.resolve())
    install_cpu_components()
    resize = upstream_resize(source)
    common: dict[str, HostArray] = {
        "recorded_platform": np.array(REFERENCE_PLATFORM),
        "upstream_revision": np.array(UPSTREAM_REVISION),
        "torch_version": np.array(str(TORCH.__version__)),
        "reference_backend": np.array("torch-cpu-fp32"),
        "weight_seed": np.array(WEIGHT_SEED),
        "ct_source": np.array("HCC-TACE-Seg HCC_063 contrast CT"),
        "xray_source": np.array("Wikimedia Commons normal PA chest radiograph"),
    }
    reference, runs = dict(common), dict(common)
    with tempfile.TemporaryDirectory() as temporary, TORCH.inference_mode():
        directory = Path(temporary)
        for name in VOLUMES:
            reference[f"stack/{name}"] = read_stack(write_volume(directory, name))
        slice2d = cast(npt.NDArray[np.uint8], reference["stack/slice2d"])
        reference["prepared/slice2d"] = prepare(slice2d, resize).numpy()
        for postprocessing in (False, True):
            model = build(postprocessing=postprocessing)
            shapes = [(name, list(value.shape)) for name, value in model.state_dict().items()]
            reference["parameter_shapes"] = np.array(json.dumps(shapes))
            for name, run in {**FAKE_RUNS, **NETWORK_RUNS}.items():
                stack = read_stack(prepare_inputs(directory, run)[0])
                prefix = f"{'post' if postprocessing else 'raw'}/{name}"
                for key, value in record_run(model, run, stack, prepare(stack, resize)).items():
                    runs[f"{prefix}/{key}"] = value
                print(f"Recorded {prefix}")
    output.mkdir(parents=True, exist_ok=True)
    write = cast(ArchiveWriter, np.savez_compressed)
    write(output / "runner_reference.npz", **reference)
    write(output / "runner_run.npz", **runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medsam2-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    record(arguments.medsam2_source, arguments.output_dir)


if __name__ == "__main__":
    main()
