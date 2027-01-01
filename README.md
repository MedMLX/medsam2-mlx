<div align="center">

# MedSAM2

Mark a lesion or organ with a box, point or mask and track it through a scan.

[![PyPI](https://img.shields.io/pypi/v/medsam2-mlx)](https://pypi.org/project/medsam2-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/medsam2-mlx)](https://pypi.org/project/medsam2-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/medsam2-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/medsam2-mlx/blob/v0.7.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/medsam2-ct-lesion-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/medsam2-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/medsam2-mlx/main/docs/showcase.png" alt="A lung nodule mask from one box prompt, propagated 5 mm above and below the prompted slice" width="100%"></a>

<sub>A box marks the nodule on the center slice. The outer slices show masks 5 mm above and below it. [LUNA16](https://zenodo.org/records/3723295) chest CT, CC BY 4.0.</sub>

[Model guide](https://medmlx.org/models/medsam2-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/medsam2-ct-lesion-mlx) · [Original model](https://github.com/bowang-lab/MedSAM2)

</div>

| Input | Output |
| :--- | :--- |
| Scan + slice-level prompt | Tracked masks on the input grid |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `medsam2` | 156 MB | 1.3 GB | One box prompt tracked through 21 slices of a 512×512×147 chest CT |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "medsam2-mlx>=0.7.1"
```

## Run

```python
from medsam2_mlx import run

result = run(
    image_path="ct.nii.gz", output_dir="out", hu_window=(-160, 240),
    box_xyxy_pixels=[120, 140, 180, 200], frame_index=40, propagation="both",
)
print(result["outputs"])
```

Weights download from `MedMLX/medsam2-ct-lesion-mlx` on first use; `medmlx setup medsam2`
downloads them ahead of time. For local weights, pass a folder containing
`MedSAM2_CTLesion.safetensors` as `weights_path`. The published
[weight repository](https://huggingface.co/MedMLX/medsam2-mlx) also contains the other
four MedSAM2 checkpoints; pass that folder as `weights_path` and the file name as
`checkpoint_name`.

To segment several images with one loaded network, use `load_model`. It takes
`weights_path`, `checkpoint_name`, `apply_postprocessing` and `precision`; each `model.run` call takes
the other arguments of `run`:

```python
from medsam2_mlx import load_model

with load_model() as model:
    for case, box, frame in [("ct1", [120, 140, 180, 200], 40), ("ct2", [90, 110, 150, 170], 55)]:
        model.run(
            image_path=f"{case}.nii.gz", output_dir=f"out/{case}", hu_window=(-160, 240),
            box_xyxy_pixels=box, frame_index=frame, propagation="both",
        )
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | NIfTI CT volume or slice, `.npz` RECIST stack, or folder of `.jpg`/`.jpeg` frames |
| `output_dir` | Directory for the outputs; created if missing |
| `weights_path` | Optional model folder |
| `checkpoint_name` | Checkpoint file name in the folder, `MedSAM2_CTLesion.safetensors` by default |
| `box_xyxy_pixels` | `[x_min, y_min, x_max, y_max]` pixels on `frame_index`; combinable with `points_xy_pixels` |
| `points_xy_pixels`, `point_labels` | `[[x, y], ...]` pixels on `frame_index`, each labeled `1` foreground or `0` background |
| `prompt_mask_path` | Binary seed NIfTI with the input's shape and affine, instead of a box or points |
| `frame_index`, `obj_id` | Zero-based prompt slice (default `0`) and positive object label (default `1`) |
| `prompts` | Prompts for several objects, replacing the single-object arguments |
| `hu_window` | For CT, set `(lower, upper)` in HU to the target tissue window before scaling to uint8. Omitting it scales the full intensity range. |
| `propagation` | `"none"` (default), `"forward"`, `"reverse"` or `"both"` |
| `slice_range` | Optional inclusive `[start, end]` that contains every prompt's slice |
| `frame_cache_bytes` | Optional byte limit for reusable image-encoder features. Least-recently-used batches are evicted together. A zero limit recomputes frames on demand. |
| `frame_batch_size` | Maximum consecutive slices to encode together ahead of propagation. Defaults to `1`. Available MLX memory and the frame-cache budget can reduce the batch. Larger batches can change FP32 rounding. |
| `stop_after_empty` | `8` by default: stop each propagation direction after that many consecutive slices with no foreground; `None` tracks the whole volume as upstream does |
| `apply_postprocessing` | `True` by default: upstream stability fallback, binarized click memory and hole filling |
| `precision` | `"source-fp32"` (default), `"tf32"` or `"fast-bf16"` |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |

**Prompts**

- For NIfTI, `x` in `box_xyxy_pixels` and `points_xy_pixels` indexes the first
  stored voxel axis, `y` the second and `frame_index` the third. Use the stored
  voxel order when a viewer rotates or flips the image. Coordinates must be
  finite and are left unclipped.
- Each `prompts` entry is a mapping with a required `obj_id` and any of `frame_index`,
  `box_xyxy_pixels`, `points_xy_pixels`, `point_labels`, `prompt_mask_path`,
  `clear_old_points` and `normalize_coords`; other keys are rejected. A box requires
  `clear_old_points` true (the default). IDs must be unique and fit in uint16.
- With propagation, every prompt must be on the same frame. `"both"` resets and reseeds
  each object before the reverse pass, as the upstream CT examples do.

**Preprocessing**

| Input | Preprocessing |
| :--- | :--- |
| NIfTI volume | Optionally clipped to `hu_window` and min-max scaled to uint8; every frame is then bicubic-resized to 512×512 and ImageNet-normalized |
| `.npz` | Use RECIST-style `imgs` in `[0, 256)` with optional `spacing`. This runtime rounds and clips to uint8. Propagation starts from the box or points, without the RECIST script’s mask reseeding. |
| Frame folder | Frames load in grayscale, in file-name order. The unreleased development version uses numeric order when all file stems are decimal numbers. |

**Outputs**

- `mask.nii.gz` (role `mask`): uint16 labels with the input's shape, affine and header,
  plus `preview.png` (role `preview`) for single-slice inputs.
- `run` returns `{"outputs": {...}, "artifacts": {...}, "details": {...}}`. `artifacts` marks
  the mask as a label map (one `object <obj_id>` label per prompted object) on the input's
  grid for NIfTI input, or in pixel space for `.npz` and frame-folder input; run metadata is
  in `details`.
- Invalid inputs raise `InvalidInputError`; missing or mismatched weights raise
  `AssetNotReadyError`; inference failures raise `ModelExecutionError`.

### Limits

- `.npz` stacks and frame folders have no NIfTI grid, so `hu_window` and `prompt_mask_path` are rejected for them.
- Where objects overlap, the later object wins. Masks are not reduced to their largest
  3D connected component, which upstream's CT script does for each lesion.

### Python API

```python
from pathlib import Path

import numpy as np
from medsam2_mlx import MedSAM2RuntimeConfig, build_predictor

config = MedSAM2RuntimeConfig(checkpoint=Path("MedSAM2_CTLesion.safetensors"))
predictor = build_predictor(config)

images = np.zeros((8, 3, 512, 512), np.float32)  # preprocessed slices, finite FP32
height, width = 512, 512  # original slice size in pixels
box = np.array([200, 200, 260, 260], np.float32)  # x0, y0, x1, y1 on frame 0

state = predictor.init_state(images, height, width, offload_video_to_cpu=True)
predictor.add_new_points_or_box(state, 0, 1, box=box)
masks = {frame_idx: logits > 0 for frame_idx, ids, logits in predictor.propagate_in_video(state)}
```

- `MedSAM2RuntimeConfig` sets the encoder batch (`frame_batch_size`), the frame cache
  (`frame_cache_bytes`) and the arithmetic `precision`.
- The predictor follows upstream `SAM2VideoPredictorNPZ`: box, point and mask prompts,
  corrections on tracked frames, multiple objects, forward and reverse propagation,
  `clear_all_prompts_in_frame`, `remove_object` and `reset_state`.
- Logits are host FP32 `(objects, 1, H, W)`; coordinates are original pixels unless
  `normalize_coords=False`.
- Weights must hold the 471 FP32 tensors of `sam2.1_hiera_t512`, which all five released
  MedSAM2 checkpoints share.

### Check a native port against Python

Reuse `predictor`, `np` and `Path` from the Python example above. Use the
same CT lesion checkpoint and `source-fp32` in both implementations.
Enable postprocessing. Start with a fresh output folder name for each run.
The off-center ellipse exposes swapped x and y coordinates.

```python
y, x = np.indices((512, 512))
gray = np.where(((x - 160) / 64)**2 + ((y - 320) / 40)**2 < 1, 1, 0)
mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
images = ((gray.astype(np.float32) - mean) / std)[None]
state = predictor.init_state(images, 512, 512)
_, _, logits = predictor.add_new_points_or_box(
    state, 0, 1, box=np.array([90, 270, 230, 370], np.float32)
)
values = logits[0, 0].astype("<f4")
assert values.shape == (512, 512) and np.isfinite(values).all()
mask = (values > 0).astype(np.uint8)
assert mask[320, 160] and not mask[160, 320]
folder = Path("reference")
folder.mkdir()
(folder / "input.f32").write_bytes(images.astype("<f4").tobytes())
(folder / "logits.f32").write_bytes(values.tobytes())
(folder / "mask.u8").write_bytes(mask.tobytes())
```

Start with the saved input to check inference independently of preprocessing.
The input has shape `(1, 3, 512, 512)`. Logits and labels each have shape
`(512, 512)`, with x changing fastest. Both `.f32` files use little-endian
FP32. Each label is one byte (0 or 1).

Check both sets of logits for finite values. Report the maximum absolute
logit difference and the count of differing labels. For any flipped labels,
inspect logits near zero. Record the package version and weight revision.
This checks one box on one frame. Test tracking separately.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `medsam2` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor medsam2
medmlx describe medsam2
```

Adjust the zero-based frame and box to your scan. Inspect `outputs/cli-medsam/mask.nii.gz` on the prompted slice and adjacent slices.

```sh
medmlx run medsam2 image_path=ct.nii.gz frame_index=40 \
  'hu_window:=[-160,240]' 'box_xyxy_pixels:=[120,140,180,200]' propagation=both \
  output_dir=outputs/cli-medsam
```

## License

[Apache-2.0](https://github.com/MedMLX/medsam2-mlx/blob/v0.7.1/LICENSE). See [third-party notices](https://github.com/MedMLX/medsam2-mlx/blob/v0.7.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms; see the [model card](https://huggingface.co/MedMLX/medsam2-mlx).
