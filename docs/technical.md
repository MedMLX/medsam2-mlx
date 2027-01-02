# Technical notes

## CT runner performance

Integer lookup-table scaling plus encoder prefetch cut warm runner latency by
4% to 9% and peak MLX memory from 1,127 to 889 MiB, with byte-identical masks.
These notes are for maintainers interpreting the measurement.

| CT and prompt | Cold (ms) | Warm (ms) | Peak footprint delta (MiB) | Peak MLX (MiB) |
| --- | ---: | ---: | ---: | ---: |
| HCC_063 box | 1,646.6 → 1,499.5 | 1,375.7 → 1,254.9 | 3,857.1 → 3,252.6 | 1,127.0 → 888.6 |
| HCC_097 point | 1,529.3 → 1,461.1 | 1,223.5 → 1,164.7 | 4,332.5 → 4,320.0 | 1,126.9 → 888.6 |

Each cell shows the baseline and candidate medians. The 96.9% paired intervals
put the warm latency reduction at 8.2–9.0% for the box and 4.1–5.3% for the
point. The written masks matched clean `db29b38` byte for byte on both CTs.

### Measurement setup

- **Machine:** Apple M1 Max, 64 GB unified memory, macOS 27.2.1, MLX 0.32.4,
  NumPy 2.5.4.
- **Baseline:** `db29b38` with the same box-prompt validation and docstring
  edits.
- **Workload:** the runner read a compressed NIfTI CT, loaded
  `MedSAM2_CTLesion.safetensors`, propagated in both directions with the default
  eight-empty-slice stopping rule, and wrote a uint16 NIfTI mask. Both
  HCC-TACE-Seg prompts came from the tumor annotations in the source voxel grid.
- **HCC_063:** 512 × 512 × 99 int16 CT, box `[98, 213, 149, 263]` on zero-based
  slice 66, no HU window.
- **HCC_097:** 512 × 512 × 111 int32 CT, foreground point `[85, 307]` on
  zero-based slice 55, HU window `[-160, 240]`.
- **Rounds:** baseline and candidate alternated over six fresh-process rounds
  per case. Each worker ran one cold call, one discarded warm-up call and three
  measured warm calls. Cold timing includes lazy MLX import and Metal startup.
  Warm calls repeat the full runner.
- **Memory:** process footprint is the peak physical footprint above the
  post-setup baseline. MLX peak is the allocator high-water mark from
  `mlx.core.get_peak_memory()`. Both cover the full worker run.

### Import prefetch not adopted

Starting the MLX and predictor imports on a worker thread while the runner reads
the volume gave an inconclusive cold-latency change at the 2% minimum-effect
band: 0.9–2.9% faster for the box (96.9% interval) and 0.8–3.5% faster for the
point (99.2% interval). Warm latency and both memory peaks were unchanged. With
MLX unavailable, the runner reported the missing runtime before an invalid
prompt frame.

## Check a native port against Python

Reuse `predictor`, `np` and `Path` from the
[Python API example](https://github.com/MedMLX/medsam2-mlx#python-api). Use the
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
