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
