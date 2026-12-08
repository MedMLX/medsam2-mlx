# MedSAM2 MLX Invariants

Formal SMT-LIB2 proofs (`tests/proofs/`) and Hypothesis property tests (`tests/test_properties.py`) verify the arithmetic, memory-management, bit-level, and runner-safety invariants of `medsam2-mlx`.

## SMT-LIB2 Proofs (Z3)

Run all proofs via pytest or directly with Z3:

```sh
pytest tests/proofs/test_proofs.py
z3 -T:15 -smt2 tests/proofs/memory_slots.smt2
z3 -T:15 -smt2 tests/proofs/bilinear_coords.smt2
z3 -T:15 -smt2 tests/proofs/bit_threshold.smt2
```

### 1. Memory-Slot Indexing and Pruning Safety (`tests/proofs/memory_slots.smt2`, `QF_LIA`)

- **Temporal slot bijection (`sam2_base.py`)**: For `M = 7` (`num_maskmem`), `slot(t_pos) = M - 1 - t_pos` maps `{0, ..., M - 1}` bijectively into `[0, M - 1]`. Conditioning memory (`t_pos = 0`, slot `6`) never collides with tracked frame slots (`t_pos in 1..6`, slots `5..0`).
- **History-pruning retention (`video_predictor.py`)**: With `spatial_keep = M - 1` and `pointer_keep = P - 1`, every spatial memory (`t_pos in 1..M-1`) and object pointer (`t_diff in 1..P-1`) queried at `frame_idx` (forward or reverse) has age `< spatial_keep` (respectively `< pointer_keep`) at the previous step `prev_frame`. `_prune_history` therefore never evicts or strips any memory needed on the next frame.
- **RoPE key partitioning (`transformer.py`)**: Conditioning-frame pointer distances `(frame_idx - cond_t) * sign` are non-negative, `0 <= num_ptr <= total_k`, and the rotated spatial prefix `total_k - num_ptr` is an exact multiple of the spatial grid size (`1024`).

### 2. Interpolation Coordinates and 2-Variable Stride Bounds (`tests/proofs/bilinear_coords.smt2`)

- **Half-pixel clamp and convex weights (`_ops.py`)**: Given `H >= 1`, `sy >= 0`, and `y0_raw = floor(sy)`, clamping `y0 = min(y0_raw, H - 1)` and `y1 = min(y0 + 1, H - 1)` keeps both gather indices in `[0, H - 1]`, maintains `(1 - dy) + dy = 1`, yields `dy in [0, 1)` when `y0_raw < H - 1`, and collapses `y0 = y1 = H - 1` at the upper boundary.
- **2-variable stride lemma (`_ops.py`)**: Factored into two 2-variable queries (`y * W + x < H * W` and `p * HW + local < PLANES * HW`), proving both bounds safety and offset injectivity without unfactored 3+ symbolic products.
- **Bicubic partition of unity (`_ops.py`)**: With `a = -0.75`, `far(t + 1) + near(t) + near(1 - t) + far(2 - t) = 1` identically for all `t in [0, 1]`.

### 3. IEEE-754 FP32 Bit-Pattern Thresholding (`tests/proofs/bit_threshold.smt2`, `QF_BV`)

Covers both `positive_fp32_mask` and the Metal hole-fill background predicate `medsam2_background` across all $2^{32}$ 32-bit patterns:

- `+0.0` (`0x00000000`) and `-0.0` (`0x80000000`) are background, never foreground.
- Positive subnormals (`sign = 0`, `0 < mag < 0x00800000`) are classified as foreground (`pos_mask = true`, `bg_mask = false`), matching NumPy FP32 `> 0` even when Metal floating-point comparisons would flush subnormals to zero.
- Negative subnormals (`sign = 1`, `0 < mag < 0x00800000`) are classified as background (`pos_mask = false`, `bg_mask = true`).
- All quiet and signaling `NaN` bit patterns (`mag > 0x7F800000`) evaluate false in both predicates.
- `pos_mask` and `bg_mask` are mutually exclusive and exhaustively partition all non-NaN FP32 bit patterns.

## Property-Tested Contracts (`tests/test_properties.py`)

- **Ingress box-prompt validation**: Any `prompts` entry pairing `box_xyxy_pixels` with `clear_old_points=False` raises `InvalidInputError` before requesting or downloading weights.
- **Subnormal bit-pattern parity**: Randomized `int32`/`uint32` bit patterns (plus IEEE-754 boundary cases) passed through `positive_fp32_mask` match NumPy's `values > 0.0` bit for bit.
- **Atomic output publication**: `publish` either commits all new outputs and removes stale previews, or rolls back any partial `os.replace`/`unlink` failure to exact pre-call bytes and symlinks without leaving staging directories; `output_targets(..., overwrite=False)` rejects existing files and dangling symlinks.
- **Uint16 label range**: Any `obj_id` outside `1..65535` is rejected before weight lookup, and `merge_result` stamps valid IDs into `uint16` label volumes without wraparound.
