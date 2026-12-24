# Runner test data

The real-image tests use these paths, which environment variables can override.
A test skips without the CT or X-ray and fails without a recorded reference:

- `MEDMLX_TEST_CT`: contrast CT NIfTI volume (defaults to
  `~/.cache/medmlx/test-data/<ct_volume>.nii.gz`).
- `MEDMLX_TEST_XRAY`: normal PA chest radiograph (defaults to
  `~/.cache/medmlx/test-data/chest_xray.jpg`).
- `MEDMLX_TEST_REFERENCES`: `work/real-reference`, containing the regenerated
  `runner_reference.npz`, `runner_run.npz`, and `reference_small.npz`.

Record all three from the CT, the X-ray and the upstream revision pinned in
`tests/reference_cases.py`, using the `reference` extra with Torch 2.14.1 on
macOS arm64. The arrays include image crops, so keep them outside Git.

```sh
for name in small runner; do
  python -m tests.record_${name}_reference \
    --medsam2-source "${MEDSAM2_SOURCE_ROOT:-$HOME/.cache/medmlx/test-data/medsam2-source}" \
    --output-dir "${MEDMLX_TEST_REFERENCES:-work/real-reference}"
done
```

The reduced-graph parity tests use the pinned upstream checkout at
`~/.cache/medmlx/test-data/medsam2-source` by default;
`MEDSAM2_SOURCE_ROOT` overrides that path.
