# Runner test data

The real-image tests use these optional paths via environment variables and skip
when a fixture is missing:

- `MEDMLX_TEST_CT`: contrast CT NIfTI volume (defaults to
  `~/.cache/medmlx/test-data/<ct_volume>.nii.gz`).
- `MEDMLX_TEST_XRAY`: normal PA chest radiograph (defaults to
  `~/.cache/medmlx/test-data/chest_xray.jpg`).
- `MEDMLX_TEST_REFERENCES`: `work/real-reference`, containing the regenerated
  `runner_reference.npz`, `runner_run.npz`, and `reference_small.npz`.

Supply `runner_reference.npz` and `runner_run.npz` from the upstream runner
recording for the CT and X-ray above. The arrays include image crops, so keep
the reference directory outside Git.

Generate `reference_small.npz` from the CT and the upstream revision pinned in
`tests/reference_cases.py`:

```sh
python -m tests.record_small_reference \
  --medsam2-source "${MEDSAM2_SOURCE_ROOT:-$HOME/.cache/medmlx/test-data/medsam2-source}" \
  --output-dir "${MEDMLX_TEST_REFERENCES:-work/real-reference}"
```

The reduced-graph parity tests use the pinned upstream checkout at
`~/.cache/medmlx/test-data/medsam2-source` by default;
`MEDSAM2_SOURCE_ROOT` overrides that path.
