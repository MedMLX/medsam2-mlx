# Runner test data

The real-image tests use these paths by default; the environment variables
override them:

- `MEDMLX_TEST_CT`: `~/.cache/medmlx/test-data/hcc_063_ct.nii.gz`, the converted
  HCC-TACE-Seg HCC_063 contrast CT.
- `MEDMLX_TEST_XRAY`: `~/.cache/medmlx/test-data/chest_xray.jpg`, the normal PA
  chest radiograph from Wikimedia Commons.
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
