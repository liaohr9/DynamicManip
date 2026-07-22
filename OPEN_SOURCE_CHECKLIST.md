# Open-source release checklist

## Passed in the public release candidate

- Root environment/policy code retains its MIT license.
- Vendored DynamicAug retains `augmentation/LICENSE` and source revision provenance.
- Raw HDF5, Zarr datasets, training checkpoints, evaluation outputs, and logs are ignored.
- No private-key, AWS access-key, or OpenAI-style token pattern was found in the source scan.
- No source-controlled asset file exceeds 95 MiB; generated 4.1 GiB checkpoints are ignored.
- User-specific cuRobo paths were replaced by checkout-relative runtime resolution.
- Primary Python wrappers default to `python3` and accept `PYTHON_BIN`.
- DP3 and DynamicAug upstream MIT licenses and notices are retained.
- The public Git history excludes third-party assets and generated datasets/checkpoints.
- The maintained DynamicAug publication surface contains no developer-home paths.
- Standard/Taylor held-out and simulator evaluations are complete and summarized in `docs/RESULTS.md`.
- Source-only CI and `scripts/audit_release.py` enforce publication boundaries.

## Maintainer checks before a public push

- Add `repository-code` to `CITATION.cff` after the GitHub repository name is chosen.
- Confirm the final project author list and preferred citation text.
- Review the clean local commit produced for release; do not merge the old asset-bearing history.
- Keep the existing Hugging Face resource repository private unless its asset and dataset licensing is independently cleared.
