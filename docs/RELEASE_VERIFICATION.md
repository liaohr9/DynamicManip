# Release verification

This source-only candidate was verified on 2026-07-23 before publication.

## Confirmed source boundary

- The release contains 319 source and documentation files before Git metadata.
- No HDF5, Zarr, checkpoint, evaluation output, log, developer-home path, credential pattern, or file larger than 10 MB is included.
- Third-party binary assets are not part of the Git release or its MIT license grant.
- The existing Hugging Face resource repository remains private and is optional for authorized collaborators.

## Automated verification

The release gate completed successfully with:

```text
RELEASE_AUDIT_OK files=319
18 passed
RELEASE_VERIFICATION_OK
```

The full robotics integration gate also completed successfully after locally importing assets:

```text
ASSET_PREPARE_OK files=405 bytes=1254970126
18 passed
INTEGRATION_VERIFICATION_OK
```

The importer merged 157 environment files and 400 DynamicAug files into 405 files. It deduplicated 151 identical overlaps, applied the declared environment-wins rule to one known conflict, and skipped one source symlink whose target was already supplied by the environment assets.

## Latency-aware evaluation update (2026-08-06)

The inference-latency catch-up update passed both publication gates in an
isolated checkout:

```text
RELEASE_AUDIT_OK files=322
33 passed
RELEASE_VERIFICATION_OK
INTEGRATION_VERIFICATION_OK
```

Real SAPIEN smoke checks injected 40 ms into each of the five public tasks at
a nominal 250 Hz scene rate. Every task requested and applied 10 scene steps
before the next action, kept both robot joint states unchanged, and wrote one
`latency_catchup.jsonl` event. The `beat_block` object moved 0.68438 mm,
`moving_box` moved 1.96218 mm, and the `whack_mole` scheduler received all 10
catch-up scene-step callbacks. These checks verify the environment coupling;
they do not replace fresh matched-seed success-rate evaluation.

The default-path smoke omitted `eval_latency_mode` entirely. A real
`beat_block` evaluation resolved it to `measured_catchup`, converted 40 ms to
10 scene steps, kept both robot joint states unchanged, moved the block by
0.68438 mm, and wrote one trace event.

## Functional smoke checks

- All five public task entrypoints were listed by `scripts/run_task.sh list`.
- The DynamicAug `whack_a_mole_modular_mesh` configuration passed its configuration gate.
- A real 253-frame environment episode passed schema validation and import-only bridging into the ignored DynamicAug data tree.
- `CITATION.cff` parsed as valid YAML and the validated Python environment reported no broken package requirements.

## Publication action still owned by the maintainer

The public GitHub URL is recorded in `CITATION.cff`. Confirm the final author list before issuing a formal release. Do not import the prior asset-bearing Git history into the public repository.
