# Release verification

This source-only candidate was verified on 2026-07-23 before publication.

## Confirmed source boundary

- The release contains 318 source and documentation files before Git metadata.
- No HDF5, Zarr, checkpoint, evaluation output, log, developer-home path, credential pattern, or file larger than 10 MB is included.
- Third-party binary assets are not part of the Git release or its MIT license grant.
- The existing Hugging Face resource repository remains private and is optional for authorized collaborators.

## Automated verification

The release gate completed successfully with:

```text
RELEASE_AUDIT_OK files=318
17 passed
RELEASE_VERIFICATION_OK
```

The full robotics integration gate also completed successfully after locally importing assets:

```text
ASSET_PREPARE_OK files=405 bytes=1254970126
17 passed
INTEGRATION_VERIFICATION_OK
```

The importer merged 157 environment files and 400 DynamicAug files into 405 files. It deduplicated 151 identical overlaps, applied the declared environment-wins rule to one known conflict, and skipped one source symlink whose target was already supplied by the environment assets.

## Functional smoke checks

- All five public task entrypoints were listed by `scripts/run_task.sh list`.
- The DynamicAug `whack_a_mole_modular_mesh` configuration passed its configuration gate.
- A real 253-frame environment episode passed schema validation and import-only bridging into the ignored DynamicAug data tree.
- `CITATION.cff` parsed as valid YAML and the validated Python environment reported no broken package requirements.

## Publication action still owned by the maintainer

Before pushing, choose the public GitHub URL and add it as `repository-code` in `CITATION.cff`, then confirm the final author list. Do not import the prior asset-bearing Git history into the public repository.
