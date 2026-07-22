# Runtime assets

DynamicManip's source release intentionally excludes robot/object meshes, textures, URDFs, and related binary assets because the combined tree does not yet have complete per-file redistribution documentation.

## Prepare assets locally

Obtain checkouts or asset directories that you are authorized to use, then run:

```bash
bash scripts/prepare_assets.sh \
  --environment-assets /path/to/environment/assets \
  --augmentation-assets /path/to/DynamicAug/assets
```

The importer:

- scans both sources and rejects unhydrated Git LFS pointers;
- keeps the portable environment copy of `embodiments/ARX-X5/curobo_tmp.yml`;
- rejects every other non-identical path conflict;
- deduplicates byte-identical overlaps;
- writes the merged tree to the ignored root `assets/` directory;
- creates `augmentation/assets -> ../assets` as a relative symlink.

The audited source revisions produce 405 files / 1,254,970,126 bytes, with 151 identical overlaps and one declared environment-wins conflict. Use `--dry-run` to inspect the inventory. Use `--force` only when intentionally replacing an existing local `assets/` directory.

These files remain local and are never staged by the repository's default ignore rules.
