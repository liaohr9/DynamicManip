# DynamicAug public subset

This directory contains the maintained DynamicAug path used by DynamicManip to turn a collected static whack-a-mole episode into dynamic augmented demonstrations.

Included:

- `dynamic-augmentation/`: shared runtime plus the `whack_a_mole_modular_mesh` task adapter;
- `scripts/run_dynamicaug.py`: Hydra generation entrypoint;
- `scripts_sh/dynamicaug.sh`: staged extract/mask/generate wrapper;
- `environment_dynamicaug.yml` and `setup.py`;
- the original DynamicAug MIT license.

Excluded from the public source release:

- experimental/private task presets and historical research notes;
- generated HDF5, masks, videos, and visualization outputs;
- robot/object binary assets.

Prepare authorized local assets from the repository root:

```bash
bash scripts/prepare_assets.sh \
  --environment-assets /path/to/environment/assets \
  --augmentation-assets /path/to/DynamicAug/assets
```

Import and validate one environment episode:

```bash
scripts/augment_episode.sh \
  --source-h5 /path/to/episode0.hdf5 \
  --demogen-task whack_a_mole_modular_mesh \
  --import-only
```

Run the extract stage:

```bash
scripts/augment_episode.sh \
  --source-h5 /path/to/episode0.hdf5 \
  --demogen-task whack_a_mole_modular_mesh \
  --stage extract
```

The source episode is linked under ignored `augmentation/data/imported/` by default. Pass `--copy` only when an independent copy is required.
