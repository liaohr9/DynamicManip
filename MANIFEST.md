# Package manifest

## Included source families

- `scripts/`: five-task orchestration wrappers, smoke wrappers, and result helpers.
- `collect_data.sh`: collection entrypoint from the package root.
- `task_config/`: shared configs plus five short task configs only.
- `envs/`: shared runtime env code plus one standalone env module for each of the five tasks.
- `script/`: RoboTwin collection/evaluation Python entrypoints used by the runners.
- `description/`: instruction generation code and required task/object descriptions.
- `scripts/prepare_assets.py`: imports user-authorized robot/object assets into the ignored local `assets/` tree.
- `policy/Dynamic_Aware_DP3/`: DP3 process/train/eval source with `ori_14` configs and RoboTwin-style compatibility entrypoints.

## Fixed task set

- `beat_block`
- `block_ball`
- `catch_box`
- `moving_box`
- `whack_mole`

## Task config files

- `task_config/beat_block.yml`
- `task_config/block_ball.yml`
- `task_config/catch_box.yml`
- `task_config/moving_box.yml`
- `task_config/whack_mole.yml`
- `task_config/_camera_config.yml`
- `task_config/_embodiment_config.yml`
- `task_config/_eval_step_limit.yml`

## Excluded generated/heavy artifacts

- third-party robot/object binary assets under `assets/`
- raw collection outputs under `data/`
- processed zarr datasets under `policy/Dynamic_Aware_DP3/data/`
- checkpoints and experiments under `policy/Dynamic_Aware_DP3/experiments/` and `policy/Dynamic_Aware_DP3/checkpoints/`
- evaluation outputs under `eval_result/`
- logs under `logs/`
- Python caches, model weights, archives, and binary data products

## Packaging rule

The public Git history is source-only. It must not contain third-party binary assets, raw/augmented datasets, checkpoints, or evaluation outputs. Runtime assets are prepared locally with `scripts/prepare_assets.sh`. Keep the repository aligned with the RoboTwin-compatible root layout, but do not add unrelated tasks, policies, private presets, or generated artifacts.
