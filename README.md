# DynamicManip

DynamicManip is a source-only research pipeline for dynamic robot manipulation. It combines a lightweight five-task RoboTwin-compatible environment, stage-aware DP3 with Taylor inference, and a maintained static-to-dynamic DynamicAug path.

## Release status

This repository intentionally contains no third-party robot/object assets, raw or augmented demonstrations, processed training data, policy checkpoints, evaluation outputs, or developer-machine presets. These files are generated or imported locally and are ignored by Git.

The source release includes:

| Path | Purpose |
| --- | --- |
| `envs/`, `task_config/`, `description/` | Five dynamic simulation tasks and collection runtime |
| `policy/Dynamic_Aware_DP3/` | DP3 plus stage classification, stage scheduling, and Taylor inference |
| `augmentation/` | Maintained DynamicAug whack-a-mole publication subset |
| `scripts/run_task.sh` | Collection, processing, training, and evaluation orchestration |
| `scripts/augment_episode.sh` | Environment HDF5 to DynamicAug bridge |
| `scripts/prepare_assets.sh` | Local import of user-authorized external assets |

## Supported tasks

| Task key | Environment task | Task config |
| --- | --- | --- |
| `beat_block` | `beat_block` | `beat_block` |
| `block_ball` | `block_ball` | `block_ball` |
| `catch_box` | `catch_box` | `catch_box` |
| `moving_box` | `moving_box` | `moving_box` |
| `whack_mole` | `whack_mole` | `whack_mole` |

The public DynamicAug subset currently exposes the validated `whack_a_mole_modular_mesh` augmentation path. The environment and policy retain all five task entrypoints.

## Installation

The validated runtime uses Python 3.10, Torch `2.12.1+cu130`, CUDA 13.0, PyTorch3D `0.7.8`, cuRobo `0.7.8.post1.dev0`, and SAPIEN `3.0.0b1` on an RTX 5090.

Clone the source repository:

```bash
git clone git@github.com:liaohr9/DynamicManip.git
cd DynamicManip
```

Create the base environment:

```bash
conda env create -f environment.yml
conda activate dynamicmanip
```

Install a CUDA/Torch/PyTorch3D/cuRobo stack appropriate for your GPU, then install the project layers:

```bash
python -m pip install -r requirements-runtime.txt
python -m pip install -r requirements-dynamic-aware.txt
python -m pip install -e augmentation
export PYTHON_BIN="$(command -v python)"
```

See [docs/INSTALL.md](docs/INSTALL.md) for the complete version and verification notes.

## Prepare runtime assets

Binary assets are not distributed under this repository's MIT license. Obtain environment and DynamicAug asset directories that you are authorized to use, then run:

```bash
bash scripts/prepare_assets.sh \
  --environment-assets /path/to/environment/assets \
  --augmentation-assets /path/to/DynamicAug/assets
```

The importer rejects Git LFS pointers and unknown conflicts, deduplicates identical files, writes ignored `assets/`, and creates `augmentation/assets -> ../assets`. The audited source revisions produce 405 files / 1.255 GB. See [docs/ASSETS.md](docs/ASSETS.md).

## Verify the checkout

Source-only gates do not require runtime assets:

```bash
bash scripts/verify_release.sh
```

Full integration gates require the robotics environment and imported assets:

```bash
bash scripts/verify_integration.sh
```

## Collect local data

List the fixed task set:

```bash
bash scripts/run_task.sh list
```

Collect one task:

```bash
RUN_ID=collect_$(date +%Y%m%d_%H%M%S) EXPERT_DATA_NUM=200 \
  bash scripts/run_task.sh collect block_ball 4
```

Raw environment episodes remain under ignored `data/` and are never hosted by this project.

Process, train, and evaluate one collected run:

```bash
RUN_ID=<same_run_id> EXPERT_DATA_NUM=200 \
  bash scripts/run_task.sh process block_ball 4

RUN_ID=<same_run_id> EXPERT_DATA_NUM=200 \
  bash scripts/run_task.sh train-eval block_ball 4 0
```

## Stage-aware DP3

Convert 200 stage-labelled HDF5 episodes with an episode-level 160/20/20 split:

```bash
python policy/Dynamic_Aware_DP3/scripts/process_stage_data.py \
  --input-dir data/dynamic_augmented/v1/mole_whacking \
  --output-zarr policy/Dynamic_Aware_DP3/data/mole_whacking-stage-200.zarr \
  --manifest policy/Dynamic_Aware_DP3/data/mole_whacking-stage-200.split.json \
  --num-episodes 200 --val-count 20 --test-count 20
```

Train 100 epochs:

```bash
policy/Dynamic_Aware_DP3/scripts/train_dynamic_aware.sh \
  dynamic_aware_full 100 0
```

Run held-out standard/Taylor inference:

```bash
python policy/Dynamic_Aware_DP3/scripts/eval_dynamic_aware_offline.py \
  --exp-dir <experiment_seed_dir> \
  --checkpoint <checkpoint_path>
```

Run matched environment evaluations:

```bash
EVAL_TEST_NUM=20 policy/Dynamic_Aware_DP3/scripts/eval_dynamic_aware_env.sh standard 100 0
EVAL_TEST_NUM=20 policy/Dynamic_Aware_DP3/scripts/eval_dynamic_aware_env.sh taylor 100 0
```

Environment evaluation is latency-aware by default; no separate evaluator
command or script is required. Existing evaluation commands read DP3's
CUDA-synchronized inference latency for each fresh policy prediction, advance
scene physics while holding the observed robot state, and only then apply the
newly predicted action. Buffered actions from the same prediction are not
charged again.

For simulator timestep $\Delta t_{\mathrm{sim}}$, inference $k$ advances

$$
N_k = \left\lfloor
\frac{t_{\mathrm{infer}}^{(k)}}{\Delta t_{\mathrm{sim}}} + r_{k-1}
\right\rfloor,
\qquad
r_k = \frac{t_{\mathrm{infer}}^{(k)}}{\Delta t_{\mathrm{sim}}} + r_{k-1} - N_k,
$$

with $r_0=0$. A near-integer tolerance prevents floating-point
representations of a nominal timestep from losing a step. At 250 Hz, for
example, 40 ms advances 10 scene steps and 100 ms advances 25.

The default is `EVAL_LATENCY_MODE=measured_catchup` with
`EVAL_LATENCY_SOURCE=model_metadata`. Useful controls are:

```bash
# Reproduce the conventional simulator behavior.
EVAL_LATENCY_MODE=none bash scripts/run_task.sh eval whack_mole 0 0 300

# Deterministic 40 ms latency injection for validation.
EVAL_LATENCY_MODE=fixed_catchup EVAL_LATENCY_FIXED_MS=40 \
  bash scripts/run_task.sh eval whack_mole 0 0 300
```

`EVAL_LATENCY_SOURCE=wall_clock` uses CUDA-synchronized end-to-end prediction
wall time. `EVAL_LATENCY_SCALE` scales the charged delay,
`EVAL_LATENCY_MAX_STEPS=0` means no cap, and
`EVAL_LATENCY_HOLD_ROBOT=True` holds the current joint and gripper targets
during catch-up. Every run records its settings in `_result.txt`, per-inference
catch-up events in `latency_catchup.jsonl`, and DP3 inference metadata in
`dynamic_inference.jsonl`.

Validated metrics are summarized in [docs/RESULTS.md](docs/RESULTS.md).

## Environment to DynamicAug

Import an environment episode without generating data:

```bash
scripts/augment_episode.sh \
  --source-h5 /path/to/episode0.hdf5 \
  --demogen-task whack_a_mole_modular_mesh \
  --import-only
```

Export the first frame for mask preparation:

```bash
scripts/augment_episode.sh \
  --source-h5 /path/to/episode0.hdf5 \
  --demogen-task whack_a_mole_modular_mesh \
  --stage extract
```

The default import is a symlink under ignored `augmentation/data/imported/`. Pass `--copy` only when an independent HDF5 copy is required.

## Optional restricted research resources

The existing `liaohr9/DynamicManip-Resources` Hugging Face repository remains private while its asset/data distribution terms are reviewed. Authorized collaborators may use:

```bash
export HF_TOKEN=hf_your_read_token
bash scripts/download_resources.sh training
```

The public source release does not require this repository: users can collect, augment, and process their own episodes. Never place a token in a script or Git commit.

## Publication boundaries

- Git history is source-only.
- `assets/`, `data/`, Zarr, HDF5, checkpoints, logs, and evaluation outputs are ignored.
- No environment-collected raw episode is hosted.
- Third-party license and provenance details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [PROVENANCE.md](PROVENANCE.md).
- Contribution and security guidance are in [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License and citation

The repository root is MIT licensed. DynamicAug and upstream DP3 retain their own MIT copyright notices beside their source. Binary assets are explicitly outside the root license grant.

See [CITATION.cff](CITATION.cff) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before publishing derived work.
