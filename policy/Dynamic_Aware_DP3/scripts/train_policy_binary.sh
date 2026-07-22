#!/usr/bin/env bash
set -euo pipefail

DEBUG="${DEBUG:-False}"
save_ckpt="${SAVE_CKPT:-True}"
WANDB_MODE_OVERRIDE="${WANDB_MODE:-}"

alg_name="${1:?algorithm/config name is required}"
task_name="${2:?task name is required}"
setting="${3:?setting is required}"
expert_data_num="${4:?expert data num is required}"
exp_tag="${5:?experiment tag is required}"
seed="${6:?seed is required}"
gpu_id="${7:?gpu id is required}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

config_name="${alg_name}"
exp_name="${task_name}-${setting}-${exp_tag}"
run_dir="experiments/${task_name}/${exp_name}/seed_${seed}"

echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

if [[ -n "${WANDB_MODE_OVERRIDE}" ]]; then
    wandb_mode="${WANDB_MODE_OVERRIDE}"
elif [[ "${DEBUG}" == "True" ]]; then
    wandb_mode="offline"
    echo -e "\033[33mDebug mode\033[0m"
else
    wandb_mode="online"
    echo -e "\033[33mTrain mode\033[0m"
fi

extra_overrides=()
if [[ -n "${DP3_TRAIN_OVERRIDES:-}" ]]; then
    read -r -a extra_overrides <<< "${DP3_TRAIN_OVERRIDES}"
fi

cd 3D-Diffusion-Policy

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${gpu_id}"
"${PYTHON_BIN}" dp3_train.py --config-name="${config_name}.yaml" \
    task_name="${task_name}" \
    hydra.run.dir="${run_dir}" \
    training.debug="${DEBUG}" \
    training.seed="${seed}" \
    training.device="cuda:0" \
    exp_name="${exp_name}" \
    logging.mode="${wandb_mode}" \
    checkpoint.save_ckpt="${save_ckpt}" \
    expert_data_num="${expert_data_num}" \
    setting="${setting}" \
    exp_tag="${exp_tag}" \
    "${extra_overrides[@]}"
