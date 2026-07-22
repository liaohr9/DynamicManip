#!/usr/bin/env bash
set -euo pipefail

config_name="${1:?DP3 config name is required}"
task_name="${2:?task name is required}"
task_config="${3:?task config is required}"
expert_data_num="${4:?expert data num is required}"
seed="${5:?seed is required}"
gpu_id="${6:?gpu id is required}"
exp_tag="${EXP_TAG:-train}"

if [[ ! -d "./data/${task_name}-${task_config}-${expert_data_num}.zarr" ]]; then
    bash process_data.sh "${task_name}" "${task_config}" "${expert_data_num}"
fi

bash scripts/train_policy_binary.sh "${config_name}" "${task_name}" "${task_config}" "${expert_data_num}" "${exp_tag}" "${seed}" "${gpu_id}"
