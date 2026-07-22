#!/usr/bin/env bash
# Purpose: Collect RoboTwin demonstrations from the submission root.

set -euo pipefail

task_name="${1:?task name is required}"
task_config="${2:?task config is required}"
gpu_id="${3:?gpu id is required}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

export CUDA_VISIBLE_DEVICES="${gpu_id}"

PYTHONWARNINGS=ignore::UserWarning \
"${PYTHON_BIN}" script/collect_data.py "${task_name}" "${task_config}"
