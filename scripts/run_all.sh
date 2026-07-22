#!/usr/bin/env bash
# Purpose: Run one action across the five DynamicAug RoboTwin tasks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export LOG_FILE="${LOG_FILE:-${ROOT_DIR}/logs/eval_runs.jsonl}"

ACTION="${1:-train-eval}"
GPU_ID="${2:-0}"
SEED="${3:-0}"
CHECKPOINT_NUM="${4:-}"

TASK_KEYS=(
    beat_block
    block_ball
    catch_box
    moving_box
    whack_mole
)

case "${ACTION}" in
    collect|process|train-eval|eval|all)
        ;;
    *)
        echo "Usage: $0 [collect|process|train-eval|eval|all] [GPU_ID] [SEED] [CHECKPOINT_NUM]" >&2
        exit 2
        ;;
esac

for task_key in "${TASK_KEYS[@]}"; do
    if [[ -n "${CHECKPOINT_NUM}" ]]; then
        bash "${SCRIPT_DIR}/run_task.sh" "${ACTION}" "${task_key}" "${GPU_ID}" "${SEED}" "${CHECKPOINT_NUM}"
    else
        bash "${SCRIPT_DIR}/run_task.sh" "${ACTION}" "${task_key}" "${GPU_ID}" "${SEED}"
    fi
done
