#!/usr/bin/env bash
set -euo pipefail

policy_name=DP3
task_name="${1:?task name is required}"
task_config="${2:?task config is required}"
ckpt_setting="${3:?checkpoint setting is required}"
expert_data_num="${4:?expert data num is required}"
seed="${5:?seed is required}"
gpu_id="${6:?gpu id is required}"
checkpoint_num="${7:-300}"
config_name="${CONFIG_NAME:-ori_14}"
exp_tag="${EXP_TAG:-test}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EVAL_LATENCY_MODE="${EVAL_LATENCY_MODE:-measured_catchup}"
EVAL_LATENCY_SOURCE="${EVAL_LATENCY_SOURCE:-model_metadata}"
EVAL_LATENCY_SCALE="${EVAL_LATENCY_SCALE:-1.0}"
EVAL_LATENCY_FIXED_MS="${EVAL_LATENCY_FIXED_MS:-0.0}"
EVAL_LATENCY_MAX_STEPS="${EVAL_LATENCY_MAX_STEPS:-0}"
EVAL_LATENCY_HOLD_ROBOT="${EVAL_LATENCY_HOLD_ROBOT:-True}"

export CUDA_VISIBLE_DEVICES="${gpu_id}"
export HYDRA_FULL_ERROR=1
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

cd ../..

status=0
PYTHONWARNINGS=ignore::UserWarning "${PYTHON_BIN}" script/eval_policy.py \
    --config "policy/${policy_name}/3D-Diffusion-Policy/diffusion_policy_3d/deploy_config/deploy_policy_${config_name}.yml" \
    --eval_test_num "${EVAL_TEST_NUM:-5}" \
    --overrides \
    --task_name "${task_name}" \
    --result_task_name "${task_name}" \
    --exp_name "${task_name}-${task_config}-${exp_tag}" \
    --task_config "${task_config}" \
    --ckpt_setting "${ckpt_setting}" \
    --expert_data_num "${expert_data_num}" \
    --seed "${seed}" \
    --checkpoint_seed "${seed}" \
    --policy_name "${policy_name}" \
    --exp_tag "${exp_tag}" \
    --checkpoint_num "${checkpoint_num}" \
    --checkpoint_task_name "${task_name}" \
    --eval_timing_mode fixed_scene_dt \
    --eval_latency_mode "${EVAL_LATENCY_MODE}" \
    --eval_latency_source "${EVAL_LATENCY_SOURCE}" \
    --eval_latency_scale "${EVAL_LATENCY_SCALE}" \
    --eval_latency_fixed_ms "${EVAL_LATENCY_FIXED_MS}" \
    --eval_latency_max_steps "${EVAL_LATENCY_MAX_STEPS}" \
    --eval_latency_hold_robot "${EVAL_LATENCY_HOLD_ROBOT}" || status=$?

if [[ "${status}" -eq 139 ]]; then
    eval_root="eval_result/${task_name}/${policy_name}/${exp_tag}_${checkpoint_num}"
    if find "${eval_root}" -mindepth 2 -maxdepth 2 -name _result.txt -print -quit 2>/dev/null | grep -q .; then
        echo "Eval command exited with 139 after _result.txt was written; continuing with recorded result." >&2
        exit 0
    fi
fi

exit "${status}"
