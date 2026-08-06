#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DP3_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${DP3_DIR}/../.." && pwd)"

MODE="${1:-taylor}"
CHECKPOINT_NUM="${2:-100}"
GPU_ID="${3:-0}"
EVAL_TEST_NUM="${EVAL_TEST_NUM:-20}"
EVAL_LATENCY_MODE="${EVAL_LATENCY_MODE:-measured_catchup}"
EVAL_LATENCY_SOURCE="${EVAL_LATENCY_SOURCE:-model_metadata}"
EVAL_LATENCY_SCALE="${EVAL_LATENCY_SCALE:-1.0}"
EVAL_LATENCY_FIXED_MS="${EVAL_LATENCY_FIXED_MS:-0.0}"
EVAL_LATENCY_MAX_STEPS="${EVAL_LATENCY_MAX_STEPS:-0}"
EVAL_LATENCY_HOLD_ROBOT="${EVAL_LATENCY_HOLD_ROBOT:-True}"
RUN_ID="${RUN_ID:-dynamic_aware_full_20260713}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_PATH="$(command -v "${PYTHON_BIN}" 2>/dev/null || true)"
if [[ -z "${PYTHON_PATH}" && -x "${PYTHON_BIN}" ]]; then
    PYTHON_PATH="${PYTHON_BIN}"
fi
if [[ -n "${PYTHON_PATH}" ]]; then
    export PATH="$(dirname "${PYTHON_PATH}"):${PATH}"
fi

if [[ "${MODE}" != "standard" && "${MODE}" != "taylor" ]]; then
    echo "MODE must be standard or taylor, got: ${MODE}" >&2
    exit 2
fi

CONFIG_PATH="${DP3_DIR}/3D-Diffusion-Policy/diffusion_policy_3d/deploy_config/deploy_policy_dynamic_aware_ori_14.yml"
EXP_NAME="mole_whacking-stage-${RUN_ID}"
EXP_TAG="${RUN_ID}_${MODE}"
LOG_PATH="${REPO_DIR}/logs/eval_${EXP_TAG}_ckpt${CHECKPOINT_NUM}.log"
STATUS_PATH="${REPO_DIR}/logs/eval_${EXP_TAG}_ckpt${CHECKPOINT_NUM}.status"
EVAL_ROOT="${REPO_DIR}/eval_result/whack_mole/DP3/${EXP_TAG}_${CHECKPOINT_NUM}"
mkdir -p "${REPO_DIR}/logs"

write_status() {
    local state="$1"
    local exit_code="${2:-0}"
    printf 'state=%s\nmode=%s\ncheckpoint=%s\ntests=%s\nexit_code=%s\nupdated_at=%s\nlog=%s\n' \
        "${state}" "${MODE}" "${CHECKPOINT_NUM}" "${EVAL_TEST_NUM}" \
        "${exit_code}" "$(date --iso-8601=seconds)" "${LOG_PATH}" \
        > "${STATUS_PATH}"
}
on_exit() {
    local exit_code=$?
    if [[ ${exit_code} -eq 0 ]]; then
        write_status completed 0
    else
        write_status failed "${exit_code}"
    fi
}
trap on_exit EXIT

exec > >(tee -a "${LOG_PATH}") 2>&1
write_status running 0

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HYDRA_FULL_ERROR=1
export DYNAMIC_AWARE_INFERENCE_MODE="${MODE}"

echo "ENV_EVAL_START mode=${MODE} checkpoint=${CHECKPOINT_NUM} tests=${EVAL_TEST_NUM}"
cd "${REPO_DIR}"
PYTHONWARNINGS=ignore::UserWarning "${PYTHON_BIN}" script/eval_policy.py \
    --config "${CONFIG_PATH}" \
    --dont_stop true \
    --eval_test_num "${EVAL_TEST_NUM}" \
    --overrides \
    --task_name whack_mole \
    --result_task_name whack_mole \
    --exp_name "${EXP_NAME}" \
    --task_config whack_mole \
    --ckpt_setting stage \
    --expert_data_num 200 \
    --seed 0 \
    --checkpoint_seed 0 \
    --policy_name DP3 \
    --exp_tag "${EXP_TAG}" \
    --checkpoint_num "${CHECKPOINT_NUM}" \
    --checkpoint_task_name mole_whacking \
    --eval_timing_mode fixed_scene_dt \
    --eval_latency_mode "${EVAL_LATENCY_MODE}" \
    --eval_latency_source "${EVAL_LATENCY_SOURCE}" \
    --eval_latency_scale "${EVAL_LATENCY_SCALE}" \
    --eval_latency_fixed_ms "${EVAL_LATENCY_FIXED_MS}" \
    --eval_latency_max_steps "${EVAL_LATENCY_MAX_STEPS}" \
    --eval_latency_hold_robot "${EVAL_LATENCY_HOLD_ROBOT}" \
    --eval_first_spawn_wait_scene_steps 10000 \
    --eval_second_spawn_wait_scene_steps 1500 \
    --eval_third_spawn_wait_scene_steps 1500

RESULT_PATH="$(find "${EVAL_ROOT}" -type f -name _result.txt -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
if [[ -z "${RESULT_PATH}" || ! -f "${RESULT_PATH}" ]]; then
    echo "Environment evaluation did not produce _result.txt under ${EVAL_ROOT}" >&2
    exit 1
fi
echo "ENV_EVAL_RESULT ${RESULT_PATH}"
cat "${RESULT_PATH}"
echo "ENV_EVAL_COMPLETE mode=${MODE} checkpoint=${CHECKPOINT_NUM}"
