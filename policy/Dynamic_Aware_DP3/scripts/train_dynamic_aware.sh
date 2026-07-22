#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DP3_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${DP3_DIR}/../.." && pwd)"

RUN_ID="${1:-dynamic_aware_full_$(date +%Y%m%d_%H%M%S)}"
EPOCHS="${2:-100}"
GPU_ID="${3:-0}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-10}"
VAL_EVERY="${VAL_EVERY:-5}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

LOG_DIR="${REPO_DIR}/logs"
LOG_PATH="${LOG_DIR}/train_${RUN_ID}.log"
STATUS_PATH="${LOG_DIR}/train_${RUN_ID}.status"
mkdir -p "${LOG_DIR}"

write_status() {
    local state="$1"
    local exit_code="${2:-0}"
    printf 'state=%s\nrun_id=%s\nepoch_target=%s\nexit_code=%s\nupdated_at=%s\nlog=%s\n' \
        "${state}" "${RUN_ID}" "${EPOCHS}" "${exit_code}" \
        "$(date --iso-8601=seconds)" "${LOG_PATH}" > "${STATUS_PATH}"
}

on_exit() {
    local exit_code=$?
    if [[ ${exit_code} -eq 0 ]]; then
        write_status completed 0
    else
        write_status failed "${exit_code}"
    fi
}
on_signal() {
    local signal_name="$1"
    local exit_code="$2"
    write_status "interrupted_${signal_name}" "${exit_code}"
    trap - EXIT
    exit "${exit_code}"
}
trap on_exit EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM

exec > >(tee -a "${LOG_PATH}") 2>&1
write_status running 0

echo "TRAIN_START run_id=${RUN_ID} epochs=${EPOCHS} gpu=${GPU_ID} batch=${BATCH_SIZE}"
echo "TRAIN_LOG ${LOG_PATH}"

cd "${DP3_DIR}"
export PYTHON_BIN
export WANDB_MODE=offline
export SAVE_CKPT=True
export DP3_TRAIN_OVERRIDES="training.num_epochs=${EPOCHS} training.checkpoint_every=${CHECKPOINT_EVERY} training.val_every=${VAL_EVERY} dataloader.batch_size=${BATCH_SIZE} dataloader.num_workers=${NUM_WORKERS} val_dataloader.batch_size=${BATCH_SIZE} val_dataloader.num_workers=${NUM_WORKERS}"

scripts/train_policy_binary.sh \
    dynamic_aware_ori_14 \
    mole_whacking \
    stage \
    200 \
    "${RUN_ID}" \
    0 \
    "${GPU_ID}"

echo "TRAIN_COMPLETE run_id=${RUN_ID}"
