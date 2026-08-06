#!/usr/bin/env bash
# Purpose: Run the five DynamicAug RoboTwin tasks from this standalone package root.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DP3_DIR="${ROOT_DIR}/policy/Dynamic_Aware_DP3"
CONFIG_NAME="ori_14"
EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-200}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_FILE="${LOG_FILE:-${ROOT_DIR}/logs/eval_runs.jsonl}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_DIR="$(dirname "${PYTHON_BIN}")"
if [[ "${PYTHON_DIR}" != "." && -d "${PYTHON_DIR}" ]]; then
    export PATH="${PYTHON_DIR}:${PATH}"
fi
RESUME_COLLECTION="${RESUME_COLLECTION:-0}"
RESUME_TRAINING="${RESUME_TRAINING:-0}"
EVAL_TEST_NUM="${EVAL_TEST_NUM:-5}"
EVAL_LATENCY_MODE="${EVAL_LATENCY_MODE:-measured_catchup}"
EVAL_LATENCY_SOURCE="${EVAL_LATENCY_SOURCE:-model_metadata}"
EVAL_LATENCY_SCALE="${EVAL_LATENCY_SCALE:-1.0}"
EVAL_LATENCY_FIXED_MS="${EVAL_LATENCY_FIXED_MS:-0.0}"
EVAL_LATENCY_MAX_STEPS="${EVAL_LATENCY_MAX_STEPS:-0}"
EVAL_LATENCY_HOLD_ROBOT="${EVAL_LATENCY_HOLD_ROBOT:-True}"

TASK_KEYS=(
    beat_block
    block_ball
    catch_box
    moving_box
    whack_mole
)

declare -A TASK_NAME=(
    [beat_block]=beat_block
    [block_ball]=block_ball
    [catch_box]=catch_box
    [moving_box]=moving_box
    [whack_mole]=whack_mole
)

declare -A TASK_CONFIG=(
    [beat_block]=beat_block
    [block_ball]=block_ball
    [catch_box]=catch_box
    [moving_box]=moving_box
    [whack_mole]=whack_mole
)

declare -A EXP_PREFIX=(
    [beat_block]=beat_block_lb_dynamic
    [block_ball]=block_ball_lb_dynamic
    [catch_box]=catch_box_lb_dynamic
    [moving_box]=moving_box_lb_dynamic
    [whack_mole]=whack_mole_lb_dynamic
)

usage() {
    cat <<EOF
Usage:
  $0 list
  $0 list-full
  $0 collect TASK_KEY [GPU_ID]
  $0 process TASK_KEY [GPU_ID]
  $0 train-eval TASK_KEY [GPU_ID] [SEED] [CHECKPOINT_NUM]
  $0 eval TASK_KEY [GPU_ID] [SEED] [CHECKPOINT_NUM]
  $0 all TASK_KEY [GPU_ID] [SEED] [CHECKPOINT_NUM]

Task keys:
  ${TASK_KEYS[*]}

Environment:
  RUN_ID=${RUN_ID}
  EXPERT_DATA_NUM=${EXPERT_DATA_NUM}
  LOG_FILE=${LOG_FILE}
  PYTHON_BIN=${PYTHON_BIN}
  EVAL_TEST_NUM=${EVAL_TEST_NUM}
  EVAL_LATENCY_MODE=${EVAL_LATENCY_MODE}
  EVAL_LATENCY_SOURCE=${EVAL_LATENCY_SOURCE}
  EVAL_LATENCY_SCALE=${EVAL_LATENCY_SCALE}
  EVAL_LATENCY_FIXED_MS=${EVAL_LATENCY_FIXED_MS}
  EVAL_LATENCY_MAX_STEPS=${EVAL_LATENCY_MAX_STEPS}
  EVAL_LATENCY_HOLD_ROBOT=${EVAL_LATENCY_HOLD_ROBOT}
  RESUME_COLLECTION=1 allows continuing an existing copied-config data directory.
  RESUME_TRAINING=1 allows resuming an existing copied-config experiment directory without a checkpoint.
EOF
}

require_task() {
    local task_key="$1"
    if [[ -z "${TASK_NAME[$task_key]+set}" ]]; then
        echo "Unknown TASK_KEY: ${task_key}" >&2
        usage >&2
        exit 2
    fi
}

print_tasks() {
    for task_key in "${TASK_KEYS[@]}"; do
        printf '%s\ttask=%s\tdp3=%s\troot=%s\n' \
            "${task_key}" "${TASK_NAME[$task_key]}" "${CONFIG_NAME}" "${ROOT_DIR}"
    done
}

print_tasks_full() {
    for task_key in "${TASK_KEYS[@]}"; do
        printf '%s\ttask=%s\ttemplate_config=%s\trun_config=%s\tdp3=%s\troot=%s\n' \
            "${task_key}" "${TASK_NAME[$task_key]}" "${TASK_CONFIG[$task_key]}" "${TASK_CONFIG[$task_key]}_${RUN_ID}" "${CONFIG_NAME}" "${ROOT_DIR}"
    done
}

validate_run_id() {
    if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
        echo "RUN_ID may only contain letters, numbers, underscore, dot, and dash: ${RUN_ID}" >&2
        exit 2
    fi
}

setup_logging() {
    local action="$1"
    local task_key="$2"
    mkdir -p "${ROOT_DIR}/logs"
    RUN_LOG="${ROOT_DIR}/logs/${RUN_ID}_${task_key}_${action}.log"
    exec > >(tee -a "${RUN_LOG}") 2>&1
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] action=${action} task=${task_key} run_id=${RUN_ID}"
    echo "root=${ROOT_DIR}"
    echo "log=${RUN_LOG}"
}

ensure_task_config() {
    local task_config="$1"
    local path="${ROOT_DIR}/task_config/${task_config}.yml"
    if [[ ! -f "${path}" ]]; then
        echo "Missing task_config: ${path}" >&2
        exit 1
    fi
}

prepare_run_task_config() {
    local template_config="$1"
    local run_config="${template_config}_${RUN_ID}"
    local template_path="${ROOT_DIR}/task_config/${template_config}.yml"
    local run_path="${ROOT_DIR}/task_config/${run_config}.yml"

    ensure_task_config "${template_config}"
    if [[ -f "${run_path}" ]]; then
        echo "Using existing run task_config: ${run_path}" >&2
        printf '%s\n' "${run_config}"
        return
    fi

    {
        echo "# Created: $(date '+%Y-%m-%d %H:%M:%S %Z')"
        echo "# Purpose: Per-run DynamicAug task config copy for RUN_ID=${RUN_ID}."
        echo "# Source: task_config/${template_config}.yml"
        sed '/^# Created:/d;/^# Purpose:/d;/^# Source:/d;s/^episode_num:.*/episode_num: '"${EXPERT_DATA_NUM}"'/' "${template_path}"
    } > "${run_path}"
    echo "Created run task_config: ${run_path}" >&2
    printf '%s\n' "${run_config}"
}

ensure_deploy_config() {
    local config_path="${ROOT_DIR}/policy/Dynamic_Aware_DP3/3D-Diffusion-Policy/diffusion_policy_3d/deploy_config/deploy_policy_${CONFIG_NAME}.yml"
    if [[ -f "${config_path}" ]]; then
        return
    fi
    echo "Creating deploy config: ${config_path}"
    (cd "${ROOT_DIR}" && "${PYTHON_BIN}" policy/Dynamic_Aware_DP3/scripts/create_deploy_config.py --policy_name DP3 --config_name "${CONFIG_NAME}")
}

collection_complete() {
    local task_name="$1"
    local task_config="$2"
    local data_dir="${ROOT_DIR}/data/${task_name}/${task_config}"
    local expected_count="${EXPERT_DATA_NUM}"
    local hdf5_count
    local video_count
    local instruction_count

    if [[ ! -d "${data_dir}/data" || ! -d "${data_dir}/instructions" || ! -d "${data_dir}/video" ]]; then
        return 1
    fi
    hdf5_count="$(find "${data_dir}/data" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)"
    video_count="$(find "${data_dir}/video" -maxdepth 1 -type f -name 'episode*.mp4' | wc -l)"
    instruction_count="$(find "${data_dir}/instructions" -maxdepth 1 -type f -name 'episode*.json' | wc -l)"
    [[ "${hdf5_count}" -ge "${expected_count}" && "${video_count}" -ge "${expected_count}" && "${instruction_count}" -ge "${expected_count}" ]]
}

collect_task() {
    local task_name="$1"
    local task_config="$2"
    local gpu_id="$3"
    local data_dir="${ROOT_DIR}/data/${task_name}/${task_config}"
    local status=0

    ensure_task_config "${task_config}"
    if [[ -d "${data_dir}/data" ]] && compgen -G "${data_dir}/data/episode*.hdf5" >/dev/null; then
        if [[ "${RESUME_COLLECTION}" != "1" ]]; then
            echo "Refusing to append to existing collection data: ${data_dir}" >&2
            echo "Use a fresh RUN_ID or set RESUME_COLLECTION=1 to continue intentionally." >&2
            exit 1
        fi
    fi

    unset LOOPBREAKER_CUROBO_PROFILE
    export LOOPBREAKER_PIN_THREADS="${LOOPBREAKER_PIN_THREADS:-1}"
    (cd "${ROOT_DIR}" && bash collect_data.sh "${task_name}" "${task_config}" "${gpu_id}") || status=$?
    if [[ "${status}" -eq 0 ]]; then
        return
    fi
    if [[ "${status}" -eq 139 ]] && collection_complete "${task_name}" "${task_config}"; then
        echo "Collection command exited with 139 after required artifacts and video were written; continuing with collected data." >&2
        return
    fi
    exit "${status}"
}

zarr_dataset_complete() {
    local zarr_path="$1"
    [[ -d "${zarr_path}/data/point_cloud" && -d "${zarr_path}/data/state" && -d "${zarr_path}/data/action" && -d "${zarr_path}/meta/episode_ends" ]]
}

process_task_data() {
    local task_name="$1"
    local task_config="$2"
    local raw_dir="${ROOT_DIR}/data/${task_name}/${task_config}"
    local zarr_path="${DP3_DIR}/data/${task_name}-${task_config}-${EXPERT_DATA_NUM}.zarr"

    if zarr_dataset_complete "${zarr_path}"; then
        echo "Dataset already exists, keeping it: ${zarr_path}"
        return
    fi
    if [[ -d "${zarr_path}" ]]; then
        local quarantine_path="${zarr_path}.incomplete_${RUN_ID}_$(date +%Y%m%d_%H%M%S)"
        echo "Moving incomplete dataset aside before reprocessing: ${zarr_path} -> ${quarantine_path}"
        mv "${zarr_path}" "${quarantine_path}"
    fi

    if [[ ! -d "${raw_dir}/data" ]] || ! compgen -G "${raw_dir}/data/episode*.hdf5" >/dev/null; then
        echo "Missing collected HDF5 data for processing: ${raw_dir}/data" >&2
        echo "Run collect first with the same RUN_ID, or set RUN_ID to an existing collected run." >&2
        exit 1
    fi
    if [[ ! -f "${raw_dir}/instructions/episode0.json" ]]; then
        echo "Missing generated instructions for processing: ${raw_dir}/instructions/episode0.json" >&2
        echo "Collection must finish successfully so description/gen_episode_instructions.sh runs." >&2
        exit 1
    fi

    (cd "${DP3_DIR}" && bash scripts_sh/process_data.sh "${task_name}" "${task_config}" "${EXPERT_DATA_NUM}")
}

checkpoint_complete() {
    local ckpt_path="$1"
    [[ -f "${ckpt_path}" ]] || return 1
    "${PYTHON_BIN}" - "${ckpt_path}" <<'PY'
import sys
import torch
try:
    torch.load(sys.argv[1], map_location="cpu")
except Exception:
    raise SystemExit(1)
PY
}

find_latest_checkpoint_num() {
    local ckpt_dir="$1"
    local max_num=-1
    local selected=""
    local file base name num

    while IFS= read -r -d '' file; do
        base="$(basename "${file}")"
        name="${base%.ckpt}"
        if [[ "${name}" =~ ^[0-9]+$ ]] && checkpoint_complete "${file}"; then
            num="${name}"
            if (( num > max_num )); then
                max_num="${num}"
                selected="${num}"
            fi
        fi
    done < <(find "${ckpt_dir}" -maxdepth 1 -type f -name '*.ckpt' -print0 2>/dev/null)

    if [[ -z "${selected}" ]]; then
        return 1
    fi
    printf '%s\n' "${selected}"
}

train_if_needed() {
    local task_name="$1"
    local task_config="$2"
    local exp_tag="$3"
    local seed="$4"
    local gpu_id="$5"
    local requested_checkpoint="$6"
    local exp_name="${task_name}-${task_config}-${exp_tag}"
    local ckpt_dir="${DP3_DIR}/experiments/${task_name}/${exp_name}/seed_${seed}/wo_color_pc"

    if [[ -n "${requested_checkpoint}" && -f "${ckpt_dir}/${requested_checkpoint}.ckpt" ]] && checkpoint_complete "${ckpt_dir}/${requested_checkpoint}.ckpt"; then
        echo "Checkpoint found, skipping training: ${ckpt_dir}/${requested_checkpoint}.ckpt"
        return
    fi

    if find_latest_checkpoint_num "${ckpt_dir}" >/dev/null; then
        echo "Existing checkpoint found in ${ckpt_dir}, skipping training."
        return
    fi

    if [[ -d "${ckpt_dir}" && "${RESUME_TRAINING}" != "1" ]]; then
        echo "Experiment directory exists without a numeric checkpoint: ${ckpt_dir}" >&2
        echo "Set RESUME_TRAINING=1 to resume intentionally, or use a fresh RUN_ID." >&2
        exit 1
    fi

    (cd "${DP3_DIR}" && bash scripts/train_policy_binary.sh "${CONFIG_NAME}" "${task_name}" "${task_config}" "${EXPERT_DATA_NUM}" "${exp_tag}" "${seed}" "${gpu_id}")
}

select_checkpoint_num() {
    local task_name="$1"
    local task_config="$2"
    local exp_tag="$3"
    local seed="$4"
    local requested_checkpoint="$5"
    local exp_name="${task_name}-${task_config}-${exp_tag}"
    local ckpt_dir="${DP3_DIR}/experiments/${task_name}/${exp_name}/seed_${seed}/wo_color_pc"

    if [[ -n "${requested_checkpoint}" ]]; then
        if [[ ! -f "${ckpt_dir}/${requested_checkpoint}.ckpt" ]] || ! checkpoint_complete "${ckpt_dir}/${requested_checkpoint}.ckpt"; then
            echo "Requested checkpoint is missing or invalid: ${ckpt_dir}/${requested_checkpoint}.ckpt" >&2
            exit 1
        fi
        printf '%s\n' "${requested_checkpoint}"
        return
    fi

    if [[ -f "${ckpt_dir}/300.ckpt" ]]; then
        printf '300\n'
        return
    fi

    if ! find_latest_checkpoint_num "${ckpt_dir}"; then
        echo "No checkpoint found in ${ckpt_dir}" >&2
        exit 1
    fi
}

eval_task() {
    local task_key="$1"
    local task_name="$2"
    local task_config="$3"
    local exp_tag="$4"
    local seed="$5"
    local gpu_id="$6"
    local checkpoint_num="$7"
    local exp_name="${task_name}-${task_config}-${exp_tag}"
    local config_path="${ROOT_DIR}/policy/Dynamic_Aware_DP3/3D-Diffusion-Policy/diffusion_policy_3d/deploy_config/deploy_policy_${CONFIG_NAME}.yml"
    local eval_root="${ROOT_DIR}/eval_result/${task_name}/DP3/${exp_tag}_${checkpoint_num}"
    local eval_dir
    local status=0

    ensure_deploy_config
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    export HYDRA_FULL_ERROR=1

    local overrides=(
        --task_name "${task_name}"
        --result_task_name "${task_name}"
        --exp_name "${exp_name}"
        --task_config "${task_config}"
        --ckpt_setting "${task_config}"
        --expert_data_num "${EXPERT_DATA_NUM}"
        --seed "${seed}"
        --checkpoint_seed "${seed}"
        --policy_name DP3
        --exp_tag "${exp_tag}"
        --checkpoint_num "${checkpoint_num}"
        --checkpoint_task_name "${task_name}"
        --eval_timing_mode fixed_scene_dt
        --eval_latency_mode "${EVAL_LATENCY_MODE}"
        --eval_latency_source "${EVAL_LATENCY_SOURCE}"
        --eval_latency_scale "${EVAL_LATENCY_SCALE}"
        --eval_latency_fixed_ms "${EVAL_LATENCY_FIXED_MS}"
        --eval_latency_max_steps "${EVAL_LATENCY_MAX_STEPS}"
        --eval_latency_hold_robot "${EVAL_LATENCY_HOLD_ROBOT}"
    )

    if [[ "${task_key}" == "whack_mole" ]]; then
        overrides+=(
            --eval_first_spawn_wait_scene_steps 10000
            --eval_second_spawn_wait_scene_steps 1500
            --eval_third_spawn_wait_scene_steps 1500
        )
    fi

    (cd "${ROOT_DIR}" && PYTHONWARNINGS=ignore::UserWarning "${PYTHON_BIN}" script/eval_policy.py --config "${config_path}" --dont_stop true --eval_test_num "${EVAL_TEST_NUM}" --overrides "${overrides[@]}") || status=$?

    if [[ ! -d "${eval_root}" ]]; then
        echo "Eval root not found after evaluation: ${eval_root}" >&2
        exit "${status:-1}"
    fi
    eval_dir="$(find "${eval_root}" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
    if [[ -z "${eval_dir}" ]]; then
        echo "No eval result directory found under ${eval_root}" >&2
        exit "${status:-1}"
    fi
    if [[ "${status}" -ne 0 ]]; then
        if [[ "${status}" -eq 139 && -f "${eval_dir}/_result.txt" ]]; then
            echo "Eval command exited with 139 after _result.txt was written; continuing with recorded result." >&2
        else
            exit "${status}"
        fi
    fi

    "${PYTHON_BIN}" "${SCRIPT_DIR}/append_eval_log.py" \
        --log-file "${LOG_FILE}" \
        --task-key "${task_key}" \
        --task-name "${task_name}" \
        --task-config "${task_config}" \
        --config-name "${CONFIG_NAME}" \
        --exp-tag "${exp_tag}" \
        --seed "${seed}" \
        --checkpoint-num "${checkpoint_num}" \
        --eval-dir "${eval_dir}" \
        --train-log "${RUN_LOG}" \
        --run-id "${RUN_ID}"
}

run_task_action() {
    local action="$1"
    local task_key="$2"
    local gpu_id="${3:-0}"
    local seed="${4:-0}"
    local requested_checkpoint="${5:-}"

    require_task "${task_key}"
    setup_logging "${action}" "${task_key}"

    local task_name="${TASK_NAME[$task_key]}"
    local template_config="${TASK_CONFIG[$task_key]}"
    local task_config
    task_config="$(prepare_run_task_config "${template_config}")"
    local exp_tag="${EXP_PREFIX[$task_key]}_${RUN_ID}"
    local checkpoint_num

    echo "task_name=${task_name}"
    echo "template_config=${template_config}"
    echo "task_config=${task_config}"
    echo "dp3_config=${CONFIG_NAME}"
    echo "expert_data_num=${EXPERT_DATA_NUM}"
    echo "exp_tag=${exp_tag}"
    echo "gpu_id=${gpu_id} seed=${seed} requested_checkpoint=${requested_checkpoint:-auto}"

    case "${action}" in
        collect)
            collect_task "${task_name}" "${task_config}" "${gpu_id}"
            ;;
        process)
            process_task_data "${task_name}" "${task_config}"
            ;;
        train-eval)
            process_task_data "${task_name}" "${task_config}"
            train_if_needed "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${gpu_id}" "${requested_checkpoint}"
            checkpoint_num="$(select_checkpoint_num "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${requested_checkpoint}")"
            eval_task "${task_key}" "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${gpu_id}" "${checkpoint_num}"
            ;;
        eval)
            checkpoint_num="$(select_checkpoint_num "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${requested_checkpoint}")"
            eval_task "${task_key}" "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${gpu_id}" "${checkpoint_num}"
            ;;
        all)
            collect_task "${task_name}" "${task_config}" "${gpu_id}"
            process_task_data "${task_name}" "${task_config}"
            train_if_needed "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${gpu_id}" "${requested_checkpoint}"
            checkpoint_num="$(select_checkpoint_num "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${requested_checkpoint}")"
            eval_task "${task_key}" "${task_name}" "${task_config}" "${exp_tag}" "${seed}" "${gpu_id}" "${checkpoint_num}"
            ;;
        *)
            echo "Unknown action: ${action}" >&2
            usage >&2
            exit 2
            ;;
    esac
}

main() {
    validate_run_id
    local action="${1:-}"
    if [[ -z "${action}" ]]; then
        usage >&2
        exit 2
    fi

    if [[ "${action}" == "list" ]]; then
        print_tasks
        return
    fi
    if [[ "${action}" == "list-full" ]]; then
        print_tasks_full
        return
    fi

    local task_key="${2:-}"
    if [[ -z "${task_key}" ]]; then
        echo "TASK_KEY is required for action ${action}" >&2
        usage >&2
        exit 2
    fi
    run_task_action "${action}" "${task_key}" "${3:-0}" "${4:-0}" "${5:-}"
}

main "$@"
