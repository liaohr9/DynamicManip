#!/usr/bin/env bash
# DynamicAug main entry (RoboTwin-style).
#
# Flag style:
#   bash dynamicaug.sh --demogen_task <cfg> --task_name <task> --task_config <cfg> --episode_idx <N> --stage gen
#
# Positional style (recommended; minimize "--"):
#   bash dynamicaug.sh <demogen_task> <task_name> <task_config> <episode_idx> [stage] [range] [mode] [n_gen] [render_video] [mask_idx]
#   bash dynamicaug.sh <demogen_task> </abs/episode0.hdf5> [mask_idx] [stage] [range] [mode] [n_gen] [render_video]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DYNAMICAUG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export DYNAMICAUG_ROOT
export DYNAMICAUG_DATA_ROOT="${DYNAMICAUG_DATA_ROOT:-${DYNAMICAUG_ROOT}/data}"
export DYNAMICAUG_ASSETS_ROOT="${DYNAMICAUG_ASSETS_ROOT:-${DYNAMICAUG_ROOT}/assets}"
# shellcheck source=shared/colors.sh
source "${SCRIPT_DIR}/shared/colors.sh"

usage() {
  cat >&2 <<'EOF'
Usage:
  # Flag style
  bash dynamicaug.sh \
    --demogen_task <hydra_config_base> \
    [--source_h5 /abs/episode0.hdf5 | --task_name <robotwin_task> --task_config <robotwin_cfg> --episode_idx <N>] \
    [--mask_idx <N>] \
    [--stage extract|wait_mask|gen|all] \
    [--camera head_camera] [--frame 0] \
    [--range <name>] [--mode random|grid] [--n_gen <int>] [--batch_size <int>] [--render_video True|False] \
    [--dataset_dir /abs/path/to/_episodes] [--all]

  # Positional style (RoboTwin-like)
  bash dynamicaug.sh <demogen_task> <task_name> <task_config> <episode_idx> [stage] [range] [mode] [n_gen] [render_video] [mask_idx]
  bash dynamicaug.sh <demogen_task> </abs/episode0.hdf5> [mask_idx] [stage] [range] [mode] [n_gen] [render_video]

Stages:
  extract   Export first frame into DynamicAug sam_mask folder (DEFAULT).
  mask      Run LangSAM to auto-generate object/target masks.
  wait_mask Block until required mask jpgs exist.
  gen       Run DynamicAug (requires masks ready).
  all       extract -> wait_mask -> gen
  auto      extract -> mask -> wait_mask -> gen (one-click, no manual mask)
  viz       Visualize latest generated dataset (randomly sample up to 20 episodes).
EOF
}

DYNAMICAUG_TASK=""
SOURCE_H5=""
TASK_NAME=""
TASK_CONFIG=""
EPISODE_IDX="0"
MASK_IDX=""
STAGE="extract"
CAMERA="head_camera"
FRAME_IDX="0"

OVR_RANGE=""
OVR_MODE=""
OVR_NGEN=""
OVR_BATCH_SIZE=""
OVR_RENDER=""
OVR_DATASET_DIR=""
OVR_VIS_ALL="0"

is_h5_path() {
  local p="$1"
  [[ -n "${p}" ]] || return 1
  [[ "${p}" == *.h5 || "${p}" == *.hdf5 ]] || return 1
  [[ -f "${p}" ]] || return 1
  return 0
}

# Positional parse
if [[ $# -gt 0 ]] && [[ "${1}" != -* ]]; then
  DYNAMICAUG_TASK="$1"; shift || true
  if [[ $# -gt 0 ]] && is_h5_path "$1"; then
    SOURCE_H5="$1"; shift || true
    if [[ $# -gt 0 ]] && [[ "${1}" =~ ^[0-9]+$ ]]; then
      MASK_IDX="$1"; shift || true
    fi
    STAGE="${1:-extract}"; shift || true
    OVR_RANGE="${1:-}"; shift || true
    OVR_MODE="${1:-}"; shift || true
    OVR_NGEN="${1:-}"; shift || true
    OVR_BATCH_SIZE="${1:-}"; shift || true
    OVR_RENDER="${1:-}"; shift || true
  else
    TASK_NAME="${1:-}"; shift || true
    TASK_CONFIG="${1:-}"; shift || true
    EPISODE_IDX="${1:-0}"; shift || true
    STAGE="${1:-extract}"; shift || true
    OVR_RANGE="${1:-}"; shift || true
    OVR_MODE="${1:-}"; shift || true
    OVR_NGEN="${1:-}"; shift || true
    OVR_BATCH_SIZE="${1:-}"; shift || true
    OVR_RENDER="${1:-}"; shift || true
    MASK_IDX="${1:-}"
  fi
fi

# Flag parse
while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DYNAMICAUG_TASK="$2"; shift 2;;
    --source_h5) SOURCE_H5="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --episode_idx) EPISODE_IDX="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --stage) STAGE="$2"; shift 2;;
    --camera) CAMERA="$2"; shift 2;;
    --frame) FRAME_IDX="$2"; shift 2;;
    --range) OVR_RANGE="$2"; shift 2;;
    --mode) OVR_MODE="$2"; shift 2;;
    --n_gen) OVR_NGEN="$2"; shift 2;;
    --batch_size) OVR_BATCH_SIZE="$2"; shift 2;;
    --render_video) OVR_RENDER="$2"; shift 2;;
    --dataset_dir) OVR_DATASET_DIR="$2"; shift 2;;
    --all) OVR_VIS_ALL="1"; shift 1;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2;;
  esac
done

[[ -n "${DYNAMICAUG_TASK}" ]] || { usage; echo "demogen_task is required" >&2; exit 2; }

if [[ -z "${MASK_IDX}" ]]; then
  MASK_IDX="${EPISODE_IDX}"
fi

COMMON_SRC_ARGS=(
  --demogen_task "${DYNAMICAUG_TASK}"
  --mask_idx "${MASK_IDX}"
  --source_h5 "${SOURCE_H5}"
  --task_name "${TASK_NAME}"
  --task_config "${TASK_CONFIG}"
  --episode_idx "${EPISODE_IDX}"
)

case "${STAGE}" in
  extract)
    EXPORT_ARGS=(
      --demogen_task "${DYNAMICAUG_TASK}"
      --source_h5 "${SOURCE_H5}"
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}"
      --mask_idx "${MASK_IDX}"
      --camera "${CAMERA}" --frame "${FRAME_IDX}"
    )
    if [[ "${OVR_VIS_ALL:-0}" == "1" || "${DYNAMICAUG_VIS_ALL:-0}" == "1" || "${OVR_VIS_ALL:-0}" == "true" || "${DYNAMICAUG_VIS_ALL:-0}" == "true" || "${OVR_VIS_ALL:-0}" == "True" || "${DYNAMICAUG_VIS_ALL:-0}" == "True" ]]; then
      EXPORT_ARGS+=(--all)
    fi
    bash "${SCRIPT_DIR}/stages/export_frame.sh" "${EXPORT_ARGS[@]}"
    ;;
  wait_mask)
    bash "${SCRIPT_DIR}/stages/wait_mask.sh" --demogen_task "${DYNAMICAUG_TASK}" --mask_idx "${MASK_IDX}"
    ;;
  mask)
    bash "${SCRIPT_DIR}/stages/langsam_mask.sh" --demogen_task "${DYNAMICAUG_TASK}" --mask_idx "${MASK_IDX}" --frame "${FRAME_IDX}"
    ;;
  gen)
    GEN_ARGS=("${COMMON_SRC_ARGS[@]}")
    if [[ -n "${OVR_RANGE}" ]]; then GEN_ARGS+=(--range "${OVR_RANGE}"); fi
    if [[ -n "${OVR_MODE}" ]]; then GEN_ARGS+=(--mode "${OVR_MODE}"); fi
    if [[ -n "${OVR_NGEN}" ]]; then GEN_ARGS+=(--n_gen "${OVR_NGEN}"); fi
    if [[ -n "${OVR_BATCH_SIZE}" ]]; then GEN_ARGS+=(--batch_size "${OVR_BATCH_SIZE}"); fi
    if [[ -n "${OVR_RENDER}" ]]; then GEN_ARGS+=(--render_video "${OVR_RENDER}"); fi
    bash "${SCRIPT_DIR}/stages/gen.sh" "${GEN_ARGS[@]}"
    if [[ "${DYNAMICAUG_AUTO_VIS:-}" == "1" || "${DYNAMICAUG_AUTO_VIS:-}" == "true" || "${DYNAMICAUG_AUTO_VIS:-}" == "True" ]]; then
      VIS_ARGS=(
        --demogen_task "${DYNAMICAUG_TASK}"
        --source_h5 "${SOURCE_H5}"
        --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}"
        --max_samples "${DYNAMICAUG_VIS_MAX_SAMPLES:-20}"
      )
      if [[ -n "${DYNAMICAUG_VIS_EPISODES:-}" ]]; then
        VIS_ARGS+=(--episodes "${DYNAMICAUG_VIS_EPISODES}")
      elif [[ "${OVR_VIS_ALL:-0}" == "1" || "${DYNAMICAUG_VIS_ALL:-0}" == "1" || "${OVR_VIS_ALL:-0}" == "true" || "${DYNAMICAUG_VIS_ALL:-0}" == "true" || "${OVR_VIS_ALL:-0}" == "True" || "${DYNAMICAUG_VIS_ALL:-0}" == "True" ]]; then
        VIS_ARGS+=(--all)
      else
        VIS_ARGS+=(--latest_n "${DYNAMICAUG_VIS_LATEST_N:-1}")
      fi
      if [[ -n "${OVR_DATASET_DIR:-}" ]]; then
        VIS_ARGS+=(--dataset_dir "${OVR_DATASET_DIR}")
      elif [[ -n "${DYNAMICAUG_VIS_DATASET_DIR:-}" ]]; then
        VIS_ARGS+=(--dataset_dir "${DYNAMICAUG_VIS_DATASET_DIR}")
      fi
      bash "${SCRIPT_DIR}/stages/visualize_dataset.sh" "${VIS_ARGS[@]}"
    fi
    ;;
  viz)
    VIS_ARGS=(
      --demogen_task "${DYNAMICAUG_TASK}"
      --source_h5 "${SOURCE_H5}"
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}"
      --max_samples "${DYNAMICAUG_VIS_MAX_SAMPLES:-20}"
    )
    if [[ -n "${DYNAMICAUG_VIS_EPISODES:-}" ]]; then
      VIS_ARGS+=(--episodes "${DYNAMICAUG_VIS_EPISODES}")
    elif [[ "${OVR_VIS_ALL:-0}" == "1" || "${DYNAMICAUG_VIS_ALL:-0}" == "1" || "${OVR_VIS_ALL:-0}" == "true" || "${DYNAMICAUG_VIS_ALL:-0}" == "true" || "${OVR_VIS_ALL:-0}" == "True" || "${DYNAMICAUG_VIS_ALL:-0}" == "True" ]]; then
      VIS_ARGS+=(--all)
    elif [[ -n "${DYNAMICAUG_VIS_LATEST_N:-}" ]]; then
      VIS_ARGS+=(--latest_n "${DYNAMICAUG_VIS_LATEST_N}")
    fi
    if [[ -n "${OVR_DATASET_DIR:-}" ]]; then
      VIS_ARGS+=(--dataset_dir "${OVR_DATASET_DIR}")
    elif [[ -n "${DYNAMICAUG_VIS_DATASET_DIR:-}" ]]; then
      VIS_ARGS+=(--dataset_dir "${DYNAMICAUG_VIS_DATASET_DIR}")
    fi
    bash "${SCRIPT_DIR}/stages/visualize_dataset.sh" "${VIS_ARGS[@]}"
    ;;
  all)
    bash "${SCRIPT_DIR}/stages/export_frame.sh" \
      --demogen_task "${DYNAMICAUG_TASK}" \
      --source_h5 "${SOURCE_H5}" \
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}" \
      --mask_idx "${MASK_IDX}" \
      --camera "${CAMERA}" --frame "${FRAME_IDX}"
    if [[ "${DYNAMICAUG_AUTO_MASK:-}" == "1" || "${DYNAMICAUG_AUTO_MASK:-}" == "true" || "${DYNAMICAUG_AUTO_MASK:-}" == "True" ]]; then
      bash "${SCRIPT_DIR}/stages/langsam_mask.sh" --demogen_task "${DYNAMICAUG_TASK}" --mask_idx "${MASK_IDX}" --frame "${FRAME_IDX}"
    fi
    bash "${SCRIPT_DIR}/stages/wait_mask.sh" --demogen_task "${DYNAMICAUG_TASK}" --mask_idx "${MASK_IDX}"
    GEN_ARGS=("${COMMON_SRC_ARGS[@]}")
    if [[ -n "${OVR_RANGE}" ]]; then GEN_ARGS+=(--range "${OVR_RANGE}"); fi
    if [[ -n "${OVR_MODE}" ]]; then GEN_ARGS+=(--mode "${OVR_MODE}"); fi
    if [[ -n "${OVR_NGEN}" ]]; then GEN_ARGS+=(--n_gen "${OVR_NGEN}"); fi
    if [[ -n "${OVR_BATCH_SIZE}" ]]; then GEN_ARGS+=(--batch_size "${OVR_BATCH_SIZE}"); fi
    if [[ -n "${OVR_RENDER}" ]]; then GEN_ARGS+=(--render_video "${OVR_RENDER}"); fi
    bash "${SCRIPT_DIR}/stages/gen.sh" "${GEN_ARGS[@]}"
    if [[ "${DYNAMICAUG_AUTO_VIS:-}" == "1" || "${DYNAMICAUG_AUTO_VIS:-}" == "true" || "${DYNAMICAUG_AUTO_VIS:-}" == "True" ]]; then
      VIS_ARGS=(
        --demogen_task "${DYNAMICAUG_TASK}"
        --source_h5 "${SOURCE_H5}"
        --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}"
        --max_samples "${DYNAMICAUG_VIS_MAX_SAMPLES:-20}"
      )
      if [[ -n "${DYNAMICAUG_VIS_EPISODES:-}" ]]; then
        VIS_ARGS+=(--episodes "${DYNAMICAUG_VIS_EPISODES}")
      elif [[ "${OVR_VIS_ALL:-0}" == "1" || "${DYNAMICAUG_VIS_ALL:-0}" == "1" || "${OVR_VIS_ALL:-0}" == "true" || "${DYNAMICAUG_VIS_ALL:-0}" == "true" || "${OVR_VIS_ALL:-0}" == "True" || "${DYNAMICAUG_VIS_ALL:-0}" == "True" ]]; then
        VIS_ARGS+=(--all)
      else
        VIS_ARGS+=(--latest_n "${DYNAMICAUG_VIS_LATEST_N:-1}")
      fi
      if [[ -n "${OVR_DATASET_DIR:-}" ]]; then
        VIS_ARGS+=(--dataset_dir "${OVR_DATASET_DIR}")
      elif [[ -n "${DYNAMICAUG_VIS_DATASET_DIR:-}" ]]; then
        VIS_ARGS+=(--dataset_dir "${DYNAMICAUG_VIS_DATASET_DIR}")
      fi
      bash "${SCRIPT_DIR}/stages/visualize_dataset.sh" "${VIS_ARGS[@]}"
    fi
    ;;
  auto)
    bash "${SCRIPT_DIR}/stages/export_frame.sh" \
      --demogen_task "${DYNAMICAUG_TASK}" \
      --source_h5 "${SOURCE_H5}" \
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}" \
      --mask_idx "${MASK_IDX}" \
      --camera "${CAMERA}" --frame "${FRAME_IDX}"
    bash "${SCRIPT_DIR}/stages/langsam_mask.sh" --demogen_task "${DYNAMICAUG_TASK}" --mask_idx "${MASK_IDX}" --frame "${FRAME_IDX}"
    bash "${SCRIPT_DIR}/stages/wait_mask.sh" --demogen_task "${DYNAMICAUG_TASK}" --mask_idx "${MASK_IDX}"
    GEN_ARGS=("${COMMON_SRC_ARGS[@]}")
    if [[ -n "${OVR_RANGE}" ]]; then GEN_ARGS+=(--range "${OVR_RANGE}"); fi
    if [[ -n "${OVR_MODE}" ]]; then GEN_ARGS+=(--mode "${OVR_MODE}"); fi
    if [[ -n "${OVR_NGEN}" ]]; then GEN_ARGS+=(--n_gen "${OVR_NGEN}"); fi
    if [[ -n "${OVR_BATCH_SIZE}" ]]; then GEN_ARGS+=(--batch_size "${OVR_BATCH_SIZE}"); fi
    if [[ -n "${OVR_RENDER}" ]]; then GEN_ARGS+=(--render_video "${OVR_RENDER}"); fi
    bash "${SCRIPT_DIR}/stages/gen.sh" "${GEN_ARGS[@]}"
    if [[ "${DYNAMICAUG_AUTO_VIS:-}" == "1" || "${DYNAMICAUG_AUTO_VIS:-}" == "true" || "${DYNAMICAUG_AUTO_VIS:-}" == "True" ]]; then
      VIS_ARGS=(
        --demogen_task "${DYNAMICAUG_TASK}"
        --source_h5 "${SOURCE_H5}"
        --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}"
        --max_samples "${DYNAMICAUG_VIS_MAX_SAMPLES:-20}"
      )
      if [[ -n "${DYNAMICAUG_VIS_EPISODES:-}" ]]; then
        VIS_ARGS+=(--episodes "${DYNAMICAUG_VIS_EPISODES}")
      elif [[ "${OVR_VIS_ALL:-0}" == "1" || "${DYNAMICAUG_VIS_ALL:-0}" == "1" || "${OVR_VIS_ALL:-0}" == "true" || "${DYNAMICAUG_VIS_ALL:-0}" == "true" || "${OVR_VIS_ALL:-0}" == "True" || "${DYNAMICAUG_VIS_ALL:-0}" == "True" ]]; then
        VIS_ARGS+=(--all)
      else
        VIS_ARGS+=(--latest_n "${DYNAMICAUG_VIS_LATEST_N:-1}")
      fi
      if [[ -n "${OVR_DATASET_DIR:-}" ]]; then
        VIS_ARGS+=(--dataset_dir "${OVR_DATASET_DIR}")
      elif [[ -n "${DYNAMICAUG_VIS_DATASET_DIR:-}" ]]; then
        VIS_ARGS+=(--dataset_dir "${DYNAMICAUG_VIS_DATASET_DIR}")
      fi
      bash "${SCRIPT_DIR}/stages/visualize_dataset.sh" "${VIS_ARGS[@]}"
    fi
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    usage
    exit 2
    ;;
esac
