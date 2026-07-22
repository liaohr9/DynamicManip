#!/usr/bin/env bash
# Visualize generated dataset after generation finishes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=shared/common.sh
source "${SCRIPT_DIR}/../shared/common.sh"

# 可视化阶段默认直接使用当前环境，不再强制要求 demogen conda 环境。
DYNAMICAUG_NO_CONDA_RUN="${DYNAMICAUG_NO_CONDA_RUN:-1}"
export DYNAMICAUG_NO_CONDA_RUN

step "生成后可视化"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash visualize_dataset.sh --demogen_task <hydra_config_base> [--dataset_dir /abs/path/to/_episodes] \
    [--source_h5 /abs/episode0.hdf5 | --task_name <robotwin_task> --task_config <robotwin_cfg> --episode_idx <N>] \
    [--max_samples 20] [--seed 0] [--episodes 16,17 | --latest_n 1 | --all] [--clear_mode targeted|all|none]
EOF
}

DYNAMICAUG_TASK=""
DATASET_DIR=""
SOURCE_H5=""
TASK_NAME=""
TASK_CONFIG=""
EPISODE_IDX="0"
MAX_SAMPLES="20"
SEED=""
EPISODES=""
LATEST_N=""
ALL_EPISODES="0"
CLEAR_MODE="targeted"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DYNAMICAUG_TASK="$2"; shift 2;;
    --dataset_dir) DATASET_DIR="$2"; shift 2;;
    --source_h5) SOURCE_H5="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --episode_idx) EPISODE_IDX="$2"; shift 2;;
    --max_samples) MAX_SAMPLES="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --episodes) EPISODES="$2"; shift 2;;
    --latest_n) LATEST_N="$2"; shift 2;;
    --all) ALL_EPISODES="1"; shift 1;;
    --clear_mode) CLEAR_MODE="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DYNAMICAUG_TASK}" ]] || { usage; die "--demogen_task is required"; }

CFG_LINES="$(query_dynamicaug_cfg "${DYNAMICAUG_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

GEN_ROOT="${DYNAMICAUG_DATA_ROOT}/datasets/generated"

if [[ -z "${DATASET_DIR}" && -n "${DYNAMICAUG_VIS_DATASET_DIR:-}" ]]; then
  DATASET_DIR="${DYNAMICAUG_VIS_DATASET_DIR}"
fi

if [[ -z "${DATASET_DIR}" && -n "${DYNAMICAUG_OUTPUT_NAME_OVERRIDE:-}" ]]; then
  override_dir="${GEN_ROOT}/${DYNAMICAUG_OUTPUT_NAME_OVERRIDE}"
  if [[ -d "${override_dir}" ]]; then
    DATASET_DIR="${override_dir}"
  fi
fi

if [[ -z "${DATASET_DIR}" ]]; then
  # Pick latest dataset for this source_name
  latest_dir=$(ls -td "${GEN_ROOT}/${source_name}"*_episodes 2>/dev/null | head -n 1 || true)
  if [[ -z "${latest_dir}" ]]; then
    die "未找到生成数据目录：${GEN_ROOT}/${source_name}*_episodes"
  fi
  DATASET_DIR="${latest_dir}"
fi

[[ -d "${DATASET_DIR}" ]] || die "dataset_dir 不存在：${DATASET_DIR}"

if [[ -n "${EPISODES}" && -n "${LATEST_N}" ]]; then
  die "--episodes 与 --latest_n 不能同时使用"
fi
if [[ "${ALL_EPISODES}" == "1" && ( -n "${EPISODES}" || -n "${LATEST_N}" ) ]]; then
  die "--all 不能与 --episodes 或 --latest_n 同时使用"
fi

if [[ "${ALL_EPISODES}" == "1" ]]; then
  all_csv=$(ls -1 "${DATASET_DIR}"/episode*.hdf5 2>/dev/null | sort -V | xargs -r -n 1 basename | sed 's/\.hdf5$//' | sed 's/^episode//' | paste -sd, -)
  [[ -n "${all_csv}" ]] || die "--all 但未找到 episode*.hdf5"
  EPISODES="${all_csv}"
fi

if [[ -n "${LATEST_N}" ]]; then
  [[ "${LATEST_N}" =~ ^[0-9]+$ ]] || die "--latest_n 必须是非负整数"
  if [[ "${LATEST_N}" -gt 0 ]]; then
    latest_csv=$(ls -1 "${DATASET_DIR}"/episode*.hdf5 2>/dev/null | sort -V | tail -n "${LATEST_N}" | xargs -r -n 1 basename | sed 's/\.hdf5$//' | sed 's/^episode//' | paste -sd, -)
    [[ -n "${latest_csv}" ]] || die "--latest_n=${LATEST_N} 但未找到 episode*.hdf5"
    EPISODES="${latest_csv}"
    MAX_SAMPLES="${LATEST_N}"
  fi
fi

if [[ -n "${EPISODES}" ]]; then
  export AUTO_VIS_EPISODES="${EPISODES}"
  IFS=',' read -r -a _episode_arr <<< "${EPISODES}"
  if [[ ${#_episode_arr[@]} -gt 0 ]]; then
    MAX_SAMPLES="${#_episode_arr[@]}"
  fi
else
  unset AUTO_VIS_EPISODES || true
fi

RESOLVED_SOURCE_H5=""
if [[ -n "${SOURCE_H5}" || -n "${TASK_NAME}" || -n "${TASK_CONFIG}" ]]; then
  RESOLVED_SOURCE_H5="$(resolve_source_h5 "${SOURCE_H5}" "${TASK_NAME}" "${TASK_CONFIG}" "${EPISODE_IDX}")"
fi

export AUTO_VIS_DATASET="${DATASET_DIR}"
export AUTO_VIS_MAX_SAMPLES="${MAX_SAMPLES}"
export AUTO_VIS_CLEAR_MODE="${CLEAR_MODE}"
CFG_PATH="${DYNAMICAUG_REPO_ROOT}/dynamic-augmentation/config/${DYNAMICAUG_TASK}.yaml"
if [[ -f "${CFG_PATH}" ]]; then
  export AUTO_VIS_CONFIG="${CFG_PATH}"
fi
if [[ -n "${RESOLVED_SOURCE_H5}" ]]; then
  export AUTO_VIS_SOURCE_H5="${RESOLVED_SOURCE_H5}"
fi
if [[ -n "${SEED}" ]]; then
  export AUTO_VIS_SEED="${SEED}"
fi

log "可视化数据集：" "${DATASET_DIR}"
if [[ -n "${AUTO_VIS_EPISODES:-}" ]]; then
  log "指定 episode：" "${AUTO_VIS_EPISODES}"
else
  log "抽样数量：" "${AUTO_VIS_MAX_SAMPLES}"
fi
log "清理模式：" "${AUTO_VIS_CLEAR_MODE}"
if [[ -n "${RESOLVED_SOURCE_H5}" ]]; then
  log "源数据：" "${RESOLVED_SOURCE_H5}"
fi
if [[ -n "${AUTO_VIS_CONFIG:-}" ]]; then
  log "配置：" "${AUTO_VIS_CONFIG}"
fi
if [[ -n "${AUTO_VIS_SEED:-}" ]]; then
  log "随机种子：" "${AUTO_VIS_SEED}"
fi

CLI_ARGS=(
  viz dataset
  --dataset_dir "${DATASET_DIR}"
  --max_samples "${MAX_SAMPLES}"
  --clear_mode "${CLEAR_MODE}"
)
if [[ -n "${AUTO_VIS_CONFIG:-}" ]]; then
  CLI_ARGS+=(--config "${AUTO_VIS_CONFIG}")
fi
if [[ -n "${RESOLVED_SOURCE_H5}" ]]; then
  CLI_ARGS+=(--source_h5 "${RESOLVED_SOURCE_H5}")
fi
if [[ -n "${AUTO_VIS_SEED:-}" ]]; then
  CLI_ARGS+=(--seed "${AUTO_VIS_SEED}")
fi
if [[ -n "${AUTO_VIS_EPISODES:-}" ]]; then
  CLI_ARGS+=(--episodes "${AUTO_VIS_EPISODES}")
fi

run_in_demogen_env python3 "${DYNAMICAUG_CLI_ENTRY}" "${CLI_ARGS[@]}"

ok "可视化完成：${DATASET_DIR}/visualizations"
