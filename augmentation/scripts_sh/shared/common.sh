#!/usr/bin/env bash
# Common helpers (RoboTwin-style) for DynamicAug pipeline scripts.
set -euo pipefail

# Resolve important roots
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=colors.sh
source "${SCRIPT_DIR}/colors.sh"
DYNAMICAUG_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DYNAMICAUG_PY_ROOT="${DYNAMICAUG_REPO_ROOT}"
DYNAMICAUG_CLI_ENTRY="${DYNAMICAUG_REPO_ROOT}/scripts/cli/gen_data_cli.py"
DYNAMICAUG_DATA_ROOT_DEFAULT="${DYNAMICAUG_REPO_ROOT}/data"
DYNAMICAUG_HYDRA_RUN_DIR_DEFAULT="${DYNAMICAUG_DATA_ROOT_DEFAULT}/hydra_runs/\${now:%Y-%m-%d}/\${now:%H-%M-%S}"

sync_prefixed_env_namespace() {
  local name value counterpart
  while IFS='=' read -r name value; do
    case "${name}" in
      DEMOGEN_*)
        counterpart="DYNAMICAUG_${name#DEMOGEN_}"
        if [[ -z "${!counterpart+x}" ]]; then
          export "${counterpart}=${value}"
        fi
        ;;
      DYNAMICAUG_*)
        counterpart="DEMOGEN_${name#DYNAMICAUG_}"
        if [[ -z "${!counterpart+x}" ]]; then
          export "${counterpart}=${value}"
        fi
        ;;
    esac
  done < <(env)
}

# Import legacy DEMOGEN_* overrides before computing defaults.
sync_prefixed_env_namespace

# Defaults (override via env)
DYNAMICAUG_CONDA_ENV="${DYNAMICAUG_CONDA_ENV:-RoboTwin}"
DYNAMICAUG_DATA_ROOT="${DYNAMICAUG_DATA_ROOT:-${DYNAMICAUG_DATA_ROOT_DEFAULT}}"
DYNAMICAUG_NO_CONDA_RUN="${DYNAMICAUG_NO_CONDA_RUN:-}"
DYNAMICAUG_HYDRA_RUN_DIR="${DYNAMICAUG_HYDRA_RUN_DIR:-${DYNAMICAUG_HYDRA_RUN_DIR_DEFAULT}}"

# Try to locate sibling repos by default
if [[ -z "${ROBOTWIN_ROOT:-}" ]]; then
  if [[ -d "${DYNAMICAUG_REPO_ROOT}/../RoboTwin" ]]; then
    ROBOTWIN_ROOT="$(cd "${DYNAMICAUG_REPO_ROOT}/../RoboTwin" && pwd)"
  else
    ROBOTWIN_ROOT=""
  fi
fi

if [[ -z "${CYCLEMANIP_ROOT:-}" ]]; then
  if [[ -d "${DYNAMICAUG_REPO_ROOT}/../CycleManip" ]]; then
    CYCLEMANIP_ROOT="$(cd "${DYNAMICAUG_REPO_ROOT}/../CycleManip" && pwd)"
  else
    CYCLEMANIP_ROOT=""
  fi
fi

# Export for child processes (python/hydra) to consume via env interpolation.
export ROBOTWIN_ROOT
export CYCLEMANIP_ROOT
export DYNAMICAUG_CONDA_ENV
export DYNAMICAUG_DATA_ROOT
export DYNAMICAUG_NO_CONDA_RUN
export DYNAMICAUG_HYDRA_RUN_DIR

# Keep legacy DEMOGEN_* names available during the rename window.
sync_prefixed_env_namespace

log() { info "$@"; }

die() {
  err "$@"
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "缺少必需命令：" "$1"
}

# Run a command inside the DynamicAug conda env when possible.
run_in_demogen_env() {
  # 1) Force using current shell environment
  if [[ "${DYNAMICAUG_NO_CONDA_RUN}" == "1" || "${DYNAMICAUG_NO_CONDA_RUN}" == "True" || "${DYNAMICAUG_NO_CONDA_RUN}" == "true" ]]; then
    "$@"
    return
  fi

  # 2) If already inside the requested env, don't wrap with conda run.
  if [[ -n "${CONDA_DEFAULT_ENV:-}" ]] && [[ -n "${DYNAMICAUG_CONDA_ENV}" ]] && [[ "${CONDA_DEFAULT_ENV}" == "${DYNAMICAUG_CONDA_ENV}" ]]; then
    "$@"
    return
  fi

  # 3) Otherwise, try conda run.
  if command -v conda >/dev/null 2>&1 && [[ -n "${DYNAMICAUG_CONDA_ENV}" ]]; then
    conda run -n "${DYNAMICAUG_CONDA_ENV}" --no-capture-output "$@"
    return
  fi

  "$@"
}

# Resolve source hdf5 path.
# Priority:
#   1) explicit --source_h5
#   2) CYCLEMANIP_ROOT/data/<task_name>/<task_config>/data/episode<idx>.hdf5
#   3) ROBOTWIN_ROOT/data/<task_name>/<task_config>/data/episode<idx>.hdf5
resolve_source_h5() {
  local source_h5="$1"
  local task_name="$2"
  local task_config="$3"
  local episode_idx="$4"

  if [[ -n "${source_h5}" ]]; then
    [[ -f "${source_h5}" ]] || die "找不到 source_h5：" "${source_h5}"
    echo "${source_h5}"
    return
  fi

  local candidates=()
  if [[ -n "${CYCLEMANIP_ROOT}" ]]; then
    candidates+=("${CYCLEMANIP_ROOT}/data/${task_name}/${task_config}/data/episode${episode_idx}.hdf5")
  fi
  if [[ -n "${ROBOTWIN_ROOT}" ]]; then
    candidates+=("${ROBOTWIN_ROOT}/data/${task_name}/${task_config}/data/episode${episode_idx}.hdf5")
  fi

  local cand=""
  for cand in "${candidates[@]}"; do
    if [[ -f "${cand}" ]]; then
      echo "${cand}"
      return
    fi
  done

  if [[ ${#candidates[@]} -eq 0 ]]; then
    die "未设置 CYCLEMANIP_ROOT / ROBOTWIN_ROOT，且未提供 --source_h5"
  fi
  die "无法推断 source_h5，尝试路径：" "${candidates[@]}" "（请设置 --source_h5 或 CYCLEMANIP_ROOT / ROBOTWIN_ROOT）"
}

relpath_for_log() {
  local path_value="${1:-}"
  if [[ -z "${path_value}" ]]; then
    printf '%s' "${path_value}"
    return
  fi
  if [[ "${path_value}" != /* ]]; then
    printf '%s' "${path_value}"
    return
  fi
  case "${path_value}" in
    "${DYNAMICAUG_REPO_ROOT}"/*)
      printf '%s' "${path_value#${DYNAMICAUG_REPO_ROOT}/}"
      return
      ;;
    "${CYCLEMANIP_ROOT}"/*)
      printf '%s' "CycleManip/${path_value#${CYCLEMANIP_ROOT}/}"
      return
      ;;
    "${ROBOTWIN_ROOT}"/*)
      printf '%s' "RoboTwin/${path_value#${ROBOTWIN_ROOT}/}"
      return
      ;;
  esac
  printf '%s' "${path_value}"
}

# Query a Hydra config for source_name + mask_names.
# Prints shell-friendly lines:
#   source_name=...
#   mask_object=...
#   mask_target=...
query_dynamicaug_cfg() {
  local dynamicaug_task="$1"
  run_in_demogen_env python3 "${DYNAMICAUG_CLI_ENTRY}" tools cfg-info --config-name "${dynamicaug_task}"
}

resolve_generation_output_dir() {
  local data_root="$1"
  local source_name="$2"
  local gen_range="$3"
  local n_gen="$4"
  local output_name_override="${5:-}"

  if [[ -n "${output_name_override}" ]]; then
    printf '%s\n' "${data_root}/datasets/generated/${output_name_override}"
    return
  fi
  printf '%s\n' "${data_root}/datasets/generated/${source_name}_${gen_range}_${n_gen}_episodes"
}

count_episode_files_in_dir() {
  local dir_path="$1"
  if [[ ! -d "${dir_path}" ]]; then
    printf '0\n'
    return
  fi
  local count="0"
  shopt -s nullglob
  local episode_path
  for episode_path in "${dir_path}"/episode*.hdf5; do
    count=$((count + 1))
  done
  shopt -u nullglob
  printf '%s\n' "${count}"
}

merge_episode_shards_into_dir() {
  local final_dir="$1"
  shift || true
  local shard_dirs=("$@")

  [[ -n "${final_dir}" ]] || die "merge_episode_shards_into_dir: final_dir 不能为空"
  [[ ${#shard_dirs[@]} -gt 0 ]] || die "merge_episode_shards_into_dir: 至少需要一个 shard 目录"

  rm -rf "${final_dir}"
  mkdir -p "${final_dir}"

  local merged_idx=0
  local shard_dir episode_path target_path
  shopt -s nullglob
  for shard_dir in "${shard_dirs[@]}"; do
    [[ -d "${shard_dir}" ]] || continue
    for episode_path in "${shard_dir}"/episode*.hdf5; do
      target_path="${final_dir}/episode${merged_idx}.hdf5"
      cp "${episode_path}" "${target_path}"
      merged_idx=$((merged_idx + 1))
    done
  done
  shopt -u nullglob

  printf '%s\n' "${merged_idx}"
}

is_truthy() {
  case "${1:-}" in
    1|true|True|TRUE|yes|Yes|YES|on|On|ON) return 0 ;;
    *) return 1 ;;
  esac
}

demogen_langsam_worker_cli() {
  run_in_demogen_env python3 "${DYNAMICAUG_REPO_ROOT}/scripts/utils/langsam_mask.py" "$@"
}

demogen_langsam_worker_ping() {
  local socket_path="$1"
  [[ -n "${socket_path}" ]] || return 1
  demogen_langsam_worker_cli --worker_socket "${socket_path}" --worker_action ping >/dev/null 2>&1
}

demogen_start_langsam_worker() {
  local socket_path="$1"
  local requested_device="${2:-}"
  local sam_type="${3:-}"
  local log_path="${4:-}"

  [[ -n "${socket_path}" ]] || die "demogen_start_langsam_worker: socket_path 不能为空"
  mkdir -p "$(dirname "${socket_path}")"
  if [[ -S "${socket_path}" ]]; then
    rm -f "${socket_path}"
  fi
  if [[ -n "${log_path}" ]]; then
    mkdir -p "$(dirname "${log_path}")"
  fi

  local cmd=(python3 "${DYNAMICAUG_REPO_ROOT}/scripts/utils/langsam_mask.py" --serve --worker_socket "${socket_path}")
  if [[ -n "${requested_device}" ]]; then cmd+=(--device "${requested_device}"); fi
  if [[ -n "${sam_type}" ]]; then cmd+=(--sam_type "${sam_type}"); fi


  if [[ -n "${log_path}" ]]; then
    (
      if [[ -n "${DYNAMICAUG_CONDA_ENV:-}" ]]; then export DYNAMICAUG_CONDA_ENV; fi
      if [[ -n "${DYNAMICAUG_NO_CONDA_RUN:-}" ]]; then export DYNAMICAUG_NO_CONDA_RUN; fi
      source "${DYNAMICAUG_REPO_ROOT}/scripts_sh/shared/common.sh"
      run_in_demogen_env "${cmd[@]}"
    ) >"${log_path}" 2>&1 &
  else
    (
      if [[ -n "${DYNAMICAUG_CONDA_ENV:-}" ]]; then export DYNAMICAUG_CONDA_ENV; fi
      if [[ -n "${DYNAMICAUG_NO_CONDA_RUN:-}" ]]; then export DYNAMICAUG_NO_CONDA_RUN; fi
      source "${DYNAMICAUG_REPO_ROOT}/scripts_sh/shared/common.sh"
      run_in_demogen_env "${cmd[@]}"
    ) >/dev/null 2>&1 &
  fi
  echo "$!"
}

demogen_wait_for_langsam_worker() {
  local socket_path="$1"
  local worker_pid="${2:-}"
  local attempts="${3:-50}"
  local sleep_s="${4:-0.2}"
  local i="0"

  while (( i < attempts )); do
    if [[ -n "${worker_pid}" ]] && ! kill -0 "${worker_pid}" >/dev/null 2>&1; then
      return 1
    fi
    if [[ -S "${socket_path}" ]] && demogen_langsam_worker_ping "${socket_path}"; then
      return 0
    fi
    sleep "${sleep_s}"
    ((i += 1))
  done
  return 1
}

demogen_stop_langsam_worker() {
  local socket_path="$1"
  local worker_pid="${2:-}"

  if [[ -S "${socket_path}" ]]; then
    demogen_langsam_worker_cli --worker_socket "${socket_path}" --worker_action shutdown >/dev/null 2>&1 || true
  fi
  if [[ -n "${worker_pid}" ]]; then
    wait "${worker_pid}" >/dev/null 2>&1 || true
  fi
  rm -f "${socket_path}" >/dev/null 2>&1 || true
}
