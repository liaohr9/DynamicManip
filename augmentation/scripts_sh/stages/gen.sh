#!/usr/bin/env bash
# Run DynamicAug (hydra) in a non-interactive, path-resolved way.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=shared/common.sh
source "${SCRIPT_DIR}/../shared/common.sh"

step "生成合成数据"

usage() {
  cat >&2 <<'EOF'
Usage:
  # Flag style
  bash gen.sh \
    --demogen_task <hydra_config_base> \
    --mask_idx <N> \
    [--source_h5 /abs/episode0.hdf5 | --task_name <robotwin_task> --task_config <robotwin_cfg> --episode_idx <N>] \
    [--active_arm left|right|auto] \
    [--range <name>] [--mode random|grid] [--n_gen <int>] [--batch_size <int>] [--render_video True|False]

  # Positional style (RoboTwin-like)
  bash gen.sh <demogen_task> <mask_idx> <task_name> <task_config> <episode_idx> [range] [mode] [n_gen] [render_video]
EOF
}

DYNAMICAUG_TASK=""
MASK_IDX=""
SOURCE_H5=""
TASK_NAME=""
TASK_CONFIG=""
EPISODE_IDX="0"

OVR_RANGE=""
OVR_MODE=""
OVR_NGEN=""
OVR_BATCH_SIZE=""
OVR_RENDER=""
OVR_ACTIVE_ARM=""

# Positional style
if [[ $# -gt 0 ]] && [[ "${1}" != -* ]]; then
  DYNAMICAUG_TASK="$1"; shift || true
  MASK_IDX="${1:-}"; shift || true
  TASK_NAME="${1:-}"; shift || true
  TASK_CONFIG="${1:-}"; shift || true
  EPISODE_IDX="${1:-0}"; shift || true
  OVR_RANGE="${1:-}"; shift || true
  OVR_MODE="${1:-}"; shift || true
  OVR_NGEN="${1:-}"; shift || true
  OVR_BATCH_SIZE="${1:-}"; shift || true
  OVR_RENDER="${1:-}"; shift || true
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DYNAMICAUG_TASK="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --source_h5) SOURCE_H5="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --episode_idx) EPISODE_IDX="$2"; shift 2;;
    --active_arm) OVR_ACTIVE_ARM="$2"; shift 2;;
    --range) OVR_RANGE="$2"; shift 2;;
    --mode) OVR_MODE="$2"; shift 2;;
    --n_gen) OVR_NGEN="$2"; shift 2;;
    --batch_size) OVR_BATCH_SIZE="$2"; shift 2;;
    --render_video) OVR_RENDER="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DYNAMICAUG_TASK}" ]] || { usage; die "--demogen_task is required"; }
[[ -n "${MASK_IDX}" ]] || { usage; die "--mask_idx is required"; }
if [[ -n "${OVR_NGEN}" ]]; then
  [[ "${OVR_NGEN}" =~ ^[0-9]+$ ]] || die "--n_gen 必须是正整数"
  [[ "${OVR_NGEN}" != "0" ]] || die "--n_gen 必须大于 0"
fi
if [[ -n "${OVR_BATCH_SIZE}" ]]; then
  [[ "${OVR_BATCH_SIZE}" =~ ^[0-9]+$ ]] || die "--batch_size 必须是正整数"
  [[ "${OVR_BATCH_SIZE}" != "0" ]] || die "--batch_size 必须大于 0"
fi

SOURCE_H5="$(resolve_source_h5 "${SOURCE_H5}" "${TASK_NAME}" "${TASK_CONFIG}" "${EPISODE_IDX}")"

# Ensure masks exist (fast check).
# 部分 realworld-style 任务只使用显式 mesh/程序生成几何，不依赖 SAM mask；
# 这类 preset 会显式设置 DYNAMICAUG_SKIP_MASK_CHECK=1。
if [[ "${DYNAMICAUG_SKIP_MASK_CHECK:-0}" == "1" || "${DYNAMICAUG_SKIP_MASK_CHECK:-0}" == "true" || "${DYNAMICAUG_SKIP_MASK_CHECK:-0}" == "True" ]]; then
  log "跳过 mask 预检查（DYNAMICAUG_SKIP_MASK_CHECK=${DYNAMICAUG_SKIP_MASK_CHECK}）"
else
  if ! bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/wait_mask.sh" --demogen_task "${DYNAMICAUG_TASK}" --mask_idx "${MASK_IDX}" --check_only >/dev/null 2>&1; then
    die "Masks not ready yet. Put mask JPGs first."
  fi
fi

log "开始生成"
detail "任务" "${DYNAMICAUG_TASK}"
detail "源数据" "$(relpath_for_log "${SOURCE_H5}")"
detail "mask" "${MASK_IDX}"
detail "输出根目录" "$(relpath_for_log "${DYNAMICAUG_DATA_ROOT}")"
detail "环境" "${CONDA_DEFAULT_ENV:-N/A}"
detail "优先 joint_action" "${DYNAMICAUG_PREFER_JOINT_ACTION:-<默认: True>}" "(可设 DYNAMICAUG_PREFER_JOINT_ACTION=0/1)"
if [[ -n "${OVR_BATCH_SIZE}" ]]; then
  detail "并行分片" "batch_size=${OVR_BATCH_SIZE}" "(最终仍归并回同一输出目录)"
fi

EXEC_MODE="conda-run"
if [[ "${DYNAMICAUG_NO_CONDA_RUN:-}" == "1" || "${DYNAMICAUG_NO_CONDA_RUN:-}" == "True" || "${DYNAMICAUG_NO_CONDA_RUN:-}" == "true" ]]; then
  EXEC_MODE="current-env"
fi
detail "执行模式" "${EXEC_MODE}" "(DYNAMICAUG_NO_CONDA_RUN=1 使用当前环境)"

# Quiet mode: skip python path dump
if [[ "${DYNAMICAUG_QUIET:-}" != "1" && "${DYNAMICAUG_QUIET:-}" != "true" && "${DYNAMICAUG_QUIET:-}" != "True" ]]; then
  run_in_demogen_env python3 -c "import os, sys; exe = sys.executable; root = os.environ.get('DYNAMICAUG_REPO_ROOT', ''); print('[INFO] Python:', exe[len(root)+1:] if root and exe.startswith(root + '/') else exe)"
fi

cd "${DYNAMICAUG_PY_ROOT}"

OVERRIDES=(
  "data_root=${DYNAMICAUG_DATA_ROOT}"
  "source_path=${SOURCE_H5}"
  "+mask_demo_ids=[${MASK_IDX}]"
)

# Optional: decouple mask root from data_root (useful for experiments)
if [[ -n "${DYNAMICAUG_MASK_ROOT:-}" ]]; then
  OVERRIDES+=("+mask_root=${DYNAMICAUG_MASK_ROOT}")
fi
if [[ -n "${DYNAMICAUG_OUTPUT_NAME_OVERRIDE:-}" ]]; then
  OVERRIDES+=("++output_name_override=${DYNAMICAUG_OUTPUT_NAME_OVERRIDE}")
fi

# Optional: control hydra output directory to avoid creating many timestamped folders.
# Examples:
#   export DYNAMICAUG_HYDRA_RUN_DIR="${DYNAMICAUG_DATA_ROOT}/hydra_runs"
#   export DYNAMICAUG_HYDRA_OUTPUT_SUBDIR=null
#   export DYNAMICAUG_HYDRA_JOB_CHDIR=false
if [[ -n "${DYNAMICAUG_HYDRA_RUN_DIR:-}" ]]; then
  OVERRIDES+=("hydra.run.dir=${DYNAMICAUG_HYDRA_RUN_DIR}")
fi
if [[ -n "${DYNAMICAUG_HYDRA_OUTPUT_SUBDIR:-}" ]]; then
  OVERRIDES+=("hydra.output_subdir=${DYNAMICAUG_HYDRA_OUTPUT_SUBDIR}")
fi
if [[ -n "${DYNAMICAUG_HYDRA_JOB_CHDIR:-}" ]]; then
  OVERRIDES+=("hydra.job.chdir=${DYNAMICAUG_HYDRA_JOB_CHDIR}")
fi

# Optional: RNG control for reproducible sweeps
if [[ -n "${DYNAMICAUG_SEED_STRATEGY:-}" ]]; then
  OVERRIDES+=("seed_strategy=${DYNAMICAUG_SEED_STRATEGY}")
fi
if [[ -n "${DYNAMICAUG_BASE_SEED:-}" ]]; then
  OVERRIDES+=("base_seed=${DYNAMICAUG_BASE_SEED}")
fi
if [[ -n "${DYNAMICAUG_SEED_SALT:-}" ]]; then
  OVERRIDES+=("seed_salt=${DYNAMICAUG_SEED_SALT}")
fi

# Optional overrides via env (keeps CLI short; avoids editing yaml)
# - DYNAMICAUG_JOINT_ACTION_BACKEND: none|ik
if [[ -n "${DYNAMICAUG_JOINT_ACTION_BACKEND:-}" ]]; then
  OVERRIDES+=("joint_action_synth_backend=${DYNAMICAUG_JOINT_ACTION_BACKEND}")
fi
if [[ -n "${DYNAMICAUG_ACTIVE_ARM:-}" ]]; then
  OVR_ACTIVE_ARM="${DYNAMICAUG_ACTIVE_ARM}"
fi
if [[ -n "${DYNAMICAUG_POST_MERGE_RESAMPLE_ENABLED:-}" ]]; then
  OVERRIDES+=("post_merge_resample_enabled=${DYNAMICAUG_POST_MERGE_RESAMPLE_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_PCD_CROP:-}" ]]; then
  OVERRIDES+=("pcd_crop=${DYNAMICAUG_PCD_CROP}")
fi
if [[ -n "${DYNAMICAUG_ENABLE_VISIBILITY_CLIPPING:-}" ]]; then
  OVERRIDES+=("enable_visibility_clipping=${DYNAMICAUG_ENABLE_VISIBILITY_CLIPPING}")
fi
if [[ -n "${DYNAMICAUG_PCD_FPS_USE_CUDA:-}" ]]; then
  OVERRIDES+=("pcd_fps_use_cuda=${DYNAMICAUG_PCD_FPS_USE_CUDA}")
fi
if [[ -n "${DYNAMICAUG_REQUIRE_CUDA_FPS:-}" ]]; then
  OVERRIDES+=("+require_cuda_fps=${DYNAMICAUG_REQUIRE_CUDA_FPS}")
fi
if [[ -n "${DYNAMICAUG_ALLOW_VARIABLE_POINTCLOUD_PADDING:-}" ]]; then
  OVERRIDES+=("allow_variable_pointcloud_padding=${DYNAMICAUG_ALLOW_VARIABLE_POINTCLOUD_PADDING}")
fi
if [[ -n "${DYNAMICAUG_POINTCLOUD_OUTPUT_CONTRACT:-}" ]]; then
  OVERRIDES+=("pointcloud_output_contract=${DYNAMICAUG_POINTCLOUD_OUTPUT_CONTRACT}")
fi
if [[ -n "${DYNAMICAUG_POINTCLOUD_CANONICAL_INSUFFICIENT_POLICY:-}" ]]; then
  OVERRIDES+=("pointcloud_canonical_insufficient_policy=${DYNAMICAUG_POINTCLOUD_CANONICAL_INSUFFICIENT_POLICY}")
fi
if [[ -n "${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_SUPPLEMENT_ENABLED:-}" ]]; then
  OVERRIDES+=("grasp_bottle_static_pointcloud_supplement.enabled=${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_SUPPLEMENT_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_SUPPLEMENT_ASSET_PATH:-}" ]]; then
  OVERRIDES+=("grasp_bottle_static_pointcloud_supplement.asset_path=${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_SUPPLEMENT_ASSET_PATH}")
fi
if [[ -n "${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_SUPPLEMENT_EXPECTED_COUNT:-}" ]]; then
  OVERRIDES+=("grasp_bottle_static_pointcloud_supplement.expected_count=${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_SUPPLEMENT_EXPECTED_COUNT}")
fi
if [[ -n "${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_FILTER_RED_OBJECT:-}" ]]; then
  OVERRIDES+=("grasp_bottle_static_pointcloud_supplement.filter_red_object=${DYNAMICAUG_GBDR_STATIC_POINTCLOUD_FILTER_RED_OBJECT}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_SUPPLEMENT_ENABLED:-}" ]]; then
  OVERRIDES+=("movingboal_static_pointcloud_supplement.enabled=${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_SUPPLEMENT_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_SUPPLEMENT_ASSET_PATH:-}" ]]; then
  OVERRIDES+=("movingboal_static_pointcloud_supplement.asset_path=${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_SUPPLEMENT_ASSET_PATH}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_SUPPLEMENT_EXPECTED_COUNT:-}" ]]; then
  OVERRIDES+=("movingboal_static_pointcloud_supplement.expected_count=${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_SUPPLEMENT_EXPECTED_COUNT}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_FILTER_RED_OBJECT:-}" ]]; then
  OVERRIDES+=("movingboal_static_pointcloud_supplement.filter_red_object=${DYNAMICAUG_MOVINGBOAL_STATIC_POINTCLOUD_FILTER_RED_OBJECT}")
fi
if [[ -n "${DYNAMICAUG_TARGET_ONLY_DEBUG_POINTCLOUD:-}" ]]; then
  OVERRIDES+=("target_only_debug_pointcloud=${DYNAMICAUG_TARGET_ONLY_DEBUG_POINTCLOUD}")
fi
if [[ -n "${DYNAMICAUG_TARGET_ONLY_DEBUG_INCLUDE_REMAINDER:-}" ]]; then
  OVERRIDES+=("target_only_debug_include_remainder=${DYNAMICAUG_TARGET_ONLY_DEBUG_INCLUDE_REMAINDER}")
fi
if [[ -n "${DYNAMICAUG_ROBOT_ONLY_DEBUG_POINTCLOUD:-}" ]]; then
  OVERRIDES+=("robot_only_debug_pointcloud=${DYNAMICAUG_ROBOT_ONLY_DEBUG_POINTCLOUD}")
fi
if [[ -n "${DYNAMICAUG_TARGET_ROBOT_NEW_SPACE_DEBUG_POINTCLOUD:-}" ]]; then
  OVERRIDES+=("target_robot_new_space_debug_pointcloud=${DYNAMICAUG_TARGET_ROBOT_NEW_SPACE_DEBUG_POINTCLOUD}")
fi
if [[ -n "${DYNAMICAUG_DYNAMIC_TARGET_ONLY_MOVING:-}" ]]; then
  OVERRIDES+=("dynamic_target_only_moving=${DYNAMICAUG_DYNAMIC_TARGET_ONLY_MOVING}")
fi
if [[ -n "${DYNAMICAUG_DYNAMIC_LOOP_TIMES:-}" ]]; then
  OVERRIDES+=("dynamic_loop_times=${DYNAMICAUG_DYNAMIC_LOOP_TIMES}")
fi
if [[ -n "${DYNAMICAUG_DYNAMIC_FORCE_STATIC_TARGET:-}" ]]; then
  OVERRIDES+=("+dynamic_force_static_target=${DYNAMICAUG_DYNAMIC_FORCE_STATIC_TARGET}")
fi
# 允许单个 preset 通过 env 精准切换动态段算法，避免改动全局 yaml。
if [[ -n "${DYNAMICAUG_DYNAMIC_FOLLOW_BRANCH_MODE:-}" ]]; then
  OVERRIDES+=("dynamic_follow_branch_mode=${DYNAMICAUG_DYNAMIC_FOLLOW_BRANCH_MODE}")
fi
if [[ -n "${DYNAMICAUG_DYNAMIC_RECOVER_MODE:-}" ]]; then
  OVERRIDES+=("dynamic_recover_mode=${DYNAMICAUG_DYNAMIC_RECOVER_MODE}")
fi
if [[ -n "${DYNAMICAUG_APLUS_INTERACT_YAW_PATCH:-}" ]]; then
  OVERRIDES+=("dynamic_interact_aplus_yaw_patch_enabled=${DYNAMICAUG_APLUS_INTERACT_YAW_PATCH}")
fi
# movingboal preset-local offline ICP controls; generic gen.sh only maps env to Hydra overrides.
if [[ -n "${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_ENABLED:-}" ]]; then
  OVERRIDES+=("movingboal_offline_icp.enabled=${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_MANIFEST:-}" ]]; then
  OVERRIDES+=("movingboal_offline_icp.manifest_path=${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_MANIFEST}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_OBJECT_MANIFEST:-}" ]]; then
  OVERRIDES+=("+movingboal_offline_icp.role_manifest_paths.object=${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_OBJECT_MANIFEST}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_BOAT_MANIFEST:-}" ]]; then
  OVERRIDES+=("+movingboal_offline_icp.role_manifest_paths.boat=${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_BOAT_MANIFEST}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_BLUE_TABLE_MANIFEST:-}" ]]; then
  OVERRIDES+=("+movingboal_offline_icp.role_manifest_paths.blue_table=${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_BLUE_TABLE_MANIFEST}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_RUNTIME_ROLES:-}" ]]; then
  OVERRIDES+=("+movingboal_offline_icp.runtime_roles=${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_RUNTIME_ROLES}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_STRICT:-}" ]]; then
  OVERRIDES+=("movingboal_offline_icp.strict=${DYNAMICAUG_MOVINGBOAL_OFFLINE_ICP_STRICT}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_BOAT_RUNTIME_ARTIFACT_ENABLED:-}" ]]; then
  OVERRIDES+=("movingboal_boat_runtime_artifact.enabled=${DYNAMICAUG_MOVINGBOAL_BOAT_RUNTIME_ARTIFACT_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_BOAT_RUNTIME_ARTIFACT_MANIFEST:-}" ]]; then
  OVERRIDES+=("movingboal_boat_runtime_artifact.manifest_path=${DYNAMICAUG_MOVINGBOAL_BOAT_RUNTIME_ARTIFACT_MANIFEST}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_BOAT_RUNTIME_ARTIFACT_STRICT:-}" ]]; then
  OVERRIDES+=("movingboal_boat_runtime_artifact.strict=${DYNAMICAUG_MOVINGBOAL_BOAT_RUNTIME_ARTIFACT_STRICT}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_FAILURE_TEACHING_ENABLED:-}" ]]; then
  OVERRIDES+=("movingboal_failure_teaching.enabled=${DYNAMICAUG_MOVINGBOAL_FAILURE_TEACHING_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_FAILURE_TEACHING_CLASS:-}" ]]; then
  OVERRIDES+=("movingboal_failure_teaching.class_sampling_mode=fixed")
  OVERRIDES+=("movingboal_failure_teaching.fixed_class=${DYNAMICAUG_MOVINGBOAL_FAILURE_TEACHING_CLASS}")
fi
if [[ -n "${DYNAMICAUG_MOVINGBOAL_FAILURE_TEACHING_FREEFALL_HORIZON_FRAMES:-}" ]]; then
  OVERRIDES+=("movingboal_failure_teaching.freefall_horizon_frames=${DYNAMICAUG_MOVINGBOAL_FAILURE_TEACHING_FREEFALL_HORIZON_FRAMES}")
fi
if [[ -n "${DYNAMICAUG_GEOMETRY_ENHANCEMENT_ENABLED:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.enabled=${DYNAMICAUG_GEOMETRY_ENHANCEMENT_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_GEOMETRY_ENHANCEMENT_BACKEND:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.backend=${DYNAMICAUG_GEOMETRY_ENHANCEMENT_BACKEND}")
fi
if [[ -n "${DYNAMICAUG_GEOMETRY_SAMPLING_MODE:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.sampling.mode=${DYNAMICAUG_GEOMETRY_SAMPLING_MODE}")
fi
if [[ -n "${DYNAMICAUG_GEOMETRY_SOURCE_COLOR_AUTHORITY:-}" ]]; then
  OVERRIDES+=("+geometry_enhancement.source_color_authority=${DYNAMICAUG_GEOMETRY_SOURCE_COLOR_AUTHORITY}")
fi
if [[ -n "${DYNAMICAUG_OBJECT_MODELED_MOTION1_ONLY:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.object_modeled_motion1_only=${DYNAMICAUG_OBJECT_MODELED_MOTION1_ONLY}")
fi
if [[ -n "${DYNAMICAUG_GE_ROBOT_ARTICULATED_ACTIVE_ARM_ONLY:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.robot_articulated_active_arm_only=${DYNAMICAUG_GE_ROBOT_ARTICULATED_ACTIVE_ARM_ONLY}")
fi
if [[ -n "${DYNAMICAUG_GE_ROBOT_ARTICULATED_INCLUDE_GRIPPER:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.robot_articulated_include_gripper=${DYNAMICAUG_GE_ROBOT_ARTICULATED_INCLUDE_GRIPPER}")
fi
if [[ -n "${DYNAMICAUG_GE_ROBOT_ARTICULATED_EXCLUDE_CAMERA_BRANCH:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.robot_articulated_exclude_camera_branch=${DYNAMICAUG_GE_ROBOT_ARTICULATED_EXCLUDE_CAMERA_BRANCH}")
fi
if [[ -n "${DYNAMICAUG_GE_ROBOT_SOURCE_CLEANUP_RADIUS:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.robot_source_cleanup_radius=${DYNAMICAUG_GE_ROBOT_SOURCE_CLEANUP_RADIUS}")
fi
if [[ -n "${DYNAMICAUG_GE_ROBOT_ARTICULATED_SAMPLING_MODE:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.robot_articulated_sampling_mode=${DYNAMICAUG_GE_ROBOT_ARTICULATED_SAMPLING_MODE}")
fi
if [[ -n "${DYNAMICAUG_GE_ROBOT_POINTS_PER_LINK:-}" ]]; then
  OVERRIDES+=("geometry_enhancement.sampling.robot_points_per_link=${DYNAMICAUG_GE_ROBOT_POINTS_PER_LINK}")
fi
if [[ -n "${DYNAMICAUG_ABLATION_VARIANT:-}" ]]; then
  OVERRIDES+=("+ablation_variant=${DYNAMICAUG_ABLATION_VARIANT}")
fi
if [[ -n "${DYNAMICAUG_RPC_ENABLED:-}" ]]; then
  OVERRIDES+=("+rpc_enabled=${DYNAMICAUG_RPC_ENABLED}")
fi
if [[ -n "${DYNAMICAUG_ROBOT_POINTCLOUD_SOURCE:-}" ]]; then
  OVERRIDES+=("+robot_pointcloud_source=${DYNAMICAUG_ROBOT_POINTCLOUD_SOURCE}")
fi

# Formal pure-DynamicAug generation semantic:
# - no geometry enhancement
# - no target/object/robot enhancement-style debug pointcloud outputs
# This is a generation semantic shortcut, not a visualization profile.
if [[ "${DYNAMICAUG_PURE_DEMOGEN:-}" == "1" || "${DYNAMICAUG_PURE_DEMOGEN:-}" == "true" || "${DYNAMICAUG_PURE_DEMOGEN:-}" == "True" ]]; then
  OVERRIDES+=("geometry_enhancement.enabled=false")
  OVERRIDES+=("target_only_debug_pointcloud=false")
  OVERRIDES+=("target_only_debug_include_remainder=false")
  OVERRIDES+=("robot_only_debug_pointcloud=false")
  OVERRIDES+=("target_robot_new_space_debug_pointcloud=false")
fi

if [[ -n "${OVR_ACTIVE_ARM}" ]]; then OVERRIDES+=("active_arm=${OVR_ACTIVE_ARM}"); fi
if [[ -n "${OVR_RANGE}" ]]; then OVERRIDES+=("generation.range_name=${OVR_RANGE}"); fi
if [[ -n "${OVR_MODE}" ]]; then OVERRIDES+=("generation.mode=${OVR_MODE}"); fi
if [[ -n "${OVR_NGEN}" ]]; then OVERRIDES+=("generation.n_gen_per_source=${OVR_NGEN}"); fi
if [[ -n "${OVR_RENDER}" ]]; then OVERRIDES+=("generation.render_video=${OVR_RENDER}"); fi

run_single_gen_command() {
  run_in_demogen_env python3 -W ignore "${DYNAMICAUG_CLI_ENTRY}" run gen --config-name="${DYNAMICAUG_TASK}.yaml" "$@"
}

set_or_append_override() {
  local -n override_array_ref=$1
  local override_key="$2"
  local override_value="$3"
  local expect_plus="${4:-0}"
  local prefix="${override_key}="
  if [[ "${expect_plus}" == "1" ]]; then
    prefix="+${override_key}="
  fi
  local idx
  for idx in "${!override_array_ref[@]}"; do
    if [[ "${override_array_ref[$idx]}" == "${override_key}="* || "${override_array_ref[$idx]}" == "+${override_key}="* ]]; then
      override_array_ref[$idx]="${prefix}${override_value}"
      return
    fi
  done
  override_array_ref+=("${prefix}${override_value}")
}

if [[ -z "${OVR_BATCH_SIZE}" || -z "${OVR_NGEN}" || "${OVR_BATCH_SIZE}" == "1" || "${OVR_NGEN}" == "1" ]]; then
  run_single_gen_command "${OVERRIDES[@]}"
  ok "完成。输出目录：" "${DYNAMICAUG_DATA_ROOT}/datasets/generated/"
  exit 0
fi

CFG_LINES="$(query_dynamicaug_cfg "${DYNAMICAUG_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

DEFAULT_GEN_RANGE="${default_generation_range:-train}"
RESOLVED_GEN_RANGE="${OVR_RANGE:-${DEFAULT_GEN_RANGE}}"
REQUESTED_N_GEN="${OVR_NGEN}"
REQUESTED_BATCH_SIZE="${OVR_BATCH_SIZE}"
RESOLVED_BATCH_SIZE="${REQUESTED_BATCH_SIZE}"
if (( RESOLVED_BATCH_SIZE > REQUESTED_N_GEN )); then
  RESOLVED_BATCH_SIZE="${REQUESTED_N_GEN}"
fi

FINAL_OUTPUT_DIR="$(resolve_generation_output_dir "${DYNAMICAUG_DATA_ROOT}" "${source_name}" "${RESOLVED_GEN_RANGE}" "${REQUESTED_N_GEN}" "${DYNAMICAUG_OUTPUT_NAME_OVERRIDE:-}")"
if [[ -d "${FINAL_OUTPUT_DIR}" ]]; then
  existing_final_count="$(count_episode_files_in_dir "${FINAL_OUTPUT_DIR}")"
  if [[ "${existing_final_count}" != "0" ]]; then
    die "最终输出目录已存在 episode，拒绝归并覆盖：$(relpath_for_log "${FINAL_OUTPUT_DIR}")"
  fi
fi
SHARD_ROOT="${FINAL_OUTPUT_DIR}__parallel_shards"
RUN_TOKEN="$(date +%Y%m%d_%H%M%S)_$$"
SHARD_SESSION_DIR="${SHARD_ROOT}/${RUN_TOKEN}"
mkdir -p "${SHARD_SESSION_DIR}"

RUN_PROFILE_GEN_PATH_BASE="${DYNAMICAUG_PROFILE_GEN_PATH:-}"
BASE_OUTPUT_NAME_OVERRIDE="${DYNAMICAUG_OUTPUT_NAME_OVERRIDE:-}"
BASE_HYDRA_RUN_DIR="${DYNAMICAUG_HYDRA_RUN_DIR:-}"
BASE_HYDRA_OUTPUT_SUBDIR="${DYNAMICAUG_HYDRA_OUTPUT_SUBDIR:-}"
BASE_HYDRA_JOB_CHDIR="${DYNAMICAUG_HYDRA_JOB_CHDIR:-}"

child_pids=()
shard_dirs=()
log_paths=()
profile_paths=()
shard_n_gens=()

for (( shard_idx=0; shard_idx<RESOLVED_BATCH_SIZE; shard_idx++ )); do
  shard_n_gen=$(( REQUESTED_N_GEN / RESOLVED_BATCH_SIZE ))
  if (( shard_idx < REQUESTED_N_GEN % RESOLVED_BATCH_SIZE )); then
    shard_n_gen=$(( shard_n_gen + 1 ))
  fi
  if (( shard_n_gen <= 0 )); then
    continue
  fi

  shard_name="shard${shard_idx}"
  if [[ -n "${BASE_OUTPUT_NAME_OVERRIDE}" ]]; then
    shard_output_name="${BASE_OUTPUT_NAME_OVERRIDE}__${RUN_TOKEN}__${shard_name}"
  else
    shard_output_name="${source_name}_${RESOLVED_GEN_RANGE}_${REQUESTED_N_GEN}_episodes__${RUN_TOKEN}__${shard_name}"
  fi
  shard_output_dir="$(resolve_generation_output_dir "${DYNAMICAUG_DATA_ROOT}" "${source_name}" "${RESOLVED_GEN_RANGE}" "${shard_n_gen}" "${shard_output_name}")"
  shard_hydra_run_dir="${SHARD_SESSION_DIR}/hydra/${shard_name}"
  shard_log_path="${SHARD_SESSION_DIR}/${shard_name}.log"
  shard_profile_path=""
  if [[ -n "${RUN_PROFILE_GEN_PATH_BASE}" ]]; then
    shard_profile_path="${SHARD_SESSION_DIR}/${shard_name}.profile.json"
  fi

  shard_dirs+=("${shard_output_dir}")
  log_paths+=("${shard_log_path}")
  profile_paths+=("${shard_profile_path}")
  shard_n_gens+=("${shard_n_gen}")

  (
    local_overrides=("${OVERRIDES[@]}")
    set_or_append_override local_overrides "output_name_override" "${shard_output_name}" 1
    set_or_append_override local_overrides "hydra.run.dir" "${shard_hydra_run_dir}" 0
    set_or_append_override local_overrides "hydra.output_subdir" "${BASE_HYDRA_OUTPUT_SUBDIR}" 0
    set_or_append_override local_overrides "hydra.job.chdir" "${BASE_HYDRA_JOB_CHDIR}" 0
    # 并行分片内每个子进程的 request_slot 都会从 0 重新计数；给 seed_salt 混入 shard_idx，
    # 避免启用 deterministic/base_seed 时不同 shard 采到完全相同的随机序列。
    if [[ -n "${DYNAMICAUG_SEED_STRATEGY:-}" || -n "${DYNAMICAUG_BASE_SEED:-}" || -n "${DYNAMICAUG_SEED_SALT:-}" ]]; then
      set_or_append_override local_overrides "seed_salt" "${DYNAMICAUG_SEED_SALT:-}_parallelshard${shard_idx}" 0
    fi
    if [[ -n "${shard_profile_path}" ]]; then
      export DYNAMICAUG_PROFILE_GEN_PATH="${shard_profile_path}"
    fi
    set_or_append_override local_overrides "generation.n_gen_per_source" "${shard_n_gen}" 0
    run_single_gen_command "${local_overrides[@]}"
  ) >"${shard_log_path}" 2>&1 &
  child_pids+=("$!")
done

parallel_failed=0
for idx in "${!child_pids[@]}"; do
  if ! wait "${child_pids[$idx]}"; then
    parallel_failed=1
    err "并行分片失败：shard${idx}，日志：$(relpath_for_log "${log_paths[$idx]}")"
  fi
done

if [[ "${parallel_failed}" == "1" ]]; then
  die "并行生成失败；请查看分片日志：$(relpath_for_log "${SHARD_SESSION_DIR}")"
fi

merged_count="$(merge_episode_shards_into_dir "${FINAL_OUTPUT_DIR}" "${shard_dirs[@]}")"
if [[ "${merged_count}" != "${REQUESTED_N_GEN}" ]]; then
  die "归并后的 episode 数量不匹配：期望 ${REQUESTED_N_GEN}，实际 ${merged_count}，目录：${FINAL_OUTPUT_DIR}"
fi

ok "完成。输出目录：" "${FINAL_OUTPUT_DIR}"
ok "并行分片目录：" "${SHARD_SESSION_DIR}"
