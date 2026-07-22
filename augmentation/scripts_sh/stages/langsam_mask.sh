#!/usr/bin/env bash
# Generate SAM masks using LangSAM from exported RGB frame.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=shared/common.sh
source "${SCRIPT_DIR}/../shared/common.sh"

step "LangSAM：自动生成 object/target mask"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash langsam_mask.sh --demogen_task <hydra_config_base> --mask_idx <N> \
    [--frame 0] [--image /abs/000000.jpg] \
    [--object_prompt "..."] [--target_prompt "..."] \
    [--device cpu|cuda] [--sam_type <name>] [--pick largest|rightmost|leftmost] \
    [--only both|object|target] [--speed_mode standard|worker_reuse]
EOF
}

DYNAMICAUG_TASK=""
MASK_IDX=""
FRAME_IDX="0"
IMAGE_PATH=""
OBJ_PROMPT=""
TAR_PROMPT=""
DEVICE=""
SAM_TYPE=""
PICK=""
ONLY="both"
SPEED_MODE="${DYNAMICAUG_LANGSAM_SPEED_MODE:-standard}"
WORKER_SOCKET="${DYNAMICAUG_LANGSAM_WORKER_SOCKET:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DYNAMICAUG_TASK="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --frame) FRAME_IDX="$2"; shift 2;;
    --image) IMAGE_PATH="$2"; shift 2;;
    --object_prompt) OBJ_PROMPT="$2"; shift 2;;
    --target_prompt) TAR_PROMPT="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --sam_type) SAM_TYPE="$2"; shift 2;;
    --pick) PICK="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --speed_mode) SPEED_MODE="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

STAGE_START_TS=$(python3 - <<'PY'
import time
print(f"{time.perf_counter():.6f}")
PY
)

[[ -n "${DYNAMICAUG_TASK}" ]] || { usage; die "--demogen_task is required"; }
[[ -n "${MASK_IDX}" ]] || { usage; die "--mask_idx is required"; }

CFG_LINES="$(query_dynamicaug_cfg "${DYNAMICAUG_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

if [[ -n "${DYNAMICAUG_MASK_ROOT:-}" ]]; then
  MASK_DIR="${DYNAMICAUG_MASK_ROOT}/${MASK_IDX}"
else
  MASK_DIR="${DYNAMICAUG_DATA_ROOT}/sam_mask/${source_name}/${MASK_IDX}"
fi

if [[ -z "${IMAGE_PATH}" ]]; then
  EXT="${DYNAMICAUG_EXPORT_FORMAT:-jpg}"
  IMAGE_PATH="${MASK_DIR}/vis_all/$(printf '%06d' "${FRAME_IDX}").${EXT}"
fi

OBJ_MASK="${MASK_DIR}/${mask_object}.jpg"
TAR_MASK="${MASK_DIR}/${mask_target}.jpg"

if [[ -z "${OBJ_PROMPT}" ]]; then OBJ_PROMPT="${mask_object_prompt}"; fi
if [[ -z "${TAR_PROMPT}" ]]; then TAR_PROMPT="${mask_target_prompt}"; fi

[[ -f "${IMAGE_PATH}" ]] || die "Input image not found: ${IMAGE_PATH}"

REQUESTED_DEVICE="${DEVICE}"
DEVICE_SOURCE="explicit_cli"
if [[ -z "${REQUESTED_DEVICE}" ]]; then
  REQUESTED_DEVICE="${LANGSAM_DEVICE:-cpu}"
  DEVICE_SOURCE="default_env_or_builtin"
fi

PROFILE_PATH="${DYNAMICAUG_PROFILE_LANGSAM_PATH:-}"
if [[ -n "${PROFILE_PATH}" ]]; then
  mkdir -p "$(dirname "${PROFILE_PATH}")"
fi

PRELAUNCH_DONE_TS=$(python3 - <<'PY'
import time
print(f"{time.perf_counter():.6f}")
PY
)

SHELL_PRELAUNCH_S=$(python3 - <<'PY' "${STAGE_START_TS}" "${PRELAUNCH_DONE_TS}"
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{end - start:.6f}")
PY
)

detail "Image" "${IMAGE_PATH}"
detail "Object prompt" "${OBJ_PROMPT}"
detail "Target prompt" "${TAR_PROMPT}"
detail "Output object mask" "${OBJ_MASK}"
detail "Output target mask" "${TAR_MASK}"
detail "Requested device" "${REQUESTED_DEVICE}"
detail "Device source" "${DEVICE_SOURCE}"

if [[ "${SPEED_MODE}" == "worker_reuse" ]]; then
  if [[ -z "${WORKER_SOCKET}" ]]; then
    warn "[langsam_mask] speed_mode=worker_reuse 但未提供 worker socket，自动回退到 standard"
    SPEED_MODE="standard"
  elif [[ ! -S "${WORKER_SOCKET}" ]]; then
    warn "[langsam_mask] worker socket 不存在：${WORKER_SOCKET}，自动回退到 standard"
    SPEED_MODE="standard"
  elif ! demogen_langsam_worker_ping "${WORKER_SOCKET}"; then
    warn "[langsam_mask] worker 无法响应：${WORKER_SOCKET}，自动回退到 standard"
    SPEED_MODE="standard"
  fi
fi

detail "Speed mode" "${SPEED_MODE}"
if [[ "${SPEED_MODE}" == "worker_reuse" ]]; then
  detail "Worker socket" "${WORKER_SOCKET}"
fi
if [[ -n "${PROFILE_PATH}" ]]; then
  detail "Profiling JSON" "${PROFILE_PATH}"
fi

EXTRA_ARGS=()
if [[ -n "${REQUESTED_DEVICE}" ]]; then EXTRA_ARGS+=("--device" "${REQUESTED_DEVICE}"); fi
if [[ -n "${SAM_TYPE}" ]]; then EXTRA_ARGS+=("--sam_type" "${SAM_TYPE}"); fi
if [[ -n "${PICK}" ]]; then EXTRA_ARGS+=("--pick" "${PICK}"); fi
if [[ -n "${ONLY}" ]]; then EXTRA_ARGS+=("--only" "${ONLY}"); fi

run_python_mask_once() {
  DYNAMICAUG_LANGSAM_STAGE_TOTAL_WALL_S="" \
  DYNAMICAUG_LANGSAM_PYTHON_SUBPROCESS_WALL_S="" \
  DYNAMICAUG_LANGSAM_SHELL_PRELAUNCH_S="${SHELL_PRELAUNCH_S}" \
  DYNAMICAUG_LANGSAM_STAGE_IMAGE="${IMAGE_PATH}" \
  DYNAMICAUG_LANGSAM_STAGE_MASK_DIR="${MASK_DIR}" \
  DYNAMICAUG_LANGSAM_STAGE_MASK_IDX="${MASK_IDX}" \
  DYNAMICAUG_LANGSAM_STAGE_FRAME_IDX="${FRAME_IDX}" \
  DYNAMICAUG_LANGSAM_STAGE_OBJECT_MASK="${OBJ_MASK}" \
  DYNAMICAUG_LANGSAM_STAGE_TARGET_MASK="${TAR_MASK}" \
  DYNAMICAUG_LANGSAM_REQUESTED_DEVICE="${REQUESTED_DEVICE}" \
  DYNAMICAUG_LANGSAM_DEVICE_SOURCE="${DEVICE_SOURCE}" \
  DYNAMICAUG_LANGSAM_SPEED_MODE="${SPEED_MODE}" \
  run_in_demogen_env python3 "${DYNAMICAUG_CLI_ENTRY}" tools mask \
    --image "${IMAGE_PATH}" \
    --object_prompt "${OBJ_PROMPT}" \
    --target_prompt "${TAR_PROMPT}" \
    --out_object "${OBJ_MASK}" \
    --out_target "${TAR_MASK}" \
    "${EXTRA_ARGS[@]}"
}

run_worker_mask_once() {
  local worker_socket="$1"
  [[ -n "${worker_socket}" ]] || die "speed_mode=worker_reuse 需要提供 worker socket"
  [[ -S "${worker_socket}" ]] || die "LangSAM worker socket 不存在：${worker_socket}"
  DYNAMICAUG_LANGSAM_STAGE_TOTAL_WALL_S="" \
  DYNAMICAUG_LANGSAM_PYTHON_SUBPROCESS_WALL_S="" \
  DYNAMICAUG_LANGSAM_SHELL_PRELAUNCH_S="${SHELL_PRELAUNCH_S}" \
  DYNAMICAUG_LANGSAM_STAGE_IMAGE="${IMAGE_PATH}" \
  DYNAMICAUG_LANGSAM_STAGE_MASK_DIR="${MASK_DIR}" \
  DYNAMICAUG_LANGSAM_STAGE_MASK_IDX="${MASK_IDX}" \
  DYNAMICAUG_LANGSAM_STAGE_FRAME_IDX="${FRAME_IDX}" \
  DYNAMICAUG_LANGSAM_STAGE_OBJECT_MASK="${OBJ_MASK}" \
  DYNAMICAUG_LANGSAM_STAGE_TARGET_MASK="${TAR_MASK}" \
  DYNAMICAUG_LANGSAM_REQUESTED_DEVICE="${REQUESTED_DEVICE}" \
  DYNAMICAUG_LANGSAM_DEVICE_SOURCE="${DEVICE_SOURCE}" \
  DYNAMICAUG_LANGSAM_SPEED_MODE="${SPEED_MODE}" \
  DYNAMICAUG_LANGSAM_WORKER_SOCKET="${worker_socket}" \
  run_in_demogen_env python3 "${DYNAMICAUG_REPO_ROOT}/scripts/utils/langsam_mask.py" \
    --image "${IMAGE_PATH}" \
    --object_prompt "${OBJ_PROMPT}" \
    --target_prompt "${TAR_PROMPT}" \
    --out_object "${OBJ_MASK}" \
    --out_target "${TAR_MASK}" \
    "${EXTRA_ARGS[@]}"
}

PYTHON_START_TS=$(python3 - <<'PY'
import time
print(f"{time.perf_counter():.6f}")
PY
)

if [[ "${SPEED_MODE}" == "worker_reuse" ]]; then
  WORKER_SOCKET="${WORKER_SOCKET}"
  run_worker_mask_once "${WORKER_SOCKET}"
else
  run_python_mask_once
fi

PYTHON_END_TS=$(python3 - <<'PY'
import time
print(f"{time.perf_counter():.6f}")
PY
)

PYTHON_SUBPROCESS_WALL_S=$(python3 - <<'PY' "${PYTHON_START_TS}" "${PYTHON_END_TS}"
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{end - start:.6f}")
PY
)

STAGE_END_TS=$(python3 - <<'PY'
import time
print(f"{time.perf_counter():.6f}")
PY
)

STAGE_TOTAL_WALL_S=$(python3 - <<'PY' "${STAGE_START_TS}" "${STAGE_END_TS}"
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{end - start:.6f}")
PY
)

STARTUP_IMPORT_S=""
if [[ -n "${PROFILE_PATH}" && -f "${PROFILE_PATH}" ]]; then
  STARTUP_IMPORT_S=$(python3 - <<'PY' "${PROFILE_PATH}" "${STAGE_TOTAL_WALL_S}" "${PYTHON_SUBPROCESS_WALL_S}" "${SHELL_PRELAUNCH_S}"
import json
import sys
from pathlib import Path

profile_path = Path(sys.argv[1])
stage_total = float(sys.argv[2])
python_subprocess = float(sys.argv[3])
shell_prelaunch = float(sys.argv[4])
payload = json.loads(profile_path.read_text(encoding='utf-8'))
timings = dict(payload.get('timings') or {})
python_main_total = float(timings.get('python_main_total_s', timings.get('total_s', 0.0)) or 0.0)
startup_import = max(0.0, python_subprocess - python_main_total)
timings['startup_import_s'] = startup_import
timings['python_subprocess_wall_s'] = python_subprocess
timings['stage_total_wall_s'] = stage_total
timings['shell_prelaunch_s'] = shell_prelaunch
payload['timings'] = timings
profile_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(f"{startup_import:.6f}")
PY
)
fi

if [[ -n "${STARTUP_IMPORT_S}" ]]; then
  printf '[PROFILE] LangSAM startup_import_s=%s\n' "${STARTUP_IMPORT_S}" >&2
fi
printf '[PROFILE] LangSAM python_subprocess_wall_s=%s\n' "${PYTHON_SUBPROCESS_WALL_S}" >&2
printf '[PROFILE] LangSAM stage_total_wall_s=%s\n' "${STAGE_TOTAL_WALL_S}" >&2
printf '[PROFILE] LangSAM shell_prelaunch_s=%s\n' "${SHELL_PRELAUNCH_S}" >&2

ok "LangSAM mask 生成完成。"
