#!/usr/bin/env bash
# Wait (or check) for required SAM mask JPGs to exist.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=shared/common.sh
source "${SCRIPT_DIR}/../shared/common.sh"

step "脚本说明：检查/等待 SAM mask JPG 是否就绪（可用 --check_only 只检查不等待）"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash wait_mask.sh --demogen_task <hydra_config_base> --mask_idx <N> [--timeout_sec 0] [--check_only]
EOF
}

DYNAMICAUG_TASK=""
MASK_IDX=""
TIMEOUT_SEC="0"
CHECK_ONLY="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DYNAMICAUG_TASK="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --timeout_sec) TIMEOUT_SEC="$2"; shift 2;;
    --check_only) CHECK_ONLY="1"; shift 1;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DYNAMICAUG_TASK}" ]] || { usage; die "--demogen_task is required"; }
[[ -n "${MASK_IDX}" ]] || { usage; die "--mask_idx is required"; }

CFG_LINES="$(query_dynamicaug_cfg "${DYNAMICAUG_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

# Allow hardcoded mask root override, e.g.
#   DYNAMICAUG_MASK_ROOT=/abs/path/to/sam_mask/<source_name>
if [[ -n "${DYNAMICAUG_MASK_ROOT:-}" ]]; then
  MASK_DIR="${DYNAMICAUG_MASK_ROOT}/${MASK_IDX}"
else
  MASK_DIR="${DYNAMICAUG_DATA_ROOT}/sam_mask/${source_name}/${MASK_IDX}"
fi
OBJ_MASK="${MASK_DIR}/${mask_object}.jpg"
TAR_MASK="${MASK_DIR}/${mask_target}.jpg"
REQUIRED_MASKS=("${OBJ_MASK}" "${TAR_MASK}")
if [[ -n "${mask_extra_static_roles:-}" ]]; then
  for extra_role in ${mask_extra_static_roles}; do
    [[ -n "${extra_role}" ]] || continue
    REQUIRED_MASKS+=("${MASK_DIR}/${extra_role}.jpg")
  done
fi

is_ready() {
  local required_mask
  for required_mask in "${REQUIRED_MASKS[@]}"; do
    [[ -s "${required_mask}" ]] || return 1
  done
  return 0
}

if [[ "${CHECK_ONLY}" = "1" ]]; then
  if is_ready; then
    ok "Mask 已就绪：" "${REQUIRED_MASKS[*]}"
    exit 0
  fi
  warn "Mask 尚未就绪，期望文件："
  for required_mask in "${REQUIRED_MASKS[@]}"; do
    warn "  ${required_mask}"
  done
  exit 2
fi

step "正在等待 mask 生成/上传，目录：" "${MASK_DIR}"
detail "  物体(object)：" "${OBJ_MASK}"
detail "  目标(target)：" "${TAR_MASK}"
if [[ ${#REQUIRED_MASKS[@]} -gt 2 ]]; then
  for required_mask in "${REQUIRED_MASKS[@]:2}"; do
    detail "  额外静态角色：" "${required_mask}"
  done
fi

start_ts=$(date +%s)
while true; do
  if is_ready; then
    ok "Mask 已就绪。"
    exit 0
  fi

  if [[ "${TIMEOUT_SEC}" != "0" ]]; then
    now_ts=$(date +%s)
    elapsed=$((now_ts - start_ts))
    if (( elapsed >= TIMEOUT_SEC )); then
      die "Timeout after ${TIMEOUT_SEC}s waiting for masks"
    fi
  fi

  sleep 2
  now_ts=$(date +%s)
  if (( (now_ts - start_ts) % 30 == 0 )); then
    detail "仍在等待..."
  fi
done
