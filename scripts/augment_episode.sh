#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

TASK=""
TASK_CONFIG=""
EPISODE="0"
SOURCE_H5=""
DEMOGEN_TASK=""
STAGE="extract"
IMPORT_MODE="link"
ENV_DATA_ROOT="${ENV_DATA_ROOT:-${REPO_DIR}/data}"
if [[ -n "${DYNAMICAUG_ROOT:-}" ]]; then
    DYNAMICAUG_ROOT="${DYNAMICAUG_ROOT}"
elif [[ -d "${REPO_DIR}/augmentation" ]]; then
    DYNAMICAUG_ROOT="${REPO_DIR}/augmentation"
else
    DYNAMICAUG_ROOT="$(cd "${REPO_DIR}/.." && pwd)/DynamicAug"
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_BIN="$(command -v "${PYTHON_BIN}")" || {
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
}
PYTHON_BIN="$(readlink -f "${PYTHON_BIN}")"
PYTHON_DIR="$(dirname "${PYTHON_BIN}")"

usage() {
    cat <<'EOF'
Usage:
  scripts/augment_episode.sh --task TASK --task-config CONFIG --episode N \
      --demogen-task CONFIG_NAME [--stage extract|mask|wait_mask|gen|all|auto|viz]

  scripts/augment_episode.sh --source-h5 /abs/episode0.hdf5 \
      --demogen-task CONFIG_NAME [--copy] [--stage STAGE]

The default import mode creates a symlink in DynamicAug/data/imported. Use
--copy only when the augmentation module must own an independent HDF5 copy.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --task-config) TASK_CONFIG="$2"; shift 2 ;;
        --episode) EPISODE="$2"; shift 2 ;;
        --source-h5) SOURCE_H5="$2"; shift 2 ;;
        --demogen-task) DEMOGEN_TASK="$2"; shift 2 ;;
        --stage) STAGE="$2"; shift 2 ;;
        --copy) IMPORT_MODE="copy"; shift ;;
        --link) IMPORT_MODE="link"; shift ;;
        --import-only) STAGE="import-only"; shift ;;
        --env-data-root) ENV_DATA_ROOT="$2"; shift 2 ;;
        --dynamicaug-root) DYNAMICAUG_ROOT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "${EPISODE}" =~ ^[0-9]+$ ]] || {
    echo "--episode must be a non-negative integer: ${EPISODE}" >&2
    exit 2
}
[[ -n "${DEMOGEN_TASK}" ]] || {
    echo "--demogen-task is required" >&2
    exit 2
}
[[ -d "${DYNAMICAUG_ROOT}" ]] || {
    echo "DynamicAug root not found: ${DYNAMICAUG_ROOT}" >&2
    exit 1
}

if [[ -z "${SOURCE_H5}" ]]; then
    [[ -n "${TASK}" && -n "${TASK_CONFIG}" ]] || {
        echo "Provide --source-h5, or both --task and --task-config" >&2
        exit 2
    }
    SOURCE_H5="${ENV_DATA_ROOT}/${TASK}/${TASK_CONFIG}/data/episode${EPISODE}.hdf5"
fi
SOURCE_H5="$(realpath "${SOURCE_H5}")"
[[ -f "${SOURCE_H5}" ]] || {
    echo "Source HDF5 not found: ${SOURCE_H5}" >&2
    exit 1
}

"${PYTHON_BIN}" - "${SOURCE_H5}" <<'PY'
import sys
import h5py

path = sys.argv[1]
with h5py.File(path, "r") as root:
    required = ["/joint_action/vector", "/pointcloud"]
    missing = [key for key in required if key not in root]
    if missing:
        raise SystemExit(f"source HDF5 is missing required fields: {missing}")
    frames = int(root["/joint_action/vector"].shape[0])
    if frames < 2:
        raise SystemExit(f"source HDF5 has too few frames: {frames}")
print(f"SOURCE_VALID frames={frames} path={path}")
PY

IMPORT_TASK="${TASK:-external}"
IMPORT_CONFIG="${TASK_CONFIG:-manual}"
IMPORT_DIR="${DYNAMICAUG_ROOT}/data/imported/${IMPORT_TASK}/${IMPORT_CONFIG}"
IMPORTED_H5="${IMPORT_DIR}/episode${EPISODE}.hdf5"
mkdir -p "${IMPORT_DIR}"

if [[ -e "${IMPORTED_H5}" || -L "${IMPORTED_H5}" ]]; then
    if [[ "$(realpath "${IMPORTED_H5}")" != "${SOURCE_H5}" ]]; then
        echo "Refusing to overwrite an existing import: ${IMPORTED_H5}" >&2
        exit 1
    fi
    echo "IMPORT_REUSE mode=${IMPORT_MODE} path=${IMPORTED_H5}"
elif [[ "${IMPORT_MODE}" == "copy" ]]; then
    cp --reflink=auto "${SOURCE_H5}" "${IMPORTED_H5}"
    echo "IMPORT_CREATED mode=copy path=${IMPORTED_H5}"
else
    ln -s "${SOURCE_H5}" "${IMPORTED_H5}"
    echo "IMPORT_CREATED mode=link path=${IMPORTED_H5}"
fi

if [[ "${STAGE}" == "import-only" ]]; then
    exit 0
fi

echo "DYNAMICAUG_START config=${DEMOGEN_TASK} stage=${STAGE} source=${IMPORTED_H5}"
cd "${DYNAMICAUG_ROOT}"
DYNAMICAUG_NO_CONDA_RUN=1 PATH="${PYTHON_DIR}:${PATH}" \
  bash scripts_sh/dynamicaug.sh \
    --demogen_task "${DEMOGEN_TASK}" \
    --source_h5 "${IMPORTED_H5}" \
    --mask_idx "${EPISODE}" \
    --stage "${STAGE}"
