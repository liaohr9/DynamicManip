#!/usr/bin/env bash
# Purpose: One-episode smoke collection for block_ball.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_ID="${1:-0}"
export EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-1}"
export RUN_ID="${RUN_ID:-smoke_block_ball_$(date +%Y%m%d_%H%M%S)}"
export PYTHON_BIN="${PYTHON_BIN:-python3}"

bash "${SCRIPT_DIR}/run_task.sh" collect block_ball "${GPU_ID}"
