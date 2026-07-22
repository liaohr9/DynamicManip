#!/usr/bin/env bash
set -euo pipefail

task_name="${1:?task name is required}"
setting="${2:?task config is required}"
max_num="${3:?max num is required}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" utils/generate_episode_instructions.py "${task_name}" "${setting}" "${max_num}"
