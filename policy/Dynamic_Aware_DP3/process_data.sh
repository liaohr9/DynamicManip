#!/usr/bin/env bash
set -euo pipefail

task_name="${1:?task name is required}"
task_config="${2:?task config is required}"
expert_data_num="${3:?expert data num is required}"

bash scripts_sh/process_data.sh "${task_name}" "${task_config}" "${expert_data_num}"
