#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${REPO_DIR}"

if git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    git diff --check
fi
"${PYTHON_BIN}" scripts/audit_release.py
"${PYTHON_BIN}" -m compileall -q \
    envs \
    policy/Dynamic_Aware_DP3/scripts \
    augmentation/dynamic-augmentation \
    augmentation/scripts
"${PYTHON_BIN}" -m pytest -q tests

failed=0
while IFS= read -r -d '' script; do
    if ! bash -n "${script}"; then
        echo "BASH_SYNTAX_FAIL ${script}" >&2
        failed=1
    fi
done < <(find scripts policy/Dynamic_Aware_DP3 augmentation/scripts_sh -type f -name '*.sh' -print0)
test "${failed}" -eq 0

DYNAMICAUG_NO_CONDA_RUN=1 "${PYTHON_BIN}" \
    augmentation/scripts/cli/gen_data_cli.py \
    tools cfg-info \
    --config-name whack_a_mole_modular_mesh \
    > /dev/null

test -d augmentation/assets/objects/toy_hand_2
test "$(find assets -type f | wc -l)" -eq 405
echo "INTEGRATION_VERIFICATION_OK"
