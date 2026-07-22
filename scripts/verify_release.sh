#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${REPO_DIR}"

if [[ -d .git ]]; then
  git diff --check
fi

"${PYTHON_BIN}" scripts/audit_release.py
"${PYTHON_BIN}" -m compileall -q envs policy augmentation scripts tests
"${PYTHON_BIN}" -m pytest -q tests

failed=0
while IFS= read -r -d '' script; do
  if ! bash -n "${script}"; then
    echo "BASH_SYNTAX_FAIL ${script}" >&2
    failed=1
  fi
done < <(find scripts policy/Dynamic_Aware_DP3 augmentation/scripts_sh -type f -name '*.sh' -print0)
test "${failed}" -eq 0

"${PYTHON_BIN}" scripts/download_resources.py training --dry-run > /dev/null
echo "RELEASE_VERIFICATION_OK"
