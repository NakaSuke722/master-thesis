#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/experiment_env.sh
exec "${PYTHON_BIN}" scripts/update_thesis_tables.py "$@"
