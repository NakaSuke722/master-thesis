#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(
    cd "$(dirname "$0")"
    pwd
)"

PROJECT_ROOT="$(
    cd "${SCRIPT_DIR}/.."
    pwd
)"

cd "${PROJECT_ROOT}"

CONFIG="configs/main/rcaeval_re1_zenodo_v2.yaml"

source scripts/experiment_env.sh
if (( $# > 1 )) || [[ -n "${1:-}" && "${1:-}" != --update-tex ]]; then
    echo "Usage: $0 [--update-tex]" >&2
    exit 2
fi

"${PYTHON_BIN}" scripts/download_rcaeval_re1.py

"${PYTHON_BIN}" src/prepare_rcaeval_re1.py \
    --config "${CONFIG}"

"${PYTHON_BIN}" -m pytest -q

zsh scripts/run_main.sh \
    service \
    "${CONFIG}" "$@"
