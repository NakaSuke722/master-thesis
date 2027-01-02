#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/experiment_env.sh
parse_experiment_options "$@"
set -- "${EXPERIMENT_ARGS[@]}"

WORKERS="${1:-${AMBER_WORKERS:-1}}"
if (( $# > 1 )) || [[ ! "$WORKERS" =~ '^[1-9][0-9]*$' ]]; then
    echo "Usage: $0 [workers] [--update-tex]" >&2
    exit 2
fi

# Parallelize cases without multiplying the BLAS thread count by the process count.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
RUN_PATH=$("${PYTHON_BIN}" -m experiments.sensitivity --workers "${WORKERS}")
echo "Saved to ${RUN_PATH}"
if (( UPDATE_TEX )); then
    "${PYTHON_BIN}" scripts/update_thesis_tables.py --sensitivity-run "${RUN_PATH}"
fi
