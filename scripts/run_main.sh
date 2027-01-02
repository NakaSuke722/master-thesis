#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/experiment_env.sh
parse_experiment_options "$@"
set -- "${EXPERIMENT_ARGS[@]}"

GRANULARITY_ARG="${1:-}"

CONFIG="${2:-configs/main/rcaeval_re1_zenodo_v2.yaml}"
WORKERS="${3:-${AMBER_WORKERS:-1}}"

if [[ ! "${WORKERS}" =~ '^[1-9][0-9]*$' ]]; then
    echo "workers must be a positive integer: ${WORKERS}" >&2
    exit 2
fi

case "${GRANULARITY_ARG}" in
    "")
        GRANULARITY=""
        ;;
    service|-service|--service)
        GRANULARITY="service"
        ;;
    metric|-metric|--metric)
        GRANULARITY="metric"
        ;;
    *)
        echo \
            "Usage: $0 [service|metric] [config] [workers] [--update-tex]" \
            >&2
        exit 2
        ;;
esac

if (( UPDATE_TEX )) && [[ "$GRANULARITY" == metric || "$CONFIG" != configs/main/rcaeval_re1_zenodo_v2.yaml || $# -gt 3 ]]; then
    echo "--update-tex requires the thesis service-level main configuration" >&2
    exit 2
fi

START_TIME=$(date +%s)

if [[ -n "${GRANULARITY}" ]]; then
    "${PYTHON_BIN}" src/runner.py \
        --config "${CONFIG}" \
        --granularity "${GRANULARITY}" \
        --workers "${WORKERS}" \
        --defer-success-notification
else
    "${PYTHON_BIN}" src/runner.py \
        --config "${CONFIG}" \
        --workers "${WORKERS}" \
        --defer-success-notification
fi

END_TIME=$(date +%s)
ELAPSED_TIME=$((END_TIME - START_TIME))

if [[ -n "${GRANULARITY}" ]]; then
    "${PYTHON_BIN}" src/aggregate_results.py \
        --config "${CONFIG}" \
        --granularity "${GRANULARITY}" \
        --total-time "${ELAPSED_TIME}"
else
    "${PYTHON_BIN}" src/aggregate_results.py \
        --config "${CONFIG}" \
        --total-time "${ELAPSED_TIME}"
fi

if (( UPDATE_TEX )); then
    "${PYTHON_BIN}" scripts/update_thesis_tables.py
fi
