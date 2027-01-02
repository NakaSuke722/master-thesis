#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source scripts/experiment_env.sh
parse_experiment_options "$@"
set -- "${EXPERIMENT_ARGS[@]}"

SELECTOR="${1:---all}"
WORKERS="${AMBER_WORKERS:-1}"
AGGREGATE_ONLY=0
if (( $# > 0 )); then shift; fi
if (( $# > 0 )) && [[ "$1" != --aggregate-only ]]; then
    WORKERS="$1"
    shift
fi
if (( $# > 0 )) && [[ "$1" == --aggregate-only ]]; then
    AGGREGATE_ONLY=1
    shift
fi
if (( $# > 0 )); then
    echo "Unexpected argument: $1" >&2
    exit 2
fi

if [[ ! "${WORKERS}" =~ '^[1-9][0-9]*$' ]]; then
    echo "workers must be a positive integer: ${WORKERS}" >&2
    exit 2
fi

case "${SELECTOR}" in
    --thesis)
        CONFIGS=(
            configs/baselines/epsilon_diagnosis.yaml
            configs/baselines/rcd.yaml
            configs/baselines/circa.yaml
            configs/baselines/baro.yaml
        )
        ;;
    --all)
        CONFIGS=(
            configs/baselines/epsilon_diagnosis.yaml
            configs/baselines/rcd.yaml
            configs/baselines/circa.yaml
            configs/baselines/run.yaml
        )
        ;;
    --epsilon-diagnosis)
        CONFIGS=(configs/baselines/epsilon_diagnosis.yaml)
        ;;
    --rcd)
        CONFIGS=(configs/baselines/rcd.yaml)
        ;;
    --circa)
        CONFIGS=(configs/baselines/circa.yaml)
        ;;
    --run)
        CONFIGS=(configs/baselines/run.yaml)
        ;;
    --baro)
        CONFIGS=(configs/baselines/baro.yaml)
        ;;
    *)
        echo "Usage: $0 [--all|--thesis|--epsilon-diagnosis|--rcd|--circa|--run|--baro] [workers] [--aggregate-only] [--update-tex]" >&2
        exit 2
        ;;
esac

if (( UPDATE_TEX )) && [[ "$SELECTOR" == --run || "$SELECTOR" == --all ]]; then
    echo "Use --thesis --update-tex for CIRCA, BARO, RCD and epsilon-Diagnosis" >&2
    exit 2
fi

for CONFIG in "${CONFIGS[@]}"; do
    echo
    echo "========================================"
    if (( AGGREGATE_ONLY )); then
        echo "Aggregating saved results only (no inference): ${CONFIG}"
    else
        echo "Running baseline: ${CONFIG}"
    fi
    echo "========================================"
    if (( AGGREGATE_ONLY )); then
        "${PYTHON_BIN}" src/aggregate_results.py \
            --config "${CONFIG}" \
            --require-complete
        continue
    fi
    START_TIME=$(date +%s)
    "${PYTHON_BIN}" src/runner.py \
        --config "${CONFIG}" \
        --workers "${WORKERS}" \
        --resume \
        --defer-success-notification
    END_TIME=$(date +%s)
    ELAPSED_TIME=$((END_TIME - START_TIME))
    echo "Inference finished; aggregating saved case results."
    "${PYTHON_BIN}" src/aggregate_results.py \
        --config "${CONFIG}" \
        --require-complete \
        --total-time "${ELAPSED_TIME}"
done

if (( UPDATE_TEX )); then
    "${PYTHON_BIN}" scripts/update_thesis_tables.py
fi
