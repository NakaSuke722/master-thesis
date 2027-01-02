# Sourced from the repository root after PROJECT_ROOT is set.
if [[ -n "${AMBER_PYTHON:-}" ]]; then
    PYTHON_BIN="${AMBER_PYTHON}"
elif [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
elif [[ -x "${PROJECT_ROOT}/venv/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

parse_experiment_options() {
    UPDATE_TEX=0
    EXPERIMENT_ARGS=()
    local arg
    for arg in "$@"; do
        if [[ "$arg" == --update-tex ]]; then
            UPDATE_TEX=1
        else
            EXPERIMENT_ARGS+=("$arg")
        fi
    done
}
