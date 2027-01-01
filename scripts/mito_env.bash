#!/bin/bash
# Where the pipeline keeps its data. Use it with:  source scripts/mito_env.bash
#
# To move everything, for example to lab storage, set the first path before that:
#   export MITO_DATA_ROOT=/sciclone/data10/<lab_group>/mito_pipeline
# Any other path can be set in the same way. scripts/settings.py holds the same list; a test compares the two.

_MITO_USER="${USER:-$(whoami)}"

# Permanent storage
export MITO_DATA_ROOT="${MITO_DATA_ROOT:-/sciclone/data10/${_MITO_USER}/mito_pipeline}"
export MITO_RAW_ROOT="${MITO_RAW_ROOT:-${MITO_DATA_ROOT}/raw_ometiff}"
export MITO_MODELS_DIR="${MITO_MODELS_DIR:-${MITO_DATA_ROOT}/models}"
export MITO_OUTPUT_ROOT="${MITO_OUTPUT_ROOT:-${MITO_DATA_ROOT}/outputs}"
export MITO_TOOLS_DIR="${MITO_TOOLS_DIR:-${MITO_DATA_ROOT}/tools}"

# Scratch: fast, but not backed up
export MITO_SCRATCH_ROOT="${MITO_SCRATCH_ROOT:-/sciclone/scr30/${_MITO_USER}/mito_work}"

export MITO_ILASTIK_BIN="${MITO_ILASTIK_BIN:-${MITO_TOOLS_DIR}/ilastik/run_ilastik.sh}"

unset _MITO_USER

# For jobs: load the Python environment, Java and the tools installed by setup_hpc_env.bash, and make a temporary folder on
# scratch for this task. /tmp and /local on the nodes are too small.
activate_mito_job() {
    local helper="${MITO_TOOLS_DIR}/activate_mito4d.sh"
    if [[ ! -f "${helper}" ]]; then
        echo "[ERROR] ${helper} not found: run scripts/setup_hpc_env.bash first" >&2
        exit 1
    fi
    set +u      # the modules use variables that may not be set
    # shellcheck disable=SC1090
    source "${helper}"
    set -u
    export TMPDIR="${MITO_SCRATCH_ROOT}/tmp/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-pid$$}}_${SLURM_ARRAY_TASK_ID:-0}"
    mkdir -p "${TMPDIR}"
    trap 'rmdir "${TMPDIR}" 2>/dev/null || true' EXIT      # only if the programs left nothing in it
}
