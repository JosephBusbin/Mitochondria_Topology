#!/bin/bash
# For jobs of the topology scripts:  source tda/slurm/activate_tda.sh
command -v module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
module load python/3.12.7 2>/dev/null || true
export TDA_ROOT="${TDA_ROOT:-/sciclone/data10/$USER/mito_topology}"             # results
export TDA_SCRATCH="${TDA_SCRATCH:-/sciclone/scr30/$USER/mito_topology}"        # large files that can be made again
source "$TDA_ROOT/env/tda_env/bin/activate"
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../scripts" && pwd)" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
