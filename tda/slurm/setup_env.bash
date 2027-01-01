#!/bin/bash
# Makes the Python environment of the topology scripts. The pipeline has its own (scripts/setup_hpc_env.bash). On a compute node:
#
#   srun -A <account> -p batch -c2 --mem=8G -t 00:40:00 bash tda/slurm/setup_env.bash
set -euo pipefail
command -v module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
module load python/3.12.7
ENV_DIR="${TDA_ROOT:-/sciclone/data10/$USER/mito_topology}/env/tda_env"
[[ -x "${ENV_DIR}/bin/python" ]] || python3 -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"
# The versions that the results were made with; as in the pipeline's environment where both use a package
python -m pip install --no-cache-dir -q numpy==2.0.2 scipy==1.18.1 scikit-image==0.26.0 tifffile==2026.4.11 opencv-python-headless==5.1.0.95 \
    pandas==3.1.1 numba==0.68.1 scikit-fmm==2025.6.23 matplotlib imagecodecs pillow h5py pyyaml        # the last two only for the tests
python -m pip freeze > "${ENV_DIR}/../env_freeze.txt"
python -c "import cv2, matplotlib, numba, pandas, skimage, tifffile; print('ready')"
