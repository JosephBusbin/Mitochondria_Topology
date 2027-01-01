#!/bin/bash
#SBATCH --job-name=Mito4D_Task
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
# Runs the pipeline with all its folders inside one folder, for example on the movies of tda/benchmark.py. From the repository:
#
#   sbatch -A <account> -o <log_%A_%a> --array=1-20 tda/slurm/pipeline_in.sbatch FOLDER CONFIG.yaml MOVIE_LIST [options of run_pipeline.bash]
#
# FOLDER gets work/ (large images) and outputs/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
FOLDER="$1"; shift
export MITO_REPO_DIR="$PWD"        # otherwise run_pipeline.bash looks for the scripts beside this file
export MITO_SCRATCH_ROOT="${FOLDER}/work" MITO_OUTPUT_ROOT="${FOLDER}/outputs"
source scripts/mito_env.bash
exec bash scripts/run_pipeline.bash "$@"
