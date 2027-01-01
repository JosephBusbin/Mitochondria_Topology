#!/bin/bash
#SBATCH --job-name=topology
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
# Runs one script of tda/ for the recordings in a list, one task per recording. From the repository:
#
#   sbatch -A <account> -o <log_%A_%a> --array=1-67%40 tda/slurm/per_recording.sbatch SCRIPT LIST [options of the script]
#
#   SCRIPT   count_objects, pictures or mask_pieces
#   LIST     one line per recording: label, image, pipeline folder, separated by tabs. The task number is the line
# A stopped count_objects task goes on where it was when it is submitted again.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source tda/slurm/activate_tda.sh
LABEL=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2" | cut -f1)
python "tda/$1.py" --label "$LABEL" --list "$2" "${@:3}"
