#!/bin/bash
# Run Stages 3 to 5 on one recording: the one in the line of LIST that has the number of the job's array task.
#
#   sbatch --array=1-N%15 scripts/run_pipeline.bash CONFIG.yaml LIST.txt [--stages 3,4,5] [--force]
#
#   --stages    which stages (default: all)
#   --force     run them even if their results are up to date
#
# LIST has one recording per line, as a full path or as a path below $MITO_RAW_ROOT. Whole runs are sent by submit_run.bash,
# which also asks for the right memory and time.
#
# Tables, cell mask and record are copied to $MITO_OUTPUT_ROOT. The large images stay in $MITO_SCRATCH_ROOT; nothing is deleted.
#
# After each stage a small file <movie>_stage<N>.done stores the stage's fingerprint (fingerprints.py). A stage is skipped while
# its fingerprint stays the same. When a stage runs, all later ones run too.
#
# Exit codes: 3 = the mitochondria do not stand out from the noise, 5 = the classifier is unusable, others = errors.
#SBATCH --job-name=mito_pipeline
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=1-1
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

stop() { echo "[ERROR] $1" >&2; exit "${2:-1}"; }

# ---------------------------------------------------------------- the repository
# Slurm runs a copy of this file from its own folder, so ask it where the original is
if [[ -z "${MITO_REPO_DIR:-}" ]]; then
    HERE="${BASH_SOURCE[0]}"
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        ORIGINAL="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1 || true)"
        if [[ -f "${ORIGINAL}" ]]; then HERE="${ORIGINAL}"; fi
    fi
    MITO_REPO_DIR="$(cd "$(dirname "${HERE}")/.." && pwd)"
fi
SCRIPTS="${MITO_REPO_DIR}/scripts"
[[ -f "${SCRIPTS}/stage3_preprocess.py" ]] || stop "no pipeline scripts in ${SCRIPTS}. Set MITO_REPO_DIR"

# ---------------------------------------------------------------- options and the recording
STAGES="3,4,5"; FORCE=0; FILES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stages) STAGES="$2"; shift 2 ;;
        --force)  FORCE=1; shift ;;
        --*)      stop "unknown option $1" ;;
        *)        FILES+=("$1"); shift ;;
    esac
done
[[ "${STAGES}" =~ ^[345](,[345])*$ ]] || stop "--stages must be like 3,4,5, not '${STAGES}'"
[[ ${#FILES[@]} -eq 2 && -f "${FILES[0]}" && -f "${FILES[1]}" ]] || stop "give the config and the list of recordings"
CONFIG="$(readlink -f "${FILES[0]}")"
LINE="${SLURM_ARRAY_TASK_ID:-1}"

# shellcheck source=mito_env.bash
source "${SCRIPTS}/mito_env.bash"
activate_mito_job
THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${THREADS}" OPENBLAS_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}" NUMEXPR_NUM_THREADS="${THREADS}"

INPUT="$(sed -n "${LINE}p" "${FILES[1]}" | tr -d '\r')"       # tr: lists written on Windows
[[ -n "${INPUT}" ]] || stop "no line ${LINE} in ${FILES[1]}"
[[ "${INPUT}" == /* ]] || INPUT="${MITO_RAW_ROOT}/${INPUT}"
[[ -f "${INPUT}" ]] || stop "recording not found: ${INPUT}"
MOVIE="$(basename "${INPUT}" .tif)"; MOVIE="${MOVIE%.ome}"
FOLDER="$(basename "$(dirname "${INPUT}")")/${MOVIE}"
WORK="${MITO_SCRATCH_ROOT}/${FOLDER}"
OUTPUT="${MITO_OUTPUT_ROOT}/${FOLDER}"
mkdir -p "${WORK}" "${OUTPUT}"

# ---------------------------------------------------------------- which stages are needed
declare -A PRINT NEEDED
read -r PRINT[3] PRINT[4] PRINT[5] < <(python3 "${SCRIPTS}/fingerprints.py" --config "${CONFIG}" --input "${INPUT}") || true
[[ -n "${PRINT[5]:-}" ]] || stop "could not make the fingerprints"

wanted()     { [[ ",${STAGES}," == *",$1,"* ]]; }
done_file()  { echo "${WORK}/${MOVIE}_stage$1.done"; }
up_to_date() { [[ -f "$(done_file "$1")" && "$(head -n 1 "$(done_file "$1")")" == "${PRINT[$1]}" ]]; }
finished()   {
    printf '%s\nstage=%s\ncompleted=%s\njob=%s_%s\n' "${PRINT[$1]}" "$1" "$(date --iso-8601=seconds)" "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}" "${LINE}" > "$(done_file "$1").new"
    mv -f "$(done_file "$1").new" "$(done_file "$1")"
}

# Before a stage runs: it and all later ones no longer count as done. Else old tables look finished if it fails
starts()     { local LATER_STAGE; for LATER_STAGE in 3 4 5; do if [[ "${LATER_STAGE}" -ge "$1" ]]; then rm -f "$(done_file "${LATER_STAGE}")"; fi; done; }

for STAGE in 3 4 5; do
    NEEDED[${STAGE}]=0
    if wanted "${STAGE}" && { [[ "${FORCE}" -eq 1 ]] || ! up_to_date "${STAGE}"; }; then NEEDED[${STAGE}]=1; fi
done
# A stage is also needed if a later one has to run and its image is gone ...
if wanted 4 && [[ "${NEEDED[5]}" -eq 1 && ! -f "${WORK}/${MOVIE}_mito_labels.tif" ]]; then NEEDED[4]=1; fi
if wanted 3 && [[ $((NEEDED[4] + NEEDED[5])) -gt 0 && ! -f "${WORK}/${MOVIE}_mito_norm.tif" ]]; then NEEDED[3]=1; fi
# ... or if an earlier one runs: it writes new images and a new record
if wanted 4 && [[ "${NEEDED[3]}" -eq 1 ]]; then NEEDED[4]=1; fi
if wanted 5 && [[ $((NEEDED[3] + NEEDED[4])) -gt 0 ]]; then NEEDED[5]=1; fi
if [[ "${NEEDED[3]}" -eq 1 && "${NEEDED[4]}" -eq 0 && "${NEEDED[5]}" -eq 1 ]]; then
    stop "${MOVIE}: Stage 3 has to run, and then Stage 4 too. Use --stages 3,4,5"
fi

if [[ $((NEEDED[4] + NEEDED[5])) -gt 0 ]] && ! wanted 3; then
    if [[ "${FORCE}" -eq 0 ]] && ! up_to_date 3; then
        if grep -qs '"qc_status": *"FAIL' "${WORK}/${MOVIE}_provenance.json"; then
            stop "${MOVIE}: Stage 3 found no signal, so Stages 4 and 5 are skipped" 3
        fi
        stop "${MOVIE}: Stage 3 has not finished with these settings. Run it first"
    fi
    [[ -f "${WORK}/${MOVIE}_mito_norm.tif" ]] || stop "${MOVIE}: Stage 3's image is gone. Use --stages 3,4,5"
fi
if [[ "${NEEDED[5]}" -eq 1 && "${NEEDED[4]}" -eq 0 && ! -f "${WORK}/${MOVIE}_mito_labels.tif" ]]; then
    stop "${MOVIE}: Stage 5 needs the labels of Stage 4. Use --stages 4,5"
fi

TO_RUN=""
for STAGE in 3 4 5; do if [[ "${NEEDED[${STAGE}]}" -eq 1 ]]; then TO_RUN+=" ${STAGE}"; fi; done
echo "${MOVIE}: stages to run:${TO_RUN:- none, all up to date} (asked for ${STAGES})"
echo "input ${INPUT}; work ${WORK}; output ${OUTPUT}"
echo "node $(hostname), ${THREADS} cores, code $(git -C "${MITO_REPO_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown), $(date --iso-8601=seconds)"

# ---------------------------------------------------------------- the stages
LATER=(--config "${CONFIG}" --movie-id "${MOVIE}" --work-dir "${WORK}")
if [[ "${NEEDED[3]}" -eq 1 ]]; then
    starts 3
    CODE=0
    python3 "${SCRIPTS}/stage3_preprocess.py" --config "${CONFIG}" --input "${INPUT}" --work-dir "${WORK}" || CODE=$?
    if [[ "${CODE}" -eq 3 ]]; then cp -p "${WORK}/${MOVIE}_provenance.json" "${OUTPUT}/"; fi     # it says why
    if [[ "${CODE}" -ne 0 ]]; then exit "${CODE}"; fi
    finished 3
fi
if [[ "${NEEDED[4]}" -eq 1 ]]; then
    starts 4
    python3 "${SCRIPTS}/stage4_segment.py" "${LATER[@]}"
    finished 4
fi
if [[ "${NEEDED[5]}" -eq 1 ]]; then
    starts 5
    python3 "${SCRIPTS}/stage5a_track.py" "${LATER[@]}"
    python3 "${SCRIPTS}/stage5b_profile.py" "${LATER[@]}"
    finished 5
fi

# ---------------------------------------------------------------- results to permanent storage
for ENDING in spots.csv edges.csv tracks.csv tracks.xml drift_shifts.csv snt_mitolandscape_tracks.csv process_0.5um_profile.csv \
              provenance.json arbor.swc cell_mask.tif; do
    if [[ -f "${WORK}/${MOVIE}_${ENDING}" ]]; then cp -p "${WORK}/${MOVIE}_${ENDING}" "${OUTPUT}/"; fi
done
echo "${MOVIE}: done, $(date --iso-8601=seconds)"
