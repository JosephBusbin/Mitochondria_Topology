#!/bin/bash
# Process a whole set of microscope files, phase by phase, on Slurm.
#
#   bash scripts/submit_run.bash PHASE --run-id NAME [options] [--execute]
#
# Without --execute it only prints the sbatch commands. Run it on dev.sciclone.wm.edu.
#
# Phases, in this order (docs/manuals/full_run_playbook.md explains them):
#   scan        list all recordings            --source-dir DIR [--file-list F] [--plasmid-csv CSV] [--mito-overrides CSV] [--chain-extract]
#   merge       merge the scan's lists again, after some of its jobs were repeated
#   extract     save the recordings as OME-TIFF
#   canary      Stage 3 on about ten recordings, to measure memory and time          [--movie-list F] [--inventory CSV]
#   stage3      Stage 3 on all recordings                                            [--movie-list F] [--inventory CSV] [--no-refit]
#   stage45     Stages 4 and 5; needs a trained classifier
#   aggregate   common tables of the run
#   retry       failed jobs again, with more memory and time                         --phase scan|extract|canary|stage3|stage45
#   status      how far the jobs are
#
# Other options: --config FILE   --raw-root DIR   --labels MITO,REVIEW   --sacct-file FILE   --no-module (Slurm is already loaded)
#
# A run keeps its lists and its record in $MITO_SCRATCH_ROOT/../mito_runs/NAME; a dry run uses the folder dryrun in it.
# The jobs of scan, extract, merge and aggregate run this same file, with __scan, __extract, __merge and __aggregate.
set -euo pipefail

stop() { echo "[ERROR] $*" >&2; exit 1; }

if [[ -z "${MITO_REPO_DIR:-}" ]]; then MITO_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
SCRIPTS="${MITO_REPO_DIR}/scripts"
PLANNER="${SCRIPTS}/plan_run.py"
if [[ $# -eq 0 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,/^set -e/{/^set -e/!s/^# \{0,1\}//p}' "${SCRIPTS}/submit_run.bash"
    exit 0
fi
PHASE="$1"; shift
# shellcheck source=mito_env.bash
source "${SCRIPTS}/mito_env.bash"

# ================================================================ inside a job
if [[ "${PHASE}" == __* ]]; then
    declare -A OPT=()
    while [[ $# -gt 0 ]]; do OPT[${1#--}]="$2"; shift 2; done
    activate_mito_job
    RUN="${OPT[run-dir]}"

    collect() {     # $1 = where to write, $2 = folder for the lists, then more options
        local out="$1" reports="$2"; shift 2
        local names=()
        # Every file gets a label from its name, but none is left out: the labels are used when the extraction is planned
        if [[ -n "${OPT[plasmid-csv]:-}" ]]; then names=(--plasmid-csv "${OPT[plasmid-csv]}"); fi
        if [[ -n "${OPT[mito-overrides]:-}" ]]; then names+=(--mito-overrides "${OPT[mito-overrides]}"); fi
        mkdir -p "${out}" "${reports}"
        python3 "${SCRIPTS}/collect_recordings.py" "${OPT[source-dir]}" "${out}" --config "${OPT[config]}" --file-list "${OPT[file-list]}" \
            --shard "${SLURM_ARRAY_TASK_ID}/${OPT[shards]}" --report-dir "${reports}" --raw-root "${OPT[raw-root]}" "${names[@]}" "$@"
    }
    merge() {       # $1 = scan or extract, $2 = number of parts that should be there
        python3 "${SCRIPTS}/merge_shards.py" "${RUN}/$1/shards" "${RUN}/$1/merged" --expected-shards "$2" --raw-root "${OPT[raw-root]}"
    }

    case "${PHASE}" in
        __scan) collect "${RUN}/scan/shards" "${RUN}/scan/shards" ;;
        __extract)
            [[ -f "${OPT[file-list]}" ]] || stop "${OPT[file-list]} is missing: did the merge succeed?"
            if [[ "${SLURM_ARRAY_TASK_ID}" -gt "$(grep -c . "${OPT[file-list]}" || true)" ]]; then
                echo "fewer files than tasks: nothing to do"      # the extraction was planned before the number of files was known
                exit 0
            fi
            collect "${OPT[raw-root]}" "${RUN}/extract/shards" --extract ;;
        __merge)
            CODE=0
            if [[ "${OPT[phase]}" == "scan" ]]; then
                merge scan "${OPT[shards]}" || CODE=$?
                # Also after an incomplete merge, to look at. The exit code still keeps the extraction from starting
                python3 "${PLANNER}" extract-list --config "${OPT[config]}" --run-dir "${RUN}" --labels "${OPT[labels]:-}"
            else
                merge extract "$(grep -c . "${RUN}/extract/extract_files.txt")" || CODE=$?
            fi
            exit "${CODE}" ;;
        __aggregate) python3 "${SCRIPTS}/aggregate.py" --run-dir "${RUN}" ;;
        *) stop "unknown step ${PHASE}" ;;
    esac
    exit 0
fi

# ================================================================ on dev: plan, then print or submit
RUN_ID=""; CONFIG="${MITO_REPO_DIR}/pipeline_config.yaml"; EXECUTE=0; LOAD_MODULE=1; PLAN=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-id)    RUN_ID="$2"; shift 2 ;;
        --config)    CONFIG="$(readlink -f "$2")"; shift 2 ;;
        --execute)   EXECUTE=1; shift ;;
        --no-module) LOAD_MODULE=0; shift ;;
        --phase)     PLAN+=(--retry-phase "$2"); shift 2 ;;
        --chain-extract|--no-refit) PLAN+=("$1"); shift ;;
        --raw-root|--source-dir|--file-list|--plasmid-csv|--mito-overrides|--labels|--movie-list|--inventory|--sacct-file) PLAN+=("$1" "$2"); shift 2 ;;
        *) stop "unknown option $1 (see --help)" ;;
    esac
done
[[ "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]] || stop "--run-id is needed, with only letters, digits, '.', '_' and '-'"
[[ -f "${CONFIG}" ]] || stop "config not found: ${CONFIG}"
[[ "${PHASE}" != "retry" || " ${PLAN[*]} " == *" --retry-phase "* ]] || stop "retry needs --phase scan|extract|canary|stage3|stage45"
if [[ "${LOAD_MODULE}" -eq 1 ]]; then
    type module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
    module load slurm/bora >/dev/null 2>&1 || stop "'module load slurm/bora' failed"
fi

RUN="$(dirname "${MITO_SCRATCH_ROOT}")/mito_runs/${RUN_ID}"
if [[ "${PHASE}" == "status" ]]; then
    python3 "${PLANNER}" status --run-dir "${RUN}"
    exit 0
fi
MANIFEST="${RUN}/run_manifest.json"
if [[ "${EXECUTE}" -eq 0 ]]; then MANIFEST="${RUN}/dryrun/run_manifest.json"; PLAN+=(--dry-run); fi

# ---------------------------------------------------------------- the commands that the planner's program uses
declare -A JOB_IDS=()
note() { echo "# $*"; }
ensure_dir() { if [[ "${EXECUTE}" -eq 1 ]]; then mkdir -p "$@"; else echo "mkdir -p $*"; fi; }

print_command() {   # one option per line, ready to be copied
    printf '%s' "$1"; shift
    local word last=""
    for word in "$@"; do
        [[ "${word}" =~ ^[A-Za-z0-9_./=:,%@+-]+$ ]] || word="$(printf '%q' "${word}")"
        if [[ "${last}" == --* && "${last}" != *=* && "${word}" != -* ]]; then printf ' %s' "${word}"; else printf ' \\\n    %s' "${word}"; fi
        last="${word}"
    done
    printf '\n'
}

submit() {          # NAME sbatch-options. @@other@@ stands for the number of the job "other", submitted before
    local name="$1" id word args=(); shift
    for word in "$@"; do
        while [[ "${word}" =~ @@([A-Za-z0-9_.-]+)@@ ]]; do word="${word//"${BASH_REMATCH[0]}"/${JOB_IDS[${BASH_REMATCH[1]}]}}"; done
        args+=("${word}")
    done
    print_command sbatch "${args[@]}"
    if [[ "${EXECUTE}" -eq 1 ]]; then
        id="$(sbatch --parsable "${args[@]}")"; id="${id%%;*}"
        [[ "${id}" =~ ^[0-9]+$ ]] || stop "sbatch answered '${id}' for ${name}"
        echo "#   -> submitted ${name} as ${id}"
    else
        id="DRY_${name}"
    fi
    JOB_IDS[${name}]="${id}"
    python3 "${PLANNER}" record --manifest "${MANIFEST}" --name "${name}" --job-id "${id}"
    echo
}

if [[ "${EXECUTE}" -eq 1 ]]; then echo "# run ${RUN_ID}: jobs WILL be submitted"; else echo "# run ${RUN_ID}: DRY RUN, nothing is submitted. Add --execute to submit"; fi
PROGRAM="$(python3 "${PLANNER}" plan "${PHASE}" --config "${CONFIG}" --run-dir "${RUN}" "${PLAN[@]}")" || stop "planning failed (see above)"
eval "${PROGRAM}"   # only calls to the functions above; the planner has quoted every word
echo "# ${#JOB_IDS[@]} job(s) $(if [[ "${EXECUTE}" -eq 1 ]]; then echo submitted; else echo "printed, none submitted"; fi)"
