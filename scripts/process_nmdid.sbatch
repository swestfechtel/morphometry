#!/usr/bin/env bash
# SLURM job array for scripts/process_nmdid.py.
#
# Each array task takes an interleaved slice of the cohort (SLURM_ARRAY_TASK_ID /
# SLURM_ARRAY_TASK_COUNT are read by the script) and fans it out over the CPUs of
# its node. Every task writes its own results/shard_XXX.csv, so tasks never
# contend for a file and a failed or pre-empted task can simply be requeued --
# re-running resumes from the rows it already flushed.
#
# Input: the cohort's segmentations with the reviewed seam decisions applied (the 2026-11-30 input
# defect): the 49 "shift" cases are read from segmentations_restitched/ (rebuilt and re-segmented
# 2026-12-07) and the 16 "exclude" cases are dropped, so 1458 of the 1474 usable/review cases run.
# The script refuses to start if a shift case has no rebuilt segmentation.
#
# Sizing: a worker holds the float64 volume and several working copies and peaks at
# about 5 GB (measured 5.0 GB on case-112367 at 8b6b4be; it was ~4 GB before the #9
# whole-volume component labelling), so memory -- not cores -- caps the workers per node.
# Keep --mem-per-cpu at 6G: c23ms's default (~2.5 GB/core) OOM-kills workers, and a task
# whose workers are killed stalls until its time limit with no rows written (the failed
# 40e3092 run). One case costs ~4 CPU-minutes, so the 1474-case
# cohort is ~100 CPU-hours: 16 tasks x 16 workers finish it in well under an hour.
#
#   sbatch scripts/process_nmdid.sbatch
#   # then, once the array has finished:
#   python scripts/process_nmdid.py -o results/nmdid_<sha> --merge
#
#SBATCH --job-name=nmdid-morph
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=logs/nmdid-morph-%A_%a.out
#SBATCH --error=logs/nmdid-morph-%A_%a.out
#SBATCH --partition=c23ms
#SBATCH --mem-per-cpu=6G   # c23ms default ~2.5 GB/core; a worker peaks at ~5 GB

set -euo pipefail

REPO=/home/sw521914/Work/morphometry
DATA=/hpcwork/p0021834/workspace_simon/nmdid

# The table must be traceable to the code that produced it: refuse a dirty checkout and key the
# output directory by commit, so rows from different commits can never land in -- or be resumed
# into -- the same shards. (The checkout must not change until the whole array has finished.)
if [ -n "$(git -C "${REPO}" status --porcelain --untracked-files=no)" ]; then
    echo "refusing to run on a dirty checkout of ${REPO}; commit or stash first" >&2
    exit 1
fi
SHA=$(git -C "${REPO}" rev-parse --short HEAD)
OUT="${REPO}/results/nmdid_${SHA}"

mkdir -p "${OUT}" "${REPO}/logs"

# Each case is already one worker process; keep the numeric libraries single-threaded
# so the workers do not oversubscribe the node.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

"${REPO}/.venv/bin/python" "${REPO}/scripts/process_nmdid.py" \
    --input "${DATA}/segmentations" \
    --output "${OUT}" \
    --cohort-status "${DATA}/cohort_status.csv" \
    --verdict usable review \
    --seam-overrides "${DATA}/seam_overrides.csv" \
    --replacements "${DATA}/segmentations_restitched"
