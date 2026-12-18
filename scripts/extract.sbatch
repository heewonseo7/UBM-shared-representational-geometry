#!/bin/bash
# UBM representations and conventional features of one subject on a GPU node; finished runs
# are skipped, so the job is safe to resubmit. Submit from the repository root:
#   sbatch scripts/extract.sbatch 01 [--runs 1] [key=value ...]
#   sbatch --array=1-16%2 scripts/extract.sbatch   # all subjects, two GPUs at a time
#SBATCH --job-name=ubm-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/extract_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    subject=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")
else
    subject=$(printf "%02d" "$((10#$1))")
    shift
fi
uv run --frozen scripts/extract.py --subject "$subject" "$@"
