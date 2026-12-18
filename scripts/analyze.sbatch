#!/bin/bash
# Experiments of one subject on a CPU node; finished outputs are kept, so the job is safe to
# resubmit. Submit from the repository root:
#   sbatch scripts/analyze.sbatch 01 [key=value ...]
#   sbatch --array=1-16 scripts/analyze.sbatch   # all subjects
#SBATCH --job-name=ubm-analyze
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/analyze_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    subject=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")
else
    subject=$(printf "%02d" "$((10#$1))")
    shift
fi
uv run --frozen scripts/analyze.py --subject "$subject" --jobs "$SLURM_CPUS_PER_TASK" "$@"
