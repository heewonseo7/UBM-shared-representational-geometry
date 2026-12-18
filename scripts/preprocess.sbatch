#!/bin/bash
# Conventional preprocessing of one recording on a compute node. Submit from the repository root:
#   sbatch scripts/preprocess.sbatch 01 1 [key=value ...]
#SBATCH --job-name=ubm-preprocess
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/runs/preprocess_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
uv run --frozen scripts/preprocess.py --subject "$1" --run "$2" "${@:3}"
