#!/bin/bash
# Execute a notebook in place on a compute node. Submit from the repository root:
#   sbatch scripts/run_notebook.sbatch notebooks/01_dataset.ipynb
#SBATCH --job-name=ubm-notebook
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/notebook_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl JUPYTER_RUNTIME_DIR=${TMPDIR:-/tmp}/jupyter
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
uv run --frozen jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=${NB_TIMEOUT:-1800} "${1:-notebooks/01_dataset.ipynb}"
