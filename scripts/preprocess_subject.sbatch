#!/bin/bash
# Conventional preprocessing of all six runs of one subject on a compute node.
# Runs whose provenance.json already exists are skipped, so the job is safe to resubmit.
# Submit from the repository root:
#   sbatch scripts/preprocess_subject.sbatch 02 [key=value ...]
#   sbatch --array=1-16 scripts/preprocess_subject.sbatch      # all subjects (one task each)
#SBATCH --job-name=ubm-preprocess-sub
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/preprocess_sub_%A_%a.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    subject=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")
else
    subject=$(printf "%02d" "$((10#$1))")
    shift
fi

out="${UBM_STORAGE:?UBM_STORAGE is not set}/data/processed/conventional/sub-$subject"
failed=()
for run in 1 2 3 4 5 6; do
    done_file="$out/sub-${subject}_ses-meg_task-facerecognition_run-$(printf "%02d" "$run")_provenance.json"
    if [[ -f "$done_file" ]]; then
        echo "=== sub-$subject run-$run: already done, skipping"
        continue
    fi
    echo "=== sub-$subject run-$run: start $(date)"
    if uv run --frozen scripts/preprocess.py --subject "$subject" --run "$run" "$@"; then
        echo "=== sub-$subject run-$run: done $(date)"
    else
        echo "=== sub-$subject run-$run: FAILED"
        failed+=("$run")
    fi
done

if ((${#failed[@]})); then
    echo "sub-$subject failed runs: ${failed[*]}"
    exit 1
fi
echo "sub-$subject: all runs complete"
