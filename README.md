# ubm-cross-modal

Shared representational geometry across EEG and MEG using Meta's
[Universal Brain Model](https://github.com/facebookresearch/universal-brain) (UBM).

Using the simultaneous EEG/MEG recordings of
[Wakeman & Henson (2015)](https://www.nature.com/articles/sdata20151)
([OpenNeuro ds000117](https://openneuro.org/datasets/ds000117)), this project investigates:

- Layer-wise representational similarity (RSA, CKA) between EEG and MEG embeddings.
- Pretrained versus randomly initialized UBM representations.
- Conventional neural feature baselines.
- Within- and cross-modality decoding.
- Stimulus-driven representational alignment.

## Workflow

Development happens on Brown's OSCAR cluster:

- Reusable code lives in `src/ubm_cross_modal/`.
- Notebooks are for exploration, validation and interpretation.
- Heavy computation runs as Slurm jobs through thin scripts in `scripts/`.
- Code stays in the repository. Data, processed recordings, representations, checkpoints, caches
  and results live under `$UBM_STORAGE` on scratch.

## Setup on OSCAR

Requires [uv](https://docs.astral.sh/uv/). UBM requires Python ≥ 3.12 (pinned in `.python-version`).

```bash
git clone https://github.com/heewonseo7/UBM-shared-representational-geometry.git
cd UBM-shared-representational-geometry
command -v uv || { curl -LsSf https://astral.sh/uv/install.sh | sh; source ~/.local/bin/env; }

cat >> ~/.bashrc <<'BASHRC'
export UBM_STORAGE=$HOME/scratch/ubm-cross-modal
export HF_HOME=$UBM_STORAGE/cache/huggingface
export UV_CACHE_DIR=$UBM_STORAGE/cache/uv
export UV_LINK_MODE=copy
BASHRC
source ~/.bashrc

bash scripts/setup.sh                 # installs dependencies, creates storage directories
uv run scripts/download.py --all      # full EEG/MEG dataset (~79 GB) into $UBM_STORAGE
```

Set the variables in `~/.bashrc` so that Slurm jobs and notebooks see them. Scratch is purged
under CCV policy and is not a backup; everything stored there can be regenerated.

`setup.sh` runs `uv sync`, creates the storage directories, shows the dataset size, and asks
whether to download one subject, the full dataset, or nothing. It is safe to re-run.
Run the full download inside `tmux` or `screen` so it survives disconnects; re-run the same
command to resume.

## Running jobs

Submit from the repository root. Slurm logs go to `logs/` (git-ignored).

```bash
sbatch scripts/preprocess.sbatch 01 1                                 # preprocess sub-01 run-01
sbatch scripts/run_notebook.sbatch notebooks/02_preprocessing.ipynb   # execute a notebook in place
squeue --me
```

Both request 4 CPUs, 32 GB and 1 hour on the `batch` partition; adjust with `sbatch` flags.
`preprocess.sbatch` passes extra `key=value` arguments as config overrides, e.g.
`sbatch scripts/preprocess.sbatch 01 1 preprocessing.eeg_reference=original`.

To work in notebooks interactively, run Jupyter in an Open OnDemand session or an interactive
job, using this environment's kernel:

```bash
uv run python -m ipykernel install --user --name ubm-cross-modal
```

## Preprocessing the full dataset

Conventional preprocessing covers 16 subjects × 6 runs = 96 recordings. One recording takes
about 12–15 minutes and peaks at about 7 GB of memory. `scripts/preprocess_subject.sbatch`
processes all six runs of one subject in a single job (4 CPUs, 16 GB, 3 hours). It skips
runs whose `*_provenance.json` already exists, so resubmitting it is safe. If a run fails, it
continues with the remaining runs and exits non-zero at the end.

1. Prepare the environment (from the repository root, on a login node):

   ```bash
   echo $UBM_STORAGE                      # must be set; see Setup
   uv sync --frozen
   uv run scripts/download.py --summary   # all subjects downloaded
   ```

2. Optionally, pilot one subject and check its log:

   ```bash
   sbatch scripts/preprocess_subject.sbatch 02
   ```

   `logs/preprocess_sub_<jobid>_*.log` should show `=== sub-02 run-N: done` for each run and
   end with `sub-02: all runs complete`.

3. Submit all subjects, either as one job array (16 parallel tasks, ~1.5 hours in total;
   add `%4` to cap concurrency, e.g. `--array=1-16%4`) or as separate jobs:

   ```bash
   sbatch --array=1-16 scripts/preprocess_subject.sbatch
   # or
   for s in $(seq -w 1 16); do sbatch scripts/preprocess_subject.sbatch $s; done
   ```

   Config overrides go at the end, e.g.
   `sbatch --array=1-16 scripts/preprocess_subject.sbatch preprocessing.eeg_reference=original`.

4. Check progress (run once when needed; do not poll in a loop):

   ```bash
   squeue --me
   sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
   grep -h "FAILED\|all runs complete" logs/preprocess_sub_<jobid>_*.log
   ```

5. Verify that all 96 recordings are done:

   ```bash
   ls $UBM_STORAGE/data/processed/conventional/sub-*/*_provenance.json | wc -l   # expect 96
   for s in $(seq -w 1 16); do
     echo "sub-$s: $(ls $UBM_STORAGE/data/processed/conventional/sub-$s/*_provenance.json 2>/dev/null | wc -l)/6"
   done
   ```

6. Resubmit any subject with missing runs; completed runs are skipped. Raise limits if a job
   ran out of time or memory:

   ```bash
   sbatch scripts/preprocess_subject.sbatch 07
   sbatch --time=04:00:00 --mem=24G scripts/preprocess_subject.sbatch 07
   ```

7. Review quality: each run's `*_provenance.json` records bad channels, rank and valid trial
   counts, and `*_trials.tsv` holds per-trial flags.

Outputs total about 20 GB (about 225 MB per run) under
`$UBM_STORAGE/data/processed/conventional/sub-XX/`.

## Data

[OpenNeuro ds000117](https://openneuro.org/datasets/ds000117/versions/2.0.0), pinned to
version **2.0.0** (`configs/data.yaml`), stored as BIDS in `$UBM_STORAGE/data/raw/ds000117/`.
The `ses-meg` session (simultaneous MEG + EEG in `.fif`), stimuli, empty-room recordings and
root metadata are downloaded; the `ses-mri` session is excluded.
Full download: ~79 GB; one subject: ~5 GB.

```bash
uv run scripts/download.py --info            # sizes, source, free space
uv run scripts/download.py --subjects 01 02  # selected subjects
uv run scripts/download.py --all             # all subjects + empty-room
uv run scripts/download.py --summary         # what is on disk
```

Downloads check free space first, skip complete files, resume partial ones, and verify hashes
and sizes.

## Storage

All paths in `configs/default.yaml` derive from `paths.storage`, which is `$UBM_STORAGE`
(or the repository root when it is unset, for local development).

```text
$UBM_STORAGE/
  data/raw/ds000117/                   BIDS dataset (read-only)
  data/processed/conventional/sub-XX/  preprocessed recordings, epochs, trial tables, provenance
  data/representations/                model representations
  checkpoints/                         model checkpoints
  results/runs/, results/figures/      W&B runs and figures
  cache/                               Hugging Face and uv caches
```

Individual paths can be overridden, e.g. `paths.raw=/elsewhere/raw`.

## Configuration

`configs/default.yaml` (paths, seed, W&B) and `configs/data.yaml` (dataset and preprocessing)
are merged with OmegaConf, then dotlist overrides:

```python
from ubm_cross_modal.config import load_config

cfg = load_config(overrides=["preprocessing.sfreq=250", "seed=1"])
```

Preprocessing parameters under `preprocessing:` are provisional.

## Weights & Biases

`tracking.init_wandb(cfg, name=..., group=...)` starts a run with the resolved config;
log figures with `tracking.log_figure(run, key, fig)`. The default mode is `offline`, writing to
`$UBM_STORAGE/results/runs/`. Sync from a login node with
`uv run wandb sync $UBM_STORAGE/results/runs/wandb/offline-run-*`. For `wandb.mode=online`, put
`WANDB_API_KEY` in `.env` (see `.env.example`) or run `uv run wandb login`. Raw recordings and
representations are never uploaded.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check src tests scripts
```

UBM checkpoints download from the Hugging Face Hub on first use (no login required);
weights are licensed CC BY-NC 4.0.

## Structure

```text
configs/             default.yaml, data.yaml
src/ubm_cross_modal/
  config.py          config loading and storage paths
  tracking.py        W&B setup
  data/              download, dataset loading, conventional preprocessing
scripts/             setup.sh, download.py, preprocess.py, *.sbatch
notebooks/           01_dataset, 02_preprocessing
tests/               pytest suite
logs/                Slurm logs (git-ignored)
```

## Status

Implemented: environment, configuration, W&B setup, dataset download and loading, dataset
exploration (`notebooks/01_dataset.ipynb`), and conventional EEG/MEG preprocessing
(`data/preprocessing.py`, piloted on sub-01 run-01 in `notebooks/02_preprocessing.ipynb`).

Not yet implemented: UBM-native preprocessing and representation extraction, baselines,
RSA/CKA, decoding, controls and statistics. Modules and configs for these are added when
the work starts.
