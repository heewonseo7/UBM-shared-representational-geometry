# ubm-cross-modal

Shared representational geometry across EEG and MEG using Meta's
[Universal Brain Model](https://github.com/facebookresearch/universal-brain) (UBM), on the
simultaneous EEG/MEG recordings of [Wakeman & Henson (2015)](https://www.nature.com/articles/sdata20151)
([OpenNeuro ds000117](https://openneuro.org/datasets/ds000117)).

The project investigates:

- Layer-wise representational similarity (RSA, CKA) between EEG and MEG embeddings.
- Pretrained versus randomly initialized UBM representations.
- Conventional neural feature baselines.
- Within- and cross-modality decoding.
- Stimulus-driven representational alignment.

Development happens on Brown's OSCAR cluster. Reusable code lives in `src/ubm_cross_modal/`,
notebooks are for exploration and visualization, and heavy computation runs as Slurm jobs
through thin scripts in `scripts/`. Data and outputs live under `$UBM_STORAGE` on scratch.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12 (pinned in `.python-version`).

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

bash scripts/setup.sh
```

The variables go in `~/.bashrc` so Slurm jobs and notebooks see them. `setup.sh` runs
`uv sync`, creates the storage directories and offers to download data; it is safe to re-run.
Scratch is purged under CCV policy and is not a backup; everything there can be regenerated.

## Data

ds000117 version **2.0.0** (pinned in `configs/data.yaml`), stored as BIDS in
`$UBM_STORAGE/data/raw/ds000117/`. Only the `ses-meg` session (simultaneous MEG + EEG),
stimuli, empty-room recordings and root metadata are downloaded: ~79 GB in total, ~5 GB per
subject.

```bash
uv run scripts/download.py --info            # sizes, source, free space
uv run scripts/download.py --subjects 01 02  # selected subjects
uv run scripts/download.py --all             # all subjects + empty-room
uv run scripts/download.py --summary         # what is on disk
```

Downloads skip complete files, resume partial ones and verify hashes. Run the full download
in `tmux` or `screen`; re-run the same command to resume.

## Preprocessing

Conventional preprocessing covers 16 subjects × 6 runs. Submit jobs from the repository root;
logs go to `logs/`. Extra `key=value` arguments are config overrides.

```bash
sbatch scripts/preprocess.sbatch 01 1                   # one run (sub-01 run-01)
sbatch scripts/preprocess_subject.sbatch 02             # all runs of one subject
sbatch --array=1-16 scripts/preprocess_subject.sbatch   # all subjects
```

A run takes ~12–15 minutes and peaks at ~7 GB; a subject job takes ~1.5 hours. Subject jobs
skip runs that already have a `*_provenance.json`, so to fix failed or missing runs, resubmit
the subject (with e.g. `--time=04:00:00 --mem=24G` if it ran out of time or memory).

Check progress and completeness:

```bash
squeue --me
grep -h "FAILED\|all runs complete" logs/preprocess_sub_<jobid>_*.log
ls $UBM_STORAGE/data/processed/conventional/sub-*/*_provenance.json | wc -l   # 96 when done
```

Each run's `*_provenance.json` records bad channels, rank, valid trial counts and
`extra_triggers`: STI101 glitches (a trigger code passing through an intermediate value at
stimulus onset or offset) that match no trial and are skipped; five runs of sub-02, 05 and 06
have one each. `*_trials.tsv` holds per-trial flags. Outputs total ~20 GB.

## Notebooks

Run a notebook as a job with `sbatch scripts/run_notebook.sbatch notebooks/02_preprocessing.ipynb`.
To work interactively, use Open OnDemand or an interactive job with this kernel:

```bash
uv run python -m ipykernel install --user --name ubm-cross-modal
```

## Configuration and storage

`configs/default.yaml` (paths, seed, W&B) and `configs/data.yaml` (dataset, preprocessing) are
merged with OmegaConf, then dotlist overrides. Preprocessing parameters are provisional.

```python
from ubm_cross_modal.config import load_config

cfg = load_config(overrides=["preprocessing.sfreq=250", "seed=1"])
```

All paths derive from `paths.storage` (`$UBM_STORAGE`, or the repository root when unset) and
can be overridden individually, e.g. `paths.raw=/elsewhere/raw`.

```text
$UBM_STORAGE/
  data/raw/ds000117/                   BIDS dataset (read-only)
  data/processed/conventional/sub-XX/  preprocessed recordings, epochs, trial tables, provenance
  data/representations/                model representations
  checkpoints/                         model checkpoints
  results/runs/, results/figures/      W&B runs and figures
  cache/                               Hugging Face and uv caches
```

UBM checkpoints download from the Hugging Face Hub on first use; weights are licensed
CC BY-NC 4.0.

## Weights & Biases

Start a run with `tracking.init_wandb(cfg, name=..., group=...)` and log figures with
`tracking.log_figure(run, key, fig)`. Runs are offline by default, written to
`$UBM_STORAGE/results/runs/`; sync with
`uv run wandb sync $UBM_STORAGE/results/runs/wandb/offline-run-*`. For `wandb.mode=online`,
put `WANDB_API_KEY` in `.env` (see `.env.example`) or run `uv run wandb login`. Raw recordings
and representations are never uploaded.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check src tests scripts
```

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
exploration, and conventional EEG/MEG preprocessing.

Not yet implemented: UBM-native preprocessing and representation extraction, baselines,
RSA/CKA, decoding, controls and statistics.
