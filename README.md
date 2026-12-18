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
