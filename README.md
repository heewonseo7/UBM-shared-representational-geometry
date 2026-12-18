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

## Setup

Requires [uv](https://docs.astral.sh/uv/). UBM requires Python ≥ 3.12 (pinned in `.python-version`).

```bash
git clone https://github.com/heewonseo7/UBM-shared-representational-geometry.git
cd UBM-shared-representational-geometry
bash scripts/setup.sh
```

`setup.sh` loads `.env` if present, installs dependencies (`uv sync`), creates the storage directories,
shows the dataset size, and asks whether to download one subject, the full dataset, or nothing.
It is safe to re-run. To install dependencies only, run `uv sync`.

```bash
cp .env.example .env    # optional: storage, cache, and W&B settings
uv run pytest
uv run ruff check .
```

UBM checkpoints download from the Hugging Face Hub on first use (no login required).
Weights are licensed CC BY-NC 4.0.

## Data

[OpenNeuro ds000117](https://openneuro.org/datasets/ds000117/versions/2.0.0), pinned to
version **2.0.0** (`configs/data.yaml`), stored as BIDS in `<storage>/data/raw/ds000117/`.
The `ses-meg` session (simultaneous MEG + EEG in `.fif`), stimuli, empty-room recordings, and
root metadata are downloaded; the `ses-mri` session (anatomical and functional MRI) is excluded.
Full download: ~79 GB; one subject: ~5 GB.

```bash
uv run scripts/download.py --info            # sizes, source, free space
uv run scripts/download.py --subjects 01 02  # selected subjects
uv run scripts/download.py --all             # all subjects + empty-room
uv run scripts/download.py --summary         # what is on disk
```

Downloads check free disk space first, skip files already complete, resume partial files,
verify hashes and sizes, and can be re-run after an interruption.

## Storage

All paths in `configs/default.yaml` derive from `paths.storage`, which defaults to the repository
root and can be set with the `UBM_STORAGE` environment variable (data, checkpoints, results).
Individual paths can also be overridden, e.g. `paths.raw=/elsewhere/raw`. Relative paths resolve
against the repository root.

| Variable | Purpose |
| --- | --- |
| `UBM_STORAGE` | root for `data/`, `checkpoints/`, `results/` |
| `HF_HOME` | Hugging Face cache (UBM checkpoints) |
| `UV_CACHE_DIR`, `UV_LINK_MODE=copy` | uv package cache, e.g. outside a small home quota |

## OSCAR (Brown HPC)

Keep code in your home directory and large files in scratch. Scratch is purged under CCV policy
and is not a backup.

```bash
cd ~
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

bash scripts/setup.sh                 # choose 3 (skip) to only install and create directories
uv run scripts/download.py --all      # full EEG/MEG dataset (~79 GB) into $UBM_STORAGE
```

Run the full download inside `tmux` or `screen` (or an interactive job) so it survives
disconnects; if interrupted, re-run the same command to resume. Use `wandb.mode=offline`
on compute nodes without internet and `uv run wandb sync results/runs/wandb/offline-run-*`
(under `$UBM_STORAGE`) from a login node.

## Configuration

`configs/default.yaml`, `data.yaml`, and `model.yaml` are always merged with OmegaConf,
then an optional experiment config (`configs/experiments/{similarity,decoding,controls}.yaml`),
then command-line overrides.

```python
from ubm_cross_modal.config import load_config

cfg = load_config("similarity", overrides=["model.size=base", "seed=1"])
```

From a script: `load_config_from_cli()` reads `experiment=similarity model.size=base seed=1`.
Model parameters in `model.yaml` are provisional until extraction is implemented.

## Weights & Biases

`tracking.init_wandb(cfg, name=..., group=...)` starts a run with the resolved config;
log metrics with `run.log(...)` and figures with `tracking.log_figure(run, key, fig)`.
The default mode is `offline` (logs in `<storage>/results/runs/`). Set `wandb.mode=online|offline|disabled`
and `wandb.entity` via overrides, and put `WANDB_API_KEY` in `.env` (see `.env.example`)
or run `uv run wandb login`. Raw recordings and representations are never uploaded.

## Structure

```text
configs/          default, data, model, and experiments/ YAML
src/ubm_cross_modal/
  config.py       config loading and merging
  tracking.py     W&B setup
  data/           download, dataset, preprocessing
  models/         UBM loading, baselines, representation extraction
  analysis/       similarity (RSA/CKA), decoding, controls, plotting
scripts/          setup.sh, download.py
notebooks/        exploration
tests/            pytest suite
data/             raw/, processed/, representations/ (git-ignored)
results/          runs/, figures/ (git-ignored)
checkpoints/      local model checkpoints (git-ignored)
```

## Dependencies

Runtime: PyTorch, universal-brain (PyPI 0.1.1), NumPy, SciPy, pandas, scikit-learn, MNE,
MNE-BIDS, openneuro-py, OmegaConf, Weights & Biases, Matplotlib, seaborn, PyArrow, tqdm, requests.

Dev: pytest, Ruff, Jupyter, ipykernel.

## Status

Implemented: environment, configuration, W&B setup, setup script, dataset download, data loading
(`data/dataset.py`), dataset exploration (`notebooks/01_dataset.ipynb`), and conventional EEG/MEG
preprocessing (`data/preprocessing.py`, piloted on sub-01 run-01 in `notebooks/02_preprocessing.ipynb`).
Not yet implemented: UBM-native preprocessing and extraction, baselines, RSA/CKA, decoding,
controls, statistics, and plotting (their modules are empty placeholders).

Compute runs on a node, from the repository root (logs in `results/runs/`):

```bash
sbatch scripts/preprocess.sbatch 01 1                          # one recording -> <storage>/data/processed/conventional
sbatch scripts/run_notebook.sbatch notebooks/02_preprocessing.ipynb
```

Preprocessing parameters (provisional) are under `preprocessing:` in `configs/data.yaml`.
