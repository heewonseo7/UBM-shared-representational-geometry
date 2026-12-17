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

`setup.sh` installs dependencies (`uv sync`), creates `data/` and `results/` directories,
shows the dataset size, and asks whether to download one subject, the full dataset, or nothing.
It is safe to re-run. To install dependencies only, run `uv sync`.

```bash
cp .env.example .env    # optional: W&B and path settings
uv run pytest
uv run ruff check .
```

UBM checkpoints download from the Hugging Face Hub on first use (no login required).
Weights are licensed CC BY-NC 4.0.

## Data

[OpenNeuro ds000117](https://openneuro.org/datasets/ds000117/versions/2.0.0), pinned to
version **2.0.0** (`configs/data/wakeman_henson.yaml`), stored as BIDS in `data/raw/ds000117/`.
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
The default mode is `offline` (logs in `results/runs/`). Set `wandb.mode=online|offline|disabled`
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
```

## Dependencies

Runtime: PyTorch, universal-brain (PyPI 0.1.1), NumPy, SciPy, pandas, scikit-learn, MNE,
MNE-BIDS, openneuro-py, OmegaConf, Weights & Biases, Matplotlib, seaborn, PyArrow, tqdm, requests.

Dev: pytest, Ruff, Jupyter, ipykernel.

## Status

Implemented: environment, configuration, W&B setup, setup script, and dataset download.
Not yet implemented: data loading, preprocessing, UBM extraction, baselines, RSA/CKA, decoding,
controls, statistics, and plotting (their modules are empty placeholders).
