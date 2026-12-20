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

## Experiments

UBM representations come from the raw recordings through the model's own preprocessing
(`universal_brain.load_processor`: 200 Hz, 0.1–75 Hz, 50/60 Hz notches, per-channel robust
scaling over the recording, ±20 clipping, recorded EEG reference), independent of the
conventional pipeline. Parameters are in `configs/experiments.yaml`.

```bash
sbatch --array=1-16%2 scripts/extract.sbatch   # GPU: representations + conventional features
sbatch --array=1-16 scripts/analyze.sbatch     # CPU: decoding, controls, RSA, CKA per subject
sbatch --mem=96G -c 8 scripts/run_notebook.sbatch notebooks/05_validation.ipynb
sbatch --mem=96G -c 8 scripts/run_notebook.sbatch notebooks/04_results.ipynb   # statistics, figures
sbatch --mem=96G -c 8 scripts/run_notebook.sbatch notebooks/07_cka.ipynb       # CKA results
```

Both jobs skip finished outputs, so resubmitting resumes. Extraction takes ~20 minutes per subject.

- **Models:** UBM Base, pretrained, and randomly initialized with seeds 0–2. The EEG and MEG
  encoders of a model share its transformer and differ only in their input layers (a random
  model is built once with both input layers so that its transformer is shared too).
- **Representations:** windows of 0.5, 1, 2, 4 and 8 s from stimulus onset (`onset` of
  `events.tsv`, which includes the 34 ms projector delay), cut from the input before encoding.
  Tokens are averaged over channels and 0.5-s patches after the input embedding (layer 0) and
  each of the 12 blocks (layers 1–12, before the final norm); register tokens are left out.
  Stored per model and run in `$UBM_STORAGE/data/representations/ubm-base/`.
- **Conventional features:** the conventional epochs (0–1 s), averaged in 20-ms bins per
  sensor, bad EEG channels interpolated. EEG and MEG sensors share no coordinate space, so
  conventional features are decoded within modality only (RSA compares them as RDMs).
- **Trials:** paired-valid trials of the conventional preprocessing whose 8-s window fits in
  the recording, the same for every model, window and modality.
- **Decoding:** category (famous, unfamiliar, scrambled; chance 1/3) within subject, by
  standardization and L2 logistic regression whose strength is chosen by inner folds of the
  training data. Five outer folds, stratified and grouped by stimulus image (both
  presentations, and EEG and MEG of a trial, are always in the same partition), are shared by
  all models, layers, windows and modalities. Cross-modal decoders are applied unchanged
  (`raw`) or after standardizing the test modality with its own training-fold statistics,
  without labels (`aligned`).
- **Fixed in advance:** the 1-s window (shorter than the 2.96–3.39 s onset asynchrony) and
  layer 12 for experiments 1, 2, 4 and 6; all layers and windows are reported.
- **Window length (5):** 4- and 8-s windows contain the next stimuli, which share the current
  category on 48% of trials (immediate repetitions). Predictions are split by whether the next
  stimulus has the same category; a gap that appears only for long windows is contamination.
- **Motor control (6):** trials with one press at least 0.1 s after the 0.5-s pre-response
  window, decoded from 0.5, 1 and 2-s windows on the same trials and folds; behaviour alone
  (response time; response time and hand) is the reference. Windows are cut before encoding,
  so attention cannot reach beyond them, but the native band-pass is a zero-phase FIR applied to
  the whole recording: its 75-Hz edge spreads samples by 88 ms, its 0.1-Hz edge by ~16 s (33-s
  filter), so every window carries a slow average of the surrounding activity. The next,
  different image's category decoded from a trial's window measures that leakage.
- **RSA (7):** correlation-distance RDMs, EEG against MEG by Spearman, for every pair of layers;
  on the same trials, across the two presentations of each image, and against 200 shuffles of
  the MEG items. Both presentations of an image are in one run, so slow drift shared by EEG
  and MEG also aligns across presentations; a time-shifted pairing (each EEG item against the
  MEG item of another image 1–5 places away in its run) keeps that drift but not the stimulus.
- **Controls:** decoding with category labels shuffled across images (100 permutations, main
  condition), next-stimulus decoding and the behaviour-only decoder (`controls`), and the
  time-shifted RSA (`rsa_shifted`); validation checks in `notebooks/05_validation.ipynb`.
- **Statistics:** subjects are the unit: one balanced accuracy, macro F1 or RSA value per
  subject and condition, random seeds averaged within subject. Wilcoxon signed-rank tests with
  Cohen's d_z, rank-biserial correlations and t-based 95% CIs; Holm correction within the
  primary family (main window and layer, fixed in advance) and within each exploratory family.
  RSA against decoding across layers: within-subject Spearman correlations tested over subjects.
  Tables in `results/summary/` (`stats_primary.csv`, `stats_exploratory.csv`, `summary_*.csv`),
  subject-level tables (`subject_*.csv`) and figures in `results/figures_final/`: six main figures
  (within-modality decoding and pooling, cross-modality transfer, temporal controls,
  representational geometry, RSA components, RSA and CKA side by side) and two supplementary (PDF, SVG, 600-dpi PNG; style
  in `src/ubm_cross_modal/figures.mplstyle`), plus two compact extended-abstract figures in
  `results/figures_report/` (functional generalization; RSA and CKA, the same figure as `fig6_rsa_cka`), plus
  print-size versions: `fig1_functional_generalization_compact` (7.0 × 1.9 in) and
  `fig2_rsa_cka_column` (one column, 3.3 in). The
  figures are drawn from the saved tables alone:
  `uv run python -m ubm_cross_modal.figures` redraws them in seconds. PNG and PDF copies are
  committed in `figures/final/` and `figures/report/`, and the summary tables (without the CKA
  tables) in `results_summary/`. `results/figures/archive/` keeps the earlier per-experiment
  figures for reference.

**Pretraining overlap:** `Ds000117` is in UBM's MEG pretraining corpus (`configs/meg.yaml` of
`universal-brain`, extended set, not held out), and the released checkpoints were trained on
the extended set, so the MEG recordings (not their labels) may have been seen in
self-supervised pretraining; the EEG of ds000117 is not in the EEG corpus. The model card does
not list the studies of the 61k-hour subset used for v0.1.

## Notebooks

Run a notebook as a job with `sbatch scripts/run_notebook.sbatch notebooks/02_preprocessing.ipynb`.
To work interactively, use Open OnDemand or an interactive job with this kernel:

```bash
uv run python -m ipykernel install --user --name ubm-cross-modal
```

## Configuration and storage

`configs/default.yaml` (paths, seed, W&B), `configs/data.yaml` (dataset, preprocessing) and
`configs/experiments.yaml` (UBM, features, analysis) are merged with OmegaConf, then dotlist
overrides. Preprocessing parameters are provisional.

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
  data/representations/                UBM representations, conventional features
  checkpoints/                         model checkpoints
  results/experiments/sub-XX/          per-subject predictions, RSA (parquet)
  results/summary/                     summary tables, tests, subject-level tables
  results/figures_final/               main and supplementary figures
  results/figures_report/              two extended-abstract figures
  results/runs/                        W&B runs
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
configs/             default.yaml, data.yaml, experiments.yaml
src/ubm_cross_modal/
  config.py          config loading and storage paths
  tracking.py        W&B setup
  data/              download, dataset loading, conventional preprocessing
  representations.py UBM inputs, encoders and layer-wise pooling; conventional features
  decoding.py        grouped folds, logistic regression, within/cross-modal predictions
  rsa.py             RDMs, EEG/MEG RSA, controls
  cka.py             debiased linear CKA, EEG/MEG CKA, controls
  experiments.py     per-subject runs of the experiments, collection
  stats.py           subject-level CIs, tests, effect sizes, correlations
  figures.py         figures; figures.mplstyle holds the shared style
scripts/             setup.sh, download.py, preprocess.py, extract.py, analyze.py, *.sbatch
notebooks/           01_dataset, 02_preprocessing, 03_ubm_validation, 04_results, 05_validation,
                     06_pooling_pilot, 07_cka
tests/               pytest suite
logs/                Slurm logs (git-ignored)
```

## Status

Implemented: environment, configuration, W&B setup, dataset download and loading, dataset
exploration, conventional EEG/MEG preprocessing, UBM representation extraction, and the seven
experiments (decoding, baselines, window and motor controls, RSA) with leakage and drift
controls, validation, statistics and figures.

CKA (`cka.py`, `notebooks/07_cka.ipynb`): debiased linear CKA between EEG and MEG on the same
controls as RSA and a within-category control, with the time-shifted control for the main
read-out; also for the channel-kept read-out (`cka_channels`, computed by `scripts/channels.py
--stage decode`).
