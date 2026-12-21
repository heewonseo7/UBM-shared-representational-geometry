# Investigating Shared Representational Geometry in a Universal Brain Foundation Model

Aditi Borra & Heewon Seo
Brown University | CPSY 1291

![Python](https://img.shields.io/badge/python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-0.10-DE5FE9?style=flat&logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?style=flat&logo=pytorch&logoColor=white)
[![OpenNeuro](https://img.shields.io/badge/OpenNeuro-ds000117-1F6FEB?style=flat)](https://openneuro.org/datasets/ds000117)

## Overview

Brain foundation models are trained on many recording modalities at once. That raises a question:
do they map different modalities into a shared representation? We test this with Meta's Universal
Brain Model (UBM) on the simultaneous EEG and MEG recordings of Wakeman and Henson (2015). Each
recording is encoded with frozen pretrained UBM, with randomly initialized UBM and with conventional
sensor features. We then ask whether a category decoder trained on one modality transfers to the
other, and whether EEG and MEG share representational geometry (RSA, CKA). Temporal and drift
controls separate stimulus-specific similarity from slow shared signals.

## Results

All values are subject means (n = 16) with t-based 95% CIs, from the 1-s window and layer 12. Both
were fixed in advance. Chance balanced accuracy is 1/3.

- **Within-modality decoding.** Pretrained UBM decodes face category above chance in every subject:
  EEG 0.441 [0.424, 0.459], MEG 0.536 [0.527, 0.545].
- **Baselines.** Pretrained beats random-weight UBM by about 0.07 in both modalities (all subjects,
  p < .001). Time-binned sensor features do better still: EEG 0.567, MEG 0.650.
- **Cross-modality decoding.** Decoders do not transfer in either direction, at any layer, with or
  without label-free alignment. The best condition reaches 0.345 (EEG → MEG aligned, Holm p = .21).
- **RSA and CKA.** EEG and MEG representations of the same trial are weakly aligned: RSA ρ = 0.078,
  debiased CKA 0.067. Pretraining strengthens this alignment, but most of it is trial-level shared
  activity. A time-shifted control shows that about 92% of the across-presentation similarity is
  slow drift. The stimulus-specific part (≈ 0.002) is no larger than for random weights.
- **Channel-preserving read-out.** Keeping channels instead of mean-pooling raises accuracy for
  every model: pretrained EEG reaches 0.505 and MEG 0.628. With channels kept, the pretraining
  advantage for MEG mostly disappears (+0.012, n.s.).

![Functional generalization](results/figures_report/fig1_functional_generalization_compact.png)

**Figure 1.** Balanced accuracy per subject (small points) with means and 95% CIs. (a) Within
modality. (b) Across modalities, with the decoder applied unchanged or after label-free alignment.
(c) Mean-pooled versus channel-kept read-out.

![RSA and CKA](results/figures_report/fig2_rsa_cka.png)

**Figure 2.** EEG–MEG RSA (top) and debiased CKA (bottom) across layers, for the same trial and
across the two presentations of each image. Time-shifted pairs keep slow drift but no stimulus
information. Right: drift, stimulus-specific and trial-level parts at layer 12.

Detailed findings, statistics, validation controls and limitations are in
[results/README.md](results/README.md).

## Methodology

- **Dataset.** Wakeman and Henson (2015), OpenNeuro ds000117 v2.0.0: 16 participants, 6 runs each,
  simultaneous 70-channel EEG and 306-channel MEG. The stimuli are famous, unfamiliar or scrambled
  faces. Of 14,157 trials, 12,756 are valid in both modalities (paired trials).
- **Preprocessing.** The conventional pipeline (MNE) applies Maxwell filtering to the MEG,
  re-references the EEG to the average, band-passes 0.1–40 Hz and cuts 0–1 s epochs. UBM inputs come
  from the raw recordings through the model's own processor: 200 Hz, 0.1–75 Hz, robust scaling.
- **Models.** UBM Base, frozen: one pretrained model and three randomly initialized ones (seeds 0–2).
- **Representations.** Windows of 0.5–8 s from stimulus onset. Tokens are mean-pooled over channels
  and time patches at the input embedding and at each of the 12 blocks. A channel-kept read-out
  uses layers 0, 6 and 12.
- **Decoding.** L2 logistic regression with five outer folds grouped by stimulus image, so both
  presentations of an image stay in the same fold. Cross-modal decoders are applied unchanged or
  after label-free standardization.
- **Geometry and controls.** RSA and debiased linear CKA between EEG and MEG are computed for the
  same trial and across presentations. Controls are shuffled items, time-shifted pairs,
  shuffled labels, next-stimulus leakage, a behaviour-only decoder, run-held-out decoding and motor
  timing.
- **Statistics.** The participant is the unit of analysis. Wilcoxon signed-rank tests are reported
  with effect sizes and t-based CIs. Holm correction runs within a primary family fixed in advance
  and within each exploratory family.

## Getting Started

Requirements: Linux or macOS, Python 3.12 (pinned in `.python-version`), and
[uv](https://docs.astral.sh/uv/). The full pipeline needs about 230 GB of disk:

| Data | Size |
|---|---|
| Raw dataset (MEG session only) | 79 GB |
| Preprocessed recordings | 21 GB |
| Mean-pooled representations | 24 GB |
| Channel-kept features | 83 GB |

Extraction uses one GPU; a CPU works but is much slower. Analysis runs on CPU.

```bash
git clone https://github.com/heewonseo7/UBM-shared-representational-geometry.git
cd UBM-shared-representational-geometry
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
uv sync                                           # exact versions from uv.lock

cp .env.example .env    # then set UBM_STORAGE to a disk with enough space
bash scripts/setup.sh   # installs, creates storage folders, offers to download data
```

`UBM_STORAGE` is the root for data, checkpoints and large outputs. If it is unset, the repository
root is used. Scripts read it from the environment, so export it in your shell profile for Slurm
jobs. UBM checkpoints download from the Hugging Face Hub on first use; the weights are licensed
CC BY-NC 4.0.

W&B logging is optional and runs offline by default (`wandb.mode` in `configs/default.yaml`). To log
online, set `wandb.mode=online` and either put `WANDB_API_KEY` in `.env` or run `uv run wandb login`.

## Reproducing Experiments

**From saved results (no dataset needed).** The figures, notebook tables and statistics in
`results/` are tracked. Redrawing every figure from the tracked tables takes seconds:

```bash
uv run python -m ubm_cross_modal.figures   # writes results/figures_final and results/figures_report
uv run pytest && uv run ruff check .
```

**Single subject.** Running one subject checks every per-subject stage (about 5 GB download):

```bash
uv run scripts/download.py --subjects 01                                     # 1. data
uv run scripts/download.py --summary
for run in 1 2 3 4 5 6; do uv run scripts/preprocess.py --subject 01 --run $run; done  # 2.
uv run scripts/extract.py --subject 01                                       # 3. representations (GPU)
uv run scripts/analyze.py --subject 01 --jobs 8                              # 4-5. decoding, RSA, CKA
```

**Full dataset with Slurm.** Submit from the repository root; logs go to `logs/`. The `#SBATCH`
partitions (`batch`, `gpu`) may need to change for your cluster. Every job skips finished outputs,
so resubmitting resumes.

```bash
uv run scripts/download.py --all                                      # 1. 79 GB
sbatch --array=1-16 scripts/preprocess_subject.sbatch                 # 2. ~1.5 h per subject
sbatch --array=1-16%2 scripts/extract.sbatch                          # 3. GPU, ~15-20 min per subject
sbatch --array=1-16 scripts/analyze.sbatch                            # 4-5. decoding, RSA, CKA
uv run scripts/channels.py --subject 01 --stage extract               #    channel-kept read-out (GPU)
uv run scripts/channels.py --subject 01 --stage decode --jobs 16      #    then decode, per subject
sbatch --mem=96G -c 8 scripts/run_notebook.sbatch notebooks/05_validation.ipynb   # 6. controls
sbatch --mem=96G -c 8 scripts/run_notebook.sbatch notebooks/04_results.ipynb      # 6. statistics
sbatch --mem=96G -c 8 scripts/run_notebook.sbatch notebooks/07_cka.ipynb          #    CKA statistics
uv run python -m ubm_cross_modal.figures                              # 7. final figures
```

Notebooks 04, 05 and 07 aggregate whichever subjects have finished outputs, and they rewrite the
tables in `results/summary/`. Running them on fewer subjects changes the tracked tables; restore
them with `git checkout results/summary`.

**Configuration.** Three YAML files are merged with OmegaConf, and any key can be overridden as
`key=value` on a script's command line:

- `configs/default.yaml`: storage paths, seed, W&B.
- `configs/data.yaml`: dataset version, conventional preprocessing.
- `configs/experiments.yaml`: models, windows, layers, folds, permutations, output paths.

**Notebooks.** `01_dataset` and `02_preprocessing` need the raw data; `03_ubm_validation` and
`06_pooling_pilot` also need the model. `04_results`, `05_validation` and `07_cka` need the
per-subject outputs. All notebooks are committed with their outputs, so they can be read on GitHub
without running anything.

## Repository Structure

```text
configs/                 default.yaml, data.yaml, experiments.yaml
src/ubm_cross_modal/
  data/                  download, BIDS loading, conventional preprocessing
  representations.py     UBM encoders, layer-wise pooling, conventional features
  decoding.py            grouped folds, logistic regression, cross-modal transfer
  rsa.py, cka.py         EEG–MEG geometry and controls
  experiments.py         per-subject experiment runs
  stats.py, figures.py   subject-level statistics and figures
scripts/                 download, preprocess, extract, analyze, channels; *.sbatch for Slurm
notebooks/               01_dataset … 07_cka: exploration, validation, results
results/
  README.md              detailed findings, statistics, limitations
  summary/               summary, statistics and subject-level tables
  figures_final/         main and supplementary figures (PDF, PNG)
  figures_report/        report figures
  figures_cka/           CKA figures
tests/                   pytest suite
```

## References

- Universal Brain Model: [facebookresearch/universal-brain](https://github.com/facebookresearch/universal-brain),
  weights at [huggingface.co/facebook/universal-brain-base](https://huggingface.co/facebook/universal-brain-base).
- Wakeman, D. G., & Henson, R. N. (2015). A multi-subject, multi-modal human neuroimaging dataset.
  *Scientific Data*, 2, 150001. [doi:10.1038/sdata.2015.1](https://doi.org/10.1038/sdata.2015.1)
- Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). Representational similarity analysis:
  connecting the branches of systems neuroscience. *Frontiers in Systems Neuroscience*, 2, 4.
  [doi:10.3389/neuro.06.004.2008](https://doi.org/10.3389/neuro.06.004.2008)
- Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of neural network
  representations revisited. *ICML*.
  [proceedings.mlr.press/v97/kornblith19a](https://proceedings.mlr.press/v97/kornblith19a.html)
- Song, L., Smola, A., Gretton, A., Bedo, J., & Borgwardt, K. (2012). Feature selection via dependence
  maximization. *JMLR*, 13, 1393–1434. [jmlr.org/papers/v13/song12a](https://jmlr.org/papers/v13/song12a.html)
  (unbiased HSIC, used for debiased CKA)
