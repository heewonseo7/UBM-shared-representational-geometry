# Findings: does the Universal Brain Model share representations across EEG and MEG?

Status, 2026-12-20. The seven experiments and all validation controls (shuffled labels,
next-stimulus leakage, behaviour baseline, run-held-out decoding, time-shifted RSA and CKA) have run on
all 16 subjects (96 recordings), and so has a channel-kept read-out that a 3-subject pooling
pilot motivated (11.6). Every number below is a full-dataset result, except the pilot table in
11.6. Unless stated otherwise, values are subject means with t-based 95% CIs, n = 16, and
p-values are Holm-corrected within their family.

## 1. Question

Does Meta's Universal Brain Model (UBM) learn representations that EEG and MEG share, and does
that shared geometry let a decoder trained on one modality work on the other?

We test this on the Wakeman & Henson face dataset (OpenNeuro ds000117). It has 16 subjects and
6 runs each, with simultaneous 70-channel EEG and 306-channel MEG. Each trial shows a famous
face, an unfamiliar face or a scrambled face, so the decoding task has three classes and
chance balanced accuracy is 1/3.

## 2. What we did, step by step

### 2.1 Data and conventional preprocessing
- **Data:** we downloaded ds000117 v2.0.0 (79 GB) to `$UBM_STORAGE/data/raw`.
- **Conventional pipeline** (`src/ubm_cross_modal/data/preprocessing.py`), per run:
  - Bad-channel detection for MEG (Maxwell) and EEG (flat, noisy, or weakly correlated with
    neighbours).
  - SSS on the MEG, average reference on the EEG, 0.1–40 Hz filtering, and epochs from 0 to 1 s.
  - Trial rejection (peak-to-peak amplitude, blinks). A trial is "valid_pair" when both its EEG
    and its MEG pass.
- **Result:** 12,756 of 14,157 trials (90.1%) are valid in both modalities.
- **Trigger check:** every `events.tsv` onset is matched to its STI101 hardware trigger. The lag
  is a constant 33.6 ms on all 14,157 trials, which is the projector delay. All windows are
  therefore locked to the `events.tsv` onset, the moment the image actually appeared.
- **Trigger glitches:** five runs had glitch triggers (an intermediate code while the trigger
  value changed). The matcher now skips these and records them in `extra_triggers`.

### 2.2 UBM inputs and representations (`src/ubm_cross_modal/representations.py`)
- **Native preprocessing:** UBM inputs come from the raw recordings through the model's own
  processor (`universal_brain.load_processor`), independent of the conventional pipeline:
  - resampled to 200 Hz, zero-phase FIR band-pass 0.1–75 Hz, 50/60 Hz notches
  - per-channel robust scaling over the whole recording, then clipping at ±20
- **Windows:** one 8-s window per stimulus, starting at onset. Shorter windows (0.5, 1, 2 and
  4 s) are cut from it **before** encoding, so the transformer never sees anything after the
  window ends.
- **Models:**
  - UBM Base pretrained, plus three randomly initialized copies (seeds 0, 1 and 2).
  - Each random model is built once with both the EEG and MEG input layers, so its two
    encoders share one transformer, just as in the pretrained model.
- **Pooling:** the output of the input embedding (layer 0) and of each of the 12 blocks
  (layers 1–12), averaged over all channel × time-patch tokens. The register tokens are left
  out.

```python
# representations.py: forward hooks pool every layer in a single forward pass
def pool(tokens):
    tokens = tokens[0].view(-1, n_data + n_registers, tokens.shape[-1])
    pooled.append(tokens[:, :n_data].float().mean(1).cpu())   # drop register tokens

hooks = [blocks[0].register_forward_pre_hook(lambda _, args: pool(args[0]))]   # layer 0
hooks += [b.register_forward_hook(lambda _, __, out: pool(out)) for b in blocks]  # 1..12
```

- **Cache:** representations are stored per model and run as `(trials, 13 layers, 768)` arrays
  for each modality and window.
- **Checks (notebook 03):**
  - UBM inputs line up with the conventional epochs (EEG lag 0, MEG lag −1 sample at 200 Hz).
  - The EEG and MEG transformers are identical within each model.
  - Encoding a window inside a batch gives the same result as encoding it alone.
  - The pooled last layer matches the encoder's output.
- **Conventional features:** the conventional epochs as 20-ms bins per sensor, with bad EEG
  channels interpolated.

### 2.3 Decoding (`src/ubm_cross_modal/decoding.py`)
- **Classifier:** standardization, then L2 logistic regression. The regularization strength is
  chosen by grouped inner folds of the training data only.
- **Outer folds:** 5 folds, stratified by category and **grouped by image**, so both
  presentations of an image are always in the same fold. EEG and MEG of a trial share one row,
  so they share a fold too. One fold assignment is used for every model, layer, window and
  modality.

```python
# decoding.py: folds grouped by stimulus image, shared by every condition
splitter = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
for fold, (_, test) in enumerate(splitter.split(y, y, groups=stimulus)):
    folds[test] = fold
```

- **Cross-modal decoding:** a decoder trained on one modality is applied to the other either
  unchanged (`raw`) or after a label-free alignment. The alignment standardizes the test
  modality with that modality's own *training-fold* statistics:

```python
variants = {"raw": model.predict(Z[test])}
if target != source:
    aligned = StandardScaler().fit(Z[train]).transform(Z[test])  # no labels, train fold only
    variants["aligned"] = model[-1].predict(aligned)
```

### 2.4 RSA (`src/ubm_cross_modal/rsa.py`)
- **RDMs:** correlation distance between items, after z-scoring each feature across items.
  EEG and MEG RDMs are compared with a Spearman correlation, for every pair of layers.
- **Three conditions:**
  - **Same trial:** the simultaneous EEG and MEG of the same trials.
  - **Other presentation:** the EEG of one presentation of each image against the MEG of its
    other presentation.
  - **Shuffled:** the MEG items permuted, 200 times per subject.
- **Time-shifted control:** each EEG item is paired with the MEG item k = ±1…5 places away in the
  same run. Pairs never wrap around run ends and never pair two presentations of one image, so
  they keep temporal proximity (slow drift) but carry no stimulus identity:

```python
# rsa.py: partner k places later/earlier within run; -1 at run ends or for the same image
for r in np.unique(run):
    positions = order[run[order] == r]
    if k > 0: partner[positions[:-k]] = positions[k:]
    else: partner[positions[-k:]] = positions[:k]
has = partner >= 0; has[has] = stimulus[partner[has]] != stimulus[has]
```

- **Decomposition** (per subject and layer):
  - drift = shifted pairing, other-presentation set
  - stimulus-specific = other presentation, matched − shifted
  - trial-level = (same trial, matched − shifted) − stimulus-specific: activity shared by the
    simultaneous EEG and MEG of one trial beyond the image itself

### 2.5 Experiment-specific controls (`src/ubm_cross_modal/experiments.py`)
- **Window length (Exp 5):** predictions are split by whether the next stimulus has the same
  category as the current one (`window_subsets`).
- **Motor control (Exp 6):** only trials with a single button press at least 0.1 s after the
  0.5-s window ends (`motor_rows`). A decoder using response time alone is the reference.

### 2.6 Statistics (`src/ubm_cross_modal/stats.py`)
- **Unit of analysis:** the subject. Each subject gets one balanced accuracy (pooled
  out-of-fold predictions) or one RSA value per condition, with random seeds averaged within
  subject.
- **Tests:** Wilcoxon signed-rank tests, one-sided against chance or two-sided for paired
  conditions, with t-based 95% CIs, effect sizes (d_z and rank-biserial) and the number of
  subjects in the expected direction.
- **Primary family (14 tests, one Holm correction):** fixed before the results, at the 1-s window
  and layer 12: within- and cross-modal decoding against chance, pretrained vs random and vs
  conventional, and RSA against the shuffled null and vs random. Table:
  `results/summary/stats_primary.csv`.
- **Exploratory families** (Holm within each): per-layer tests, window lengths, motor control,
  RSA decomposition, run-held-out decoding. Table: `stats_exploratory.csv`.
- **RSA vs decoding across layers:** a Spearman correlation over the 13 layers within each
  subject, Fisher-z averaged and tested across subjects (`stats_rsa_decoding.csv`), with
  repeated-measures correlation as a check. Layers are never treated as independent samples.

### 2.7 How it ran
- **Compute:** one Slurm GPU array for extraction (~13 min per subject) and CPU arrays for
  analysis (~4–13 min per subject).
- **Resuming:** both skip finished outputs, so rerunning a job picks up where it stopped.
- **Fixed in advance:** the 1-s window and layer 12 were chosen before seeing any results. All
  other windows and layers are reported too.

### 2.8 CKA (`src/ubm_cross_modal/cka.py`)
- **Measure:** debiased linear CKA (unbiased HSIC estimator) between the EEG and MEG representations of the same items, for every EEG × MEG layer pair; about 0 for unrelated representations, so tests are against 0.
- **Inputs:** the 1-s representations of the RSA (2.4): every UBM layer, and the conventional features. Random UBM: mean over the three seeds.
- **Controls:** same trial; other presentation (EEG of one presentation of each image against MEG of the other, both directions averaged); within category (other presentation within famous, unfamiliar and scrambled images separately, averaged); and the time-shifted pairing of the RSA (2.4), with CKA in place of ρ.
- **Read-outs:** the main read-out (averaged over channels and time patches) and the channel-kept read-out at layers 0, 6 and 12 (11.6); CKA needs no common coordinates, so EEG and MEG are compared directly, without the PCA.
- **Statistics:** as in 2.6. The relation to decoding repeats section 12 with CKA in place of RSA.

## 3. Experiment 1: within-modality decoding

Values are means with 95% CIs, n = 16.

| | EEG → EEG | MEG → MEG |
|---|---|---|
| Pretrained UBM | 0.441 [0.424, 0.459] | 0.536 [0.527, 0.545] |
| Random UBM | 0.375 [0.361, 0.389] | 0.461 [0.444, 0.478] |

- **Result:** pretrained UBM decodes all three categories above chance in both modalities, and
  in every subject (Holm-corrected p < .001).
- **Modality difference:** MEG is about 0.09 higher than EEG.
- **Macro F1** gives nearly the same values.

## 4. Experiment 2: cross-modality decoding

- **Result:** transfer fails in both directions.

| Pretrained UBM | EEG → MEG | MEG → EEG |
|---|---|---|
| Decoder applied unchanged | 0.336 | 0.331 |
| Label-free aligned | 0.345 [0.327, 0.363] | 0.335 |

- **Statistics (primary family):** no cross-modal condition is above chance after correction.
  - The largest effect, EEG → MEG aligned, is +0.011 [−0.007, +0.029] over chance (d_z = 0.33,
    11/16 subjects above, uncorrected p = .052, Holm p = .21).
  - Against the shuffled-label null, which sits slightly below 1/3 (mean 0.325) as expected for
    grouped folds, that condition gives group p = .010, and 6 of 16 subjects are individually
    above their null. So there may be a very small transfer signal, but it is below 0.35, it does
    not survive the primary test, and random UBM reaches the same level (pretrained − random
    +0.008 [−0.014, +0.029], p = 1). It is not evidence that pretraining creates transfer.
  - Raw transfer: EEG → MEG +0.003 [−0.001, +0.008], MEG → EEG −0.003 [−0.009, +0.003].
- **Degenerate predictions:** the unchanged decoder predicts mostly two classes in the other
  modality (EEG → MEG: 50% "unfamiliar", 11% "scrambled"), whatever the true class. Macro F1 falls
  to about 0.25. Alignment removes that bias but not the failure to separate classes.
- **Transfer loss:** about 0.10 (EEG) and 0.20 (MEG) in balanced accuracy compared with
  within-modality decoding.
- **Asymmetry:** EEG → MEG with alignment is slightly higher than MEG → EEG (+0.010
  [−0.008, +0.028], p = 1). There is no evidence for asymmetry, but the data cannot exclude a
  small one.
- **Run-held-out check:** training on 5 runs and testing on the sixth gives the same picture
  (aligned EEG → MEG 0.349 [0.330, 0.368], Holm p = .33).

## 5. Experiment 3: decoding across layers
- **Pretrained, within modality:** accuracy rises with depth, EEG from 0.401 at layer 0 to
  about 0.44 from layer 6 on, and MEG from 0.469 to 0.536 at layer 12.
- **Random UBM:** flat across layers (EEG ≈ 0.37, MEG ≈ 0.46).
- **Pretrained vs random:** pretrained is better at every layer (Holm p < .05), except the MEG
  input embedding.
- **Depth trend** (Spearman r between layer and accuracy within subject): pretrained EEG
  r = 0.54 [0.30, 0.72], 14/16 subjects, p = .006; MEG r = 0.82 [0.75, 0.88], 16/16, p < .001.
  Random MEG shows a weaker trend (r = 0.41, p = .04); random EEG none.
- **Cross-modal:** no layer is above chance after correction in either direction or variant
  (52 tests). The best is EEG → MEG aligned at layer 8, at 0.351 [0.332, 0.370], and no
  cross-modal condition has a depth trend (all |r| < 0.08). So the layers that serve
  within-modality decoding best do not create transfer.

## 6. Experiment 4: baselines

Values are balanced accuracy at 1 s, last layer.

| | EEG | MEG |
|---|---|---|
| Conventional features | **0.567** | **0.650** |
| Pretrained UBM | 0.441 | 0.536 |
| Random UBM (each seed) | 0.373–0.377 | 0.459–0.464 |

- **Pretraining helps:**
  - pretrained beats random by +0.067 [0.047, 0.087] (EEG, d_z = 1.76) and +0.075 [0.061, 0.088]
    (MEG, d_z = 2.87), all 16 subjects, p < .001
  - each random seed separately gives the same result (+0.065 to +0.077)
- **Conventional features are best:** they beat pretrained UBM by 0.126 [0.109, 0.143] (EEG,
  d_z = 3.96) and 0.115 [0.095, 0.134] (MEG, d_z = 3.17), in every subject, p < .001.
- **Same ranking holding out whole runs:** pretrained − random +0.076 (EEG) and +0.065 (MEG);
  pretrained − conventional −0.117 and −0.130 (all p < .001).
- **Architecture alone carries information:** random UBM is well above chance, especially for
  MEG (0.46). Part of the decodable signal therefore survives a random transformer and
  mean-pooling.
- **No conventional cross-modal decoding:** EEG and MEG sensors share no coordinate space, so we
  did not run it.

## 7. Experiment 5: window length
- **Longer windows hurt:**
  - pretrained EEG: 0.443 (0.5 s), 0.441 (1 s), 0.426, 0.403, 0.370 (8 s)
  - pretrained MEG: 0.538, 0.536, 0.523, 0.518, 0.476
- **Next-stimulus contamination:** once the window reaches the next stimulus (onsets are
  2.96–3.39 s apart), accuracy depends on that stimulus's category.
  - Pretrained MEG at 8 s: 0.554 when the next stimulus has the same category, 0.400 when it
    differs.
  - The gap between these two cases grows from 1 s to 4 s (EEG +0.048, MEG +0.095) and 8 s
    (EEG +0.075, MEG +0.142), p ≤ .01. The 2-s window shows no reliable gap.
  - So 4-s and 8-s scores are partly decoding the neighbouring trial.
- **Statistics vs 1 s:** pretrained 8 s is lower in every subject (EEG −0.072, MEG −0.060,
  p < .001), 4 s is lower for EEG (−0.038, p = .005), and 0.5 s and 2 s do not differ.
- **Overlapping windows across folds:** windows up to 2 s never share samples with a window in
  another fold. At 4 s, 84% of test windows overlap a training window (23% of samples); at 8 s,
  98%. Holding out whole runs removes that overlap, and gives the same pattern (pretrained EEG
  0.441, 0.449, 0.425, 0.417, 0.381; MEG 0.535, 0.523, 0.517, 0.509, 0.464). Overlap does not
  inflate the long-window scores, which are already the lowest.
- **Answer:** more context does not help UBM decode the current stimulus; past one SOA, the extra
  context is mostly the next trial.

## 8. Experiment 6: motor responses
- **Trials used:** single-press trials with the response at least 0.6 s after onset, 309–844 per
  subject. The press is a symmetry judgement, not a category report.
- **Behaviour alone:** response time alone gives 0.348 [0.331, 0.364] (p = 1). Response time
  plus hand gives 0.423 [0.396, 0.450] (15/16, p = .001), because hand choice is weakly linked to
  category (11.3). This is the reference a neural decoder must beat.
- **Before any response** (0.5-s window, ending ≥ 0.1 s before the press), all features decode
  above chance (p < .001):

| 0.5-s pre-response | EEG | MEG | vs response time + hand |
|---|---|---|---|
| Pretrained UBM | 0.435 | 0.514 | EEG +0.012 [−0.026, +0.049], p = 1; MEG +0.091 [0.059, 0.122], p = .002 |
| Random UBM | 0.378 | 0.430 | EEG −0.045, MEG +0.007, both n.s. |
| Conventional | 0.544 | 0.615 | EEG +0.121, MEG +0.192, both p ≤ .001 |

- **Longer windows:** 1 s vs 0.5 s adds nothing for pretrained UBM (EEG −0.006, MEG −0.008,
  p = 1), nor 2 s vs 1 s. Conventional features gain a little at 1 s (+0.015 to +0.024, n.s.
  after correction).
- **Answer:** pretrained MEG and conventional features decode category before the press beyond
  what behaviour predicts. Pretrained EEG does not beat the behaviour baseline in this subset;
  whatever it decodes there, the data cannot separate it from response-related information.
  Including the press does not raise any score, so motor activity does not drive the main
  results. Filter leakage (11.1) is not excluded by this design.

## 9. Experiment 7: RSA

| Spearman ρ, layer 12 | Same trial | Other presentation |
|---|---|---|
| Pretrained UBM | 0.078 [0.053, 0.103] | 0.030 [0.021, 0.038] |
| Random UBM | 0.008 [0.006, 0.011] | 0.007 [0.004, 0.010] |
| Conventional | 0.144 [0.126, 0.162] | 0.009 [0.006, 0.011] |

- **Primary tests:** pretrained is above the shuffled null and above random in both conditions,
  in all 16 subjects (d_z 1.5–1.8, p < .001). The shuffled null's 95th percentile is
  0.002–0.007.
- **Across layers:** pretrained same-trial RSA dips at layers 2–3 (0.029) and peaks at layers
  9–10 (0.085–0.088). Across EEG × MEG layer pairs it is highest for deep layers in both
  modalities. Random UBM is flat across layers.
- **The shuffled null is the wrong reference for the other-presentation condition.** It keeps
  slow drift out of the null; the time-shifted control keeps it in (2.4):

| ρ, layer 12 | Drift (shifted) | Stimulus-specific | Trial-level |
|---|---|---|---|
| Pretrained UBM | 0.028 | +0.0024 [0.0006, 0.0041], 13/16, p = .046 | +0.046 [0.026, 0.067], 16/16, p < .001 |
| Random UBM | 0.005 | +0.0019 [0.0001, 0.0037], 11/16, p = .14 | −0.0001, p = 1 |
| Conventional | 0.002 | +0.0062 [0.0035, 0.0089], 16/16, p < .001 | +0.134 [0.115, 0.154], 16/16, p < .001 |

- **Reading:**
  - About 92% of the pretrained other-presentation RSA (0.028 of 0.030) is shared slow drift, not
    stimulus geometry. Random UBM's above-null value is drift too.
  - The stimulus-specific part is tiny for pretrained UBM (0.002), not different from random
    (+0.0005 [−0.0014, +0.0023], p = 1), and if anything below conventional features (−0.004
    [−0.007, −0.0005], p = .14 after Holm). Per layer it reaches corrected
    significance only at layers 9–10 (≈ 0.0026, p = .05 and .04).
  - The same-trial alignment is real and specific to pretraining (pretrained − random +0.070,
    p < .001), but it is mostly a trial-level component: activity the simultaneous EEG and MEG of
    one trial share beyond the image (for example attention, arousal, artefacts or the response
    to this particular presentation). Conventional features carry about three times as much
    (pretrained − conventional −0.066 [−0.092, −0.041], p = .002).
- **Answer:** EEG and MEG UBM representations share geometry on the same trial, and pretraining
  increases it, but there is little evidence of a shared stimulus-specific geometry beyond what
  a random-weight network or the raw sensors provide.

## 10. Experiment 8: CKA

| CKA, layer 12 | Same trial | Other presentation |
|---|---|---|
| Pretrained UBM | 0.067 [0.042, 0.091] | 0.025 [0.017, 0.033] |
| Random UBM | 0.007 [0.004, 0.009] | 0.006 [0.003, 0.009] |
| Conventional | 0.165 [0.131, 0.199] | 0.007 [0.005, 0.010] |

- **Primary tests:** pretrained is above random in both conditions (same trial +0.060 [0.036, 0.084], 16/16; other presentation +0.019 [0.011, 0.027], 15/16; p < .001). Against conventional features it is below on the same trial (−0.098 [−0.138, −0.058], 1/16, p < .001) and above on other presentation (+0.018 [0.009, 0.026], 14/16, p = .001).
- **Across layers:** pretrained same-trial CKA dips at layers 2–3 (0.027) and peaks at layer 10 (0.078). Across EEG × MEG layer pairs it is highest for deep layers in both modalities; for other presentation, deep EEG layers against MEG layers 0–1. Random UBM is flat across layers.
- **Within category:** 0.026 [0.016, 0.037] for pretrained UBM, as for other presentation.

The time-shifted control separates drift from stimulus-specific similarity, as for the RSA (2.4):

| CKA, layer 12 | Drift (shifted) | Stimulus-specific | Trial-level |
|---|---|---|---|
| Pretrained UBM | 0.024 | +0.0017 [−0.0000, 0.0034], 11/16, p = .09 | +0.041 [0.020, 0.061], 16/16, p < .001 |
| Random UBM | 0.005 | +0.0011 [−0.0005, 0.0027], 10/16, p = .22 | +0.0001 [−0.0016, 0.0019], 9/16, p = .78 |
| Conventional | 0.002 | +0.0056 [0.0031, 0.0081], 16/16, p < .001 | +0.156 [0.123, 0.190], 16/16, p < .001 |

- **Reading:**
  - About 93% of the pretrained other-presentation CKA (0.024 of 0.025) is shared slow drift, not stimulus geometry.
  - The stimulus-specific part is tiny for pretrained UBM (0.002), not different from random (+0.0006 [−0.0012, 0.0024], p = .78), and below conventional features (−0.0039 [−0.0067, −0.0012], p = .046). Per layer it does not reach corrected significance (p ≥ .32).
  - The same-trial alignment is specific to pretraining (random UBM +0.0001) and mostly trial-level. Conventional features carry about four times as much (0.156).
  - Keeping channels (11.6) raises pretrained other-presentation CKA from 0.025 to 0.212 at layer 12 (+0.187, 16/16, p = .001; +0.067 at layer 0, +0.127 at layer 6); random UBM rises by +0.003.
  - Across layers, CKA does not track cross-modality decoding (pretrained, within-subject Spearman r = 0.03–0.08, p = 1), which stays near chance (section 4); same-trial CKA tracks within-modality decoding (r = 0.55 [0.31, 0.72], 13/16, p = .009).

**Answer:** CKA agrees with the RSA (section 9): EEG and MEG UBM representations share geometry on the same trial, and pretraining increases it, but there is little evidence of a shared stimulus-specific geometry beyond what a random-weight network or the raw sensors provide.

## 11. Validation

### 11.1 Leakage from outside the window (native filter)
- **The filter:** the UBM band-pass is a zero-phase FIR applied to the whole recording. Its 75-Hz
  edge spreads samples by only 88 ms, but its 0.1-Hz edge needs a 33-s filter, which spreads
  low-frequency signal by about ±16 s. The README and config had used the 88-ms figure; both
  are corrected.
- **Simulation:** a sustained unit response starting 0.1–1 s after a window shifts that window
  by −0.09 to −0.10, almost uniformly (range across the window < 0.005). So the leak is a
  near-constant offset per channel, about 10% of the response, fading by 10 s.
- **Next-stimulus test:** we decode the category of the next (different) image from the current
  window. All features score 0.32–0.34 on average at 0.5 and 1 s, in EEG and MEG, and none is
  above chance after correction.
  We find no evidence that stimulus information leaks back into the window, but a small leak
  below this test's sensitivity (about ±0.01) is not excluded.
- **Motor responses:** with the leak being an offset, a pre-response window can carry a trace of
  the press. The motor control (section 8) bounds what it adds: including the press itself adds
  nothing. A definitive test would re-extract the representations with a causal filter (11.6).

### 11.2 Train/test leakage
- No image is split across folds, and EEG and MEG of a trial share a fold.
- Windows up to 2 s share no samples across folds; 4-s and 8-s windows do (section 7).
- **Run-held-out decoding** (train on 5 runs, test on the sixth, all 16 subjects) agrees with the
  stimulus folds within ±0.013 for every condition (no difference survives correction): pretrained
  EEG 0.449 vs 0.441, MEG 0.523 vs 0.536, conventional 0.567/0.652 vs 0.567/0.650, cross-modal at
  chance. Neither sample sharing nor within-run drift inflates the main results.

### 11.3 Response hand
- Participants judge symmetry, but the response hand is weakly linked to category (right hand:
  58% for famous faces, 54% for the other two). The behaviour baseline in section 8 therefore
  includes the hand.

### 11.4 Checks that passed
- **Completeness:** 16 subjects, 96 runs, 4 models (384/384 files), all 12,756 valid-pair trials,
  no non-finite values, 1,564 decoding conditions per subject, one fold assignment for all.
- **Classes:** 31–35% per fold; every condition predicts every trial exactly once.
- **Shuffled labels** (labels permuted across images, 100 per subject): null mean 0.325–0.333,
  group 95th percentile ≤ 0.338. Within-modality pretrained, random and conventional scores are
  above it in all 16 subjects (random EEG in 10–11 of 16).
- **Representations:** no collapse. Pretrained effective dimensionality grows with depth
  (EEG 13.6 → 25.9, MEG 7.5 → 16.9); random stays flat (8.6, 6.8). Mean pairwise cosine is high
  (0.90–0.99), as expected for averaged tokens, so most variance is a shared offset; the decoder
  standardizes features first.
- **Models:** pretrained and random share parameter names and shapes (85.4 M parameters) and see
  identical inputs.
- **Dummy classifiers:** 0.333–0.335.

### 11.5 Pretraining overlap
- `Ds000117` is listed in UBM's MEG pretraining configuration (`holdout: false`) but not in the
  EEG corpus. The released v0.1 checkpoint was trained on an unlisted subset of that corpus, so
  **we cannot tell whether these MEG recordings were seen**. If they were, it was without
  labels (self-supervised).
- Possible effect: MEG representations could be better tuned to these recordings than EEG. This
  could contribute to the MEG > EEG gap and to the pretrained > random gap for MEG, and it makes
  the EEG results the cleaner test of generalization. It cannot create cross-modal transfer, which
  is absent anyway.
- Resolving it needs the checkpoint's training manifest, or a checkpoint with ds000117 held out.

### 11.6 Representation pooling and proposed follow-ups
- **Pilot** (`notebooks/06_pooling_pilot.ipynb`, subjects 01–03, pretrained and random seed 0,
  1-s window, layers 0, 6 and 12, same folds and decoder). Four read-outs of the same forward pass:
  - **mean:** the main analysis, averaged over channels and time patches (768 features)
  - **time:** averaged over channels, time patches kept (1,536)
  - **registers:** the 4 register tokens averaged (768; not defined at layer 0)
  - **channels:** averaged over time patches, channels kept (EEG 53,760, MEG 235,008), reduced
    to 200 dimensions by a PCA fitted on training folds only; within-modality only, because EEG
    and MEG channels have no common coordinates

| Balanced accuracy, 3-subject mean | mean | time | registers | channels |
|---|---|---|---|---|
| Pretrained EEG, layer 12 | 0.421 | 0.428 | 0.412 | **0.464** |
| Pretrained MEG, layer 12 | 0.539 | 0.549 | 0.527 | **0.621** |
| Pretrained MEG, layer 0 | 0.498 | 0.494 | — | **0.650** |
| Random EEG, layer 12 | 0.374 | 0.377 | 0.374 | **0.421** |
| Random MEG, layer 12 | 0.483 | 0.495 | 0.483 | **0.649** |

  - **Time and register read-outs** match mean pooling within about ±0.015, and cross-modal
    decoding stays at chance with them too (0.29–0.34).
  - **Keeping channels** raises within-modality accuracy in every subject: pretrained +0.056
    (EEG, range +0.006 to +0.113) and +0.118 (MEG, +0.053 to +0.167); random +0.052 and +0.168.
  - With channels kept, **UBM reaches the level of the conventional features** (MEG about 0.65,
    conventional 0.65 on the full dataset), and **pretraining no longer helps for MEG**:
    random 0.649 vs pretrained 0.621 at layer 12, and the pretrained MEG score falls with depth
    (0.650 → 0.621). For EEG, pretrained stays ahead (+0.043).
- **Full dataset** (all 16 subjects, all four models, settings fixed before the run;
  `summary_channels.csv`, tests in the `channels` family of `stats_exploratory.csv`,
  figure 1d–e, `fig1_within_modality`):

| Balanced accuracy | EEG, channels kept | EEG, averaged | MEG, channels kept | MEG, averaged |
|---|---|---|---|---|
| Pretrained, layer 0 | 0.485 [0.469, 0.501] | 0.401 | 0.643 [0.628, 0.657] | 0.469 |
| Pretrained, layer 6 | 0.504 [0.485, 0.523] | 0.442 | 0.636 [0.618, 0.654] | 0.520 |
| Pretrained, layer 12 | 0.505 [0.484, 0.525] | 0.441 | 0.628 [0.611, 0.646] | 0.536 |
| Random (3 seeds), layer 12 | 0.440 [0.426, 0.454] | 0.375 | 0.616 [0.598, 0.635] | 0.461 |
| Conventional | 0.567 [0.547, 0.587] | | 0.650 [0.631, 0.669] | |

  - **Keeping channels helps every model:** pretrained +0.063 [0.046, 0.080] (EEG, 16/16) and
    +0.093 [0.075, 0.111] (MEG, 16/16); random +0.065 (EEG) and +0.155 (MEG); all p < .001.
  - **Pretrained vs random, channels kept:**
    - EEG: pretrained ahead at every layer, +0.043 to +0.065, in all 16 subjects (p < .001).
    - MEG: a small advantage at layer 0 (+0.027 [0.012, 0.042], 13/16, p = .005) that shrinks
      with depth (layer 6 +0.020, p = .055; layer 12 +0.012 [−0.004, +0.029], 9/16, p = .18).
  - **Conventional features are still ahead:** pretrained − conventional −0.063
    [−0.079, −0.046] for EEG (16/16 below, p < .001) and −0.022 [−0.037, −0.006] for MEG
    (13/16 below, p = .052).
  - **Pilot vs full dataset:** the pilot's "random MEG beats pretrained" came from its three
    subjects and one random seed; on the full dataset it does not hold. The pilot did correctly
    show that averaging over channels discards information, especially for MEG.
  - **Reading:** about half of the gap between UBM and conventional features was the averaged
    read-out. With channels kept, pretraining still clearly helps EEG, but helps MEG only a
    little, and less in deep layers, where a random-weight transformer does almost as well.
    Pretrained UBM's deep layers do not add category information beyond its input embedding
    for MEG (0.643 → 0.628), and add a little for EEG (0.485 → 0.505).
- **Proposed, not launched:**
  - re-extraction with a causal (or short) high-pass, to remove filter leakage: one GPU array as
    in the main extraction (~16 × 13 min) plus the analysis array (~16 × 20 min CPU)
  - a learned EEG→MEG mapping (e.g. ridge or Procrustes on training-fold trials), which would
    test transfer after supervised alignment rather than standardization: CPU only, about an hour

## 12. Relationship between RSA and cross-modal decoding

Within each subject we correlated, across the 13 layers, the EEG–MEG RSA with decoding
(Spearman, Fisher-z averaged; layers are not treated as independent):

| Pretrained UBM | Within-modality decoding | Cross-modal decoding (aligned) |
|---|---|---|
| Same-trial RSA | r = 0.52 [0.32, 0.67], 14/16, p = .002 | r = 0.02 [−0.23, 0.26], 8/16, p = 1 |
| Other-presentation RSA | r = 0.22 [−0.09, 0.49], p = 1 | r = 0.08 [−0.18, 0.33], p = 1 |

- Layers with more EEG–MEG alignment are layers where each modality decodes better on its own,
  but not layers where a decoder transfers. Repeated-measures correlation, which pools layers
  across subjects, gives r = 0.35 for within decoding and a weaker r = 0.21 for aligned cross
  decoding (uncorrected p = .004), so a weak layer-wise link to transfer cannot be ruled out; the
  subject-level test, our planned analysis, finds none.
- Random UBM shows no relation (all |r| < 0.18).
- **Geometry vs function:** representational similarity here is a second-order, trial-by-trial
  measure; transfer needs the decision axes to line up in the same feature coordinates. UBM
  provides the first (weakly, and mostly at the trial level) without the second.

## 13. Interpretation

**Confirmed (full dataset, primary tests):**
- Pretrained UBM decodes stimulus category in both EEG (0.441) and MEG (0.536), above chance in
  every subject, and better than random-weight UBM (+0.07) at every layer except the MEG input
  embedding, in every subject.
- Simple time-binned sensor features decode better still (+0.12), in every subject. (Both
  comparisons use the averaged read-out; see the channel-kept results below.)
- Decoders do not transfer between modalities, in either direction, at any layer, with or
  without label-free alignment, and pretrained does not transfer better than random.
- EEG and MEG UBM representations of the same trial have weakly similar geometry (ρ ≈ 0.08),
  more than for random weights and less than for conventional features.

**Supported by controls (exploratory):**
- Most of UBM's across-presentation similarity is slow drift; the stimulus-specific part is
  tiny (≈ 0.002) and not larger than for random weights.
- Same-trial similarity is mostly trial-level shared activity.
- Neither overlapping windows, run structure, neighbouring stimuli (at ≤ 2 s) nor the button
  press explain the within-modality results.

**Channel-kept read-out (full dataset, exploratory, 11.6):**
- Averaging over channels discards information: keeping channels adds 0.06–0.16 for every model.
- With channels kept, pretraining still helps EEG clearly (+0.065 at layer 12) but MEG only a
  little (+0.012 at layer 12, not significant; +0.027 at layer 0). So the pretraining advantage
  for MEG in experiments 1, 3 and 4 is mostly a property of the averaged read-out.
- Conventional features remain best, though for MEG the gap shrinks to 0.02.

**Inconclusive:**
- A very small EEG → MEG transfer after alignment (+0.011, below 0.35) cannot be excluded; it
  does not survive the primary test and random UBM shows the same.
- Whether pretrained EEG carries category information before the press beyond what behaviour
  predicts.
- How much MEG pretraining overlap contributes.

**For the hypothesis:** the results challenge the idea that UBM learns a shared EEG/MEG
representation that supports functional transfer. Pretraining makes the EEG representation
more informative (with either read-out), makes the MEG representation more informative mainly
when channels are averaged, and makes EEG and MEG of the same trial more alike, but that
alignment is not stimulus-specific and does not put the two modalities in a common decodable
space. Non-significant transfer is not proof that no transfer exists: our 95% CIs exclude gains
above about 0.03 balanced accuracy under these read-outs (mean pooling, linear decoders,
standardization). This does not show shared neural computation or functional equivalence.

## 14. Limitations
- **Pretraining overlap** for the MEG is unresolved (11.5).
- **Filter leakage:** the native ±16-s low-frequency spread is bounded but not removed (11.1).
- **Read-out:** linear decoders throughout. Experiments 1–7 use averaged tokens; the
  channel-kept read-out (11.6) decodes 0.06–0.16 better and shrinks the MEG pretraining
  advantage, so experiments 1, 3 and 4 describe the averaged read-out. It covers layers 0, 6
  and 12 only, and it cannot be used across modalities, where the time and register read-outs
  also stay at chance (pilot).
- **Alignment:** only standardization was tested; a learned mapping is a different question.
- **Model coverage:** one model size (Base), three random seeds.
- **Fixed choices:** the 1-s window and layer 12 were fixed in advance; best layers are
  descriptive only.
- **Blink trials** are excluded, not corrected (sub-13 loses about a third of trials in two
  runs). **EEG reference:** UBM sees the original recording reference.
- **Statistics:** n = 16 gives CIs of about ±0.02 on balanced accuracy; Wilcoxon p-values with
  n = 16 have a floor (p ≥ 1.5e-5 one-sided).
- **Numerics:** GPU recomputation differs by about 1e-4 relative; the decoder sometimes warns of
  incomplete convergence under the strongest regularization.

## 15. Where things are

Tracked in this folder:

| What | Where |
|---|---|
| Tables and tests | [`summary/`](summary/): `stats_primary.csv`, `stats_exploratory.csv`, `stats_rsa_decoding.csv`, `stats_cka_*.csv`, `summary_*.csv`, `validation_*.csv`, subject-level `subject_*.csv`, and `decoding_scores.parquet` (every subject and condition) |
| Main and supplementary figures | [`figures_final/`](figures_final/) (PDF, 600-dpi PNG): `fig1_within_modality` (Exp 1, 3, 4; pooling, 11.6), `fig2_cross_modality` (Exp 2, 3), `fig3_temporal_controls` (Exp 5, 6), `fig4_representational_geometry` (Exp 7), `fig5_rsa_components` (section 12), `fig6_rsa_cka` (sections 9–10), `figS1_additional_decoding` (macro F1, random seeds, paired differences, transfer per subject), `figS2_validation_controls` (run-held-out, behaviour, leakage) |
| Report figures | [`figures_report/`](figures_report/): `fig1_functional_generalization` (layer 12, 1-s window; print size `_compact`, 7.0 × 1.9 in) and `fig2_rsa_cka` (same as `fig6_rsa_cka`; one-column `_column`, 3.3 in) |
| CKA figures | [`figures_cka/`](figures_cka/): `fig_cka`, `fig_cka_pooling`, `fig_cka_vs_decoding` (from `notebooks/07_cka.ipynb`) |

`uv run python -m ubm_cross_modal.figures` redraws the main and report figures from `summary/` alone.

Outside Git, under `$UBM_STORAGE`:

| What | Where |
|---|---|
| Representations | `data/representations/` (channel-kept features in `ubm-base/channels/`) |
| Per-subject outputs | `results/experiments/sub-XX/*.parquet` |
| Earlier per-experiment figures | `results/figures/archive/` |
| W&B offline runs | `results/runs/` |

Code: notebooks `03_ubm_validation`, `04_results` (statistics and figures), `05_validation`,
`06_pooling_pilot` (`summary/pooling_pilot.csv`), `07_cka`; the channel-kept read-out is
`scripts/channels.py` (`--stage extract` on GPU, `--stage decode` on CPU); configuration in
`configs/experiments.yaml`.

The `exp*_summary.csv` and `exp*_tests.csv` tables are from an earlier version of the results
notebook and are kept unchanged; the `summary_*` and `stats_*` tables supersede them.
