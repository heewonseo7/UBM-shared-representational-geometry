"""Per-subject runs of the experiments on cached representations, and their collection.

Every analysis uses one trial set per subject (paired-valid trials whose longest window fits
in the recording) and one assignment of trials to outer folds, shared by all models, layers,
windows and modalities; subsets (motor control) keep each trial's fold.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from omegaconf import DictConfig

from ubm_cross_modal import rsa
from ubm_cross_modal.config import resolve_path
from ubm_cross_modal.decoding import decode, make_folds
from ubm_cross_modal.representations import (
    MODALITIES,
    load_conventional,
    load_trials,
    load_ubm,
    model_names,
    window_key,
)

CONVENTIONAL = "conventional"
OUTPUTS = ("trials", "decoding", "motor", "rsa", "rsa_null")


def output_path(cfg: DictConfig, subject: str, name: str) -> Path:
    return resolve_path(cfg.analysis.output) / f"sub-{subject}" / f"{name}.parquet"


def subject_data(cfg: DictConfig, subject: str) -> tuple[pd.DataFrame, dict]:
    """The subject's trial set with outer folds, and its features by (source, duration):
    {modality: (trials, layers, dim)}; conventional features have one layer."""
    trials = load_trials(cfg, subject)
    ubm = {name: load_ubm(cfg, name, subject) for name in model_names(cfg)}
    conventional = load_conventional(cfg, subject)
    ids = set(ubm["pretrained"]["trial_id"]) & set(conventional["trial_id"])
    trials = trials[trials.valid_pair & trials.trial_id.isin(ids)].reset_index(drop=True)
    trials["fold"] = make_folds(
        trials.category.to_numpy(), trials.stimulus.to_numpy(), cfg.analysis.n_folds, cfg.seed
    )
    features = {}
    for name, arrays in ubm.items():
        rows = pd.Index(arrays["trial_id"]).get_indexer(trials.trial_id)
        for duration in cfg.ubm.durations:
            features[name, duration] = {
                m: arrays[window_key(m, duration)][rows] for m in MODALITIES
            }
    rows = pd.Index(conventional["trial_id"]).get_indexer(trials.trial_id)
    for duration in cfg.features.durations:
        features[CONVENTIONAL, duration] = {
            m: conventional[window_key(m, duration)][rows, None] for m in MODALITIES
        }
    return trials, features


def _decode_layer(features, layer, trials, rows, cfg, cross, labels):
    X = {m: v[rows, layer] for m, v in features.items()}
    y = trials[labels].to_numpy()[rows]
    groups = trials.stimulus.to_numpy()[rows]
    out = decode(X, y, groups, trials.fold.to_numpy()[rows], cfg.analysis, cfg.seed, cross)
    out["trial_id"] = trials.trial_id.to_numpy()[rows][out.pop("trial")]
    return out


def decode_all(cfg, trials, features, rows, durations=None, cross=True, n_jobs=1) -> pd.DataFrame:
    """Out-of-fold predictions for every source, duration and layer on the trials ``rows``."""
    keys = [k for k in features if durations is None or k[1] in durations]
    tasks = [(k, layer) for k in keys for layer in range(features[k]["eeg"].shape[1])]
    run = delayed(_decode_layer)
    results = Parallel(n_jobs=n_jobs)(
        run(features[k], layer, trials, rows, cfg, cross and k[0] != CONVENTIONAL, "category")
        for k, layer in tasks
    )
    for (key, layer), result in zip(tasks, results, strict=True):
        result.insert(0, "layer", layer)
        result.insert(0, "duration", key[1])
        result.insert(0, "source", key[0])
    return pd.concat(results, ignore_index=True)


def motor_rows(trials: pd.DataFrame, cfg: DictConfig) -> np.ndarray:
    """Trials with one button press after the pre-response window plus the filter margin."""
    pre = min(cfg.analysis.motor.windows)
    ok = (trials.n_presses == 1) & (trials.rt >= pre + cfg.analysis.motor.margin)
    return np.flatnonzero(ok.to_numpy())


def run_subject(cfg: DictConfig, subject: str, n_jobs: int = 1) -> None:
    """All per-subject analyses; outputs that exist already are kept (resume)."""
    if all(output_path(cfg, subject, name).exists() for name in OUTPUTS):
        return
    trials, features = subject_data(cfg, subject)
    output_path(cfg, subject, "trials").parent.mkdir(parents=True, exist_ok=True)
    trials.to_parquet(output_path(cfg, subject, "trials"))
    everything = np.arange(len(trials))

    if not output_path(cfg, subject, "decoding").exists():
        decoding = decode_all(cfg, trials, features, everything, n_jobs=n_jobs)
        decoding.to_parquet(output_path(cfg, subject, "decoding"))

    if not output_path(cfg, subject, "motor").exists():
        rows = motor_rows(trials, cfg)
        windows = list(cfg.analysis.motor.windows)
        motor = decode_all(cfg, trials, features, rows, windows, cross=False, n_jobs=n_jobs)
        rt = {"rt": trials[["rt"]].to_numpy()[:, None]}
        rt_only = _decode_layer(rt, 0, trials, rows, cfg, False, "category")
        rt_only = rt_only.assign(source="response_time", duration=np.nan, layer=0)
        pd.concat([motor, rt_only], ignore_index=True).to_parquet(
            output_path(cfg, subject, "motor")
        )

    if not output_path(cfg, subject, "rsa").exists():
        duration = cfg.analysis.main_duration
        sources = [k for k in features if k[1] == duration]
        n_permutations = cfg.analysis.rsa.n_permutations
        results = Parallel(n_jobs=n_jobs)(
            delayed(rsa.compare)(
                features[k]["eeg"], features[k]["meg"], trials, n_permutations, cfg.seed
            )
            for k in sources
        )
        matrices = [m.assign(source=k[0]) for k, (m, _) in zip(sources, results, strict=True)]
        nulls = [n.assign(source=k[0]) for k, (_, n) in zip(sources, results, strict=True)]
        pd.concat(nulls, ignore_index=True).to_parquet(output_path(cfg, subject, "rsa_null"))
        pd.concat(matrices, ignore_index=True).to_parquet(output_path(cfg, subject, "rsa"))


def collect(cfg: DictConfig, name: str, subjects: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(output_path(cfg, s, name)).assign(subject=s) for s in subjects]
    return pd.concat(frames, ignore_index=True)


def window_subsets(predictions: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    """Predictions tagged by the next stimulus: inside the window or not, and of the same
    category as the trial ("concordant") or another ("discordant")."""
    info = trials.set_index("trial_id")[["next_category", "next_onset", "category"]]
    out = predictions.join(info, on="trial_id")
    known = out.next_category.notna()
    same = out.next_category == out.category
    out["neighbor"] = np.select(
        [known & same, known & ~same], ["concordant", "discordant"], default="none"
    )
    out["neighbor_in_window"] = out.next_onset < out.duration
    return out
