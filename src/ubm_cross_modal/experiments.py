"""Per-subject runs of the experiments on cached representations, and their collection.

Every analysis uses one trial set per subject (paired-valid trials whose longest window fits
in the recording) and one assignment of trials to outer folds, shared by all models, layers,
windows and modalities; subsets (motor control) keep each trial's fold.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf

from ubm_cross_modal import cka, rsa
from ubm_cross_modal.config import resolve_path
from ubm_cross_modal.decoding import decode, make_folds, score
from ubm_cross_modal.representations import (
    MODALITIES,
    channels_path,
    load_conventional,
    load_trials,
    load_ubm,
    model_names,
    window_key,
)

CONVENTIONAL = "conventional"
OUTPUTS = (
    "trials",
    "decoding",
    "motor",
    "rsa",
    "rsa_null",
    "shuffled",
    "controls",
    "rsa_time",
    "runs",
    "cka",
    "cka_time",
)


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


def decode_all(
    cfg, trials, features, rows, durations=None, cross=True, n_jobs=1, layers=None
) -> pd.DataFrame:
    """Out-of-fold predictions for every source, duration and layer (or ``layers``; single-layer
    sources keep theirs) on the trials ``rows``."""
    keys = [k for k in features if durations is None or k[1] in durations]
    tasks = [
        (k, layer)
        for k in keys
        for layer in range(features[k]["eeg"].shape[1])
        if layers is None or features[k]["eeg"].shape[1] == 1 or layer in layers
    ]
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


def _main_features(cfg: DictConfig, features: dict, durations: list[float]) -> dict:
    """The main layer of every source (conventional: its only layer) at ``durations``."""
    layer = cfg.analysis.main_layer
    return {
        k: {m: v[:, [0 if k[0] == CONVENTIONAL else layer]] for m, v in f.items()}
        for k, f in features.items()
        if k[1] in durations
    }


def _shuffled_score(features, trials, cfg, source, permutation):
    rows = np.arange(len(trials))
    out = _decode_layer(features, 0, trials, rows, cfg, source != CONVENTIONAL, "shuffled")
    return score(out, ["train", "test", "variant"]).assign(source=source, permutation=permutation)


def shuffled_scores(cfg: DictConfig, trials: pd.DataFrame, features: dict, n_jobs: int):
    """Main-condition scores with the category labels permuted across stimulus images (both
    presentations of an image keep one label) and the outer folds unchanged."""
    main = _main_features(cfg, features, [cfg.analysis.main_duration])
    images = trials.drop_duplicates("stimulus")
    rng = np.random.default_rng(cfg.seed)
    shuffled = []
    for _ in range(cfg.analysis.controls.n_permutations):
        labels = dict(
            zip(images.stimulus, rng.permutation(images.category.to_numpy()), strict=True)
        )
        shuffled.append(trials.assign(shuffled=trials.stimulus.map(labels)))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_shuffled_score)(f, t, cfg, k[0], p)
        for p, t in enumerate(shuffled)
        for k, f in main.items()
    )
    return pd.concat(results, ignore_index=True)


def control_decoding(cfg: DictConfig, trials: pd.DataFrame, features: dict, n_jobs: int):
    """Two leakage controls, out-of-fold predictions on the shared folds.
    next_stimulus: the next image's category (a different image) decoded from this trial's
    windows, which only information from outside the window (filtering, context) can give;
    the current category alone is its reference ("current_category").
    response: the category decoded from response time and hand on the motor-control trials."""
    durations = list(cfg.analysis.motor.windows[:2])
    main = _main_features(cfg, features, durations)
    nxt = trials.next_category.notna() & (trials.next_stimulus != trials.stimulus)
    nxt = np.flatnonzero(nxt.to_numpy())
    tasks = [(k, f, nxt, "next_category") for k, f in main.items()]
    current = pd.get_dummies(trials.category).to_numpy(float)
    tasks.append((("current_category", np.nan), {"eeg": current[:, None]}, nxt, "next_category"))
    response = trials[["rt"]].assign(right=trials.response.eq("right")).to_numpy(float)
    rows = motor_rows(trials, cfg)
    tasks.append((("response", np.nan), {"eeg": response[:, None]}, rows, "category"))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_decode_layer)(f, 0, trials, r, cfg, False, labels) for _, f, r, labels in tasks
    )
    for (key, _, _, labels), result in zip(tasks, results, strict=True):
        control = "response" if labels == "category" else "next_stimulus"
        result.insert(0, "duration", key[1])
        result.insert(0, "source", key[0])
        result.insert(0, "control", control)
    return pd.concat(results, ignore_index=True)


def run_heldout(cfg: DictConfig, trials: pd.DataFrame, features: dict, n_jobs: int):
    """Robustness check of the main decoding with whole runs as outer folds: each image's
    presentations are in one run, so test trials share no recording, filtering or scaling
    with training trials. Every layer at the main window, the main layer at the others."""
    by_run = trials.assign(fold=trials.run - 1)
    rows = np.arange(len(trials))
    main = cfg.analysis.main_duration
    others = [d for d in cfg.ubm.durations if d != main]
    return pd.concat(
        [
            decode_all(cfg, by_run, features, rows, [main], n_jobs=n_jobs),
            decode_all(
                cfg, by_run, features, rows, others, n_jobs=n_jobs, layers=[cfg.analysis.main_layer]
            ),
        ],
        ignore_index=True,
    )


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

    if not output_path(cfg, subject, "shuffled").exists():
        shuffled = shuffled_scores(cfg, trials, features, n_jobs)
        shuffled.to_parquet(output_path(cfg, subject, "shuffled"))

    if not output_path(cfg, subject, "controls").exists():
        controls = control_decoding(cfg, trials, features, n_jobs)
        controls.to_parquet(output_path(cfg, subject, "controls"))

    if not output_path(cfg, subject, "runs").exists():
        run_heldout(cfg, trials, features, n_jobs).to_parquet(output_path(cfg, subject, "runs"))

    if not output_path(cfg, subject, "rsa_time").exists():
        sources = [k for k in features if k[1] == cfg.analysis.main_duration]
        results = Parallel(n_jobs=n_jobs)(
            delayed(rsa.time_controls)(features[k]["eeg"], features[k]["meg"], trials)
            for k in sources
        )
        shifted = [r.assign(source=k[0]) for k, r in zip(sources, results, strict=True)]
        pd.concat(shifted, ignore_index=True).to_parquet(output_path(cfg, subject, "rsa_time"))

    if not output_path(cfg, subject, "cka").exists():
        sources = [k for k in features if k[1] == cfg.analysis.main_duration]
        results = Parallel(n_jobs=n_jobs)(
            delayed(cka.compare)(features[k]["eeg"], features[k]["meg"], trials) for k in sources
        )
        matrices = [m.assign(source=k[0]) for k, m in zip(sources, results, strict=True)]
        pd.concat(matrices, ignore_index=True).to_parquet(output_path(cfg, subject, "cka"))

    if not output_path(cfg, subject, "cka_time").exists():
        sources = [k for k in features if k[1] == cfg.analysis.main_duration]
        results = Parallel(n_jobs=n_jobs)(
            delayed(cka.time_controls)(features[k]["eeg"], features[k]["meg"], trials)
            for k in sources
        )
        shifted = [r.assign(source=k[0]) for k, r in zip(sources, results, strict=True)]
        pd.concat(shifted, ignore_index=True).to_parquet(output_path(cfg, subject, "cka_time"))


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


def run_channels(cfg: DictConfig, subject: str, n_jobs: int = 1) -> None:
    """Within-modality decoding of the channel-kept read-out, on the subject's trials and folds,
    with a PCA fitted on the training folds; skipped if its output exists."""
    path = output_path(cfg, subject, "channels")
    if path.exists():
        return
    trials = pd.read_parquet(output_path(cfg, subject, "trials"))
    with np.load(channels_path(cfg, subject)) as arrays:
        arrays = dict(arrays)
    rows = pd.Index(arrays.pop("trial_id")).get_indexer(trials.trial_id)
    assert (rows >= 0).all()
    analysis = OmegaConf.to_container(cfg.analysis, resolve=True) | {
        "pca": cfg.analysis.channels.pca
    }
    reduced = OmegaConf.create({"analysis": analysis, "seed": cfg.seed})
    everything = np.arange(len(trials))
    tasks = [(key, i) for key in arrays for i in range(len(cfg.analysis.channels.layers))]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_decode_layer)(
            {key.split("|")[1]: arrays[key][rows, i : i + 1].astype(np.float32)},
            0,
            trials,
            everything,
            reduced,
            False,
            "category",
        )  # fmt: skip
        for key, i in tasks
    )
    for (key, i), result in zip(tasks, results, strict=True):
        result.insert(0, "layer", cfg.analysis.channels.layers[i])
        result.insert(0, "source", key.split("|")[0])
    pd.concat(results, ignore_index=True).to_parquet(path)


def run_cka_channels(cfg: DictConfig, subject: str) -> None:
    """EEG/MEG CKA of the channel-kept read-out ("channels" pooling) at the configured layers,
    on the subject's trials; skipped if its output exists."""
    path = output_path(cfg, subject, "cka_channels")
    if path.exists():
        return
    trials = pd.read_parquet(output_path(cfg, subject, "trials"))
    with np.load(channels_path(cfg, subject)) as arrays:
        rows = pd.Index(arrays["trial_id"]).get_indexer(trials.trial_id)
        assert (rows >= 0).all()
        layers = np.asarray(cfg.analysis.channels.layers)
        matrices = []
        for name in model_names(cfg):
            eeg, meg = (
                arrays[f"{name}|{m}"][rows].reshape(len(rows), len(layers), -1).astype(np.float32)
                for m in MODALITIES
            )
            matrix = cka.compare(eeg, meg, trials).assign(source=name)
            matrix["eeg_layer"] = layers[matrix.eeg_layer]
            matrix["meg_layer"] = layers[matrix.meg_layer]
            matrices.append(matrix)
    pd.concat(matrices, ignore_index=True).to_parquet(path)
