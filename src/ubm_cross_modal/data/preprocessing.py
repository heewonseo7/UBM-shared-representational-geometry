"""Conventional EEG/MEG preprocessing: trials, bad channels, SSS, reference, filters, epochs."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import mne
import mne_bids
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from ubm_cross_modal.config import ROOT, resolve_path
from ubm_cross_modal.data import dataset as ds

MEG_TYPES = ("mag", "grad")
EEG_PICKS = ("eeg", "eog", "ecg")
MEG_PICKS = ("meg", "eog", "ecg")
TRIAL_COLUMNS = [
    "trial_id", "subject", "session", "task", "run", "trial", "onset", "sample", "value",
    "trial_type", "category", "repetition", "stimulus", "stim_file", "response", "rt", "n_presses",
]  # fmt: skip


def channel_picks(info: mne.Info, types: tuple[str, ...]) -> np.ndarray:
    """Channel indices of these types, bad channels included."""
    flags = {t: t in types for t in ("meg", "eeg", "eog", "ecg")}
    return mne.pick_types(info, **flags, exclude=[])


def robust_z(x: np.ndarray) -> np.ndarray:
    median = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - median))
    return (x - median) / mad if mad > 0 else np.zeros_like(x, dtype=float)


def trial_table(events: pd.DataFrame) -> pd.DataFrame:
    """One row per stimulus (events.tsv onsets) with a stable id and its first button press."""
    events = events.sort_values("onset", ignore_index=True)
    trial = events.is_stimulus.cumsum()
    presses = events[events.button.notna() & (trial > 0)].assign(trial=trial)
    responses = presses.groupby("trial").agg(
        response=("button", "first"), press_onset=("onset", "first"), n_presses=("onset", "size")
    )
    trials = events[events.is_stimulus].assign(trial=trial).join(responses, on="trial")
    trials["rt"] = trials.pop("press_onset") - trials.onset
    trials["n_presses"] = trials.n_presses.fillna(0).astype(int)
    trials["trial_id"] = [
        f"sub-{s}_run-{r:02d}_trial-{t:03d}"
        for s, r, t in zip(trials.subject, trials.run, trials.trial, strict=True)
    ]
    trials = trials.assign(session=ds.SESSION, task=ds.TASK)
    return trials[TRIAL_COLUMNS].reset_index(drop=True)


def add_trigger_samples(
    trials: pd.DataFrame, raw: mne.io.BaseRaw, max_lag: float = 0.1
) -> tuple[pd.DataFrame, list[dict]]:
    """Match each trial to the nearest same-value STI101 trigger (button bits masked).

    Also returns the unmatched triggers: bit-skew glitches where the code passes through an
    intermediate value at stimulus onset or offset (e.g. 13 -> 5 -> 0).
    """
    triggers = mne.find_events(
        raw, "STI101", shortest_event=1, consecutive=True, uint_cast=True,
        mask=255, mask_type="and", verbose="error",
    )  # fmt: skip
    triggers = triggers[np.isin(triggers[:, 2], trials.value.unique())]
    samples = triggers[:, 0] - raw.first_samp
    matched = []
    for sample, value in zip(trials["sample"], trials.value, strict=True):
        gap = np.where(triggers[:, 2] == value, np.abs(samples - sample), np.inf)
        i = int(gap.argmin())
        if gap[i] > max_lag * raw.info["sfreq"]:
            raise ValueError(f"no STI101 trigger within {max_lag} s of trial sample {sample}")
        matched.append(i)
    if len(set(matched)) != len(matched):
        raise ValueError("an STI101 trigger matches more than one trial")
    extra = [
        {"sample": int(samples[i]), "value": int(triggers[i, 2])}
        for i in sorted(set(range(len(triggers))) - set(matched))
    ]
    trigger_sample = samples[matched]
    lag_ms = (trials["sample"] - trigger_sample) / raw.info["sfreq"] * 1e3
    return trials.assign(trigger_sample=trigger_sample, trigger_lag_ms=lag_ms), extra


def events_array(trials: pd.DataFrame, raw: mne.io.BaseRaw) -> np.ndarray:
    """MNE events at the events.tsv onsets, at the raw's current sampling rate."""
    samples = raw.first_samp + raw.time_as_index(trials.onset.to_numpy(), use_rounding=True)
    return np.column_stack([samples, np.zeros(len(trials), int), np.ones(len(trials), int)])


def highpass_edge(sfreq: float, l_freq: float | None, h_freq: float | None) -> float:
    """Half the length (s) of MNE's default FIR band-pass: data this close to a recording
    boundary are affected by edge padding (large with MEG drift and a 0.1 Hz high-pass)."""
    if not l_freq:
        return 0.0
    return len(mne.filter.create_filter(None, sfreq, l_freq, h_freq, verbose="error")) / sfreq / 2


def add_edge_flags(
    trials: pd.DataFrame, duration: float, edge: float, epochs_cfg: DictConfig
) -> pd.DataFrame:
    start = trials.onset + epochs_cfg.tmin
    stop = trials.onset + epochs_cfg.tmax
    return trials.assign(filter_edge=(start < edge) | (stop > duration - edge))


def calibration_files(subject: str, run: int, root: Path | None = None) -> tuple[Path, Path]:
    path = ds.bids_path(subject, run, root)
    return path.meg_calibration_fpath, path.meg_crosstalk_fpath


def eeg_channel_stats(raw: mne.io.BaseRaw, cfg: DictConfig) -> pd.DataFrame:
    """Flat (recorded reference), variance after EOG regression (average reference),
    high-frequency power ratio, and median correlation with the 4 nearest electrodes."""
    band = raw.copy().pick(["eeg", "eog"]).load_data().filter(*cfg.eeg_band, verbose="error")
    sd_band = band.get_data("eeg").std(1)
    band.set_eeg_reference(projection=True, verbose="error")  # required by EOGRegression
    sd_average = band.copy().apply_proj(verbose="error").get_data("eeg").std(1)
    regression = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog").fit(band)
    clean = regression.apply(band).get_data("eeg")
    sd_clean = clean.std(1)

    psd = raw.compute_psd(picks="eeg", fmin=1.0, fmax=100.0, verbose="error")
    highfreq = psd.get_data(fmin=55.0, fmax=95.0).mean(1)
    highfreq /= psd.get_data(fmin=1.0, fmax=40.0).mean(1)

    names = band.copy().pick("eeg").ch_names
    positions = np.array([band.info["chs"][band.ch_names.index(ch)]["loc"][:3] for ch in names])
    distance = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    neighbors = np.argsort(distance, axis=1)[:, 1:5]
    corr = np.corrcoef(clean[:, ::10])
    neighbor_corr = np.median(np.take_along_axis(corr, neighbors, axis=1), axis=1)

    stats = pd.DataFrame({
        "channel": names, "type": "eeg", "sd": sd_band, "sd_clean": sd_clean,
        "eog_explained": 1 - sd_clean**2 / sd_average**2,
        "z_sd": robust_z(np.log(sd_clean)), "z_highfreq": robust_z(np.log(highfreq)),
        "neighbor_corr": neighbor_corr,
    })  # fmt: skip
    flags = {
        "flat": stats.sd < cfg.eeg_flat_std,
        "noisy": stats.z_sd > cfg.eeg_noisy_z,
        "highfreq": stats.z_highfreq > cfg.eeg_highfreq_z,
        "uncorrelated": stats.neighbor_corr < cfg.eeg_min_neighbor_corr,
    }
    return _with_flags(stats, flags)


def meg_channel_stats(
    raw: mne.io.BaseRaw, calibration: Path, cross_talk: Path, cfg: DictConfig, maxwell: DictConfig
) -> pd.DataFrame:
    """find_bad_channels_maxwell scores after removing cHPI and line noise (filter_chpi)."""
    prepared = raw.copy().pick("meg").load_data()
    mne.chpi.filter_chpi(prepared, include_line=True, verbose="error")
    noisy, flat, scores = mne.preprocessing.find_bad_channels_maxwell(
        prepared, limit=cfg.meg_limit, duration=cfg.meg_duration, min_count=cfg.meg_min_count,
        return_scores=True, origin=sss_origin(raw.info, maxwell), coord_frame=maxwell.coord_frame,
        calibration=calibration, cross_talk=cross_talk, verbose="error",
    )  # fmt: skip
    with np.errstate(invalid="ignore"):
        noisy_windows = (scores["scores_noisy"] > scores["limits_noisy"]).sum(1)
        flat_windows = (scores["scores_flat"] < scores["limits_flat"]).sum(1)
    sd = prepared.copy().filter(1.0, 40.0, verbose="error").get_data().std(1)
    stats = pd.DataFrame({
        "channel": scores["ch_names"], "type": scores["ch_types"], "sd": sd,
        "max_noisy_score": np.nanmax(np.nan_to_num(scores["scores_noisy"], nan=-np.inf), 1),
        "noisy_windows": noisy_windows, "flat_windows": flat_windows,
    })  # fmt: skip
    stats["z_sd"] = stats.groupby("type").sd.transform(lambda s: robust_z(np.log(s.to_numpy())))
    flags = {"flat": stats.channel.isin(flat), "noisy": stats.channel.isin(noisy)}
    return _with_flags(stats, flags)


def _with_flags(stats: pd.DataFrame, flags: dict[str, pd.Series]) -> pd.DataFrame:
    stats["reasons"] = [
        ";".join(name for name, flag in flags.items() if flag.iloc[i]) for i in range(len(stats))
    ]
    stats["candidate"] = stats.reasons != ""
    return stats


def select_bads(channel_stats: pd.DataFrame, cfg: DictConfig) -> list[str]:
    automatic = channel_stats.channel[channel_stats.candidate] if cfg.use_automatic else []
    return sorted({*automatic, *cfg.eeg_manual, *cfg.meg_manual})


def sss_origin(info: mne.Info, cfg: DictConfig) -> tuple[float, float, float]:
    """SSS origin (head frame, m): fixed, or a sphere fit to the configured digitization kinds.

    MNE's "auto" fit includes the extra head-shape points, which in ds000117 lie largely on the
    face and pull the origin ~23 mm below the fiducial plane; the EEG electrodes cover the scalp.
    """
    if cfg.origin != "auto":
        return tuple(float(x) for x in cfg.origin)
    _, origin, _ = mne.bem.fit_sphere_to_headshape(
        info, dig_kinds=tuple(cfg.origin_dig_kinds), units="m", verbose="error"
    )
    return tuple(float(x) for x in origin)


def maxwell_filter(
    raw: mne.io.BaseRaw, calibration: Path, cross_talk: Path, cfg: DictConfig
) -> mne.io.BaseRaw:
    """SSS (tSSS if st_duration is set) with fine calibration and cross-talk; bads reconstructed."""
    return mne.preprocessing.maxwell_filter(
        raw, calibration=calibration, cross_talk=cross_talk, origin=sss_origin(raw.info, cfg),
        coord_frame=cfg.coord_frame, st_duration=cfg.st_duration, destination=cfg.destination,
        verbose="error",
    )  # fmt: skip


def set_eeg_reference(inst, kind: str):
    """Original (recorded, nose) or common average reference; average excludes bad channels."""
    if kind == "original":
        return inst
    if kind == "average":
        return inst.set_eeg_reference("average", projection=False, verbose="error")
    raise ValueError(f"Unknown EEG reference {kind!r}")


def needs_notch(h_freq: float | None, line_freq: float, sfreq: float) -> bool:
    """Whether the line frequency falls below the stopband of MNE's default low-pass."""
    if h_freq is None:
        return True
    transition = min(max(0.25 * h_freq, 2.0), sfreq / 2 - h_freq)
    return line_freq < h_freq + transition


def filter_resample(raw: mne.io.BaseRaw, cfg: DictConfig) -> mne.io.BaseRaw:
    """Notch (if needed), band-pass, then resample continuous data (FIR before FFT resampling)."""
    picks = channel_picks(raw.info, ("meg", "eeg", "eog", "ecg"))
    sfreq = raw.info["sfreq"]
    if cfg.notch is True or (cfg.notch == "auto" and needs_notch(cfg.h_freq, cfg.line_freq, sfreq)):
        raw.notch_filter(
            np.arange(cfg.line_freq, sfreq / 2, cfg.line_freq), picks=picks, verbose="error"
        )
    raw.filter(cfg.l_freq, cfg.h_freq, picks=picks, verbose="error")
    return raw.resample(cfg.sfreq, verbose="error")


def make_epochs(
    raw: mne.io.BaseRaw, trials: pd.DataFrame, types: tuple[str, ...], cfg: DictConfig
) -> mne.Epochs:
    """Stimulus-locked epochs with the trial table as metadata; bad channels are kept marked."""
    return mne.Epochs(
        raw, events_array(trials, raw), {"stimulus": 1}, tmin=cfg.tmin, tmax=cfg.tmax,
        baseline=tuple(cfg.baseline), picks=channel_picks(raw.info, types), metadata=trials.reset_index(drop=True),
        preload=True, reject_by_annotation=False, verbose="error",
    )  # fmt: skip


def event_timing_error(epochs: mne.Epochs, first_samp: int) -> float:
    """Largest difference (s) between epoch event times and events.tsv onsets."""
    times = (epochs.events[:, 0] - first_samp) / epochs.info["sfreq"]
    return float(np.abs(times - epochs.metadata.onset.to_numpy()).max())


def flag_trials(epochs: mne.Epochs, modality: str, cfg: DictConfig) -> pd.DataFrame:
    """Peak-to-peak and variance statistics per trial over good channels; flags, no rejection."""
    flags = pd.DataFrame({"trial_id": epochs.metadata.trial_id.to_numpy()})
    reasons = [[] for _ in range(len(epochs))]
    for kind in MEG_TYPES if modality == "meg" else ("eeg",):
        picks = mne.pick_types(
            epochs.info, meg=kind if kind in MEG_TYPES else False, eeg=kind == "eeg", exclude="bads"
        )
        data = epochs.get_data(picks=picks)
        ptp = np.ptp(data, axis=2).max(1)
        variance_z = robust_z(np.log(data.var(2).mean(1)))
        flags[f"{kind}_ptp"] = ptp
        flags[f"{kind}_variance_z"] = variance_z
        for i in np.flatnonzero(ptp > cfg[kind]):
            reasons[i].append(f"{kind}_ptp")
        for i in np.flatnonzero(np.abs(variance_z) > cfg.variance_z):
            reasons[i].append(f"{kind}_variance")
    flags[f"valid_{modality}"] = [not r for r in reasons]
    flags[f"reason_{modality}"] = [";".join(r) for r in reasons]
    return flags


def assess_trials(
    trials: pd.DataFrame, epochs: dict[str, mne.Epochs], cfg: DictConfig
) -> pd.DataFrame:
    """Add per-modality validity, reasons, ocular statistics, and paired validity to trials."""
    out = trials.copy()
    for modality, modality_epochs in epochs.items():
        out = out.merge(flag_trials(modality_epochs, modality, cfg), on="trial_id", how="left")
        epoched = out.trial_id.isin(modality_epochs.metadata.trial_id)
        drop_log = pd.Series(modality_epochs.drop_log, index=trials.trial_id)
        out[f"valid_{modality}"] = (
            out[f"valid_{modality}"].astype("boolean").fillna(False).astype(bool)
        )
        out.loc[~epoched, f"reason_{modality}"] = [
            "not_epoched:" + ",".join(drop_log[t]) for t in out.trial_id[~epoched]
        ]
    if "filter_edge" in out:
        for modality in epochs:
            edge = out.filter_edge.to_numpy()
            out.loc[edge, f"valid_{modality}"] = False
            out.loc[edge, f"reason_{modality}"] = [
                ";".join(filter(None, [reason, "filter_edge"]))
                for reason in out.loc[edge, f"reason_{modality}"].fillna("")
            ]
    eog = next(iter(epochs.values()))
    eog_ptp = pd.Series(
        np.ptp(eog.get_data(picks="eog"), axis=2).max(1), index=eog.metadata.trial_id
    )
    out["eog_ptp"] = out.trial_id.map(eog_ptp)
    out["blink"] = out.eog_ptp > cfg.eog
    out["valid_pair"] = out[[f"valid_{m}" for m in epochs]].all(axis=1)
    return out


def preprocess_recording(subject: str, run: int, cfg: DictConfig, root: Path | None = None) -> dict:
    """Run the conventional pipeline on one recording; returns outputs and provenance."""
    p = cfg.preprocessing
    root = root or ds.bids_root(cfg)
    raw = ds.load_raw(subject, run, root).load_data()
    trials, extra_triggers = add_trigger_samples(
        trial_table(ds.load_events(subject, run, root)), raw
    )
    edge = highpass_edge(raw.info["sfreq"], p.l_freq, p.h_freq)
    trials = add_edge_flags(trials, raw.times[-1], edge, p.epochs)
    calibration, cross_talk = calibration_files(subject, run, root)

    channel_stats = pd.concat(
        [
            eeg_channel_stats(raw, p.bads),
            meg_channel_stats(raw, calibration, cross_talk, p.bads, p.maxwell),
        ],
        ignore_index=True,
    )
    bads = select_bads(channel_stats, p.bads)
    raw.info["bads"] = bads
    if p.maxwell.enabled:
        raw = maxwell_filter(raw, calibration, cross_talk, p.maxwell)
    rank = {k: int(v) for k, v in mne.compute_rank(raw, rank="info", verbose="error").items()}
    raw = filter_resample(raw, p)

    epochs_eeg = set_eeg_reference(make_epochs(raw, trials, EEG_PICKS, p.epochs), p.eeg_reference)
    epochs_meg = make_epochs(raw, trials, MEG_PICKS, p.epochs)
    if not epochs_eeg.metadata.trial_id.equals(epochs_meg.metadata.trial_id):
        raise RuntimeError("EEG and MEG epochs are not aligned")
    trials = assess_trials(trials, {"eeg": epochs_eeg, "meg": epochs_meg}, p.flags)

    provenance = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "dataset": {"id": cfg.dataset.id, "version": str(cfg.dataset.version)},
        "input": str(ds.bids_path(subject, run, root).fpath.relative_to(root)),
        "calibration": calibration.name,
        "cross_talk": cross_talk.name,
        "preprocessing": OmegaConf.to_container(p, resolve=True),
        "bads": bads,
        "filter_edge_s": edge,
        "sss_origin_m": sss_origin(raw.info, p.maxwell),
        "rank": rank,
        "sfreq": raw.info["sfreq"],
        "eeg_reference": p.eeg_reference,
        "event_timing_error_s": max(
            event_timing_error(e, raw.first_samp) for e in (epochs_eeg, epochs_meg)
        ),
        "extra_triggers": extra_triggers,
        "n_trials": len(trials),
        "n_valid": {k: int(trials[f"valid_{k}"].sum()) for k in ("eeg", "meg", "pair")},
        "versions": {
            "mne": mne.__version__,
            "mne_bids": mne_bids.__version__,
            "numpy": np.__version__,
        },
    }
    return {
        "raw": raw, "epochs_eeg": epochs_eeg, "epochs_meg": epochs_meg, "trials": trials,
        "channel_stats": channel_stats, "provenance": provenance,
    }  # fmt: skip


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() or None


def output_paths(cfg: DictConfig, subject: str, run: int) -> dict[str, Path]:
    subject = subject.removeprefix("sub-")
    folder = resolve_path(cfg.preprocessing.output) / f"sub-{subject}"
    stem = f"sub-{subject}_ses-{ds.SESSION}_task-{ds.TASK}_run-{int(run):02d}"
    return {
        "raw": folder / f"{stem}_desc-preproc_meg.fif",
        "epochs_eeg": folder / f"{stem}_desc-eeg_epo.fif",
        "epochs_meg": folder / f"{stem}_desc-meg_epo.fif",
        "trials": folder / f"{stem}_trials.tsv",
        "channel_stats": folder / f"{stem}_channels.tsv",
        "provenance": folder / f"{stem}_provenance.json",
    }


def save_outputs(result: dict, paths: dict[str, Path]) -> None:
    """Continuous raw keeps the recorded EEG reference; EEG epochs carry the configured one."""
    paths["raw"].parent.mkdir(parents=True, exist_ok=True)
    for key in ("raw", "epochs_eeg", "epochs_meg"):
        result[key].save(paths[key], overwrite=True, verbose="error")
    for key in ("trials", "channel_stats"):
        result[key].to_csv(paths[key], sep="\t", index=False, na_rep="n/a")
    paths["provenance"].write_text(json.dumps(result["provenance"], indent=2, default=str))
