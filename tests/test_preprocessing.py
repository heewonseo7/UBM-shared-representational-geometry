import mne
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from ubm_cross_modal.config import load_config
from ubm_cross_modal.data import dataset as ds
from ubm_cross_modal.data import preprocessing as pp

SFREQ = 1100.0
N_EEG = 16
TRIGGER_LAG = 37


@pytest.fixture
def cfg():
    return load_config(overrides=["preprocessing.l_freq=1.0"]).preprocessing


def make_events(onsets, press_delays, subject="01", run=1):
    """events.tsv rows as returned by dataset.load_events: stimuli and button presses."""
    rows = []
    for i, (onset, delay) in enumerate(zip(onsets, press_delays, strict=True)):
        trial_type, value = [("IniFF", 5), ("ImmFF", 6), ("IniSF", 17)][i % 3]
        rows.append(
            {
                "onset": onset,
                "trial_type": trial_type,
                "value": value,
                "stim_file": f"meg/f{i:03d}.bmp",
            }
        )
        for d in np.atleast_1d(delay) if delay is not None else []:
            rows.append(
                {"onset": onset + d, "trial_type": "btnL", "value": 256, "stim_file": np.nan}
            )
    events = pd.DataFrame(rows).assign(duration=0.0)
    events["sample"] = np.round(events.onset * SFREQ).astype(int)
    tt = events.trial_type
    events["is_stimulus"] = tt.str[3:].isin(ds.CATEGORIES)
    events["category"] = tt.str[3:].map(ds.CATEGORIES)
    events["repetition"] = tt.str[:3].map(ds.REPETITIONS)
    events["button"] = tt.map(ds.BUTTONS)
    events["stimulus"] = events.stim_file.str.extract(r"(\w+)\.bmp$", expand=False)
    return events.assign(subject=subject, run=run).sample(frac=1, random_state=0)


def make_raw(trials, n_seconds=40.0, first_samp=5000, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"EEG{i:03d}" for i in range(1, N_EEG + 1)]
    names += ["MEG0111", "MEG0112", "MEG0113", "EOG061", "ECG063", "STI101"]
    types = ["eeg"] * N_EEG + ["mag", "grad", "grad", "eog", "ecg", "stim"]
    scales = [5e-6] * N_EEG + [1e-13, 1e-12, 1e-12, 2e-5, 1e-4, 0]
    info = mne.create_info(names, SFREQ, types)
    for ch in info["chs"][:N_EEG]:
        ch["loc"][:3] = rng.normal(size=3) * 0.05
    data = rng.normal(size=(len(names), int(n_seconds * SFREQ))) * np.array(scales)[:, None]
    for sample, value in zip(trials["sample"] - TRIGGER_LAG, trials.value, strict=True):
        data[-1, sample : sample + 100] = value
    data[-1, trials["sample"].iloc[0] : trials["sample"].iloc[0] + 30] += 256  # overlapping press
    return mne.io.RawArray(data, info, first_samp=first_samp, verbose="error")


@pytest.fixture
def trials():
    onsets = [2.0, 5.1, 8.3, 11.4, 14.6, 17.9, 39.5]
    delays = [0.7, None, [0.6, 0.9], 0.8, 0.65, 0.7, None]
    return pp.trial_table(make_events(onsets, delays))


def test_trial_table_ids_order_and_responses(trials):
    assert trials.trial_id.tolist()[:2] == ["sub-01_run-01_trial-001", "sub-01_run-01_trial-002"]
    assert trials.trial_id.is_unique and trials.onset.is_monotonic_increasing
    assert trials.trial.tolist() == list(range(1, 8))
    assert trials.rt.iloc[0] == pytest.approx(0.7)
    assert np.isnan(trials.rt.iloc[1]) and trials.n_presses.iloc[1] == 0
    assert trials.n_presses.iloc[2] == 2 and trials.rt.iloc[2] == pytest.approx(0.6)
    assert set(trials.category) <= set(ds.CATEGORIES.values())


def test_trigger_samples_match_with_masked_buttons(trials):
    out, extra = pp.add_trigger_samples(trials, make_raw(trials))
    assert (out["sample"] - out.trigger_sample == TRIGGER_LAG).all()
    assert out.trigger_lag_ms.iloc[0] == pytest.approx(TRIGGER_LAG / SFREQ * 1e3)
    assert extra == []


def test_trigger_glitches_are_skipped_and_reported(trials):
    raw = make_raw(trials)
    stim = raw._data[-1]
    onset = trials["sample"].iloc[1] - TRIGGER_LAG
    stim[onset + 100 : onset + 103] = 5  # offset glitch: code passes through another trial value
    onset = trials["sample"].iloc[3] - TRIGGER_LAG
    stim[onset - 1] = trials.value.iloc[3] - 1  # onset glitch one sample early
    out, extra = pp.add_trigger_samples(trials, raw)
    assert (out["sample"] - out.trigger_sample == TRIGGER_LAG).all()
    assert extra == [{"sample": trials["sample"].iloc[1] - TRIGGER_LAG + 100, "value": 5}]


def test_missing_trigger_raises(trials):
    raw = make_raw(trials)
    onset = trials["sample"].iloc[2] - TRIGGER_LAG
    raw._data[-1, onset : onset + 100] = 0
    with pytest.raises(ValueError, match="no STI101 trigger"):
        pp.add_trigger_samples(trials, raw)


def test_resampled_epochs_keep_timing_alignment_and_shape(trials, cfg):
    raw = pp.filter_resample(make_raw(trials), cfg)
    assert raw.info["sfreq"] == cfg.sfreq
    events = pp.events_array(trials, raw)
    assert (
        np.abs((events[:, 0] - raw.first_samp) / cfg.sfreq - trials.onset).max() <= 0.5 / cfg.sfreq
    )

    eeg = pp.make_epochs(raw, trials, pp.EEG_PICKS, cfg.epochs)
    meg = pp.make_epochs(raw, trials, pp.MEG_PICKS, cfg.epochs)
    n_times = round((cfg.epochs.tmax - cfg.epochs.tmin) * cfg.sfreq) + 1
    assert eeg.get_data().shape == (
        len(trials) - 1,
        N_EEG + 2,
        n_times,
    )  # last trial runs past the end
    assert meg.get_data().shape == (len(trials) - 1, 3 + 2, n_times)
    assert eeg.metadata.trial_id.equals(meg.metadata.trial_id)
    np.testing.assert_array_equal(eeg.events[:, 0], meg.events[:, 0])
    assert pp.event_timing_error(eeg, raw.first_samp) <= 0.5 / cfg.sfreq


def test_rejection_bookkeeping_keeps_every_trial(trials, cfg):
    raw = pp.filter_resample(make_raw(trials), cfg)
    eeg = pp.make_epochs(raw, trials, pp.EEG_PICKS, cfg.epochs)
    meg = pp.make_epochs(raw, trials, pp.MEG_PICKS, cfg.epochs)
    eeg._data[1, 0, 50] += 1e-3
    out = pp.assess_trials(trials, {"eeg": eeg, "meg": meg}, cfg.flags)

    assert out.trial_id.tolist() == trials.trial_id.tolist()
    assert not out.valid_eeg.iloc[1] and "eeg_ptp" in out.reason_eeg.iloc[1]
    assert out.valid_meg.iloc[1] and not out.valid_pair.iloc[1]
    assert not out.valid_pair.iloc[-1] and out.reason_eeg.iloc[-1].startswith("not_epoched")
    assert out.valid_pair.sum() == (out.valid_eeg & out.valid_meg).sum()


def test_bad_channels_kept_and_excluded_from_average(trials, cfg):
    raw = make_raw(trials)
    raw.info["bads"] = ["EEG002"]
    epochs = pp.make_epochs(raw, trials, pp.EEG_PICKS, cfg.epochs)
    assert "EEG002" in epochs.ch_names and epochs.info["bads"] == ["EEG002"]
    pp.set_eeg_reference(epochs, "average")
    good = mne.pick_types(epochs.info, eeg=True, exclude="bads")
    assert np.abs(epochs.get_data(picks=good).mean(1)).max() < 1e-12
    with pytest.raises(ValueError):
        pp.set_eeg_reference(epochs, "mastoids")


def test_eeg_channel_stats_flags_flat_and_noisy(trials, cfg):
    raw = make_raw(trials)
    raw._data[2] *= 1e-3
    raw._data[3] *= 30
    stats = pp.eeg_channel_stats(raw, cfg.bads).set_index("channel")
    assert "flat" in stats.reasons["EEG003"]
    assert "noisy" in stats.reasons["EEG004"]
    assert stats.candidate.sum() <= 4


def test_preprocessing_config_and_notch_rule():
    cfg = load_config(overrides=["preprocessing.maxwell.enabled=false", "preprocessing.sfreq=250"])
    p = cfg.preprocessing
    assert not p.maxwell.enabled and p.sfreq == 250
    assert p.eeg_reference in ("original", "average") and p.epochs.baseline[1] == 0.0
    assert not pp.needs_notch(40.0, 50.0, 1100.0)
    assert pp.needs_notch(75.0, 50.0, 1100.0) and pp.needs_notch(None, 50.0, 1100.0)


def test_output_paths_use_configured_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("UBM_STORAGE", str(tmp_path))
    paths = pp.output_paths(load_config(), "sub-01", 1)
    assert all(
        p.is_relative_to(tmp_path / "data/processed/conventional/sub-01") for p in paths.values()
    )
    assert paths["epochs_eeg"].name.endswith("_epo.fif") and paths["raw"].name.endswith("_meg.fif")


def test_sss_origin_fixed_or_fit_to_eeg_electrodes(trials):
    cfg = load_config().preprocessing.maxwell
    raw = make_raw(trials)
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(N_EEG, 3))
    directions[:, 2] = np.abs(directions[:, 2])
    centre = np.array([0.004, 0.006, 0.042])
    positions = centre + 0.09 * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    montage = mne.channels.make_dig_montage(
        dict(zip(raw.ch_names[:N_EEG], positions, strict=True)),
        nasion=[0, 0.1, 0], lpa=[-0.08, 0, 0], rpa=[0.08, 0, 0], coord_frame="head",
    )  # fmt: skip
    raw.set_montage(montage, on_missing="ignore")
    np.testing.assert_allclose(pp.sss_origin(raw.info, cfg), centre, atol=1e-3)
    fixed = OmegaConf.merge(cfg, {"origin": [0.0, 0.0, 0.04]})
    assert pp.sss_origin(raw.info, fixed) == (0.0, 0.0, 0.04)


def test_filter_edge_trials_are_invalid_in_both_modalities(trials, cfg):
    assert pp.highpass_edge(SFREQ, 0.1, 40.0) == pytest.approx(16.5, abs=0.1)
    assert pp.highpass_edge(SFREQ, None, 40.0) == 0.0
    flagged = pp.add_edge_flags(trials, duration=20.0, edge=3.0, epochs_cfg=cfg.epochs)
    assert flagged.filter_edge.tolist() == [True, False, False, False, False, True, True]

    raw = pp.filter_resample(make_raw(trials), cfg)
    epochs = {
        m: pp.make_epochs(raw, flagged, picks, cfg.epochs)
        for m, picks in [("eeg", pp.EEG_PICKS), ("meg", pp.MEG_PICKS)]
    }
    out = pp.assess_trials(flagged, epochs, cfg.flags)
    for m in ("eeg", "meg"):
        assert not out[f"valid_{m}"][flagged.filter_edge].any()
        assert out[f"reason_{m}"][flagged.filter_edge].str.contains("filter_edge").all()
    assert out.valid_pair.tolist() == [False, True, True, True, True, False, False]
