"""Layer-wise UBM representations of stimulus-locked windows, and conventional sensor features.

UBM inputs come from the raw recordings through the model's own (native) preprocessing,
independent of the conventional pipeline; only the conventional features read its epochs.
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from neuraltrain.pretrain import encoder as ubm_encoder
from omegaconf import DictConfig
from universal_brain import load_processor
from universal_brain.checkpoints import on_device, resolve

from ubm_cross_modal.config import resolve_path
from ubm_cross_modal.data import dataset as ds
from ubm_cross_modal.data.preprocessing import output_paths, trial_table

MODALITIES = ("eeg", "meg")
SFREQ = 200.0
CONVENTIONAL_PICKS = {"eeg": ["eeg"], "meg": ["mag", "grad"]}


def model_names(cfg: DictConfig) -> list[str]:
    return ["pretrained", *(f"random{seed}" for seed in cfg.ubm.random_seeds)]


def window_key(modality: str, duration: float) -> str:
    return f"{modality}_{duration:g}s"


def load_encoders(cfg: DictConfig, name: str, device: str = "cpu") -> dict:
    """The EEG and MEG encoders of one model, built together so that a random initialization
    gives both modalities the same transformer (only their input layers differ)."""
    checkpoint, _ = resolve(cfg.ubm.model)
    seed = None if name == "pretrained" else int(name.removeprefix("random"))
    model = ubm_encoder.load_pretrained_model(
        checkpoint, load_weights=seed is None, random_init_seed=seed or 0, modalities=MODALITIES
    )
    return {
        m: on_device(ubm_encoder.wrap_encoder(model, device=m), progress=False).to(device).eval()
        for m in MODALITIES
    }


POOLINGS = {  # data tokens (windows, channels, patches, dim), registers (windows, n, dim)
    "mean": lambda data, registers: data.mean((1, 2)),
    "time": lambda data, registers: data.mean(1).flatten(1),
    "channels": lambda data, registers: data.mean(2).flatten(1),
    "registers": lambda data, registers: registers.mean(1),
}


@torch.no_grad()
def encode_layers(encoder, inputs: dict[str, torch.Tensor], pooling: str = "mean") -> np.ndarray:
    """Pooled tokens after the input embedding (layer 0) and each transformer block:
    (windows, layers, features). "mean" (the representations of the experiments) averages the
    data tokens over channels and time patches and leaves the register tokens out; "time" keeps
    one channel average per patch, "channels" one patch average per channel, "registers"
    averages the register tokens. Tokens are ordered channel-major, then registers."""
    model = encoder.model
    blocks = list(model.encoder.layers.values())
    n_registers = model.config.n_register_tokens
    x = inputs["x"]
    n_patches = int(np.ceil(x.shape[-1] / encoder.time_patch_size))
    n_data = x.shape[1] * n_patches
    budget = max(1, ubm_encoder.NO_GRAD_BATCH_PATCHES // n_data)
    pooled: list[torch.Tensor] = []

    def pool(tokens: torch.Tensor) -> None:
        tokens = tokens[0].view(-1, n_data + n_registers, tokens.shape[-1]).float()  # all valid
        data = tokens[:, :n_data].view(len(tokens), x.shape[1], n_patches, -1)
        pooled.append(POOLINGS[pooling](data, tokens[:, n_data:]).cpu())

    hooks = [blocks[0].register_forward_pre_hook(lambda _, args: pool(args[0]))]
    hooks += [b.register_forward_hook(lambda _, __, out: pool(out)) for b in blocks]
    out = []
    try:
        for start in range(0, len(x), budget):
            pooled.clear()
            encoder(**{k: v[start : start + budget] for k, v in inputs.items()})
            out.append(torch.stack(pooled, 1))
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat(out).numpy()


def ubm_path(cfg: DictConfig, name: str, subject: str, run: int) -> Path:
    folder = resolve_path(cfg.ubm.output) / f"ubm-{cfg.ubm.model}" / name / f"sub-{subject}"
    return folder / f"sub-{subject}_run-{int(run):02d}.npz"


def recording_windows(subject: str, run: int, raw: mne.io.BaseRaw, duration: float):
    """Trials whose window of the longest duration fits in the recording."""
    trials = trial_table(ds.load_events(subject, run))
    return trials[trials.onset + duration <= raw.times[-1]].reset_index(drop=True)


def extract_recording(cfg: DictConfig, subject: str, run: int, encoders: dict, device: str) -> None:
    """Native UBM inputs of every stimulus window, encoded by every model; one file per model."""
    raw = ds.load_raw(subject, run)
    longest = max(cfg.ubm.durations)
    trials = recording_windows(subject, run, raw, longest)
    outputs = {name: {"trial_id": trials.trial_id.to_numpy(str)} for name in encoders}
    for modality in MODALITIES:
        processor = load_processor(cfg.ubm.model, device=modality)
        inputs = processor(raw, starts=trials.onset.tolist(), duration=longest)
        for duration in cfg.ubm.durations:
            window = {
                "x": inputs["x"][..., : int(round(duration * SFREQ))],
                "channel_positions": inputs["channel_positions"],
            }
            for name, model in encoders.items():
                key = window_key(modality, duration)
                outputs[name][key] = encode_layers(model[modality], window)
        del inputs
    for name, arrays in outputs.items():
        path = ubm_path(cfg, name, subject, run)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".tmp.npz"), **arrays)
        path.with_suffix(".tmp.npz").rename(path)
    if device == "cuda":
        torch.cuda.empty_cache()


def channels_path(cfg: DictConfig, subject: str) -> Path:
    return resolve_path(cfg.ubm.output) / f"ubm-{cfg.ubm.model}" / "channels" / f"sub-{subject}.npz"


def extract_channels(cfg: DictConfig, subject: str, trials: pd.DataFrame, encoders: dict) -> None:
    """Channel-kept read-out ("channels" pooling) of the main window of ``trials`` at the
    configured layers, for every model, as float16 arrays keyed "model|modality"."""
    layers, duration = list(cfg.analysis.channels.layers), cfg.analysis.main_duration
    arrays, ids = {}, []
    for run in range(1, 7):
        raw = ds.load_raw(subject, run)
        windows = trials[trials.run == run]
        ids.append(windows.trial_id.to_numpy(str))
        for modality in MODALITIES:
            processor = load_processor(cfg.ubm.model, device=modality)
            inputs = processor(raw, starts=windows.onset.tolist(), duration=duration)
            for name, model in encoders.items():
                x = encode_layers(model[modality], inputs, "channels")[:, layers]
                arrays.setdefault(f"{name}|{modality}", []).append(x.astype(np.float16))
    path = channels_path(cfg, subject)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.concatenate(v) for k, v in arrays.items()} | {"trial_id": np.concatenate(ids)}
    np.savez(path.with_suffix(".tmp.npz"), **arrays)
    path.with_suffix(".tmp.npz").rename(path)


def conventional_recording(cfg: DictConfig, subject: str, run: int) -> dict[str, np.ndarray]:
    """Time-binned sensor signals (trials, sensors x bins) of the conventional epochs; bad EEG
    channels are interpolated so that every run of a subject has the same sensors."""
    paths = output_paths(cfg, subject, run)
    out = {}
    for modality in MODALITIES:
        epochs = mne.read_epochs(paths[f"epochs_{modality}"], verbose="error")
        epochs.pick(CONVENTIONAL_PICKS[modality])
        if modality == "eeg" and epochs.info["bads"]:
            epochs.interpolate_bads(reset_bads=True, verbose="error")
        out["trial_id"] = epochs.metadata.trial_id.to_numpy(str)
        step = int(round(cfg.features.bin * epochs.info["sfreq"]))
        for duration in cfg.features.durations:
            data = epochs.get_data(tmin=0.0, tmax=duration - 1 / epochs.info["sfreq"])
            data = data[..., : data.shape[-1] // step * step]
            binned = data.reshape(*data.shape[:2], -1, step).mean(-1)
            out[window_key(modality, duration)] = binned.reshape(len(binned), -1)
    return out


def conventional_path(cfg: DictConfig, subject: str) -> Path:
    return resolve_path(cfg.ubm.output) / "conventional" / f"sub-{subject}.npz"


def extract_conventional(cfg: DictConfig, subject: str) -> None:
    runs = [conventional_recording(cfg, subject, run) for run in range(1, 7)]
    arrays = {key: np.concatenate([r[key] for r in runs]) for key in runs[0]}
    path = conventional_path(cfg, subject)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_ubm(cfg: DictConfig, name: str, subject: str) -> dict[str, np.ndarray]:
    """All windows of a subject's six runs for one model, keyed as in :func:`window_key`."""
    runs = [np.load(ubm_path(cfg, name, subject, run)) for run in range(1, 7)]
    return {key: np.concatenate([r[key] for r in runs]) for key in runs[0].files}


def load_conventional(cfg: DictConfig, subject: str) -> dict[str, np.ndarray]:
    with np.load(conventional_path(cfg, subject)) as arrays:
        return dict(arrays)


def load_trials(cfg: DictConfig, subject: str) -> pd.DataFrame:
    """The conventional trial tables of a subject, with each trial's next stimulus category."""
    paths = [output_paths(cfg, subject, run)["trials"] for run in range(1, 7)]
    trials = pd.concat([pd.read_csv(p, sep="\t", na_values="n/a") for p in paths])
    trials = trials.sort_values(["run", "onset"], ignore_index=True)
    trials["next_category"] = trials.groupby("run").category.shift(-1)
    trials["next_onset"] = trials.groupby("run").onset.shift(-1) - trials.onset
    trials["next_stimulus"] = trials.groupby("run").stimulus.shift(-1)
    return trials
