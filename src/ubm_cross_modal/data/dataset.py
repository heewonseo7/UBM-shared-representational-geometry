"""Discover and load the ds000117 MEG/EEG task recordings with MNE-BIDS."""

import json
from pathlib import Path

import mne
import pandas as pd
from mne_bids import BIDSPath, find_matching_paths, read_raw_bids
from omegaconf import DictConfig

from ubm_cross_modal.config import load_config, resolve_path

TASK = "facerecognition"
SESSION = "meg"
CATEGORIES = {"FF": "famous", "UF": "unfamiliar", "SF": "scrambled"}
REPETITIONS = {"Ini": "initial", "Imm": "immediate", "Del": "delayed"}
BUTTONS = {"btnL": "left", "btnR": "right"}


def bids_root(cfg: DictConfig | None = None) -> Path:
    return resolve_path((cfg or load_config()).dataset.root)


def bids_path(subject: str, run: int, root: Path | None = None) -> BIDSPath:
    return BIDSPath(
        subject=subject.removeprefix("sub-"),
        session=SESSION,
        task=TASK,
        run=f"{int(run):02d}",
        datatype="meg",
        suffix="meg",
        extension=".fif",
        root=root or bids_root(),
    )


def list_recordings(root: Path | None = None) -> pd.DataFrame:
    """One row per task recording: subject, run, file path and size."""
    paths = find_matching_paths(
        root or bids_root(),
        sessions=SESSION,
        tasks=TASK,
        suffixes="meg",
        extensions=".fif",
        datatypes="meg",
    )
    return pd.DataFrame(
        {
            "subject": p.subject,
            "run": int(p.run),
            "path": p.fpath,
            "size_mb": p.fpath.stat().st_size / 1e6,
        }
        for p in paths
    ).sort_values(["subject", "run"], ignore_index=True)


def list_subjects(root: Path | None = None) -> list[str]:
    return sorted(list_recordings(root).subject.unique())


def load_raw(subject: str, run: int, root: Path | None = None, **kwargs) -> mne.io.Raw:
    """Read one recording (MEG + EEG + auxiliary channels) lazily, with BIDS events and bads."""
    return read_raw_bids(bids_path(subject, run, root), verbose="error", **kwargs)


def load_events(subject: str, run: int, root: Path | None = None) -> pd.DataFrame:
    """The events.tsv of a recording with stimulus category, repetition, and identity parsed."""
    path = bids_path(subject, run, root).copy().update(suffix="events", extension=".tsv")
    events = pd.read_csv(path.fpath, sep="\t", na_values="n/a")
    trial_type = events.trial_type
    events["is_stimulus"] = trial_type.str[3:].isin(CATEGORIES)
    events["category"] = trial_type.str[3:].map(CATEGORIES)
    events["repetition"] = trial_type.str[:3].map(REPETITIONS)
    events["button"] = trial_type.map(BUTTONS)
    events["stimulus"] = events.stim_file.str.extract(r"(\w+)\.bmp$", expand=False)
    return events.assign(subject=subject.removeprefix("sub-"), run=int(run))


def load_channels(subject: str, run: int, root: Path | None = None) -> pd.DataFrame:
    path = bids_path(subject, run, root).copy().update(suffix="channels", extension=".tsv")
    return pd.read_csv(path.fpath, sep="\t", na_values="n/a")


def load_sidecar(subject: str, run: int, root: Path | None = None) -> dict:
    """The recording's _meg.json (sampling rate, duration, channel counts, empty-room)."""
    path = bids_path(subject, run, root).copy().update(extension=".json")
    return json.loads(path.fpath.read_text())
