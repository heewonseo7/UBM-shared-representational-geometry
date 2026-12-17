"""Download Wakeman & Henson (2015), OpenNeuro ds000117, as BIDS (MRI session excluded)."""

import argparse
import shutil
import sys
from pathlib import Path

import openneuro
import requests
from omegaconf import DictConfig

from ubm_cross_modal.config import ROOT, load_config

GRAPHQL_URL = "https://openneuro.org/crn/graphql"
ROOT_PATTERNS = ["stimuli", "/*.json", "/*.tsv", "/README", "/CHANGES"]
EXCLUDE = ["sub-*/ses-mri"]
DISK_MARGIN = 2 * 1024**3


def dataset_from_config(cfg: DictConfig | None = None) -> tuple[str, str, Path]:
    """Return (OpenNeuro id, pinned version, absolute BIDS root)."""
    dataset = (cfg or load_config()).dataset
    root = Path(dataset.root)
    return dataset.id, str(dataset.version), root if root.is_absolute() else ROOT / root


def fetch_manifest(dataset_id: str, version: str) -> dict[str, int]:
    """Map each file in the pinned snapshot to its size in bytes."""
    query = (
        f'{{ snapshot(datasetId: "{dataset_id}", tag: "{version}") '
        "{ files(recursive: true) { filename size } } }"
    )
    response = requests.post(GRAPHQL_URL, json={"query": query}, timeout=120)
    response.raise_for_status()
    body = response.json()
    if body.get("errors") or not (body.get("data") or {}).get("snapshot"):
        raise RuntimeError(
            f"OpenNeuro query failed for {dataset_id} {version}: {body.get('errors')}"
        )
    return {f["filename"]: f["size"] for f in body["data"]["snapshot"]["files"] if f["size"]}


def all_subjects(manifest: dict[str, int]) -> list[str]:
    return sorted({p.split("/")[0] for p in manifest if p.startswith("sub-") and "/" in p})


def normalize_subjects(subjects: list[str]) -> list[str]:
    return [
        s if s.startswith("sub-") else f"sub-{int(s):02d}" if s.isdigit() else f"sub-{s}"
        for s in subjects
    ]


def select(manifest: dict[str, int], subjects: list[str]) -> dict[str, int]:
    """Files openneuro-py fetches for these subjects with ROOT_PATTERNS and EXCLUDE."""
    keep = set(subjects)

    def wanted(path: str) -> bool:
        parts = path.split("/")
        if any(p.startswith(".") for p in parts):
            return False
        if len(parts) == 1:
            return parts[0] in ("README", "CHANGES") or parts[0].endswith((".json", ".tsv"))
        if parts[0] == "stimuli":
            return True
        return parts[0] in keep and parts[1] != "ses-mri"

    return {p: s for p, s in manifest.items() if wanted(p)}


def missing_bytes(files: dict[str, int], root: Path) -> int:
    total = 0
    for path, size in files.items():
        local = root / path
        have = local.stat().st_size if local.is_file() else 0
        total += size - have if have <= size else size
    return total


def verify(files: dict[str, int], root: Path) -> list[str]:
    """Return files that are absent or whose size differs from the snapshot."""
    return [
        p for p, s in files.items() if not (root / p).is_file() or (root / p).stat().st_size != s
    ]


def fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def summarize(root: Path) -> str:
    subjects = sorted(p.name for p in root.glob("sub-*") if (p / "ses-meg").is_dir())
    runs = list(root.glob("sub-*/ses-meg/meg/*_task-facerecognition_*_meg.fif"))
    usage = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return (
        f"Subjects:   {len(subjects)} ({', '.join(subjects) or 'none'})\n"
        f"Recordings: {len(runs)} task runs (MEG+EEG .fif)\n"
        f"Disk usage: {fmt(usage)}\n"
        f"Location:   {root}"
    )


def download(subjects: list[str] | None = None, cfg: DictConfig | None = None) -> Path:
    """Download selected subjects (all if None), skipping complete files and resuming partial ones."""
    dataset_id, version, root = dataset_from_config(cfg)
    manifest = fetch_manifest(dataset_id, version)
    available = all_subjects(manifest)
    subjects = available if subjects is None else normalize_subjects(subjects)
    unknown = sorted(set(subjects) - set(available))
    if unknown:
        raise ValueError(f"Unknown subjects: {', '.join(unknown)}")

    files = select(manifest, subjects)
    root.mkdir(parents=True, exist_ok=True)
    need = missing_bytes(files, root)
    free = shutil.disk_usage(root).free
    print(
        f"Selected {len(files)} files ({fmt(sum(files.values()))}); {fmt(need)} left to download."
    )
    if need == 0 and not verify(files, root):
        print("✓ All requested files already present.")
        return root
    if need + DISK_MARGIN > free:
        raise RuntimeError(
            f"Not enough disk space: need {fmt(need)} + {fmt(DISK_MARGIN)} margin, "
            f"{fmt(free)} free at {root}."
        )

    openneuro.download(
        dataset=dataset_id,
        tag=version,
        target_dir=root,
        include=subjects + ROOT_PATTERNS,
        exclude=EXCLUDE,
    )

    bad = verify(files, root)
    if bad:
        raise RuntimeError(
            f"{len(bad)} files missing or incomplete, e.g. {bad[:3]}. Re-run to resume."
        )
    print(f"✓ Verified {len(files)} files against snapshot {version}.")
    return root


def info(cfg: DictConfig | None = None) -> None:
    dataset_id, version, root = dataset_from_config(cfg)
    manifest = fetch_manifest(dataset_id, version)
    subjects = all_subjects(manifest)
    participants = [s for s in subjects if s != "sub-emptyroom"]
    one = select(manifest, participants[:1])
    full = select(manifest, subjects)
    root.mkdir(parents=True, exist_ok=True)
    print(
        f"Dataset:  Wakeman & Henson (2015) multi-subject EEG/MEG, {dataset_id} v{version}\n"
        f"Source:   https://openneuro.org/datasets/{dataset_id}/versions/{version}\n"
        f"Target:   {root}\n"
        f"Size:     one subject ~{fmt(sum(one.values()))}, "
        f"full dataset ~{fmt(sum(full.values()))} ({len(participants)} subjects + empty-room; MRI excluded)\n"
        f"Free:     {fmt(shutil.disk_usage(root).free)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--info", action="store_true", help="show dataset details and sizes")
    group.add_argument("--subjects", nargs="+", metavar="ID", help="e.g. 01 02 or sub-01")
    group.add_argument("--all", action="store_true", help="all subjects plus empty-room")
    group.add_argument("--summary", action="store_true", help="summarize local data")
    args = parser.parse_args(argv)

    try:
        if args.info:
            info()
        elif args.summary:
            print(summarize(dataset_from_config()[2]))
        else:
            print(summarize(download(None if args.all else args.subjects)))
    except Exception as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    return 0
