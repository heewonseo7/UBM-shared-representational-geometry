"""UBM representations (pretrained and random models) and conventional features of one subject.

Usage: uv run scripts/extract.py --subject 01 [--runs 1 2] [ubm.random_seeds=[0] ...]
Runs whose files exist for every model are skipped. Run on a GPU node.
"""

import argparse
import sys

import torch

from ubm_cross_modal.config import load_config
from ubm_cross_modal.representations import (
    conventional_path,
    extract_conventional,
    extract_recording,
    load_encoders,
    model_names,
    ubm_path,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, help="e.g. 01")
    parser.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. key=value")
    args = parser.parse_args(argv)

    cfg = load_config(overrides=args.overrides)
    names = model_names(cfg)
    todo = [
        r for r in args.runs if not all(ubm_path(cfg, n, args.subject, r).exists() for n in names)
    ]
    if todo:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoders = {name: load_encoders(cfg, name, device) for name in names}
        for run in todo:
            print(f"sub-{args.subject} run-{run}: encoding", flush=True)
            extract_recording(cfg, args.subject, run, encoders, device)
    if len(args.runs) == 6 and not conventional_path(cfg, args.subject).exists():
        print(f"sub-{args.subject}: conventional features", flush=True)
        extract_conventional(cfg, args.subject)
    print(f"sub-{args.subject}: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
