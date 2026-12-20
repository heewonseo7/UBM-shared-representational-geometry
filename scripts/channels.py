"""Channel-kept UBM read-out of one subject: extraction (GPU) or within-modality decoding and
EEG/MEG CKA (CPU). Finished outputs are kept, so jobs resume.

Usage: uv run scripts/channels.py --subject 01 --stage extract|decode [--jobs 16] [key=value ...]
"""

import argparse
import sys

import pandas as pd
import torch

from ubm_cross_modal.config import load_config
from ubm_cross_modal.experiments import output_path, run_channels, run_cka_channels
from ubm_cross_modal.representations import (
    channels_path,
    extract_channels,
    load_encoders,
    model_names,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, help="e.g. 01")
    parser.add_argument("--stage", choices=["extract", "decode"], required=True)
    parser.add_argument("--jobs", type=int, default=1, help="parallel workers (decode)")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. key=value")
    args = parser.parse_args(argv)

    cfg = load_config(overrides=args.overrides)
    if args.stage == "extract" and not channels_path(cfg, args.subject).exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoders = {name: load_encoders(cfg, name, device) for name in model_names(cfg)}
        trials = pd.read_parquet(output_path(cfg, args.subject, "trials"))
        extract_channels(cfg, args.subject, trials, encoders)
    if args.stage == "decode":
        run_channels(cfg, args.subject, n_jobs=args.jobs)
        run_cka_channels(cfg, args.subject)
    print(f"sub-{args.subject} {args.stage}: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
