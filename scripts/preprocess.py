"""Conventional preprocessing of one recording into <paths.processed>/conventional.

Usage: uv run scripts/preprocess.py --subject 01 --run 1 [preprocessing.eeg_reference=original ...]
Run on a compute node (loads ~2 GB per recording; Maxwell filtering takes minutes).
"""

import argparse
import sys

from ubm_cross_modal.config import load_config
from ubm_cross_modal.data.preprocessing import output_paths, preprocess_recording, save_outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, help="e.g. 01")
    parser.add_argument("--run", type=int, required=True, help="e.g. 1")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. key=value")
    args = parser.parse_args(argv)

    cfg = load_config(overrides=args.overrides)
    result = preprocess_recording(args.subject, args.run, cfg)
    paths = output_paths(cfg, args.subject, args.run)
    save_outputs(result, paths)

    provenance = result["provenance"]
    print(f"bads: {provenance['bads']}; rank: {provenance['rank']}")
    print(f"valid trials of {provenance['n_trials']}: {provenance['n_valid']}")
    print("\n".join(str(path) for path in paths.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
