"""Decoding (experiments 1-5), motor control (6), RSA (7) and CKA of one subject from the
cached representations; outputs that exist are kept, so interrupted jobs resume.

Usage: uv run scripts/analyze.py --subject 01 [--jobs 16] [key=value ...]
"""

import argparse
import sys

from ubm_cross_modal.config import load_config
from ubm_cross_modal.experiments import run_subject


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, help="e.g. 01")
    parser.add_argument("--jobs", type=int, default=1, help="parallel workers")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. key=value")
    args = parser.parse_args(argv)

    run_subject(load_config(overrides=args.overrides), args.subject, n_jobs=args.jobs)
    print(f"sub-{args.subject}: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
