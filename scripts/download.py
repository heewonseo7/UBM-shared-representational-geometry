"""Download OpenNeuro ds000117. Usage: uv run scripts/download.py --info | --subjects 01 02 | --all"""

import sys

from ubm_cross_modal.data.download import main

if __name__ == "__main__":
    sys.exit(main())
