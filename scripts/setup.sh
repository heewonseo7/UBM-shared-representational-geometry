#!/usr/bin/env bash
# Initialize the project: dependencies, directories, and (optionally) the ds000117 dataset.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

ok() { printf '✓ %s\n' "$1"; }
fail() { printf '✗ %s\n' "$1" >&2; exit 1; }

command -v uv >/dev/null 2>&1 \
  || fail "uv not found. Install it: https://docs.astral.sh/uv/getting-started/installation/"
ok "uv $(uv --version | awk '{print $2}') found"

uv sync || fail "uv sync failed"
ok "Dependencies installed"

uv run python -c "
from ubm_cross_modal.config import create_dirs, load_config, resolve_path
create_dirs(cfg := load_config())
print('  storage:', resolve_path(cfg.paths.storage))
" || fail "Could not create storage directories"
ok "Data, checkpoint, and results directories ready"

download() { uv run scripts/download.py "$@"; }

echo
download --info || fail "Could not fetch dataset details from OpenNeuro"
echo

if [[ ! -t 0 ]]; then
  echo "Non-interactive shell: skipping dataset download."
  choice=3
else
  echo "Download data now?"
  echo "  1) One subject (sub-01)"
  echo "  2) Full dataset"
  echo "  3) Skip"
  read -rp "Choice [1-3]: " choice
fi

case "$choice" in
  1) download --subjects 01 || fail "Dataset download failed (re-run to resume)"; ok "Dataset ready" ;;
  2) download --all || fail "Dataset download failed (re-run to resume)"; ok "Dataset ready" ;;
  *) echo "Skipped. Download later with:"
     echo "  uv run scripts/download.py --subjects 01   # or --all" ;;
esac

echo
ok "Setup complete. Model checkpoints are fetched on first use, not here."
