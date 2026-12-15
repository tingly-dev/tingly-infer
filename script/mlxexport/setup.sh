#!/usr/bin/env bash
# Create the pinned export environment (conversion time / CI only).
#
#   script/mlxexport/setup.sh <venv dir> [--dry-run]
#
# Needs uv (https://docs.astral.sh/uv/) and Python >= 3.12. Installs exactly
# requirements.lock with --no-deps and hash checking: mlx, the platform's
# backend wheel (mlx-cpu on Linux, mlx-metal on macOS), mlx-lm, numpy, tqdm.
# No torch, transformers or huggingface_hub.
set -euo pipefail
VENV=$1 DRY=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
run() { echo "+ $*"; [ "$DRY" = "--dry-run" ] || "$@"; }
run uv venv -q -p "${PYTHON:-python3}" "$VENV"
run uv pip install -q -p "$VENV/bin/python" --no-deps --require-hashes -r "$HERE/requirements.lock"
