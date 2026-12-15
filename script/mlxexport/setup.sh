#!/usr/bin/env bash
# Create the pinned export environment (conversion time / CI only).
#
#   script/mlxexport/setup.sh <venv dir> [--oracle] [--dry-run]
#
# Needs uv (https://docs.astral.sh/uv/) and Python >= 3.12. Installs exactly
# requirements.lock with --no-deps and hash checking: mlx, the platform's
# backend wheel (mlx-cpu on Linux, mlx-metal on macOS), mlx-lm, numpy, tqdm.
# No torch, transformers or huggingface_hub.
#
# --oracle installs requirements-oracle.lock instead: the same packages plus
# tokenizers, which oracle.py uses to turn the prompt text into ids. Both
# locks are hash-verified; use --ids at generation time to avoid the larger
# environment.
set -euo pipefail
VENV=${1:?usage: setup.sh <venv dir> [--oracle] [--dry-run]}
shift
DRY= ORACLE=
for a in "$@"; do
  case $a in
    --dry-run) DRY=--dry-run ;;
    --oracle) ORACLE=1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
LOCK=$HERE/requirements.lock
if [ -n "$ORACLE" ]; then LOCK=$HERE/requirements-oracle.lock; fi
run() { echo "+ $*"; [ "$DRY" = "--dry-run" ] || "$@"; }
run uv venv -q -p "${PYTHON:-python3}" "$VENV"
run uv pip install -q -p "$VENV/bin/python" --no-deps --require-hashes -r "$LOCK"
