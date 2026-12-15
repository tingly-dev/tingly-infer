#!/usr/bin/env bash
# Path A spike end to end (see README.md). Offline conversion uses Python;
# the run step is a CGO_ENABLED=0 Go binary calling mlx-c via purego.
#
#   script/mlxfn/run.sh <venv> <mlx model dir> <out dir> <libmlxc.so path> [--dry-run]
#
# <venv> must have mlx (mlx[cpu] on Linux) and mlx-lm; libmlxc must be built
# against the same MLX version (the .mlxfn format is not version-stable).
set -euo pipefail
VENV=$1 MODEL=$2 OUT=$3 LIB=$4 DRY=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
run() { echo "+ $*"; [ "$DRY" = "--dry-run" ] || "$@"; }
run mkdir -p "$OUT"
run "$VENV/bin/python" -I "$HERE/export_step.py" "$MODEL" "$OUT"
run "$VENV/bin/python" -I "$HERE/export_fixed.py" "$MODEL" "$OUT"
run "$VENV/bin/python" -I "$HERE/probe_shapeless.py" "$OUT"
run env CGO_ENABLED=0 go build -tags mlxspike -o "$OUT/mlxfn" "$HERE"
SITE='<venv site-packages>'
[ "$DRY" = "--dry-run" ] || SITE=$("$VENV/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
for mode in fixed concat; do
  run env LD_LIBRARY_PATH="$SITE/mlx/lib:$SITE/mlx_cpu.libs" "$OUT/mlxfn" -mode "$mode" \
    -tokenizer "$MODEL" -lib "$LIB" -dir "$OUT"
done
