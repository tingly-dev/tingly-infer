#!/usr/bin/env bash
# Build the pinned mlx-c shared library used by mlx.
#
#   script/mlxrt/build.sh <venv> <out dir> [--dry-run]
#
# The venv must contain MLX 0.33.0 (the version mlx is
# pinned to): `uv pip install "mlx[cpu]==0.33.0"` on Linux, or
# `uv pip install "mlx==0.33.0"` on macOS. mlx-c is built against that wheel's
# prebuilt MLX, so MLX itself is not compiled. Nothing is installed system
# wide; the library lands in <out dir>.
#
# Pin: mlx-c commit 3a68346 (see MLXVersion/MlxCCommit in the Go package),
# plus patches/mlx-c-0.33.0.patch, the MLX 0.33.0 compatibility change from
# mlx-c PR #150 (not merged upstream yet). Drop the patch when mlx-c main
# supports MLX 0.33.0.
set -euo pipefail

VENV=${1:?usage: build.sh <venv> <out dir> [--dry-run]}
OUT=${2:?usage: build.sh <venv> <out dir> [--dry-run]}
DRY=${3:-}
COMMIT=3a6834635226a4c3d72135ade8a5cbc8fd2cfd76
HERE=$(cd "$(dirname "$0")" && pwd)

run() { echo "+ $*"; [ "$DRY" = "--dry-run" ] || "$@"; }

PY="$VENV/bin/python"
[ -x "$PY" ] || { echo "no python at $PY" >&2; exit 1; }
SITE=$($PY -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
MLX_DIR="$SITE/mlx/share/cmake/MLX"
[ -d "$MLX_DIR" ] || { echo "no MLX CMake package at $MLX_DIR" >&2; exit 1; }

VER=$($PY -I -c 'import mlx.core as mx; print(mx.__version__)')
[ "$VER" = "0.33.0" ] || { echo "mlx $VER in $VENV, want 0.33.0" >&2; exit 1; }

SRC="$OUT/mlx-c"
if [ ! -d "$SRC/.git" ]; then
  run git clone https://github.com/ml-explore/mlx-c "$SRC"
fi
run git -C "$SRC" checkout --force "$COMMIT"
PATCH="$HERE/patches/mlx-c-$VER.patch"
[ -f "$PATCH" ] || { echo "missing mlx-c patch $PATCH" >&2; exit 1; }
run git -C "$SRC" apply "$PATCH"

# Ninja is faster but optional; macOS does not ship it by default.
GEN=()
if command -v ninja >/dev/null 2>&1; then
  GEN=(-G Ninja)
else
  echo "ninja not found; using the default CMake generator" >&2
fi
run cmake -S "$SRC" -B "$OUT/build" ${GEN[@]+"${GEN[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DMLX_C_BUILD_EXAMPLES=OFF \
  -DMLX_C_USE_SYSTEM_MLX=ON \
  -DMLX_DIR="$MLX_DIR"
JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
run cmake --build "$OUT/build" -j "$JOBS"

if [ "$DRY" != "--dry-run" ]; then
  LIB=$(ls "$OUT"/build/libmlxc.so "$OUT"/build/libmlxc.dylib 2>/dev/null | head -1 || true)
  [ -n "$LIB" ] || { echo "build produced no libmlxc" >&2; exit 1; }
  cp "$LIB" "$OUT/$(basename "$LIB")"
  echo "MLX_LIB=$OUT/$(basename "$LIB")"
fi
