#!/usr/bin/env bash
# Build the pinned MLX runtime pair on an Apple Silicon Mac and write the
# libmlxc release archive plus its SHA-256, so script/mlx/assets.go can pin it.
#
#   script/mlxrt/package.sh [out dir]       # default dist
#
# libmlx.dylib and mlx.metallib are not in this archive: they come from the
# pinned mlx-metal wheel and the installer takes them from there. The archive
# only carries the half that has no official prebuilt binary, libmlxc.dylib.
#
# Needs macOS arm64, CMake, Xcode command line tools, git and uv. Pass
# MLX_VENV=<venv with mlx==0.32.5> to skip the venv setup, or
# MLX_LIBC=<libmlxc.dylib> to package an existing build.
set -euo pipefail

OUT=${1:-dist}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
cd "$HERE"

ARGS=()
if [ -n "${MLX_VENV:-}" ]; then
  ARGS+=(-venv "$MLX_VENV")
fi
if [ -n "${MLX_LIBC:-}" ]; then
  ARGS+=(-mlxc "$MLX_LIBC")
fi

# macOS ships bash 3.2, where "${ARGS[@]}" on an empty array is an unbound
# variable under set -u; ${ARGS[@]+...} guards it.
CGO_ENABLED=0 go run ./script/mlx -package "$OUT" ${ARGS[@]+"${ARGS[@]}"}
