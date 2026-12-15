#!/usr/bin/env bash
# Capture mlx-lm references and check the Go graph runner against them.
#
#   script/mlxexport/oracle.sh <venv> <libmlxc> <work dir> [options] [MODEL...]
#
# Options: --list FILE (one model per line, # comments), --steps N (decode
# steps, default 15), --cap N / --chunk N (graph buckets, defaults 256 / 16),
# --device cpu|gpu, --cache DIR (also exported as HF_HUB_CACHE), --dry-run.
# With no MODEL and no --list, script/mlxexport/oracle-models.txt is used.
#
# For each model the exporter traces graphs from the safetensors headers
# (no weight download), oracle.py loads the real weights once through mlx-lm
# and writes a compact reference (HF cache first), and the Go test
# (CGO_ENABLED=0, mlx-c via purego) runs the exported graphs against those
# references: exact pass first, then a deliberately perturbed step that must
# fail. Everything lands in <work dir>/{store,refs}.
set -euo pipefail
VENV=${1:?usage: oracle.sh <venv> <libmlxc> <work dir> [options] [MODEL...]}
LIB=${2:?missing libmlxc}
WORK=${3:?missing work dir}
shift 3
DRY= MODELS=() LIST= STEPS=15 CAP=256 CHUNK=16 DEVICE=cpu CACHE=
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --list) LIST=$2; shift ;;
    --steps) STEPS=$2; shift ;;
    --cap) CAP=$2; shift ;;
    --chunk) CHUNK=$2; shift ;;
    --device) DEVICE=$2; shift ;;
    --cache) CACHE=$2; shift ;;
    *) MODELS+=("$1") ;;
  esac
  shift
done
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
if [ -n "$CACHE" ]; then
  mkdir -p "$CACHE"
  export HF_HUB_CACHE=$(cd "$CACHE" && pwd)
fi
if [ ${#MODELS[@]} -eq 0 ] && [ -z "$LIST" ]; then
  LIST=$HERE/oracle-models.txt
fi
PY="$VENV/bin/python -I"
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
SITE=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="$SITE/mlx/lib:$SITE/mlx_cpu.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Dry runs still print the per-model plan (cache hit or download size) and
# write nothing.
if [ -n "$DRY" ]; then
  run $PY "$HERE/oracle.py" --out "$WORK/refs" --steps "$STEPS" --dry-run \
    ${LIST:+--list "$LIST"} "${MODELS[@]}"
  run env CGO_ENABLED=0 go -C "$ROOT" build -tags mlxspike -o "$WORK/runner" ./script/mlxexport/runner
  run $PY "$HERE/mlxexport.py" --out "$WORK/store" --cap "$CAP" --chunk "$CHUNK" --device "$DEVICE" \
    ${LIST:+--list "$LIST"} "${MODELS[@]}"
  run $PY "$HERE/oracle.py" --out "$WORK/refs" --steps "$STEPS" \
    ${LIST:+--list "$LIST"} "${MODELS[@]}"
  echo "+ MLX_LIB=$LIB MLX_ORACLE_STORE=$WORK/store MLX_ORACLE_REFS=$WORK/refs go test -tags mlxspike ./script/mlxexport/runner -run TestOracle -v"
  exit 0
fi

env CGO_ENABLED=0 go -C "$ROOT" build -tags mlxspike -o "$WORK/runner" ./script/mlxexport/runner
$PY "$HERE/mlxexport.py" --out "$WORK/store" --cap "$CAP" --chunk "$CHUNK" --device "$DEVICE" \
  ${LIST:+--list "$LIST"} "${MODELS[@]}"
$PY "$HERE/oracle.py" --out "$WORK/refs" --steps "$STEPS" \
  ${LIST:+--list "$LIST"} "${MODELS[@]}"
MLX_LIB=$LIB MLX_ORACLE_STORE="$WORK/store" MLX_ORACLE_REFS="$WORK/refs" MLX_ORACLE_DEVICE="$DEVICE" \
  env CGO_ENABLED=0 go -C "$ROOT" test -tags mlxspike -count=1 -v ./script/mlxexport/runner -run TestOracle
