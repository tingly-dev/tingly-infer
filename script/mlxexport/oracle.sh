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
if [ -n "$CACHE" ]; then
  if [ -n "$DRY" ]; then
    export HF_HUB_CACHE=$CACHE
  else
    mkdir -p "$CACHE"
    export HF_HUB_CACHE=$(cd "$CACHE" && pwd)
  fi
fi
if [ ${#MODELS[@]} -eq 0 ] && [ -z "$LIST" ]; then
  LIST=$HERE/oracle-models.txt
fi
# Bash 3.2 (macOS) errors on an empty array under `set -u`, so build the
# argument list explicitly. It is never empty: MODELS or LIST is set above.
MODEL_ARGS=()
if [ -n "$LIST" ]; then MODEL_ARGS+=(--list "$LIST"); fi
if [ ${#MODELS[@]} -gt 0 ]; then MODEL_ARGS+=("${MODELS[@]}"); fi
if [ -n "$DRY" ]; then
  case $WORK in /*) ;; *) WORK=$PWD/$WORK ;; esac  # no mkdir in a dry run
else
  mkdir -p "$WORK"
  WORK=$(cd "$WORK" && pwd)
fi
PY="$VENV/bin/python -I"
SITE=
if [ -x "$VENV/bin/python" ]; then
  SITE=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  export LD_LIBRARY_PATH="$SITE/mlx/lib:$SITE/mlx_cpu.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Dry run: print the per-model plan for real (cache hit or download size, no
# downloads) and echo the commands that would follow.
if [ -n "$DRY" ]; then
  if [ -n "$SITE" ]; then
    $PY "$HERE/oracle.py" --out "$WORK/refs" --steps "$STEPS" --device "$DEVICE" --dry-run \
      "${MODEL_ARGS[@]}"
  else
    echo "(venv is not set up yet; skipping the per-model plan)"
  fi
  echo "+ env CGO_ENABLED=0 go -C $ROOT build -tags mlxspike -o $WORK/runner ./script/mlxexport/runner"
  echo "+ $PY $HERE/mlxexport.py --out $WORK/store --cap $CAP --chunk $CHUNK --device $DEVICE ${MODEL_ARGS[*]}"
  echo "+ $PY $HERE/oracle.py --out $WORK/refs --steps $STEPS --device $DEVICE ${MODEL_ARGS[*]}"
  echo "+ MLX_LIB=$LIB MLX_ORACLE_STORE=$WORK/store MLX_ORACLE_REFS=$WORK/refs go test -tags mlxspike ./script/mlxexport/runner -run TestOracle -v"
  exit 0
fi
: "${SITE:?$VENV/bin/python is missing; run script/mlxexport/setup.sh first}"

env CGO_ENABLED=0 go -C "$ROOT" build -tags mlxspike -o "$WORK/runner" ./script/mlxexport/runner
$PY "$HERE/mlxexport.py" --out "$WORK/store" --cap "$CAP" --chunk "$CHUNK" --device "$DEVICE" \
  "${MODEL_ARGS[@]}"
$PY "$HERE/oracle.py" --out "$WORK/refs" --steps "$STEPS" --device "$DEVICE" \
  "${MODEL_ARGS[@]}"
MLX_LIB=$LIB MLX_ORACLE_STORE="$WORK/store" MLX_ORACLE_REFS="$WORK/refs" MLX_ORACLE_DEVICE="$DEVICE" \
  env CGO_ENABLED=0 go -C "$ROOT" test -tags mlxspike -count=1 -v ./script/mlxexport/runner -run TestOracle
