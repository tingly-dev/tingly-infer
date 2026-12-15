#!/usr/bin/env bash
# Go-vs-Python logit parity for graphs exported without weights.
#
#   script/mlxexport/parity.sh <venv> <libmlxc.so> <work dir> <model dir>... [--dry-run]
#
# For each model directory: goinfer tokenizes a fixed prompt, reference.py runs
# stock mlx-lm with the real weights, mlxexport.py exports graphs from the
# safetensors headers (store-header) and from config.json alone
# (store-config), and the Go runner (CGO_ENABLED=0, mlx-c via purego) loads
# the model's own safetensors and compares logits. All models go into the same
# two stores, so models that share a key share one graph file.
set -euo pipefail
VENV=$1 LIB=$2 WORK=$3
shift 3
DRY= MODELS=()
for a in "$@"; do [ "$a" = "--dry-run" ] && DRY=1 || MODELS+=("$a"); done
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY="$VENV/bin/python -I"
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
SITE='<venv site-packages>'
[ -n "$DRY" ] || SITE=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="$SITE/mlx/lib:$SITE/mlx_cpu.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROMPT="The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is"

run mkdir -p "$WORK"
run env CGO_ENABLED=0 go -C "$ROOT" build -tags mlxspike -o "$WORK/runner" ./script/mlxexport/runner
run $PY "$HERE/mlxexport.py" --out "$WORK/store-header" --cap 256 --chunk 16 --device cpu "${MODELS[@]}"
run $PY "$HERE/mlxexport.py" --out "$WORK/store-config" --cap 256 --chunk 16 --device cpu --source config --dtype float16 "${MODELS[@]}"
for m in "${MODELS[@]}"; do
  ref="$WORK/ref-$(basename "$m")"
  ids='<ids>'
  [ -n "$DRY" ] || ids=$("$WORK/runner" -model "$m" -tokenize "$PROMPT")
  run $PY "$HERE/reference.py" "$m" --ids "$ids" --steps 15 --out "$ref"
  for s in header config; do
    run "$WORK/runner" -lib "$LIB" -store "$WORK/store-$s" -model "$m" -ref "$ref" -device cpu
  done
done
