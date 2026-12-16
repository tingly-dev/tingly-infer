#!/usr/bin/env bash
# Cross-platform build and vet matrix for Tingly Infer.
#
#   script/check/platforms.sh [--no-test]
#
# Compatibility wrapper: the matrix lives in `go run ./script/check build`, the
# same code path as `task build:matrix` and CI, so this script only translates
# the old flags. TARGETS overrides the target list (space separated).
#
#   script/check/platforms.sh            # matrix + host test suite
#   script/check/platforms.sh --no-test  # matrix only (build:matrix behaviour)
set -Eeuo pipefail

SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")
ROOT=$(cd "$(dirname "$SELF")/../.." && pwd)
cd "$ROOT"

tests=1
for arg in "$@"; do
  case $arg in
    --no-test) tests=0 ;;
    -h|--help) exec go run ./script/check --help ;;
    *) echo "platforms.sh: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

args=(build)
if [ "$tests" = 1 ]; then
  args+=(--tests)
fi
if [ -n "${TARGETS:-}" ]; then
  args+=(--targets "$TARGETS")
fi
exec go run ./script/check "${args[@]}"
