#!/usr/bin/env bash
# Cross-platform build and vet matrix for Tingly Infer.
#
#   script/check/platforms.sh [--no-test]
#
# Cross-compiles every main package (./cmd/..., ./script/...) and vets ./...
# for linux/amd64, linux/arm64, darwin/arm64 and windows/amd64 with
# CGO_ENABLED=0. The spike column vets the mlxspike-tagged code, which only
# builds where purego provides Dlopen (darwin, the BSDs and Linux). Unless
# --no-test is given, the host test suite and a compile-only mlxspike test
# run follow. TARGETS overrides the target list (space separated).
#
# Every check keeps its output; the first failure prints that output in full
# and exits non-zero.
set -Eeuo pipefail

SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")
ROOT=$(cd "$(dirname "$SELF")/../.." && pwd)
cd "$ROOT"

TARGETS=${TARGETS:-"linux/amd64 linux/arm64 darwin/arm64 windows/amd64"}
RUN_TESTS=1

while [ $# -gt 0 ]; do
  case $1 in
    --no-test) RUN_TESTS=0 ;;
    -h|--help) sed -n '2,14p' "$SELF" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "platforms.sh: unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

LOG=$(mktemp "${TMPDIR:-/tmp}/platforms.XXXXXX")
trap 'rm -f "$LOG"' EXIT

# check runs one command into $LOG and prints ok/FAIL. On failure it dumps the
# command, its target environment and the full output, then stops the matrix.
check() {
  local label=$1
  shift
  if "$@" >"$LOG" 2>&1; then
    printf '%-9s' ok
    return 0
  fi
  printf '%-9s\n' FAIL >&2
  {
    echo "platforms.sh: $CURRENT $label failed"
    printf 'command:'
    printf ' %q' "$@"
    echo
    echo '--- full output ---'
    cat "$LOG"
    echo '--- end ---'
  } >&2
  exit 1
}

printf '%-16s%-9s%-9s%-9s\n' target build vet spike
for target in $TARGETS; do
  CURRENT=$target
  os=${target%/*}
  arch=${target#*/}
  printf '%-16s' "$target"
  check build env CGO_ENABLED=0 GOOS="$os" GOARCH="$arch" go build ./cmd/... ./script/...
  check vet env CGO_ENABLED=0 GOOS="$os" GOARCH="$arch" go vet ./...
  check spike env CGO_ENABLED=0 GOOS="$os" GOARCH="$arch" go vet -tags mlxspike ./...
  printf '\n'
done

if [ "$RUN_TESTS" = 1 ]; then
  CURRENT=host
  printf '\n%-32s%-9s\n' 'host check' result
  printf '%-32s' 'go test ./...'
  check test env -u GOOS -u GOARCH CGO_ENABLED=0 go test ./...
  printf '\n'
  printf '%-32s' 'go test -tags mlxspike ./...'
  check mlxspike env -u GOOS -u GOARCH CGO_ENABLED=0 go test -run XXX -tags mlxspike ./...
  printf '\n'
fi
