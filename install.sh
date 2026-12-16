#!/bin/sh
# Install a released tingly-infer binary without compiling anything.
#
#   curl -fsSL https://raw.githubusercontent.com/tingly-dev/tingly-infer/main/install.sh -o install.sh
#   sh install.sh
#
# The script resolves the latest GitHub release (or VERSION), downloads the
# archive and its SHA256SUMS entry, verifies the digest, and installs the
# binary under $PREFIX/bin. It never pipes a remote script into a shell.
#
# Environment:
#   VERSION=v0.1.0   install a specific release instead of the latest
#   PREFIX=~/.local  install root; the binary goes to $PREFIX/bin
#   BASE_URL=...     release download base URL; point it at a mirror
#   ALLOW_ROOT=1     permit running as root (refused by default)
set -eu

REPO=${REPO:-tingly-dev/tingly-infer}
PREFIX=${PREFIX:-${HOME:?HOME is not set}/.local}
BASE_URL=${BASE_URL:-https://github.com/$REPO/releases/download}
ALLOW_ROOT=${ALLOW_ROOT:-0}
BIN_DIR=$PREFIX/bin

say() { printf '%s\n' "$*"; }
die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

# Installing system-wide as root is almost always a mistake: the binary then
# needs root to update and the models directory ends up root-owned.
uid=$(id -u 2>/dev/null || true)
if [ "$uid" = 0 ] && [ "$ALLOW_ROOT" != 1 ]; then
	die "refusing to install as root; set ALLOW_ROOT=1 if this is intended"
fi

command -v curl >/dev/null 2>&1 || die "curl is required"
command -v tar >/dev/null 2>&1 || die "tar is required"

# ---------------------------------------------------------------- platform
uname_s=$(uname -s 2>/dev/null) || die "cannot detect the operating system (uname -s)"
case "$uname_s" in
Linux) os=linux ;;
Darwin) os=darwin ;;
MINGW* | MSYS* | CYGWIN* | Windows_NT) os=windows ;;
*) die "unsupported operating system: $uname_s (releases cover linux, darwin and windows)" ;;
esac

uname_m=$(uname -m 2>/dev/null) || die "cannot detect the CPU architecture (uname -m)"
case "$uname_m" in
x86_64 | amd64) arch=amd64 ;;
aarch64 | arm64) arch=arm64 ;;
*) die "unsupported CPU architecture: $uname_m (releases cover amd64 and arm64)" ;;
esac

# Reject pairs the release matrix does not publish, with a platform message
# instead of a generic 404 from the download URL.
case "$os/$arch" in
linux/amd64 | linux/arm64 | darwin/arm64 | windows/amd64) ;;
*) die "no release for $os/$arch; published targets are linux/amd64, linux/arm64, darwin/arm64 and windows/amd64" ;;
esac

# ----------------------------------------------------------------- version
BASE_URL=${BASE_URL%/}
if [ -n "${VERSION:-}" ]; then
	version=$VERSION
else
	latest=$(curl -fsSL -o /dev/null -w '%{url_effective}' \
		"https://github.com/$REPO/releases/latest") ||
		die "cannot resolve the latest release; set VERSION=vX.Y.Z (BASE_URL only changes where files are downloaded from)"
	case "$latest" in
	*/releases/tag/*) version=${latest##*/} ;;
	*) die "no published release found (resolved '$latest'); set VERSION=vX.Y.Z" ;;
	esac
fi
case "$version" in
'' | *[!A-Za-z0-9._+-]*) die "invalid version '$version'" ;;
esac

case "$os" in
windows) ext=zip ;;
*) ext=tar.gz ;;
esac
asset="tingly-infer_${version}_${os}_${arch}.${ext}"
url="$BASE_URL/$version/$asset"
sums_url="$BASE_URL/$version/SHA256SUMS"

# ------------------------------------------------------------------- fetch
tmp=$(mktemp -d "${TMPDIR:-/tmp}/tingly-infer.XXXXXX") || die "cannot create a temporary directory"
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

say "downloading $asset ($version, $os/$arch)"
curl -fL --retry 3 --retry-delay 2 -o "$tmp/$asset" "$url" || die "download failed: $url"
curl -fsSL --retry 3 --retry-delay 2 -o "$tmp/SHA256SUMS" "$sums_url" || die "download failed: $sums_url"

sha256_of() {
	if command -v sha256sum >/dev/null 2>&1; then
		sha256sum "$1" | awk '{print $1}'
	elif command -v shasum >/dev/null 2>&1; then
		shasum -a 256 "$1" | awk '{print $1}'
	elif command -v openssl >/dev/null 2>&1; then
		openssl dgst -sha256 "$1" | awk '{print $NF}'
	else
		return 1
	fi
}

want=$(awk -v f="$asset" '$2 == f { print $1; exit }' "$tmp/SHA256SUMS")
[ -n "$want" ] || die "SHA256SUMS has no entry for $asset"
got=$(sha256_of "$tmp/$asset") || die "no sha256 tool found (need sha256sum, shasum or openssl)"
[ "$want" = "$got" ] || die "checksum mismatch for $asset
  expected $want
  got      $got"

# ----------------------------------------------------------------- extract
mkdir "$tmp/extract"
case "$ext" in
tar.gz) tar -xzf "$tmp/$asset" -C "$tmp/extract" || die "cannot extract $asset" ;;
zip)
	command -v unzip >/dev/null 2>&1 || die "unzip is required for the windows archive"
	unzip -q "$tmp/$asset" -d "$tmp/extract" || die "cannot extract $asset"
	;;
esac

bin=$tmp/extract/tingly-infer
[ "$os" = windows ] && bin=$bin.exe
[ -f "$bin" ] || die "$asset does not contain $(basename "$bin")"

# The release pipeline already ran this on a matching host; repeating it here
# catches a corrupted download even before the file is published.
if [ "$os" != windows ]; then
	chmod 0755 "$bin"
	if ! "$bin" --version >"$tmp/version.txt" 2>/dev/null; then
		die "the downloaded binary does not run on this host"
	fi
	first_line=$(head -n 1 "$tmp/version.txt")
	case "$first_line" in
	*"$version"*) ;;
	*) die "version mismatch: binary reports '$first_line', expected $version" ;;
	esac
fi

# ----------------------------------------------------------------- install
mkdir -p "$BIN_DIR" || die "cannot create $BIN_DIR"
dest=$BIN_DIR/tingly-infer
[ "$os" = windows ] && dest=$dest.exe
if command -v install >/dev/null 2>&1; then
	install -m 0755 "$bin" "$dest" || die "cannot write $dest"
else
	cp "$bin" "$dest" || die "cannot write $dest"
	chmod 0755 "$dest"
fi

say "installed tingly-infer $version to $dest"
say ""
case ":$PATH:" in
*":$BIN_DIR:"*) ;;
*) say "Add $BIN_DIR to PATH, then open a new shell." ;;
esac
# The binary alone cannot serve: point at the command that installs the runtime
# and a model, then at the offline check. setup prints the exact serve command
# for the directory and model it chose, so do not duplicate it here.
say "Next:"
say "  tingly-infer setup --yes"
say "      install the pinned llama.cpp runtime and a starter model, write a"
say "      service file, then print the serve and curl commands"
say "  tingly-infer doctor"
say "      check the installed binary, runtime and model files offline"
say ""
say "No network on this host? Export a bundle where the models already are,"
say "copy it over, then import it here:"
say "  tingly-infer bundle export --config SERVICE.yaml"
say '  tingly-infer bundle import tingly-infer-bundle.tar.gz --dest "${TINGLY_INFER_DIR:-$HOME/.tingly-infer}"'
say ""
say "Run 'tingly-infer -h' for every serving option."
