// Package engineversion resolves the human-readable engine version recorded in
// eval quality baselines and local performance reports so both tracks name
// engine builds consistently.
package engineversion

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
)

// Llama chooses the version recorded for a llama.cpp run. A managed or
// version-named install directory (for example lib/b13368/linux-amd64-cpu)
// wins over the compile-time pin, so a library with its own build tag in the
// path is named accurately; otherwise the pin the binding verified against is
// used.
func Llama(library, pin string) string {
	if strings.TrimSpace(library) == "" {
		return pin
	}
	dir := filepath.Clean(library)
	if info, err := os.Stat(dir); err == nil && !info.IsDir() {
		dir = filepath.Dir(dir)
	}
	// Managed installs are laid out as lib/<tag>/<target>; only accept a tag
	// from that layout so checkout paths like ~/v2/work/lib cannot be mistaken
	// for an engine version.
	tagDir := filepath.Dir(dir)
	tag := filepath.Base(tagDir)
	if filepath.Base(filepath.Dir(tagDir)) == "lib" && IsVersionTag(tag) {
		return tag
	}
	return pin
}

// IsVersionTag reports whether s looks like a release/build tag such as
// b13368 or v1.2.0. Only simple numeric/b-labeled tags are accepted so
// ordinary path components are not mistaken for a version.
func IsVersionTag(s string) bool {
	if s == "" || (s[0] != 'b' && s[0] != 'v') {
		return false
	}
	rest := s[1:]
	if rest == "" {
		return false
	}
	digits := 0
	for _, r := range rest {
		switch {
		case r >= '0' && r <= '9':
			digits++
		case r == '.':
		default:
			return false
		}
	}
	return digits > 0
}

// SDCPP turns the sd.cpp library's "version commit" string into a compact
// engine version for fingerprints and baseline filenames. Upstream
// sd_version() reports "unknown" for release builds, so the commit is used and
// matched against the pinned installer tag when possible.
func SDCPP(raw string) string {
	fields := strings.Fields(strings.TrimSpace(raw))
	if len(fields) == 0 {
		return ""
	}
	version, commit := fields[0], ""
	if len(fields) > 1 {
		commit = fields[len(fields)-1]
	}
	if !strings.EqualFold(version, "unknown") && version != "" {
		if commit != "" && !strings.Contains(version, commit) {
			return version + "-" + commit
		}
		return version
	}
	if commit != "" {
		if strings.HasSuffix(sdcpppack.Version, commit) {
			return sdcpppack.Version
		}
		return commit
	}
	return ""
}
