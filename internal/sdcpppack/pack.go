// Package sdcpppack locates and checks Task-managed stable-diffusion.cpp
// libraries. The release layout depends on symlink chains such as
// libggml.so -> libggml.so.1 -> libggml.so.1.0.0, so the receipt records each
// symlink's target instead of resolving it into a copy: the dynamic linker
// identifies the loaded ggml by SONAME, and a duplicated file would register a
// second ggml instance.
package sdcpppack

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/limitread"
)

const Version = "master-1247-bb5af6a"
const receipt = ".sha256.json"

// maxReceiptBytes bounds the receipt before decoding. It maps file names to
// digests, so a real one is a few KB.
const maxReceiptBytes = 1 << 20

// Dir is the installation directory of one target under the repository's
// default lib/ tree.
func Dir(target string) string { return DirAt("lib", target) }

// DirAt is the installation directory for target under libDir.
func DirAt(libDir, target string) string {
	return filepath.Join(libDir, "sdcpp", Version, target)
}

// AssetsFor returns the pinned archives for target. A copy is returned so a
// caller cannot mutate the manifest.
func AssetsFor(target string) ([]Asset, bool) {
	assets, ok := Packages[target]
	if !ok {
		return nil, false
	}
	out := make([]Asset, len(assets))
	copy(out, assets)
	return out, true
}

// Targets lists every platform triple with a pinned stable-diffusion.cpp
// archive. It mirrors script/sdcpp/assets.go; a test in script/sdcpp keeps the
// two lists in sync.
var Targets = []string{
	"linux-amd64-cpu", "linux-amd64-amd",
	"darwin-arm64-metal", "darwin-arm64-cpu",
	"windows-amd64-cpu", "windows-amd64-amd",
}

// SupportsTarget reports whether a pinned archive exists for target.
func SupportsTarget(target string) bool {
	for _, t := range Targets {
		if t == target {
			return true
		}
	}
	return false
}

// LibraryName is the main shared library of the platform.
func LibraryName(target string) string {
	switch {
	case strings.HasPrefix(target, "windows-"):
		return "stable-diffusion.dll"
	case strings.HasPrefix(target, "darwin-"):
		return "libstable-diffusion.dylib"
	default:
		return "libstable-diffusion.so"
	}
}

// snapshot fingerprints a flat directory. Regular files carry their SHA-256,
// symlinks their target. Any other entry is unexpected in a release archive.
func snapshot(dir, target string) (map[string]string, error) {
	files, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	sums := map[string]string{}
	for _, f := range files {
		name := f.Name()
		if name == receipt {
			continue
		}
		switch {
		case f.Type()&os.ModeSymlink != 0:
			link, err := os.Readlink(filepath.Join(dir, name))
			if err != nil {
				return nil, err
			}
			if !filepath.IsLocal(link) || strings.ContainsAny(link, "/\\:") {
				return nil, fmt.Errorf("unexpected symlink %s -> %s", name, link)
			}
			sums[name] = "link:" + link
		case f.Type().IsRegular():
			file, err := os.Open(filepath.Join(dir, name))
			if err != nil {
				return nil, err
			}
			h := sha256.New()
			_, err = io.Copy(h, file)
			file.Close()
			if err != nil {
				return nil, err
			}
			sums[name] = "sha256:" + fmt.Sprintf("%x", h.Sum(nil))
		default:
			return nil, fmt.Errorf("unexpected entry %s", name)
		}
	}
	if main := LibraryName(target); sums[main] == "" {
		return nil, fmt.Errorf("missing %s in %s", main, dir)
	}
	return sums, nil
}

// Seal writes the receipt of a staged installation.
func Seal(dir, target string) error {
	sums, err := snapshot(dir, target)
	if err != nil {
		return err
	}
	data, err := json.Marshal(sums)
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, receipt), data, 0644)
}

// Verify checks an installed directory against its receipt.
func Verify(dir, target string) error {
	data, err := limitread.File(filepath.Join(dir, receipt), maxReceiptBytes)
	if err != nil {
		return err
	}
	var expected map[string]string
	if err := json.Unmarshal(data, &expected); err != nil {
		return err
	}
	actual, err := snapshot(dir, target)
	if err != nil {
		return err
	}
	if !maps.Equal(expected, actual) {
		return fmt.Errorf("library files changed in %s", dir)
	}
	return nil
}
