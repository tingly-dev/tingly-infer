// Package whisperpack locates and checks Task-managed whisper.cpp libraries.
// The release layout uses symlink chains such as
// libwhisper.so -> libwhisper.so.1 -> libwhisper.so.1.9.6, so the receipt
// records each symlink's target instead of resolving it into a copy: the
// dynamic linker identifies the loaded library by SONAME, and a duplicated
// libggml would register a second ggml instance.
package whisperpack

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

// Version is the pinned whisper.cpp release tag (its assets report 1.9.6).
const Version = "b5907"
const receipt = ".sha256.json"

// maxReceiptBytes bounds the receipt before decoding. It maps file names to
// digests, so a real one is a few KB.
const maxReceiptBytes = 1 << 20

// Dir is the installation directory of one target under the repository's
// default lib/ tree.
func Dir(target string) string { return DirAt("lib", target) }

// DirAt is the installation directory for target under libDir.
func DirAt(libDir, target string) string {
	return filepath.Join(libDir, "whisper", Version, target)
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

// Targets lists every platform triple with a pinned whisper.cpp archive. It
// mirrors script/whisper/assets.go; a test in script/whisper keeps the two
// lists in sync. macOS publishes only an XCFramework of static libraries, so
// it builds from the pinned source instead; see LLAMA.md.
var Targets = []string{
	"linux-amd64-cpu", "linux-arm64-cpu", "windows-amd64-cpu",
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
		return "whisper.dll"
	case strings.HasPrefix(target, "darwin-"):
		return "libwhisper.dylib"
	default:
		return "libwhisper.so"
	}
}

// GgmlName is the ggml core library the release ships next to whisper.
func GgmlName(target string) string {
	switch {
	case strings.HasPrefix(target, "windows-"):
		return "ggml.dll"
	case strings.HasPrefix(target, "darwin-"):
		return "libggml.dylib"
	default:
		return "libggml.so"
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
	if ggml := GgmlName(target); sums[ggml] == "" {
		return nil, fmt.Errorf("missing %s in %s", ggml, dir)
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
