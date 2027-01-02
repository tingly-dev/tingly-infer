// Package mlxpack locates and checks Task-managed MLX runtime libraries.
//
// An MLX runtime is a pair of native libraries that must be built against the
// same MLX release:
//
//   - libmlx.dylib and its Metal kernels (mlx.metallib), taken from the pinned
//     mlx-metal wheel on PyPI;
//   - libmlxc.dylib, built from the pinned mlx-c commit against that wheel.
//
// The installer writes the installed files flat into Dir(target), seals their
// digests in .sha256.json, and records provenance in install.json. Verification
// never needs the network: it checks the receipt, the file set and install.json.
package mlxpack

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"

	"github.com/tingly-dev/tingly-infer/limitread"
)

// Version is the MLX release both halves must agree on. It is duplicated from
// mlx on purpose: the packer must fail closed if a wheel or
// mlx-c commit drifts from the binding, and a test cross-checks the two.
const Version = "0.33.0"

// MlxCCommit is the pinned mlx-c revision (see mlx.MlxCCommit). MLX 0.33.0
// also needs script/mlxrt/patches/mlx-c-0.33.0.patch, applied by build.sh.
const MlxCCommit = "3a6834635226a4c3d72135ade8a5cbc8fd2cfd76"

const (
	receipt  = ".sha256.json"
	metaFile = "install.json"
	// maxMetaBytes bounds install.json before decoding. It is a small fixed
	// record, so anything larger is not ours.
	maxMetaBytes = 1 << 20
)

// Files are the installed runtime files. libmlxc is built locally (or comes
// from a release archive), so only the other two can be pinned per wheel
// member; install.json records the libmlxc digest that was sealed.
var Files = []string{"libmlxc.dylib", "libmlx.dylib", "mlx.metallib"}

// Dir returns the install directory for target under the repository's default
// lib/ tree, for example lib/mlx/0.33.0/darwin-arm64. It is relative so Task
// runs from the repository root and tests can chdir to a temporary directory.
func Dir(target string) string { return DirAt("lib", target) }

// DirAt is the installation directory for target under libDir.
func DirAt(libDir, target string) string {
	return filepath.Join(libDir, "mlx", Version, target)
}

// Targets lists every platform with a pinned MLX runtime.
var Targets = []string{"darwin-arm64"}

// SupportsTarget reports whether a pinned MLX runtime exists for target.
func SupportsTarget(target string) bool {
	for _, t := range Targets {
		if t == target {
			return true
		}
	}
	return false
}

// Asset is one pinned download needed for an MLX runtime.
type Asset struct {
	Name   string
	URL    string
	Size   int64
	SHA256 string
}

// AssetsFor returns the pinned wheel downloads for target. libmlxc.dylib is
// built from source or supplied by the caller, so it is not listed here.
func AssetsFor(target string) ([]Asset, bool) {
	sp, ok := packages[target]
	if !ok {
		return nil, false
	}
	out := make([]Asset, 0, len(sp.wheels))
	for _, w := range sp.wheels {
		out = append(out, Asset{Name: w.name, URL: w.url, Size: w.size, SHA256: w.sha256})
	}
	return out, true
}

// Meta records what was installed and where libmlxc came from.
type Meta struct {
	MLX        string `json:"mlx"`
	MlxCCommit string `json:"mlxc_commit"`
	MlxCSource string `json:"mlxc_source"`
	MlxCSHA256 string `json:"mlxc_sha256"`
}

// snapshot hashes every regular file in dir except the receipt. The
// directory is flat by construction, and the operator must control it.
func snapshot(dir string) (map[string]string, error) {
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
		if !f.Type().IsRegular() {
			return nil, fmt.Errorf("unexpected entry %s", name)
		}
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
		sums[name] = fmt.Sprintf("%x", h.Sum(nil))
	}
	for _, name := range Files {
		if sums[name] == "" {
			return nil, fmt.Errorf("missing %s in %s", name, dir)
		}
	}
	return sums, nil
}

// Seal writes install.json and then the digest receipt. install.json is itself
// covered by the receipt, so provenance cannot be edited without a mismatch.
func Seal(dir string, meta Meta) error {
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(dir, metaFile), data, 0644); err != nil {
		return err
	}
	sums, err := snapshot(dir)
	if err != nil {
		return err
	}
	encoded, err := json.Marshal(sums)
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, receipt), encoded, 0644)
}

// Verify checks the receipt against the current files. It does not load the
// libraries; check does that on macOS.
func Verify(dir string) error {
	data, err := limitread.File(filepath.Join(dir, receipt), maxMetaBytes)
	if err != nil {
		return err
	}
	var expected map[string]string
	if err := json.Unmarshal(data, &expected); err != nil {
		return err
	}
	actual, err := snapshot(dir)
	if err != nil {
		return err
	}
	if !maps.Equal(expected, actual) {
		return fmt.Errorf("library files changed in %s", dir)
	}
	return nil
}

// ReadMeta reads the bounded install.json record.
func ReadMeta(dir string) (Meta, error) {
	data, err := limitread.File(filepath.Join(dir, metaFile), maxMetaBytes)
	if err != nil {
		return Meta{}, err
	}
	var meta Meta
	if err := json.Unmarshal(data, &meta); err != nil {
		return Meta{}, err
	}
	if meta.MLX == "" || meta.MlxCCommit == "" || meta.MlxCSHA256 == "" {
		return Meta{}, fmt.Errorf("incomplete %s in %s", metaFile, dir)
	}
	return meta, nil
}
