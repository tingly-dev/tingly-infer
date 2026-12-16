package llamapack

import (
	"fmt"
	"net/url"
	"path"
	"strings"
)

// Asset is one pinned release archive: its published file name, exact size and
// SHA-256. The digest is lowercase hex, matching the GitHub release metadata.
type Asset struct {
	Name   string
	Size   int64
	SHA256 string
}

// Packages pins every supported target to the archives the installer extracts.
// Pinned from https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13171.
// The CUDA packages also need the corresponding runtime archive. Windows
// cudart archives omit the build number (cudart-llama-bin-win-cuda-...), while
// Linux ones include it (cudart-llama-b13171-bin-ubuntu-cuda-...).
var Packages = map[string][]Asset{
	"linux-amd64-cpu": {
		{"llama-b13171-bin-ubuntu-x64.tar.gz", 23947989, "9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b"},
	},
	"linux-amd64-amd": {
		{"llama-b13171-bin-ubuntu-vulkan-x64.tar.gz", 36947787, "40233e459624654c2d05cc4e43df51c3072be4ac255e3d83e69380fe1a2708b0"},
	},
	"linux-amd64-cuda": {
		{"llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz", 231041958, "cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742"},
		{"cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz", 594373580, "ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699"},
	},
	"linux-arm64-cpu": {
		{"llama-b13171-bin-ubuntu-arm64.tar.gz", 19460825, "3e4742f96a224d3e28f5eddb9e35dbe69927e63f9abde50fd42231038c4e237d"},
	},
	"linux-arm64-amd": {
		{"llama-b13171-bin-ubuntu-vulkan-arm64.tar.gz", 29674076, "ca976ee4314b0555021d4592864b46f0529731bb13defbcd88d3b035d03c139f"},
	},
	"linux-arm64-cuda": {
		{"llama-b13171-bin-ubuntu-cuda-13.5-arm64.tar.gz", 229930218, "8d541a7fdb7d6fc4eda2a460a8b0caadf6739deabe4e6e7b949bdb6127404932"},
		{"cudart-llama-b13171-bin-ubuntu-cuda-13.5-arm64.tar.gz", 559873939, "ec5da12a4374a722bf03e002b48301eee1c59d754bf90e0493ffd70049a89101"},
	},
	"windows-amd64-cpu": {
		{"llama-b13171-bin-win-cpu-x64.zip", 25741203, "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef"},
	},
	"windows-amd64-amd": {
		{"llama-b13171-bin-win-vulkan-x64.zip", 39010051, "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd"},
	},
	"windows-amd64-cuda": {
		{"llama-b13171-bin-win-cuda-12.4-x64.zip", 377856069, "eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b"},
		{"cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"},
	},
	"windows-arm64-cpu": {
		{"llama-b13171-bin-win-cpu-arm64.zip", 13681975, "ce9979d10ef19cda45ffcec16fe32ccb390ab25b3316ddf2ccf4246cbbd12c98"},
	},
	"windows-arm64-amd": {
		{"llama-b13171-bin-win-vulkan-arm64.zip", 26506542, "4c2ad3b5f810514ab27c8ff7de22aa9d43df7abda6717867481056d79605c225"},
	},
	"windows-arm64-cuda": {
		{"llama-b13171-bin-win-cuda-13.5-arm64.zip", 223212747, "2a32965252bfd22afe5caebead355a2deebc70c95a600944c1f4e0689f295ca9"},
		{"cudart-llama-bin-win-cuda-13.5-arm64.zip", 278821062, "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca"},
	},
	"darwin-amd64-cpu": {
		{"llama-b13171-bin-macos-x64.tar.gz", 12864698, "bae9cd399cb4d676a85c736edbc7c0ef4e186a5be615efd0b8d17bdaaff04b86"},
	},
	"darwin-amd64-metal": {
		{"llama-b13171-bin-macos-x64.tar.gz", 12864698, "bae9cd399cb4d676a85c736edbc7c0ef4e186a5be615efd0b8d17bdaaff04b86"},
	},
	"darwin-arm64-cpu": {
		{"llama-b13171-bin-macos-arm64.tar.gz", 17281988, "2aabc6be47f7287c30c734c6af2118a765b8e1db17bde84af3a34c134561d84b"},
	},
	"darwin-arm64-metal": {
		{"llama-b13171-bin-macos-arm64.tar.gz", 17281988, "2aabc6be47f7287c30c734c6af2118a765b8e1db17bde84af3a34c134561d84b"},
	},
}

// SupportedTargets is every triple the installer accepts. Each one must be
// pinned so a release upgrade does not leave a platform without a runtime.
var SupportedTargets = []string{
	"linux-amd64-cpu", "linux-amd64-amd", "linux-amd64-cuda",
	"linux-arm64-cpu", "linux-arm64-amd", "linux-arm64-cuda",
	"windows-amd64-cpu", "windows-amd64-amd", "windows-amd64-cuda",
	"windows-arm64-cpu", "windows-arm64-amd", "windows-arm64-cuda",
	"darwin-amd64-cpu", "darwin-amd64-metal",
	"darwin-arm64-cpu", "darwin-arm64-metal",
}

// cudaRuntime pins the toolkit version the release ships for each CUDA target.
var cudaRuntime = map[string]string{
	"linux/amd64":   "12.8",
	"linux/arm64":   "13.5",
	"windows/amd64": "12.4",
	"windows/arm64": "13.5",
}

// ReleaseURL is the location the installer downloads a pinned asset from. It
// is a variable so tests can prove the archive cache needs no network.
var ReleaseURL = func(name string) string {
	return "https://github.com/ggml-org/llama.cpp/releases/download/" + Version + "/" + name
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

// ExpectedAssets derives the published archive names for a target from the
// release's naming scheme. CUDA targets list the main archive first and the
// cudart runtime second, matching the order install extracts them in.
func ExpectedAssets(target string) ([]string, error) {
	parts := strings.Split(target, "-")
	if len(parts) != 3 {
		return nil, fmt.Errorf("target %q is not os-arch-profile", target)
	}
	goos, arch, backend := parts[0], parts[1], parts[2]

	var platform, ext, archTag string
	switch goos {
	case "linux":
		platform, ext = "ubuntu", ".tar.gz"
	case "windows":
		platform, ext = "win", ".zip"
	case "darwin":
		platform, ext = "macos", ".tar.gz"
	default:
		return nil, fmt.Errorf("target %q: unknown OS %q", target, goos)
	}
	switch arch {
	case "amd64":
		archTag = "x64"
	case "arm64":
		archTag = "arm64"
	default:
		return nil, fmt.Errorf("target %q: unknown architecture %q", target, arch)
	}

	main := "llama-" + Version + "-bin-" + platform
	switch backend {
	case "cpu":
		if goos == "windows" {
			return []string{main + "-cpu-" + archTag + ext}, nil
		}
		return []string{main + "-" + archTag + ext}, nil
	case "metal":
		if goos != "darwin" {
			return nil, fmt.Errorf("target %q: metal is macOS only", target)
		}
		return []string{main + "-" + archTag + ext}, nil
	case "amd":
		if goos == "darwin" {
			return nil, fmt.Errorf("target %q: macOS has no Vulkan package", target)
		}
		return []string{main + "-vulkan-" + archTag + ext}, nil
	case "cuda":
		version, ok := cudaRuntime[goos+"/"+arch]
		if !ok {
			return nil, fmt.Errorf("target %q: no CUDA runtime pinned", target)
		}
		runtime := "cudart-llama-" + Version + "-bin-" + platform + "-cuda-" + version + "-" + archTag + ext
		if goos == "windows" {
			runtime = "cudart-llama-bin-win-cuda-" + version + "-" + archTag + ext
		}
		return []string{main + "-cuda-" + version + "-" + archTag + ext, runtime}, nil
	}
	return nil, fmt.Errorf("target %q: unknown backend %q", target, backend)
}

// ValidateManifest checks a pinned manifest offline: every supported target is
// present, its archive names follow the release's naming scheme, sizes are
// positive, digests are lowercase SHA-256 and the download URLs are
// well-formed. VerifyManifest adds the network check against the release.
func ValidateManifest(manifest map[string][]Asset) error {
	for target := range manifest {
		if !contains(SupportedTargets, target) {
			return fmt.Errorf("unexpected target %q", target)
		}
	}
	for _, target := range SupportedTargets {
		assets, ok := manifest[target]
		if !ok {
			return fmt.Errorf("target %q is not pinned", target)
		}
		want, err := ExpectedAssets(target)
		if err != nil {
			return err
		}
		if len(assets) != len(want) {
			return fmt.Errorf("%s: %d archives, want %d (%s)", target, len(assets), len(want), strings.Join(want, ", "))
		}
		for i, a := range assets {
			if a.Name != want[i] {
				return fmt.Errorf("%s: archive %d is %q, want %q", target, i, a.Name, want[i])
			}
			if a.Size <= 0 {
				return fmt.Errorf("%s: %s has invalid size %d", target, a.Name, a.Size)
			}
			if !validSHA256(a.SHA256) {
				return fmt.Errorf("%s: %s has invalid SHA-256 %q", target, a.Name, a.SHA256)
			}
			if err := validateURL(a.Name); err != nil {
				return err
			}
		}
	}
	return nil
}

func contains(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}

func validSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}

func validateURL(name string) error {
	if name == "" || name != path.Base(name) || strings.Contains(name, `\`) {
		return fmt.Errorf("asset name %q is not a plain file name", name)
	}
	u, err := url.Parse(ReleaseURL(name))
	if err != nil {
		return fmt.Errorf("asset %s: %w", name, err)
	}
	wantPath := "/ggml-org/llama.cpp/releases/download/" + Version + "/" + name
	if u.Scheme != "https" || u.Host != "github.com" || u.Path != wantPath || u.RawQuery != "" || u.Fragment != "" {
		return fmt.Errorf("asset %s: malformed URL %q", name, u.String())
	}
	return nil
}
