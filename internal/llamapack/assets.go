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
// Pinned from https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13368.
// The CUDA packages also need the corresponding runtime archive. Windows
// cudart archives omit the build number (cudart-llama-bin-win-cuda-...), while
// Linux ones include it (cudart-llama-b13368-bin-ubuntu-cuda-...).
// Upstream stopped publishing macOS x64 archives as of b13358, so darwin-amd64
// targets are no longer pinned; macOS arm64 (Metal) remains supported.
var Packages = map[string][]Asset{
	"linux-amd64-cpu": {
		{"llama-b13368-bin-ubuntu-x64.tar.gz", 24501903, "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"},
	},
	"linux-amd64-amd": {
		{"llama-b13368-bin-ubuntu-vulkan-x64.tar.gz", 29003767, "cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5"},
	},
	"linux-amd64-cuda": {
		{"llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz", 242645820, "ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82"},
		{"cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz", 594379620, "c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22"},
	},
	"linux-arm64-cpu": {
		{"llama-b13368-bin-ubuntu-arm64.tar.gz", 19904357, "d8d87879ea308f4f3e6bfcd2ed2b913e39da20d1da890958607be6aa51494580"},
	},
	"linux-arm64-amd": {
		{"llama-b13368-bin-ubuntu-vulkan-arm64.tar.gz", 24392530, "fc115b1915440b027e787cbeb323afca71c79f461ac3e264f0df744b0c4f31be"},
	},
	"linux-arm64-cuda": {
		{"llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz", 222838975, "0fbf1afb636afa30ec80a8b9c2befd03c2a1e73d4fa9ebd3778fa2d69ff2242e"},
		{"cudart-llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz", 559874467, "256a0f9dd41147b7d6cee13a6f949b3d6a3500123a3b187695cec4566cb3257d"},
	},
	"windows-amd64-cpu": {
		{"llama-b13368-bin-win-cpu-x64.zip", 27446602, "6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f"},
	},
	"windows-amd64-amd": {
		{"llama-b13368-bin-win-vulkan-x64.zip", 30696248, "77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07"},
	},
	"windows-amd64-cuda": {
		{"llama-b13368-bin-win-cuda-12.4-x64.zip", 389543210, "3295675782a69300436556f588fc56c3bd09200c6c9a259aca1114c0bcd56654"},
		{"cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"},
	},
	"windows-arm64-cpu": {
		{"llama-b13368-bin-win-cpu-arm64.zip", 15285060, "657c75770f99e64ad1be8714244af0889e68fa77cb12fc080867e497286c7598"},
	},
	"windows-arm64-amd": {
		{"llama-b13368-bin-win-vulkan-arm64.zip", 18888251, "2ec662c8493b390b331fd7ac5162a7841f8c41555422f30767326817c0947400"},
	},
	"windows-arm64-cuda": {
		{"llama-b13368-bin-win-cuda-13.5-arm64.zip", 216817086, "f3c6af15f4eedbeeb960a9c926150a4ef8585be1f25088a3e18315959ecfa53c"},
		{"cudart-llama-bin-win-cuda-13.5-arm64.zip", 278821062, "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca"},
	},
	"darwin-arm64-cpu": {
		{"llama-b13368-bin-macos-arm64.tar.gz", 17629551, "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c"},
	},
	"darwin-arm64-metal": {
		{"llama-b13368-bin-macos-arm64.tar.gz", 17629551, "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c"},
	},
}

// SupportedTargets is every triple the installer accepts. Each one must be
// pinned so a release upgrade does not leave a platform without a runtime.
var SupportedTargets = []string{
	"linux-amd64-cpu", "linux-amd64-amd", "linux-amd64-cuda",
	"linux-arm64-cpu", "linux-arm64-amd", "linux-arm64-cuda",
	"windows-amd64-cpu", "windows-amd64-amd", "windows-amd64-cuda",
	"windows-arm64-cpu", "windows-arm64-amd", "windows-arm64-cuda",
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
		if arch == "amd64" {
			return nil, fmt.Errorf("target %q: upstream no longer publishes macOS x64 archives", target)
		}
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
