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
// Pinned from https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13865.
// The CUDA packages also need the corresponding runtime archive. Windows
// cudart archives omit the build number (cudart-llama-bin-win-cuda-...), while
// Linux ones include it (cudart-llama-b13865-bin-ubuntu-cuda-...).
// Upstream stopped publishing macOS x64 archives as of b13358, so darwin-amd64
// targets are no longer pinned; macOS arm64 (Metal) remains supported.
var Packages = map[string][]Asset{
	"linux-amd64-cpu": {
		{"llama-b13865-bin-ubuntu-x64.tar.gz", 24927653, "ddd9c07014aaf3c89a2875bd7c1bf7049552616146c5fcf6900aa45b988e8ba3"},
	},
	"linux-amd64-amd": {
		{"llama-b13865-bin-ubuntu-vulkan-x64.tar.gz", 33135057, "f7a269cdb5ebce4780ca1aa2476ed32c47b20f2d360201d2f47cdd076cc4e19f"},
	},
	"linux-amd64-cuda": {
		{"llama-b13865-bin-ubuntu-cuda-12.8-x64.tar.gz", 245408162, "b07002d32522502867768550378f988748eb9d18c65713643a8db9267c01a5d3"},
		{"cudart-llama-b13865-bin-ubuntu-cuda-12.8-x64.tar.gz", 594379773, "19d763c260e9083a5c52da5c901e16bea05b68281898b448ddfd3f50bbee98a5"},
	},
	"linux-arm64-cpu": {
		{"llama-b13865-bin-ubuntu-arm64.tar.gz", 20358666, "c1f1f775a5068b63501403f010005776331a9384a2ac13b06eb983092ed96b13"},
	},
	"linux-arm64-amd": {
		{"llama-b13865-bin-ubuntu-vulkan-arm64.tar.gz", 28553050, "4456c362bcd773455b42221666d55332c771a2713e88fa906dc969b3552c334b"},
	},
	"linux-arm64-cuda": {
		{"llama-b13865-bin-ubuntu-cuda-13.5-arm64.tar.gz", 224403340, "dd669b9d38b5f905236f68734a03745682979d4d365c6146cd895ad2d1aac2f0"},
		{"cudart-llama-b13865-bin-ubuntu-cuda-13.5-arm64.tar.gz", 559873936, "216dea10ecf4aaf4429e206a6a34f3ea3494258b7f63ac28bc15260a997c5847"},
	},
	"windows-amd64-cpu": {
		{"llama-b13865-bin-win-cpu-x64.zip", 27842406, "0cb0d604dac80efab250e732999db5bae76eb84c82a18565495156c93eb76949"},
	},
	"windows-amd64-amd": {
		{"llama-b13865-bin-win-vulkan-x64.zip", 31264196, "de6308c8e95f087e4cd9189b1e26eb731738677f6e312f9fbd008eed10121305"},
	},
	"windows-amd64-cuda": {
		{"llama-b13865-bin-win-cuda-12.4-x64.zip", 393864472, "3aafce6a54b226d1d18394cd64364290f9bfc57cc403dfb3ba39723dd3e45630"},
		{"cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"},
	},
	"windows-arm64-cpu": {
		{"llama-b13865-bin-win-cpu-arm64.zip", 15669354, "6890b7cb1fd1d6e6f2ed87aaffdfe3f30593feb413a9058bde3fbd42ed816f2f"},
	},
	"windows-arm64-amd": {
		{"llama-b13865-bin-win-vulkan-arm64.zip", 20450491, "68309c2e2f554da1bc5f2d2e72498c0f6dbd1bcd5f631ff13a8976e59c9eb5b3"},
	},
	"windows-arm64-cuda": {
		{"llama-b13865-bin-win-cuda-13.5-arm64.zip", 218424366, "62f3eb088626eb136ff01c5121d9cfd2c6e08656c3419aec7a29a072e14836d9"},
		{"cudart-llama-bin-win-cuda-13.5-arm64.zip", 278821062, "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca"},
	},
	"darwin-arm64-cpu": {
		{"llama-b13865-bin-macos-arm64.tar.gz", 17997488, "3c66f81d553a1727965b95798ad859924db0d38866ffb41ff2f146b4b2aee408"},
	},
	"darwin-arm64-metal": {
		{"llama-b13865-bin-macos-arm64.tar.gz", 17997488, "3c66f81d553a1727965b95798ad859924db0d38866ffb41ff2f146b4b2aee408"},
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
