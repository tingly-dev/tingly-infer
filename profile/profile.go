package profile

import (
	"fmt"
	"os"
	"runtime"
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/metal"
)

// Device selects a local device matching the requested acceleration profile.
func Device(profile, name string, devices []infer.Device) (string, error) {
	if strings.Contains(name, ",") {
		seen := map[string]bool{}
		for _, id := range strings.Split(name, ",") {
			if id == "" || seen[id] {
				return "", fmt.Errorf("empty or duplicate device %q", id)
			}
			seen[id] = true
			if _, err := Device(profile, id, devices); err != nil {
				return "", err
			}
		}
		return name, nil
	}
	for _, d := range devices {
		if name != "" && name != d.Name {
			continue
		}
		backend := strings.ToLower(d.Backend)
		// The GGML Metal backend registers as "MTL" (confirmed in the b13368 macOS
		// archive; upstream ggml-metal.cpp still defines it in b13865); keep the
		// exact device ID for offload.
		if metal.Matches(backend) {
			backend = "metal"
		}
		desc := strings.ToLower(d.Description)
		switch profile {
		case "amd":
			amd := strings.Contains(desc, "amd") || strings.Contains(desc, "radeon") ||
				strings.Contains(desc, "advanced micro devices")
			if backend == "hip" || backend == "rocm" || (backend == "vulkan" && amd) {
				return d.Name, nil
			}
		case "cuda", "metal":
			if backend == profile {
				return d.Name, nil
			}
		}
	}
	if len(devices) == 0 {
		return "", fmt.Errorf("llama.cpp reported no local GPUs for %s; check the loaded library and GPU access", profile)
	}
	available := make([]string, 0, len(devices))
	for _, d := range devices {
		available = append(available, fmt.Sprintf("%s [%s]", d.Name, d.Backend))
	}
	if name == "" {
		name = "auto"
	}
	return "", fmt.Errorf("no matching %s GPU (device %q), detected %s", profile, name, strings.Join(available, ", "))
}

// Devices lists every local device matching the profile, for automatic
// placement. It fails like Device when none matches.
func Devices(profile string, devices []infer.Device) ([]string, error) {
	var names []string
	for _, d := range devices {
		if name, err := Device(profile, d.Name, devices); err == nil {
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		_, err := Device(profile, "", devices)
		return nil, err
	}
	return names, nil
}

// Library resolves the llama.cpp directory: "auto" finds the managed lib/
// pack for the device profile, "none" disables llama.cpp. There is no pure-Go
// engine, so required callers fail when no runtime is found.
func Library(deviceProfile, lib string, required bool) (string, error) {
	if lib == "none" {
		if required {
			return "", fmt.Errorf("LIB=none disables the required llama.cpp runtime")
		}
		return "", nil
	}
	if lib != "auto" {
		return lib, nil
	}
	target := runtime.GOOS + "-" + runtime.GOARCH + "-" + deviceProfile
	dir := llamapack.Dir(target)
	if _, err := os.Lstat(dir); os.IsNotExist(err) {
		if !required {
			return "", nil
		}
		return "", fmt.Errorf("missing %s: run task llama:fetch for the same TARGET or set LIB", dir)
	} else if err != nil {
		return "", err
	}
	if err := llamapack.Verify(dir, target); err != nil {
		return "", fmt.Errorf("verify %s: %w", dir, err)
	}
	return dir, nil
}
