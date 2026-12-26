package setup

import (
	"runtime"

	"github.com/tingly-dev/tingly-infer"
)

// Host describes the machine a plan targets. The zero value selects the
// running host, including the host's memory.
type Host struct {
	// GOOS and GOARCH select the target platform; empty uses runtime.GOOS and
	// runtime.GOARCH.
	GOOS, GOARCH string
	// Profile selects the native acceleration target: cpu, metal, amd
	// (Vulkan) or cuda. Set it to override detection; "cpu" forces CPU only.
	// Empty detects it on the running platform: nvidia-smi or the NVIDIA
	// driver selects cuda, an AMD card with dedicated VRAM selects amd, and
	// Apple Silicon selects metal, each only when a pinned llama.cpp runtime
	// exists for it. Empty for another platform means cpu, or metal for
	// darwin/arm64.
	Profile string
	// ProfileDetected reports that Profile came from detection.
	ProfileDetected bool
	// Devices are the accelerators the plan may place layers on. Detection
	// fills them from the pre-install probe; RuntimeDevices gives exact
	// figures once a runtime is installed. Nil with a GPU profile means the
	// VRAM is unknown.
	Devices []infer.Device
	// TotalRAM and AvailableRAM are host memory in bytes. RAMKnown false leaves
	// RAM guidance at catalog.RAMUnknown.
	TotalRAM, AvailableRAM uint64
	RAMKnown               bool
}

// DetectHost fills a Host from the running machine.
func DetectHost() Host {
	total, available, ok := hostMemory()
	return Host{
		GOOS: runtime.GOOS, GOARCH: runtime.GOARCH,
		TotalRAM: total, AvailableRAM: available, RAMKnown: ok,
	}.detect()
}

// resolved fills unset platform fields and infers RAMKnown when the caller
// supplied memory figures.
func (h Host) resolved() Host {
	if h.GOOS == "" {
		h.GOOS = runtime.GOOS
	}
	if h.GOARCH == "" {
		h.GOARCH = runtime.GOARCH
	}
	if h.Profile == "" {
		h.Profile = ProfileCPU
		if h.GOOS == "darwin" && h.GOARCH == "arm64" {
			h.Profile = ProfileMetal
		}
	}
	if !h.RAMKnown && (h.TotalRAM > 0 || h.AvailableRAM > 0) {
		h.RAMKnown = true
	}
	return h
}

func (h Host) zero() bool {
	return h.GOOS == "" && h.GOARCH == "" && h.Profile == "" &&
		h.TotalRAM == 0 && h.AvailableRAM == 0 && !h.RAMKnown && h.Devices == nil
}

// Target returns the platform triple used for llama.cpp, whisper.cpp and
// stable-diffusion.cpp, for example linux-amd64-cpu.
func (h Host) Target() string {
	r := h.resolved()
	return r.GOOS + "-" + r.GOARCH + "-" + r.Profile
}
