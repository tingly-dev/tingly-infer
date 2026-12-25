package setup

import "runtime"

// Host describes the machine a plan targets. The zero value selects the
// running host, including the host's memory.
type Host struct {
	// GOOS and GOARCH select the target platform; empty uses runtime.GOOS and
	// runtime.GOARCH.
	GOOS, GOARCH string
	// Profile selects the native acceleration target: cpu, metal, amd or cuda.
	// Empty means cpu, matching the default binary build.
	Profile string
	// TotalRAM and AvailableRAM are host memory in bytes. RAMKnown false leaves
	// RAM guidance at catalog.RAMUnknown.
	TotalRAM, AvailableRAM uint64
	RAMKnown               bool
}

// DetectHost fills a Host from the running machine.
func DetectHost() Host {
	total, available, ok := hostMemory()
	return Host{
		GOOS: runtime.GOOS, GOARCH: runtime.GOARCH, Profile: "cpu",
		TotalRAM: total, AvailableRAM: available, RAMKnown: ok,
	}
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
		h.Profile = "cpu"
	}
	if !h.RAMKnown && (h.TotalRAM > 0 || h.AvailableRAM > 0) {
		h.RAMKnown = true
	}
	return h
}

func (h Host) zero() bool {
	return h.GOOS == "" && h.GOARCH == "" && h.Profile == "" &&
		h.TotalRAM == 0 && h.AvailableRAM == 0 && !h.RAMKnown
}

// Target returns the platform triple used for llama.cpp, whisper.cpp and
// stable-diffusion.cpp, for example linux-amd64-cpu.
func (h Host) Target() string {
	r := h.resolved()
	return r.GOOS + "-" + r.GOARCH + "-" + r.Profile
}
