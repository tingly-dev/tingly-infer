package artifact

import (
	"runtime"
	"strings"
)

// Host is the machine description collected from the operating system. OS is
// the Go GOOS value ("darwin", "linux", ...); Arch is GOARCH; OSVersion is a
// human-readable product/kernel description when available.
type Host struct {
	OS        string
	OSVersion string
	Arch      string
	CPUModel  string
	Cores     int
	RAMBytes  uint64
	LoadAvg   []float64
	GPU       string
}

// HostProbe holds the platform operations used to collect a Host. Nil fields
// fall back to the real platform probes; tests inject fakes to exercise the
// collection and formatting logic on any host.
type HostProbe struct {
	OSVersion func() string
	CPUModel  func() string
	RAMBytes  func() uint64
	LoadAvg   func() []float64
	GPU       func() string
}

// DefaultProbe returns the real platform probe for the current host.
func DefaultProbe() HostProbe {
	return HostProbe{
		OSVersion: platformOSVersion,
		CPUModel:  platformCPUModel,
		RAMBytes:  platformRAMBytes,
		LoadAvg:   platformLoadAvg,
		GPU:       platformGPU,
	}
}

// Host collects one host description through the probe, filling unset probe
// fields with the platform defaults.
func (p HostProbe) Host() Host {
	d := DefaultProbe()
	h := Host{OS: runtime.GOOS, Arch: runtime.GOARCH, Cores: runtime.NumCPU()}
	pickString := func(fn, fallback func() string) string {
		if fn != nil {
			return strings.TrimSpace(fn())
		}
		if fallback != nil {
			return strings.TrimSpace(fallback())
		}
		return ""
	}
	h.OSVersion = pickString(p.OSVersion, d.OSVersion)
	h.CPUModel = pickString(p.CPUModel, d.CPUModel)
	if p.RAMBytes != nil {
		h.RAMBytes = p.RAMBytes()
	} else if d.RAMBytes != nil {
		h.RAMBytes = d.RAMBytes()
	}
	if p.LoadAvg != nil {
		h.LoadAvg = p.LoadAvg()
	} else if d.LoadAvg != nil {
		h.LoadAvg = d.LoadAvg()
	}
	h.GPU = pickString(p.GPU, d.GPU)
	return h
}

// DetectHost probes the current machine.
func DetectHost() Host { return DefaultProbe().Host() }

// OSVersion returns the current operating system's version description.
func OSVersion() string { return DetectHost().OSVersion }

// LoadAvg returns the current 1/5/15-minute load averages, or nil when the
// platform does not expose them.
func LoadAvg() []float64 { return platformLoadAvg() }

// DetectHardware returns the hardware fingerprint block for the current host.
// An empty gpu is recorded as "none".
func DetectHardware(gpu string) Hardware {
	h := DetectHost()
	if strings.TrimSpace(gpu) == "" {
		gpu = "none"
	}
	return Hardware{CPUModel: h.CPUModel, Cores: h.Cores, RAMBytes: h.RAMBytes, GPU: gpu}
}

// ProcessRSS returns the current process resident set size in bytes, or 0 when
// the platform cannot report it.
func ProcessRSS() uint64 { return platformProcessRSS() }

// ProcessPeakRSS returns the process peak resident set size in bytes, or 0
// when the platform cannot report it.
func ProcessPeakRSS() uint64 { return platformProcessPeakRSS() }
