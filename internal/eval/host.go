package eval

import (
	"fmt"
	"os"
	"runtime"
	"strings"
)

// Hardware is the machine description recorded in a baseline fingerprint.
type Hardware struct {
	CPUModel string `json:"cpu_model"`
	Cores    int    `json:"cores"`
	RAMBytes uint64 `json:"ram_bytes"`
	GPU      string `json:"gpu"`
}

// DetectHardware reports the host hardware. CPU model and RAM come from
// /proc on Linux; other platforms report "unknown" and zero RAM. GPU is
// "none" unless the caller records a device name.
func DetectHardware(gpu string) Hardware {
	if strings.TrimSpace(gpu) == "" {
		gpu = "none"
	}
	h := Hardware{CPUModel: "unknown", Cores: runtime.NumCPU(), GPU: gpu}
	if runtime.GOOS == "linux" {
		if model := linuxCPUModel(); model != "" {
			h.CPUModel = model
		}
		if ram := linuxMemTotal(); ram > 0 {
			h.RAMBytes = ram
		}
	}
	return h
}

func linuxCPUModel() string {
	data, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(data), "\n") {
		key, val, ok := strings.Cut(line, ":")
		if ok && strings.TrimSpace(key) == "model name" {
			if v := strings.TrimSpace(val); v != "" {
				return v
			}
		}
	}
	return ""
}

func linuxMemTotal() uint64 {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "MemTotal:" {
			var kb uint64
			if _, err := fmt.Sscanf(fields[1], "%d", &kb); err == nil {
				return kb << 10
			}
		}
	}
	return 0
}

// OSName is the operating system and architecture recorded in fingerprints
// and reports.
func OSName() string {
	return runtime.GOOS + "/" + runtime.GOARCH
}
