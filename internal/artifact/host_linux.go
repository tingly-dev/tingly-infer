//go:build linux

package artifact

import (
	"os"
	"path/filepath"
)

func platformOSVersion() string { return collectLinux(hostFiles{read: os.ReadFile}).OSVersion }

func platformCPUModel() string { return collectLinux(hostFiles{read: os.ReadFile}).CPUModel }

func platformRAMBytes() uint64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	return ParseMemTotal(string(b))
}

func platformLoadAvg() []float64 {
	b, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return nil
	}
	return ParseLoadAvg(string(b))
}

func platformGPU() string {
	return collectLinux(hostFiles{read: os.ReadFile, glob: filepath.Glob}).GPU
}

func platformProcessRSS() uint64 {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	rss, _ := ParseProcStatus(string(b))
	return rss
}

func platformProcessPeakRSS() uint64 {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	_, peak := ParseProcStatus(string(b))
	return peak
}
