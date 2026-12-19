//go:build !linux && !darwin

package artifact

import (
	"os"
	"strings"
)

func platformOSVersion() string { return "" }

// platformCPUModel falls back to PROCESSOR_IDENTIFIER (set on Windows).
func platformCPUModel() string { return strings.TrimSpace(os.Getenv("PROCESSOR_IDENTIFIER")) }

func platformRAMBytes() uint64 { return 0 }

func platformLoadAvg() []float64 { return nil }

func platformGPU() string { return "" }

func platformProcessRSS() uint64 { return 0 }

func platformProcessPeakRSS() uint64 { return 0 }
