//go:build darwin

package artifact

import (
	"os"
	"os/exec"
	"strconv"

	"golang.org/x/sys/unix"
)

func darwinSysctls() sysctls {
	return sysctls{
		str: func(name string) (string, error) { return unix.Sysctl(name) },
		u64: func(name string) (uint64, error) { return unix.SysctlUint64(name) },
		raw: func(name string) ([]byte, error) { return unix.SysctlRaw(name) },
	}
}

func platformOSVersion() string { return collectDarwin(darwinSysctls()).OSVersion }
func platformCPUModel() string  { return collectDarwin(darwinSysctls()).CPUModel }
func platformRAMBytes() uint64  { return collectDarwin(darwinSysctls()).RAMBytes }
func platformLoadAvg() []float64 {
	return collectDarwin(darwinSysctls()).LoadAvg
}
func platformGPU() string { return collectDarwin(darwinSysctls()).GPU }

// platformProcessRSS asks ps for the current process RSS on macOS without
// cgo. The value is reported in KiB.
func platformProcessRSS() uint64 {
	out, err := exec.Command("ps", "-o", "rss=", "-p", strconv.Itoa(os.Getpid())).Output()
	if err != nil {
		return 0
	}
	return ParsePSRSSBytes(string(out))
}

// platformProcessPeakRSS reads getrusage; ru_maxrss is in bytes on macOS.
func platformProcessPeakRSS() uint64 {
	var ru unix.Rusage
	if err := unix.Getrusage(unix.RUSAGE_SELF, &ru); err != nil {
		return 0
	}
	return rusageMaxrssBytes(int64(ru.Maxrss), "darwin")
}
