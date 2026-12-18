//go:build windows

package memory

import (
	"errors"
	"unsafe"

	"golang.org/x/sys/windows"
)

// memoryStatusEx mirrors MEMORYSTATUSEX from winbase.h.
type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

var (
	modKernel32              = windows.NewLazySystemDLL("kernel32.dll")
	procGlobalMemoryStatusEx = modKernel32.NewProc("GlobalMemoryStatusEx")
)

// WindowsProbe reads total and available physical memory through
// GlobalMemoryStatusEx. Status is injectable for tests.
type WindowsProbe struct {
	Status func() (total, available uint64, err error)
}

// NewProbe returns the platform memory pressure probe.
func NewProbe() Probe { return WindowsProbe{} }

func (p WindowsProbe) Read() (Reading, error) {
	status := p.Status
	if status == nil {
		status = globalMemoryStatus
	}
	total, available, err := status()
	if err != nil {
		return Reading{}, err
	}
	if total == 0 {
		return Reading{}, errors.New("windows: GlobalMemoryStatusEx reported zero total memory")
	}
	if available > total {
		available = total
	}
	return Reading{Available: available, Total: total}, nil
}

func globalMemoryStatus() (uint64, uint64, error) {
	var m memoryStatusEx
	m.Length = uint32(unsafe.Sizeof(m))
	r1, _, err := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&m)))
	if r1 == 0 {
		if err == nil {
			err = errors.New("windows: GlobalMemoryStatusEx failed")
		}
		return 0, 0, err
	}
	return m.TotalPhys, m.AvailPhys, nil
}
