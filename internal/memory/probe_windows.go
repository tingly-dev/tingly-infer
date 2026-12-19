//go:build windows

package memory

import (
	"errors"
	"fmt"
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

// callMemoryStatus invokes GlobalMemoryStatusEx through call and interprets
// its BOOL result plus GetLastError. Win32 reports success through the BOOL
// return value, not the thread's last-error code: LazyProc.Call always returns
// a non-nil error derived from GetLastError, so a successful call can carry
// Errno(0) and a failed call can also report 0 (or a stale code). Only treat a
// nonzero error code on a zero BOOL as a real error; otherwise report a
// generic failure rather than a misleading Errno(0) message.
func callMemoryStatus(call func(*memoryStatusEx) (uintptr, error)) (memoryStatusEx, error) {
	var m memoryStatusEx
	m.Length = uint32(unsafe.Sizeof(m))
	r1, callErr := call(&m)
	if r1 == 0 {
		if callErr != nil && !errors.Is(callErr, windows.ERROR_SUCCESS) {
			return memoryStatusEx{}, fmt.Errorf("windows: GlobalMemoryStatusEx failed: %w", callErr)
		}
		return memoryStatusEx{}, errors.New("windows: GlobalMemoryStatusEx failed")
	}
	return m, nil
}

func globalMemoryStatus() (uint64, uint64, error) {
	m, err := callMemoryStatus(func(m *memoryStatusEx) (uintptr, error) {
		r1, _, lastErr := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(m)))
		return r1, lastErr
	})
	if err != nil {
		return 0, 0, err
	}
	return m.TotalPhys, m.AvailPhys, nil
}
