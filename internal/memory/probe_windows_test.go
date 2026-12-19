//go:build windows

package memory

import (
	"errors"
	"strings"
	"testing"

	"golang.org/x/sys/windows"
)

func TestCallMemoryStatusErrorSemantics(t *testing.T) {
	// BOOL success is authoritative even when GetLastError is Errno(0)
	// (LazyProc.Call always returns a non-nil error wrapper).
	m, err := callMemoryStatus(func(m *memoryStatusEx) (uintptr, error) {
		m.TotalPhys, m.AvailPhys = 16000, 8000
		return 1, windows.Errno(0)
	})
	if err != nil || m.TotalPhys != 16000 || m.AvailPhys != 8000 {
		t.Fatalf("success with Errno(0): %+v %v", m, err)
	}
	// A stale nonzero last-error on BOOL success must not fail the call.
	m, err = callMemoryStatus(func(m *memoryStatusEx) (uintptr, error) {
		m.TotalPhys, m.AvailPhys = 100, 50
		return 1, windows.ERROR_INVALID_PARAMETER
	})
	if err != nil || m.TotalPhys != 100 || m.AvailPhys != 50 {
		t.Fatalf("success with stale error: %+v %v", m, err)
	}
	// BOOL failure with GetLastError 0 yields a clear generic error, not
	// Errno(0) ("The operation completed successfully").
	_, err = callMemoryStatus(func(*memoryStatusEx) (uintptr, error) {
		return 0, windows.Errno(0)
	})
	if err == nil || errors.Is(err, windows.ERROR_SUCCESS) || !strings.Contains(err.Error(), "GlobalMemoryStatusEx failed") {
		t.Fatalf("failure with Errno(0): %v", err)
	}
	// BOOL failure with a real last-error preserves the Windows error code.
	_, err = callMemoryStatus(func(*memoryStatusEx) (uintptr, error) {
		return 0, windows.ERROR_INVALID_PARAMETER
	})
	if !errors.Is(err, windows.ERROR_INVALID_PARAMETER) {
		t.Fatalf("failure with real errno lost code: %v", err)
	}
	// A nil error from an injected caller is handled like a zero last-error.
	_, err = callMemoryStatus(func(*memoryStatusEx) (uintptr, error) { return 0, nil })
	if err == nil || !strings.Contains(err.Error(), "GlobalMemoryStatusEx failed") {
		t.Fatalf("failure with nil error: %v", err)
	}
}

func TestWindowsProbeInjectedStatus(t *testing.T) {
	p := WindowsProbe{Status: func() (uint64, uint64, error) { return 1000, 2000, nil }}
	r, err := p.Read()
	if err != nil || r.Total != 1000 || r.Available != 1000 {
		t.Fatalf("clamp/read: %+v %v", r, err)
	}
	p = WindowsProbe{Status: func() (uint64, uint64, error) { return 0, 0, nil }}
	if _, err := p.Read(); err == nil {
		t.Fatal("zero total accepted")
	}
	want := errors.New("call failed")
	p = WindowsProbe{Status: func() (uint64, uint64, error) { return 0, 0, want }}
	if _, err := p.Read(); !errors.Is(err, want) {
		t.Fatalf("status error lost: %v", err)
	}
}
