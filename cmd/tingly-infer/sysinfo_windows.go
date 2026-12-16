//go:build windows

package main

import "golang.org/x/sys/windows"

func diskFree(path string) (free, total uint64, ok bool) {
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return 0, 0, false
	}
	var avail, totalBytes, freeBytes uint64
	if err := windows.GetDiskFreeSpaceEx(p, &avail, &totalBytes, &freeBytes); err != nil {
		return 0, 0, false
	}
	return avail, totalBytes, true
}

// hostMemory is unknown without an extra kernel32 binding; doctor reports the
// check as informational on Windows.
func hostMemory() (total, available uint64, ok bool) { return 0, 0, false }
