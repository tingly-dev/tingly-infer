//go:build windows

package model

import (
	"os"

	"golang.org/x/sys/windows"
)

// fileIdentity returns the volume serial number and 64-bit file index that
// identify a file's content slot. os.FileInfo on Windows carries no index, so
// this opens the path for attributes only. A zero index is rejected for the
// same reason as a zero inode on Unix: it cannot distinguish files.
func fileIdentity(path string, _ os.FileInfo) (dev, ino uint64, ok bool) {
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return 0, 0, false
	}
	h, err := windows.CreateFile(p, windows.FILE_READ_ATTRIBUTES,
		windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE,
		nil, windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS, 0)
	if err != nil {
		return 0, 0, false
	}
	defer windows.CloseHandle(h)
	var info windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(h, &info); err != nil {
		return 0, 0, false
	}
	ino = uint64(info.FileIndexHigh)<<32 | uint64(info.FileIndexLow)
	if ino == 0 {
		return 0, 0, false
	}
	return uint64(info.VolumeSerialNumber), ino, true
}
