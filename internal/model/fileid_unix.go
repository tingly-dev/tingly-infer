//go:build unix

package model

import (
	"os"
	"syscall"
)

// fileIdentity returns the device and inode that identify a file's content
// slot. Together with size and mtime they key a cached digest: a replaced or
// truncated file changes at least one of them.
func fileIdentity(st os.FileInfo) (dev, ino uint64, ok bool) {
	sys, ok := st.Sys().(*syscall.Stat_t)
	if !ok {
		return 0, 0, false
	}
	return uint64(sys.Dev), uint64(sys.Ino), true
}
