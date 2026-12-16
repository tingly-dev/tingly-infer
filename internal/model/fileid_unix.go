//go:build unix

package model

import (
	"os"
	"syscall"
)

// fileIdentity returns the device and inode that identify a file's content
// slot. Together with size and mtime they key a cached digest: a replaced or
// truncated file changes at least one of them. A zero inode is rejected because
// some mounts report it for every file, leaving only size and mtime. The path
// is unused: stat already carries the identity on Unix.
func fileIdentity(_ string, st os.FileInfo) (dev, ino uint64, ok bool) {
	sys, ok := st.Sys().(*syscall.Stat_t)
	if !ok {
		return 0, 0, false
	}
	// Inode zero is not a usable slot: some network and FUSE mounts report it
	// for every file, which would reduce the key to size and mtime.
	if sys.Ino == 0 {
		return 0, 0, false
	}
	return uint64(sys.Dev), uint64(sys.Ino), true
}
