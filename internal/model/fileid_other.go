//go:build !unix && !windows

package model

import "os"

// fileIdentity has no device and inode on this platform. The digest cache
// deliberately declines to store or reuse an entry there: a size and mtime key
// alone is too weak to skip re-reading a trusted checkpoint.
func fileIdentity(string, os.FileInfo) (dev, ino uint64, ok bool) {
	return 0, 0, false
}
