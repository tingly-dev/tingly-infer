//go:build darwin

package main

import "golang.org/x/sys/unix"

func diskFree(path string) (free, total uint64, ok bool) {
	var st unix.Statfs_t
	if err := unix.Statfs(path, &st); err != nil {
		return 0, 0, false
	}
	bsize := uint64(st.Bsize)
	return uint64(st.Bavail) * bsize, st.Blocks * bsize, true
}

// hostMemory reports the installed memory. macOS has no portable "available"
// figure without sampling vm_stat, so available stays zero and doctor treats
// it as unknown.
func hostMemory() (total, available uint64, ok bool) {
	total, err := unix.SysctlUint64("hw.memsize")
	if err != nil {
		return 0, 0, false
	}
	return total, 0, true
}
