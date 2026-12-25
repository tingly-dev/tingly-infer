//go:build darwin

package setup

import "golang.org/x/sys/unix"

// hostMemory reports installed memory. macOS has no portable "available"
// figure without sampling vm_stat, so available stays zero.
func hostMemory() (total, available uint64, ok bool) {
	total, err := unix.SysctlUint64("hw.memsize")
	if err != nil {
		return 0, 0, false
	}
	return total, 0, true
}
