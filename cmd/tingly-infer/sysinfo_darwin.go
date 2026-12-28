//go:build darwin

package main

import (
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"golang.org/x/sys/unix"
)

func diskFree(path string) (free, total uint64, ok bool) {
	var st unix.Statfs_t
	if err := unix.Statfs(path, &st); err != nil {
		return 0, 0, false
	}
	bsize := uint64(st.Bsize)
	return uint64(st.Bavail) * bsize, st.Blocks * bsize, true
}

// hostMemory reports installed and available memory. Available comes from the
// same sysctl/vm_stat reading the memory-pressure monitor uses (free +
// inactive + speculative pages); if that fails only the total is known and
// available stays zero, which doctor treats as unknown.
func hostMemory() (total, available uint64, ok bool) {
	if r, err := memory.NewProbe().Read(); err == nil {
		return r.Total, r.Available, true
	}
	total, err := unix.SysctlUint64("hw.memsize")
	if err != nil {
		return 0, 0, false
	}
	return total, 0, true
}
