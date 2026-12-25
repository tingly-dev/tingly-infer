//go:build !linux && !darwin && !windows

package setup

func hostMemory() (total, available uint64, ok bool) { return 0, 0, false }
