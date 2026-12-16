//go:build !linux && !darwin && !windows

package main

func diskFree(path string) (free, total uint64, ok bool) { return 0, 0, false }

func hostMemory() (total, available uint64, ok bool) { return 0, 0, false }
