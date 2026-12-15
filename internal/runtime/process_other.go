//go:build !linux

package runtime

// Non-Linux builds expose the portable gauges and report the procfs-only
// values as zero so the exposition shape stays stable across platforms.
func processRSSBytes() uint64 { return 0 }
func processOpenFDs() int     { return 0 }
