//go:build !linux && !darwin

package runtime

// Other builds expose the portable gauges and report the platform probes they
// do not implement as zero so the exposition shape stays stable.
func processRSSBytes() uint64 { return 0 }
func hostRSSBytes() uint64    { return 0 }
func processOpenFDs() int     { return 0 }
