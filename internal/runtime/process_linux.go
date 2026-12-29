//go:build linux

package runtime

import (
	"os"
)

// processRSSBytes reads the resident field of /proc/self/statm in pages.
func processRSSBytes() uint64 {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	return parseStatmRSS(string(data), uint64(os.Getpagesize()))
}

// hostRSSBytes reports the process resident set size on Linux through procfs.
func hostRSSBytes() uint64 { return processRSSBytes() }

// processOpenFDs counts /proc/self/fd. The directory handle opened for the
// read is included in the count, so consecutive samples stay comparable.
func processOpenFDs() int {
	entries, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		return 0
	}
	return len(entries)
}
