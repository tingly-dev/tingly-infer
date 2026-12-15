//go:build linux

package runtime

import (
	"os"
	"strconv"
	"strings"
)

// processRSSBytes reads the resident field of /proc/self/statm in pages.
func processRSSBytes() uint64 {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0
	}
	pages, err := strconv.ParseUint(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	return pages * uint64(os.Getpagesize())
}

// processOpenFDs counts /proc/self/fd. The directory handle opened for the
// read is included in the count, so consecutive samples stay comparable.
func processOpenFDs() int {
	entries, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		return 0
	}
	return len(entries)
}
