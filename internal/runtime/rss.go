package runtime

import (
	"encoding/binary"
	"strconv"
	"strings"
)

// parseStatmRSS returns the resident set size in bytes from the first two
// fields of /proc/self/statm (size, resident) and the system page size.
func parseStatmRSS(data string, pageSize uint64) uint64 {
	fields := strings.Fields(data)
	if len(fields) < 2 {
		return 0
	}
	pages, err := strconv.ParseUint(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	if pageSize != 0 && pages > ^uint64(0)/pageSize {
		return 0
	}
	return pages * pageSize
}

// rusage_info_v2 is macOS's <sys/resource.h> record filled by
// proc_pid_rusage(pid, RUSAGE_INFO_V2, ...). The struct starts with a 16-byte
// UUID followed by uint64 fields: user_time, system_time, pkg_idle_wkups,
// interrupt_wkups, pageins, wired_size, resident_size, phys_footprint, ...
// The layout is fixed by the macOS ABI; the constants live here without a
// build tag so the parser is covered by tests on every platform.
const (
	rusageInfoV2               = 2
	rusageInfoV2Size           = 160 // sizeof(struct rusage_info_v2)
	rusageInfoV2ResidentOffset = 16 + 6*8
)

// parseRusageResidentSize extracts ri_resident_size from a RUSAGE_INFO_V2
// buffer. A short buffer or zeroed result yields 0.
func parseRusageResidentSize(buf []byte) uint64 {
	if len(buf) < rusageInfoV2ResidentOffset+8 {
		return 0
	}
	return binary.NativeEndian.Uint64(buf[rusageInfoV2ResidentOffset:])
}
