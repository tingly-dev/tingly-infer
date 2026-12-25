//go:build linux

package setup

import (
	"os"
	"strconv"
	"strings"
)

func hostMemory() (total, available uint64, ok bool) {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, 0, false
	}
	var haveTotal, haveAvail bool
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		kb, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total, haveTotal = kb<<10, true
		case "MemAvailable:":
			available, haveAvail = kb<<10, true
		}
	}
	return total, available, haveTotal || haveAvail
}
