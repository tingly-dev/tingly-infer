package memory

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// VMStat is the subset of macOS vm_stat output used to estimate available
// memory. PageSize is zero when the header did not report one.
type VMStat struct {
	FreePages        uint64
	InactivePages    uint64
	SpeculativePages uint64
	PageSize         uint64
}

// ParseVMStat parses the text printed by macOS vm_stat. The header's
// "(page size of N bytes)" is optional; all three page counters are required.
func ParseVMStat(data string) (VMStat, error) {
	var v VMStat
	var free, inactive, speculative bool
	for line := range strings.SplitSeq(data, "\n") {
		if v.PageSize == 0 {
			if i := strings.Index(line, "page size of "); i >= 0 {
				rest := line[i+len("page size of "):]
				if j := strings.Index(rest, " bytes"); j > 0 {
					if n, err := strconv.ParseUint(strings.TrimSpace(rest[:j]), 10, 64); err == nil {
						v.PageSize = n
					}
				}
			}
		}
		key, value, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		var dst *uint64
		var seen *bool
		switch key {
		case "Pages free":
			dst, seen = &v.FreePages, &free
		case "Pages inactive":
			dst, seen = &v.InactivePages, &inactive
		case "Pages speculative":
			dst, seen = &v.SpeculativePages, &speculative
		default:
			continue
		}
		value = strings.TrimSpace(value)
		value = strings.TrimSuffix(value, ".")
		n, err := strconv.ParseUint(value, 10, 64)
		if err != nil {
			return VMStat{}, fmt.Errorf("vm_stat %s: %w", key, err)
		}
		*dst, *seen = n, true
	}
	if !free || !inactive || !speculative {
		return VMStat{}, errors.New("vm_stat: missing Pages free, inactive or speculative")
	}
	return v, nil
}
