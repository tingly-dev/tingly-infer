package memory

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// ReadDarwin builds a macOS Reading from sysctl values and, when the page
// counters are not available through sysctl, from vm_stat output. It holds no
// darwin-only code so Linux CI can test it with recorded values; DarwinProbe
// supplies the real sysctl and vm_stat.
//
// Available is free + inactive + speculative pages, capped at hw.memsize.
func ReadDarwin(sysctl func(name string) ([]byte, error), vmstat func() (string, error)) (Reading, error) {
	num := func(name string) (uint64, error) {
		b, err := sysctl(name)
		if err != nil {
			return 0, err
		}
		return sysctlUint(name, b)
	}
	total, err := num("hw.memsize")
	if err != nil {
		return Reading{}, err
	}
	if total == 0 {
		return Reading{}, errors.New("darwin: hw.memsize reported zero")
	}
	pageSize, _ := num("hw.pagesize")
	pages, paged := uint64(0), false
	if free, err := num("vm.page_free_count"); err == nil {
		if inactive, err := num("vm.page_inactive_count"); err == nil {
			if speculative, err := num("vm.page_speculative_count"); err == nil {
				pages, paged = free+inactive+speculative, true
			}
		}
	}
	if !paged || pageSize == 0 {
		if vmstat == nil {
			return Reading{}, errors.New("darwin: cannot determine free and inactive memory")
		}
		if out, err := vmstat(); err == nil {
			if vs, err := ParseVMStat(out); err == nil {
				pages = vs.FreePages + vs.InactivePages + vs.SpeculativePages
				if vs.PageSize > 0 {
					pageSize = vs.PageSize
				}
				paged = true
			}
		}
	}
	if !paged || pageSize == 0 {
		return Reading{}, errors.New("darwin: cannot determine free and inactive memory")
	}
	available := uint64(math.MaxUint64)
	if pages <= math.MaxUint64/pageSize {
		available = pages * pageSize
	}
	if available > total {
		available = total
	}
	r := Reading{Available: available, Total: total}
	if level, err := num("kern.memorystatus_vm_pressure_level"); err == nil {
		switch {
		case level >= 4:
			r.OSPressure = "critical"
		case level >= 2:
			r.OSPressure = "warning"
		case level == 1:
			r.OSPressure = "normal"
		}
	}
	return r, nil
}

func sysctlUint(name string, b []byte) (uint64, error) {
	switch len(b) {
	case 4:
		return uint64(binary.NativeEndian.Uint32(b)), nil
	case 8:
		return binary.NativeEndian.Uint64(b), nil
	}
	return 0, fmt.Errorf("sysctl %s: unexpected %d-byte value", name, len(b))
}
