//go:build darwin

package memory

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os/exec"

	"golang.org/x/sys/unix"
)

// DarwinProbe reads total memory, free/inactive/speculative page counts and
// the kernel memory pressure level through sysctl, falling back to vm_stat for
// the page counters. Sysctl and VMStat are injectable for tests.
type DarwinProbe struct {
	Sysctl func(name string) ([]byte, error)
	VMStat func() (string, error)
}

// NewProbe returns the platform memory pressure probe.
func NewProbe() Probe { return DarwinProbe{} }

func (p DarwinProbe) Read() (Reading, error) {
	sysctl := p.Sysctl
	if sysctl == nil {
		sysctl = func(name string) ([]byte, error) { return unix.SysctlRaw(name) }
	}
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
		vmstat := p.VMStat
		if vmstat == nil {
			vmstat = defaultVMStat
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

func defaultVMStat() (string, error) {
	out, err := exec.Command("/usr/bin/vm_stat").Output()
	if err != nil {
		return "", err
	}
	return string(out), nil
}
