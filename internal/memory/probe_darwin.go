//go:build darwin

package memory

import (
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
	vmstat := p.VMStat
	if vmstat == nil {
		vmstat = defaultVMStat
	}
	return ReadDarwin(sysctl, vmstat)
}

func defaultVMStat() (string, error) {
	out, err := exec.Command("/usr/bin/vm_stat").Output()
	if err != nil {
		return "", err
	}
	return string(out), nil
}
