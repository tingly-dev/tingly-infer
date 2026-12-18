//go:build linux

package memory

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

// Meminfo holds the /proc/meminfo fields the memory pressure probe uses.
// Values are bytes. HasAvailable reports whether the kernel supplied
// MemAvailable; older kernels omit it and Available falls back to
// MemFree + Buffers + Cached + SReclaimable.
type Meminfo struct {
	Total        uint64
	Available    uint64
	Free         uint64
	Buffers      uint64
	Cached       uint64
	SReclaimable uint64
	HasAvailable bool
}

// ParseMeminfo parses /proc/meminfo text into byte counts. It rejects input
// without a positive MemTotal or with a malformed recognized field.
func ParseMeminfo(data string) (Meminfo, error) {
	var m Meminfo
	for line := range strings.SplitSeq(data, "\n") {
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		var (
			value uint64
			known bool
		)
		switch key {
		case "MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached", "SReclaimable":
			known = true
		}
		if !known {
			continue
		}
		n, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			return Meminfo{}, fmt.Errorf("meminfo %s: %w", key, err)
		}
		unit := uint64(1)
		if len(fields) > 1 && strings.EqualFold(fields[1], "kB") {
			unit = 1 << 10
		} else if len(fields) > 1 && !strings.EqualFold(fields[1], "B") {
			return Meminfo{}, fmt.Errorf("meminfo %s: unexpected unit %q", key, fields[1])
		}
		if n > ^uint64(0)/unit {
			return Meminfo{}, fmt.Errorf("meminfo %s: value overflows bytes", key)
		}
		value = n * unit
		switch key {
		case "MemTotal":
			m.Total = value
		case "MemAvailable":
			m.Available, m.HasAvailable = value, true
		case "MemFree":
			m.Free = value
		case "Buffers":
			m.Buffers = value
		case "Cached":
			m.Cached = value
		case "SReclaimable":
			m.SReclaimable = value
		}
	}
	if m.Total == 0 {
		return Meminfo{}, errors.New("meminfo: missing MemTotal")
	}
	if !m.HasAvailable {
		m.Available = m.Free + m.Buffers + m.Cached + m.SReclaimable
	}
	if m.Available > m.Total {
		m.Available = m.Total
	}
	return m, nil
}

// ParsePSI parses /proc/pressure/memory. It recognizes the "some" and "full"
// lines; unknown lines are ignored, but malformed recognized lines fail.
func ParsePSI(data string) (PSI, error) {
	var p PSI
	var found bool
	for line := range strings.SplitSeq(data, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		var dst *PSIStat
		switch fields[0] {
		case "some":
			dst, found = &p.Some, true
		case "full":
			dst, found = &p.Full, true
		default:
			continue
		}
		for _, field := range fields[1:] {
			key, val, ok := strings.Cut(field, "=")
			if !ok {
				return PSI{}, fmt.Errorf("psi: malformed field %q", field)
			}
			switch key {
			case "avg10", "avg60", "avg300":
				f, err := strconv.ParseFloat(val, 64)
				if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f < 0 {
					return PSI{}, fmt.Errorf("psi %s: invalid %s=%q", fields[0], key, val)
				}
				switch key {
				case "avg10":
					dst.Avg10 = f
				case "avg60":
					dst.Avg60 = f
				case "avg300":
					dst.Avg300 = f
				}
			case "total":
				n, err := strconv.ParseUint(val, 10, 64)
				if err != nil {
					return PSI{}, fmt.Errorf("psi %s: invalid total=%q", fields[0], val)
				}
				dst.TotalMicros = n
			}
		}
	}
	if !found {
		return PSI{}, errors.New("psi: no some or full line")
	}
	return p, nil
}

// LinuxProbe reads memory availability from /proc/meminfo and, when present,
// stall figures from /proc/pressure/memory. Empty paths select the defaults.
type LinuxProbe struct {
	MeminfoPath string
	PSIPath     string
}

// NewProbe returns the platform memory pressure probe.
func NewProbe() Probe { return LinuxProbe{} }

func (p LinuxProbe) Read() (Reading, error) {
	meminfoPath := p.MeminfoPath
	if meminfoPath == "" {
		meminfoPath = "/proc/meminfo"
	}
	data, err := os.ReadFile(meminfoPath)
	if err != nil {
		return Reading{}, err
	}
	mi, err := ParseMeminfo(string(data))
	if err != nil {
		return Reading{}, err
	}
	reading := Reading{Available: mi.Available, Total: mi.Total}
	psiPath := p.PSIPath
	if psiPath == "" {
		psiPath = "/proc/pressure/memory"
	}
	// PSI is optional: kernels built without CONFIG_PSI have no file, and a
	// malformed optional file must not hide the authoritative meminfo reading.
	if psi, err := os.ReadFile(psiPath); err == nil {
		if parsed, err := ParsePSI(string(psi)); err == nil {
			reading.PSI = sanitizePSI(&parsed)
		}
	}
	return reading, nil
}
