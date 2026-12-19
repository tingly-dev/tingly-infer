package artifact

import (
	"encoding/binary"
	"math"
	"runtime"
	"strconv"
	"strings"
)

// This file holds the pure parsing and selection logic shared by the platform
// probes. It is compiled on every platform, so the macOS and Linux collection
// paths can be tested on a Linux host with injected sysctl/file readers.

// ParseCPUModel extracts the CPU brand string from /proc/cpuinfo text. It
// prefers "model name" and falls back to "Hardware" / "Processor" (common on
// ARM systems).
func ParseCPUModel(data string) string {
	var hardware, processor string
	for _, line := range strings.Split(data, "\n") {
		key, value, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		value = strings.TrimSpace(value)
		if value == "" {
			continue
		}
		switch strings.TrimSpace(key) {
		case "model name":
			return value
		case "Hardware":
			hardware = value
		case "Processor":
			processor = value
		}
	}
	if hardware != "" {
		return hardware
	}
	return processor
}

// ParseMemTotal extracts MemTotal from /proc/meminfo text as bytes. It
// returns 0 when the field is missing or malformed.
func ParseMemTotal(data string) uint64 {
	for _, line := range strings.Split(data, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || fields[0] != "MemTotal:" {
			continue
		}
		kb, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			return 0
		}
		if len(fields) > 2 && strings.EqualFold(fields[2], "kB") {
			return kb << 10
		}
		return kb
	}
	return 0
}

// ParseLoadAvg parses the first three values of /proc/loadavg (or any
// whitespace-separated "1 5 15" load average line). It returns nil unless all
// three values are finite, non-negative numbers.
func ParseLoadAvg(text string) []float64 {
	fields := strings.Fields(text)
	if len(fields) < 3 {
		return nil
	}
	out := make([]float64, 0, 3)
	for _, f := range fields[:3] {
		v, err := strconv.ParseFloat(f, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return nil
		}
		out = append(out, v)
	}
	return out
}

// ParseOSRelease extracts PRETTY_NAME from /etc/os-release text.
func ParseOSRelease(data string) string {
	for _, line := range strings.Split(data, "\n") {
		key, value, ok := strings.Cut(line, "=")
		if !ok || strings.TrimSpace(key) != "PRETTY_NAME" {
			continue
		}
		value = strings.TrimSpace(value)
		if len(value) >= 2 && ((value[0] == '"' && value[len(value)-1] == '"') || (value[0] == '\'' && value[len(value)-1] == '\'')) {
			value = value[1 : len(value)-1]
		}
		return strings.TrimSpace(value)
	}
	return ""
}

// ParseProcStatus extracts VmRSS and VmHWM (peak RSS) from /proc/self/status
// text as bytes. Missing fields yield 0.
func ParseProcStatus(data string) (rss, peak uint64) {
	for _, line := range strings.Split(data, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		kb, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "VmRSS:":
			rss = kb << 10
		case "VmHWM:":
			peak = kb << 10
		}
	}
	return rss, peak
}

// ParseNvidiaModel extracts the "Model: ..." line from a
// /proc/driver/nvidia/gpus/*/information file.
func ParseNvidiaModel(data string) string {
	for _, line := range strings.Split(data, "\n") {
		key, value, ok := strings.Cut(line, ":")
		if ok && strings.TrimSpace(key) == "Model" {
			return strings.TrimSpace(value)
		}
	}
	return ""
}

// ParsePSRSSBytes parses the output of `ps -o rss= -p <pid>` (KiB on macOS and
// Linux) into bytes.
func ParsePSRSSBytes(out string) uint64 {
	fields := strings.Fields(out)
	if len(fields) == 0 {
		return 0
	}
	kb, err := strconv.ParseUint(fields[0], 10, 64)
	if err != nil {
		return 0
	}
	return kb << 10
}

// FormatDarwinOSVersion formats macOS product version and build as
// "macOS <product> (<build>)".
func FormatDarwinOSVersion(product, build string) string {
	product, build = strings.TrimSpace(product), strings.TrimSpace(build)
	switch {
	case product != "" && build != "":
		return "macOS " + product + " (" + build + ")"
	case product != "":
		return "macOS " + product
	case build != "":
		return "macOS (" + build + ")"
	default:
		return ""
	}
}

// ParseDarwinLoadAvg decodes the raw vm.loadavg sysctl value: three
// native-endian fixpt_t (uint32) load averages followed by a long fscale.
func ParseDarwinLoadAvg(raw []byte) []float64 {
	if len(raw) < 12 {
		return nil
	}
	// On 64-bit Darwin the long fscale sits at offset 16 (after 12 bytes of
	// uint32 values and 4 bytes of alignment padding); accept the packed
	// 32-bit layout at offset 12 as a fallback.
	fscale := uint64(2048)
	if len(raw) >= 24 {
		if v := binary.NativeEndian.Uint64(raw[16:24]); v > 0 {
			fscale = v
		}
	} else if len(raw) >= 16 {
		if v := uint64(binary.NativeEndian.Uint32(raw[12:16])); v > 0 {
			fscale = v
		}
	}
	out := make([]float64, 3)
	for i := range out {
		out[i] = float64(binary.NativeEndian.Uint32(raw[i*4:i*4+4])) / float64(fscale)
	}
	return out
}

// rusageMaxrssBytes converts a getrusage ru_maxrss value to bytes. macOS
// reports bytes; Linux reports KiB.
func rusageMaxrssBytes(maxrss int64, goos string) uint64 {
	if maxrss <= 0 {
		return 0
	}
	if goos == "darwin" {
		return uint64(maxrss)
	}
	return uint64(maxrss) << 10
}

type sysctls struct {
	str func(name string) (string, error)
	u64 func(name string) (uint64, error)
	raw func(name string) ([]byte, error)
}

// collectDarwin builds a Host from injected sysctl readers. It mirrors
// macOS's sysctl queries without cgo: machdep.cpu.brand_string, hw.memsize,
// kern.osproductversion / kern.osversion and vm.loadavg.
func collectDarwin(s sysctls) Host {
	h := Host{OS: "darwin", Arch: runtime.GOARCH, Cores: runtime.NumCPU()}
	if s.str != nil {
		if brand, err := s.str("machdep.cpu.brand_string"); err == nil {
			h.CPUModel = strings.TrimSpace(brand)
		}
		product, _ := s.str("kern.osproductversion")
		build, _ := s.str("kern.osversion")
		h.OSVersion = FormatDarwinOSVersion(product, build)
	}
	if s.u64 != nil {
		if mem, err := s.u64("hw.memsize"); err == nil {
			h.RAMBytes = mem
		}
	}
	if s.raw != nil {
		if raw, err := s.raw("vm.loadavg"); err == nil {
			h.LoadAvg = ParseDarwinLoadAvg(raw)
		}
	}
	// Apple Silicon uses a unified GPU named after the SoC, which is what
	// machdep.cpu.brand_string reports ("Apple M2 Max").
	if strings.HasPrefix(h.CPUModel, "Apple") {
		h.GPU = h.CPUModel
	}
	return h
}

type hostFiles struct {
	read func(path string) ([]byte, error)
	glob func(pattern string) ([]string, error)
}

// collectLinux builds a Host from injected file readers (/proc and
// /etc/os-release).
func collectLinux(f hostFiles) Host {
	h := Host{OS: "linux", Arch: runtime.GOARCH, Cores: runtime.NumCPU()}
	read := func(path string) string {
		if f.read == nil {
			return ""
		}
		b, err := f.read(path)
		if err != nil {
			return ""
		}
		return string(b)
	}
	h.CPUModel = ParseCPUModel(read("/proc/cpuinfo"))
	h.RAMBytes = ParseMemTotal(read("/proc/meminfo"))
	h.LoadAvg = ParseLoadAvg(read("/proc/loadavg"))
	pretty := ParseOSRelease(read("/etc/os-release"))
	kernel := strings.TrimSpace(read("/proc/sys/kernel/osrelease"))
	switch {
	case pretty != "" && kernel != "":
		h.OSVersion = pretty + " (Linux " + kernel + ")"
	case pretty != "":
		h.OSVersion = pretty
	case kernel != "":
		h.OSVersion = "Linux " + kernel
	}
	if f.glob != nil {
		if paths, err := f.glob("/proc/driver/nvidia/gpus/*/information"); err == nil && len(paths) > 0 {
			if b, err := f.read(paths[0]); err == nil {
				h.GPU = ParseNvidiaModel(string(b))
			}
		}
	}
	return h
}
