package memory

import (
	"encoding/binary"
	"errors"
	"testing"
)

// fakeSysctl answers like macOS: hw.memsize and hw.pagesize are 8 bytes, the
// vm.page_*_count counters and the pressure level 4 bytes.
func fakeSysctl(values map[string]uint64) func(string) ([]byte, error) {
	return func(name string) ([]byte, error) {
		v, ok := values[name]
		if !ok {
			return nil, errors.New("sysctl: unknown oid " + name)
		}
		switch name {
		case "hw.memsize", "hw.pagesize":
			return binary.NativeEndian.AppendUint64(nil, v), nil
		}
		return binary.NativeEndian.AppendUint32(nil, uint32(v)), nil
	}
}

// vm_stat on a 32 GB Apple Silicon Mac (16 KiB pages).
const appleVMStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            700000.
Pages inactive:                          290000.
Pages speculative:                         5000.
Pages throttled:                              0.
Pages wired down:                        200000.
Pages purgeable:                          12000.
"Translation faults":                 123456789.
Pages stored in compressor:              150000.
`

func TestReadDarwinSysctl(t *testing.T) {
	r, err := ReadDarwin(fakeSysctl(map[string]uint64{
		"hw.memsize": 32 << 30, "hw.pagesize": 16384,
		"vm.page_free_count": 100000, "vm.page_inactive_count": 300000, "vm.page_speculative_count": 50000,
		"kern.memorystatus_vm_pressure_level": 1,
	}), nil)
	if err != nil {
		t.Fatal(err)
	}
	if r.Total != 32<<30 || r.Available != 450000*16384 || r.OSPressure != "normal" {
		t.Fatalf("reading = %+v", r)
	}
}

func TestReadDarwinVMStatFallback(t *testing.T) {
	// No page counters in sysctl: vm_stat supplies them and the page size.
	r, err := ReadDarwin(fakeSysctl(map[string]uint64{"hw.memsize": 32 << 30, "kern.memorystatus_vm_pressure_level": 2}),
		func() (string, error) { return appleVMStat, nil })
	if err != nil {
		t.Fatal(err)
	}
	if r.Available != (10000+290000+5000)*16384 || r.OSPressure != "warning" {
		t.Fatalf("reading = %+v", r)
	}
	// Available never exceeds the installed memory.
	r, err = ReadDarwin(fakeSysctl(map[string]uint64{"hw.memsize": 1 << 30, "hw.pagesize": 16384,
		"vm.page_free_count": 1 << 20, "vm.page_inactive_count": 0, "vm.page_speculative_count": 0}), nil)
	if err != nil || r.Available != 1<<30 {
		t.Fatalf("capped reading = %+v, %v", r, err)
	}
}

func TestReadDarwinErrors(t *testing.T) {
	if _, err := ReadDarwin(fakeSysctl(nil), nil); err == nil {
		t.Fatal("missing hw.memsize accepted")
	}
	if _, err := ReadDarwin(fakeSysctl(map[string]uint64{"hw.memsize": 0}), nil); err == nil {
		t.Fatal("zero hw.memsize accepted")
	}
	noPages := fakeSysctl(map[string]uint64{"hw.memsize": 32 << 30})
	if _, err := ReadDarwin(noPages, nil); err == nil {
		t.Fatal("no page counters and no vm_stat accepted")
	}
	if _, err := ReadDarwin(noPages, func() (string, error) { return "", errors.New("exec: vm_stat not found") }); err == nil {
		t.Fatal("failed vm_stat accepted")
	}
	if _, err := ReadDarwin(noPages, func() (string, error) { return "Pages free: 1.\n", nil }); err == nil {
		t.Fatal("partial vm_stat accepted")
	}
}
