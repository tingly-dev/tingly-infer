//go:build linux

package memory

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

const meminfoFixture = `MemTotal:       16000000 kB
MemFree:         1000000 kB
MemAvailable:    9000000 kB
Buffers:          200000 kB
Cached:          4000000 kB
SReclaimable:     300000 kB
SwapCached:            0 kB
`

const psiFixture = `some avg10=0.25 avg60=0.10 avg300=0.05 total=123456789
full avg10=0.01 avg60=0.00 avg300=0.00 total=987654
`

func TestParseMeminfo(t *testing.T) {
	m, err := ParseMeminfo(meminfoFixture)
	if err != nil {
		t.Fatal(err)
	}
	if m.Total != 16000000<<10 || m.Available != 9000000<<10 || !m.HasAvailable || m.Free != 1000000<<10 || m.Cached != 4000000<<10 {
		t.Fatalf("%+v", m)
	}
	// Kernels older than 3.14 omit MemAvailable; estimate from free+reclaimable.
	old := `MemTotal: 1000 kB
MemFree: 100 kB
Buffers: 50 kB
Cached: 200 kB
SReclaimable: 25 kB
`
	m, err = ParseMeminfo(old)
	if err != nil {
		t.Fatal(err)
	}
	if m.HasAvailable || m.Available != (100+50+200+25)<<10 {
		t.Fatalf("%+v", m)
	}
	// Values larger than total are clamped.
	m, err = ParseMeminfo("MemTotal: 100 kB\nMemAvailable: 200 kB\n")
	if err != nil || m.Available != 100<<10 {
		t.Fatal(m, err)
	}
	for _, bad := range []string{"", "MemFree: 5 kB\n", "MemTotal: 5 kB\nMemAvailable: nope kB\n", "MemTotal: 5 kB\nMemAvailable: 1 MB\n"} {
		if _, err := ParseMeminfo(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

func TestParsePSI(t *testing.T) {
	p, err := ParsePSI(psiFixture)
	if err != nil {
		t.Fatal(err)
	}
	if p.Some.Avg10 != 0.25 || p.Some.Avg60 != 0.10 || p.Some.Avg300 != 0.05 || p.Some.TotalMicros != 123456789 {
		t.Fatalf("some: %+v", p.Some)
	}
	if p.Full.Avg10 != 0.01 || p.Full.TotalMicros != 987654 {
		t.Fatalf("full: %+v", p.Full)
	}
	for _, bad := range []string{
		"", "other avg10=0.00", "some avg10=nope", "some avg10=-1", "full avg10=0.1 badfield",
		"some avg10=NaN avg60=0.00 avg300=0.00 total=1",
		"some avg10=+Inf avg60=0.00 avg300=0.00 total=1",
		"full avg60=-Inf avg300=0.00 total=1",
		"some avg300=Infinity total=1",
	} {
		if _, err := ParsePSI(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

func TestLinuxProbeFakeFiles(t *testing.T) {
	dir := t.TempDir()
	meminfo := filepath.Join(dir, "meminfo")
	psi := filepath.Join(dir, "psi")
	if err := os.WriteFile(meminfo, []byte(meminfoFixture), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(psi, []byte(psiFixture), 0600); err != nil {
		t.Fatal(err)
	}
	p := LinuxProbe{MeminfoPath: meminfo, PSIPath: psi}
	r, err := p.Read()
	if err != nil {
		t.Fatal(err)
	}
	if r.Total != 16000000<<10 || r.Available != 9000000<<10 || r.PSI == nil || r.PSI.Some.Avg10 != 0.25 || r.OSPressure != "" {
		t.Fatalf("%+v", r)
	}
	// Missing PSI file is optional; malformed PSI is ignored too.
	r, err = LinuxProbe{MeminfoPath: meminfo, PSIPath: filepath.Join(dir, "absent")}.Read()
	if err != nil || r.Total != 16000000<<10 || r.PSI != nil {
		t.Fatal(r, err)
	}
	badPSI := filepath.Join(dir, "badpsi")
	if err := os.WriteFile(badPSI, []byte("garbage"), 0600); err != nil {
		t.Fatal(err)
	}
	if r, err := (LinuxProbe{MeminfoPath: meminfo, PSIPath: badPSI}).Read(); err != nil || r.PSI != nil {
		t.Fatal(r, err)
	}
	// Non-finite PSI values are dropped without losing the meminfo reading.
	nanPSI := filepath.Join(dir, "nanpsi")
	if err := os.WriteFile(nanPSI, []byte("some avg10=NaN avg60=0.00 avg300=0.00 total=1\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if r, err := (LinuxProbe{MeminfoPath: meminfo, PSIPath: nanPSI}).Read(); err != nil || r.PSI != nil || r.Total != 16000000<<10 {
		t.Fatal(r, err)
	}
	if _, err := (LinuxProbe{MeminfoPath: filepath.Join(dir, "absent")}).Read(); err == nil {
		t.Fatal("missing meminfo accepted")
	}
}

// TestLinuxProbeRealHost reads this host's /proc/meminfo and PSI. It is skipped
// only where /proc/meminfo is not readable (for example a restricted CI jail).
func TestLinuxProbeRealHost(t *testing.T) {
	if _, err := os.Stat("/proc/meminfo"); err != nil {
		t.Skip(err)
	}
	r, err := NewProbe().Read()
	if err != nil {
		t.Fatal(err)
	}
	if r.Total == 0 || r.Available == 0 || r.Available > r.Total {
		t.Fatalf("implausible reading: %+v", r)
	}
	pct, _ := r.AvailablePercent()
	t.Logf("host probe: available=%d bytes total=%d bytes (%.1f%%) psi=%s os_pressure=%q",
		r.Available, r.Total, pct, psiSummary(r.PSI), r.OSPressure)
	if r.PSI != nil {
		t.Logf("psi totals: some=%d full=%d", r.PSI.Some.TotalMicros, r.PSI.Full.TotalMicros)
	}
}

func psiSummary(p *PSI) string {
	if p == nil {
		return "absent"
	}
	return fmt.Sprintf("some avg10=%.2f full avg10=%.2f", p.Some.Avg10, p.Full.Avg10)
}
