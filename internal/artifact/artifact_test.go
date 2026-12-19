package artifact

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func testHost() Host {
	return Host{
		OS:        "darwin",
		OSVersion: "macOS 15.5 (24F74)",
		Arch:      "arm64",
		CPUModel:  "Apple M2 Max",
		Cores:     12,
		RAMBytes:  68719476736,
		LoadAvg:   []float64{1.25, 2.5, 3.75},
		GPU:       "Apple M2 Max",
	}
}

func testFingerprint() Fingerprint {
	host := testHost()
	return Build(BuildInput{
		Model: Model{
			Name:            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
			ID:              "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
			Repo:            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
			Revision:        "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
			Architecture:    "qwen2",
			Family:          "qwen2",
			Quantization:    "4-bit group 64 affine",
			FileBytes:       281161472,
			FileMiB:         268.137,
			ProjectorSHA256: strings.Repeat("c", 64),
			AdapterSHA256:   strings.Repeat("d", 64),
		},
		Engine:         "mlx",
		EngineVersion:  "0.32.5",
		ModuleVersion:  "0.32.5",
		RuntimeVersion: "go1.27.4",
		GoVersion:      "go1.27.4",
		Config: map[string]any{
			"device":  "gpu",
			"threads": 12,
			"prompts": []int{128, 1024},
			"steps":   16,
		},
		GPU:          "Apple M2 Max",
		SharedHost:   true,
		Date:         time.Date(2026, 12, 19, 2, 21, 0, 0, time.UTC),
		LoadAvgStart: []float64{1.25, 2.5, 3.75},
		LoadAvgEnd:   []float64{1.5, 2.6, 3.8},
		Host:         &host,
	})
}

func TestBuildFingerprintFields(t *testing.T) {
	fp := testFingerprint()
	if err := fp.Validate(); err != nil {
		t.Fatalf("valid fingerprint rejected: %v", err)
	}
	if fp.ModelName != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" || fp.ModelFamily != "qwen2" ||
		fp.ModelRevision != "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3" || fp.Quant != "4-bit group 64 affine" {
		t.Fatalf("model identity: %+v", fp)
	}
	if fp.Engine != "mlx" || fp.EngineVersion != "0.32.5" || fp.GoVersion != "go1.27.4" || fp.RuntimeVersion != "go1.27.4" {
		t.Fatalf("engine identity: %+v", fp)
	}
	if fp.OS != "darwin/arm64" || fp.OSVersion != "macOS 15.5 (24F74)" || fp.Arch != "arm64" {
		t.Fatalf("os identity: %+v", fp)
	}
	if fp.Hardware.CPUModel != "Apple M2 Max" || fp.Hardware.Cores != 12 || fp.Hardware.RAMBytes != 68719476736 ||
		fp.Hardware.GPU != "Apple M2 Max" || len(fp.Hardware.LoadAvgStart) != 3 || len(fp.Hardware.LoadAvgEnd) != 3 || !fp.Hardware.SharedHost {
		t.Fatalf("hardware: %+v", fp.Hardware)
	}
	if fp.Date != "2026-12-19T02:21:00Z" {
		t.Fatalf("date = %q", fp.Date)
	}
	if fp.Config["device"] != "gpu" || fp.Config["threads"] != 12 || fp.Config["steps"] != 16 {
		t.Fatalf("config = %+v", fp.Config)
	}
	// Engine-only GPU defaults to none; model family falls back to architecture.
	host := testHost()
	fp2 := Build(BuildInput{Model: Model{Name: "m", SHA256: strings.Repeat("a", 64), Quantization: "Q8_0", Architecture: "qwen2"}, Engine: "goinfer-cpu", Config: map[string]any{}, Host: &host})
	if fp2.Hardware.GPU != "none" || fp2.ModelFamily != "qwen2" || fp2.ModelName != "m" {
		t.Fatalf("defaults: %+v", fp2)
	}
	if fp2.ModelSHA256 == "" || fp2.Config == nil {
		t.Fatalf("missing defaults: %+v", fp2)
	}
}

func TestFingerprintValidation(t *testing.T) {
	base := testFingerprint()
	if err := base.Validate(); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name   string
		mutate func(*Fingerprint)
		want   string
	}{
		{"short sha", func(f *Fingerprint) { f.ModelSHA256 = "abc" }, "model_sha256"},
		{"no model identity", func(f *Fingerprint) { f.ModelSHA256, f.ModelName, f.ModelRevision = "", "", "" }, "model_sha256"},
		{"no quant", func(f *Fingerprint) { f.Quant = "" }, "quant"},
		{"no engine", func(f *Fingerprint) { f.Engine = "" }, "engine"},
		{"no runtime", func(f *Fingerprint) { f.RuntimeVersion = "" }, "runtime_version"},
		{"no config", func(f *Fingerprint) { f.Config = nil }, "config"},
		{"no hardware", func(f *Fingerprint) { f.Hardware = Hardware{} }, "hardware"},
		{"no os", func(f *Fingerprint) { f.OS = "" }, "os"},
		{"no date", func(f *Fingerprint) { f.Date = "" }, "date"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := base
			tc.mutate(&f)
			err := f.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Validate() = %v, want error mentioning %q", err, tc.want)
			}
		})
	}
	// A revision-only fingerprint (MLX repo snapshot without a single file
	// digest) is accepted when the model name/revision identify it.
	revOnly := base
	revOnly.ModelSHA256 = ""
	if err := revOnly.Validate(); err != nil {
		t.Fatalf("revision-only fingerprint rejected: %v", err)
	}
}

func TestFingerprintJSONRoundTripAndGolden(t *testing.T) {
	fp := testFingerprint()
	data, err := json.MarshalIndent(fp, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	data = append(data, '\n')
	goldenPath := filepath.Join("testdata", "golden", "fingerprint.json")
	if os.Getenv("UPDATE_GOLDEN") == "1" {
		if err := os.MkdirAll(filepath.Dir(goldenPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(goldenPath, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if string(data) != string(want) {
		t.Fatalf("golden mismatch:\ngot:\n%s\nwant:\n%s", data, want)
	}
	var decoded Fingerprint
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if err := decoded.Validate(); err != nil {
		t.Fatal(err)
	}
	if got := decoded.Mismatches(fp); len(got) != 0 {
		t.Fatalf("round trip mismatches: %v", got)
	}
}

func TestMismatchesIgnoreProvenanceAndOptionalFields(t *testing.T) {
	a := testFingerprint()
	b := a
	b.Date = "2027-01-01T00:00:00Z"
	b.Hardware.LoadAvgStart = []float64{99, 99, 99}
	b.Hardware.LoadAvgEnd = []float64{88, 88, 88}
	b.Hardware.SharedHost = false
	if got := a.Mismatches(b); len(got) != 0 {
		t.Fatalf("volatile fields mismatched: %v", got)
	}
	// Optional additions present on only one side do not mismatch.
	legacy := a
	legacy.OSVersion, legacy.Arch, legacy.GoVersion, legacy.ModuleVersion = "", "", "", ""
	legacy.ModelRevision, legacy.ModelFamily, legacy.ModelName = "", "", ""
	if got := legacy.Mismatches(a); len(got) != 0 {
		t.Fatalf("one-sided optional fields mismatched: %v", got)
	}
	// Zero RAM on an older macOS baseline is unknown, not a mismatch.
	noRAM := a
	noRAM.Hardware.RAMBytes = 0
	if got := noRAM.Mismatches(a); len(got) != 0 {
		t.Fatalf("zero baseline RAM mismatched: %v", got)
	}
	b.ModelRevision = "other"
	b.OSVersion = "macOS 16.0"
	b.Hardware.GPU = "metal"
	b.Config = map[string]any{"device": "cpu", "threads": 12}
	joined := strings.Join(a.Mismatches(b), "\n")
	for _, want := range []string{"model_revision", "os_version", "hardware.gpu", "config.device"} {
		if !strings.Contains(joined, want) {
			t.Errorf("mismatches missing %q:\n%s", want, joined)
		}
	}
}

func TestParseHelpers(t *testing.T) {
	cpuinfo := "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz\n"
	if got := ParseCPUModel(cpuinfo); got != "Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz" {
		t.Fatalf("cpu = %q", got)
	}
	if got := ParseCPUModel("processor: 0\nHardware: Raspberry Pi 5\n"); got != "Raspberry Pi 5" {
		t.Fatalf("arm cpu = %q", got)
	}
	if got := ParseMemTotal("MemTotal:       16000000 kB\nMemFree: 1 kB\n"); got != 16000000<<10 {
		t.Fatalf("memtotal = %d", got)
	}
	if got := ParseLoadAvg("1.25 2.50 3.75 1/100 123\n"); len(got) != 3 || got[0] != 1.25 || got[2] != 3.75 {
		t.Fatalf("loadavg = %v", got)
	}
	if got := ParseLoadAvg("garbage"); got != nil {
		t.Fatalf("bad loadavg = %v", got)
	}
	if got := ParseLoadAvg("NaN 1 2"); got != nil {
		t.Fatalf("NaN loadavg = %v", got)
	}
	if got := ParseLoadAvg("+Inf 1 2"); got != nil {
		t.Fatalf("Inf loadavg = %v", got)
	}
	if got := ParseOSRelease("NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 24.04.1 LTS\"\n"); got != "Ubuntu 24.04.1 LTS" {
		t.Fatalf("os-release = %q", got)
	}
	if rss, peak := ParseProcStatus("VmPeak: 1 kB\nVmRSS: 2048 kB\nVmHWM: 4096 kB\n"); rss != 2048<<10 || peak != 4096<<10 {
		t.Fatalf("status = %d %d", rss, peak)
	}
	if got := ParsePSRSSBytes("  12345 \n"); got != 12345<<10 {
		t.Fatalf("ps rss = %d", got)
	}
	if got := ParsePSRSSBytes("nope"); got != 0 {
		t.Fatalf("bad ps rss = %d", got)
	}
	if got := ParseNvidiaModel("Model: NVIDIA RTX 4090\nIRQ: 1\n"); got != "NVIDIA RTX 4090" {
		t.Fatalf("nvidia model = %q", got)
	}
}

func TestDarwinCollectionFromInjectedSysctls(t *testing.T) {
	// Synthetic vm.loadavg payload matching the 64-bit Darwin layout:
	// fixpt_t[3] followed at offset 16 by long fscale.
	raw := make([]byte, 24)
	binary.NativeEndian.PutUint32(raw[0:4], 1*2048)
	binary.NativeEndian.PutUint32(raw[4:8], 2*2048)
	binary.NativeEndian.PutUint32(raw[8:12], 3*2048)
	binary.NativeEndian.PutUint64(raw[16:24], 2048)
	strs := map[string]string{
		"machdep.cpu.brand_string": "Apple M2 Max",
		"kern.osproductversion":    "15.5",
		"kern.osversion":           "24F74",
	}
	nums := map[string]uint64{"hw.memsize": 68719476736}
	h := collectDarwin(sysctls{
		str: func(name string) (string, error) { return strs[name], nil },
		u64: func(name string) (uint64, error) { return nums[name], nil },
		raw: func(string) ([]byte, error) { return raw, nil },
	})
	if h.OS != "darwin" || h.Arch == "" || h.Cores < 1 {
		t.Fatalf("host basics: %+v", h)
	}
	if h.CPUModel != "Apple M2 Max" {
		t.Fatalf("cpu = %q", h.CPUModel)
	}
	if h.OSVersion != "macOS 15.5 (24F74)" {
		t.Fatalf("os version = %q", h.OSVersion)
	}
	if h.RAMBytes != 68719476736 {
		t.Fatalf("ram = %d", h.RAMBytes)
	}
	if len(h.LoadAvg) != 3 || h.LoadAvg[0] != 1 || h.LoadAvg[1] != 2 || h.LoadAvg[2] != 3 {
		t.Fatalf("loadavg = %v", h.LoadAvg)
	}
	if h.GPU != "Apple M2 Max" {
		t.Fatalf("gpu = %q", h.GPU)
	}
}

func TestLinuxCollectionFromInjectedFiles(t *testing.T) {
	files := map[string]string{
		"/proc/cpuinfo":              "model name : Example CPU\n",
		"/proc/meminfo":              "MemTotal: 16384000 kB\n",
		"/proc/loadavg":              "0.50 0.25 0.10 1/200 42\n",
		"/etc/os-release":            "PRETTY_NAME=\"Example Linux 1.0\"\n",
		"/proc/sys/kernel/osrelease": "6.8.0-test\n",
		"/proc/driver/nvidia/gpus/0000:01:00.0/information": "Model: NVIDIA Test GPU\n",
	}
	h := collectLinux(hostFiles{
		read: func(path string) ([]byte, error) {
			if v, ok := files[path]; ok {
				return []byte(v), nil
			}
			return nil, os.ErrNotExist
		},
		glob: func(string) ([]string, error) {
			return []string{"/proc/driver/nvidia/gpus/0000:01:00.0/information"}, nil
		},
	})
	if h.OS != "linux" || h.CPUModel != "Example CPU" || h.RAMBytes != 16384000<<10 {
		t.Fatalf("host = %+v", h)
	}
	if h.OSVersion != "Example Linux 1.0 (Linux 6.8.0-test)" {
		t.Fatalf("os version = %q", h.OSVersion)
	}
	if len(h.LoadAvg) != 3 || h.LoadAvg[0] != 0.5 {
		t.Fatalf("loadavg = %v", h.LoadAvg)
	}
	if h.GPU != "NVIDIA Test GPU" {
		t.Fatalf("gpu = %q", h.GPU)
	}
}

func TestHostProbeInjectionAndCurrentHost(t *testing.T) {
	p := HostProbe{
		OSVersion: func() string { return "Test OS 1.0" },
		CPUModel:  func() string { return "Test CPU" },
		RAMBytes:  func() uint64 { return 1 << 30 },
		LoadAvg:   func() []float64 { return []float64{0.1, 0.2, 0.3} },
		GPU:       func() string { return "Test GPU" },
	}
	h := p.Host()
	if h.OSVersion != "Test OS 1.0" || h.CPUModel != "Test CPU" || h.RAMBytes != 1<<30 || h.GPU != "Test GPU" || len(h.LoadAvg) != 3 || h.Cores < 1 {
		t.Fatalf("probe host = %+v", h)
	}
	cur := DetectHost()
	if cur.OS == "" || cur.Arch == "" || cur.Cores < 1 {
		t.Fatalf("current host incomplete: %+v", cur)
	}
	if cur.CPUModel == "" {
		t.Logf("note: CPU model unavailable on this host: %+v", cur)
	}
	if rss := ProcessRSS(); rss == 0 {
		t.Logf("note: process RSS unavailable on %s", cur.OS)
	}
	_ = ProcessPeakRSS()
}

func TestPathHelpers(t *testing.T) {
	if got := SafeName("Qwen2.5-0.5B_Instruct/4bit"); got != "qwen2.5-0.5b_instruct-4bit" {
		t.Fatalf("SafeName = %q", got)
	}
	if got := FileModelName("mlx-community/Qwen2.5-0.5B-Instruct-4bit"); got != "Qwen2.5-0.5B-Instruct-4bit" {
		t.Fatalf("FileModelName = %q", got)
	}
	if got := HardwareSlug("Intel(R) Xeon(R) CPU E5-2698 v4 @ 2.20GHz", "cpu", "v0.27.0", 8); got != "xeon-e5-2698-v4-goinfer-cpu-v0.27.0-8t" {
		t.Fatalf("cpu slug = %q", got)
	}
	if got := HardwareSlug("Apple M4", "llama", "b13171", 4); got != "apple-m4-llama-b13171-4t" {
		t.Fatalf("llama slug = %q", got)
	}
	if got := HardwareSlug("Apple M2 Max", "mlx", "0.32.5", 12); got != "apple-m2-max-mlx-0.32.5-12t" {
		t.Fatalf("mlx slug = %q", got)
	}
	fp := testFingerprint()
	if got := PerfOutputPath(fp.ModelName, fp, 12); got != "eval/perf/qwen2.5-0.5b-instruct-4bit.apple-m2-max-mlx-0.32.5-12t.json" {
		t.Fatalf("perf path = %q", got)
	}
	if got := Kind("tingly-infer/bench-mlx-v1"); got != "bench-mlx" {
		t.Fatalf("Kind = %q", got)
	}
	if got := Kind("tingly-infer/eval-perf-v1"); got != "eval-perf" {
		t.Fatalf("Kind = %q", got)
	}
}
