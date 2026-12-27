package setup

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
)

// fakeProbe replaces the system probe; tests switch to vdevice once it lands.
func fakeProbe(t *testing.T, profile string, devices ...infer.Device) {
	t.Helper()
	old := probe
	probe = func(string, string, uint64) (string, []infer.Device) { return profile, devices }
	t.Cleanup(func() { probe = old })
}

func gpu(name string, totalGiB, freeGiB uint64) infer.Device {
	return infer.Device{ID: "CUDA/" + name, Name: name, Backend: "CUDA", Kind: "gpu", TotalBytes: totalGiB << 30, FreeBytes: freeGiB << 30}
}

func hostPlatform() bool {
	_, ok := map[string]bool{"linux/amd64": true, "linux/arm64": true, "windows/amd64": true}[runtime.GOOS+"/"+runtime.GOARCH]
	return ok
}

func TestDetectHostProfile(t *testing.T) {
	if !hostPlatform() {
		t.Skip("CUDA runtime not pinned for this platform")
	}
	fakeProbe(t, ProfileCUDA, gpu("CUDA0", 24, 20))
	h := DetectHost()
	if h.Profile != ProfileCUDA || !h.ProfileDetected || len(h.Devices) != 1 || !strings.HasSuffix(h.Target(), "-cuda") {
		t.Fatalf("host = %+v", h)
	}
	plan, err := Plan(context.Background(), "qwen3-4b", Host{})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Runtimes[0].Target != runtime.GOOS+"-"+runtime.GOARCH+"-cuda" || !plan.Runtimes[0].Supported {
		t.Fatalf("runtime = %+v", plan.Runtimes[0])
	}
	if plan.Device.Level != infer.FitDevice || plan.Fit.Verdict != FitOK || plan.Device.Placement.Partition.Devices[0] != "CUDA0" {
		t.Fatalf("fit = %+v / %+v", plan.Device, plan.Fit)
	}
	// An explicit profile is the manual override: no probe, CPU only.
	plan, err = Plan(context.Background(), "qwen3-4b", Host{Profile: ProfileCPU, TotalRAM: 32 << 30, AvailableRAM: 16 << 30})
	if err != nil || plan.Host.ProfileDetected || plan.Device.Level != infer.FitCPU || plan.Fit.Verdict != FitOK || !strings.HasSuffix(plan.Runtimes[0].Target, "-cpu") {
		t.Fatalf("override = %+v / %+v, %v", plan.Device, plan.Fit, err)
	}
	// A profile without a pinned runtime stays on cpu.
	fakeProbe(t, "tpu", gpu("TPU0", 24, 24))
	if h := DetectHost(); h.Profile != ProfileCPU || h.Devices != nil {
		t.Fatalf("unpinned profile = %+v", h)
	}
	// Another platform is never probed.
	fakeProbe(t, ProfileCUDA, gpu("CUDA0", 24, 24))
	if h := (Host{GOOS: "plan9", GOARCH: "mips"}).detect().resolved(); h.Profile != ProfileCPU || h.ProfileDetected {
		t.Fatalf("foreign host = %+v", h)
	}
}

func TestPlanDeviceFitTiers(t *testing.T) {
	cat, err := catalog.Load()
	if err != nil {
		t.Fatal(err)
	}
	ram := func(h Host) Host {
		h.GOOS, h.GOARCH, h.Profile = "linux", "amd64", ProfileCUDA
		h.TotalRAM, h.AvailableRAM, h.RAMKnown = 64<<30, 48<<30, true
		return h
	}
	// qwen3-8b weights are about 4.7 GiB.
	for _, tc := range []struct {
		name    string
		devices []infer.Device
		level   infer.FitLevel
		verdict FitVerdict
	}{
		{"one card", []infer.Device{gpu("CUDA0", 8, 7), gpu("CUDA1", 24, 23)}, infer.FitDevice, FitOK},
		{"two cards", []infer.Device{gpu("CUDA0", 4, 4), gpu("CUDA1", 4, 4)}, infer.FitMultiDevice, FitOK},
		{"partial offload", []infer.Device{gpu("CUDA0", 4, 4)}, infer.FitOffload, FitSlow},
		{"cpu only", []infer.Device{{Name: "CUDA0", Backend: "CUDA", TotalBytes: 512 << 20, FreeBytes: 512 << 20}}, infer.FitCPU, FitSlow},
	} {
		plan, err := PlanFromCatalog(context.Background(), cat, "qwen3-8b", ram(Host{Devices: tc.devices}))
		if err != nil {
			t.Fatal(err)
		}
		if plan.Device.Level != tc.level || plan.Fit.Verdict != tc.verdict || !plan.Device.Estimated || plan.Fit.Summary == "" {
			t.Errorf("%s: device %+v fit %+v", tc.name, plan.Device, plan.Fit)
		}
		if tc.level == infer.FitOffload && (plan.Device.Placement.Fraction <= 0 || plan.Device.Placement.Fraction >= 1 || plan.Device.Placement.OffloadLayers != 0) {
			t.Errorf("%s: offload without a layer count reports a fraction: %+v", tc.name, plan.Device.Placement)
		}
	}
	// Unknown device memory falls back to the RAM verdict.
	plan, err := PlanFromCatalog(context.Background(), cat, "qwen3-8b", ram(Host{}))
	if err != nil || plan.Device.Level != "" || plan.Fit.Verdict != FitOK {
		t.Fatalf("unknown = %+v / %+v, %v", plan.Device, plan.Fit, err)
	}
	// Partial offload with too little RAM is insufficient.
	h := ram(Host{Devices: []infer.Device{gpu("CUDA0", 4, 4)}})
	h.TotalRAM, h.AvailableRAM = 2<<30, 1<<30
	plan, err = PlanFromCatalog(context.Background(), cat, "qwen3-8b", h)
	if err != nil || plan.Fit.Verdict != FitInsufficient {
		t.Fatalf("low RAM = %+v, %v", plan.Fit, err)
	}
	// sd-turbo has no CUDA build: the CPU runtime means a CPU fit.
	plan, err = PlanFromCatalog(context.Background(), cat, "sd-turbo", ram(Host{Devices: []infer.Device{gpu("CUDA0", 24, 24)}}))
	if err != nil || plan.Device.Level != infer.FitCPU || plan.Fit.Verdict != FitSlow {
		t.Fatalf("image = %+v / %+v, %v", plan.Device, plan.Fit, err)
	}
	// Speech stays on the CPU even on a GPU host.
	plan, err = PlanFromCatalog(context.Background(), cat, "whisper-small", ram(Host{Devices: []infer.Device{gpu("CUDA0", 24, 24)}}))
	if err != nil || plan.Device.Level != infer.FitCPU || !strings.HasSuffix(plan.Runtimes[0].Target, "-cpu") {
		t.Fatalf("speech = %+v, %+v, %v", plan.Device, plan.Runtimes, err)
	}
}

func TestModelConfigRequestsGPU(t *testing.T) {
	for _, tc := range []struct {
		target string
		layers int
	}{
		{"linux-amd64-cpu", 0},
		{"linux-amd64-cuda", -1},
		{"windows-amd64-amd", -1},
		{"darwin-arm64-metal", infer.AutoMetal},
	} {
		r := &Result{
			Model:    catalog.Model{Name: "chat", Hardware: catalog.HardwareCPU},
			Path:     "/models/chat/model.gguf",
			Runtimes: []RuntimeResult{{Runtime: RuntimeLlama, Target: tc.target, Dir: "/lib/llama", State: StateInstalled}},
		}
		cfg, err := r.ModelConfig("")
		if err != nil || cfg.Options.OffloadLayers != tc.layers {
			t.Errorf("%s: OffloadLayers %d, want %d (%v)", tc.target, cfg.Options.OffloadLayers, tc.layers, err)
		}
	}
}

func TestParseNvidiaSMI(t *testing.T) {
	out := []byte("0, NVIDIA GeForce RTX 4090, 00000000:01:00.0, 24564, 23000\n1, NVIDIA GeForce RTX 3090, 00000000:C1:00.0, 24576, 30000\nbad line\n")
	d := parseNvidiaSMI(out)
	if len(d) != 2 || d[0].Name != "CUDA0" || d[0].ID != "local/host/0000:01:00.0" || d[0].PhysicalID != "0000:01:00.0" || d[1].ID != "local/host/0000:c1:00.0" ||
		d[0].TotalBytes != 24564<<20 || d[0].FreeBytes != 23000<<20 || d[1].FreeBytes != d[1].TotalBytes {
		t.Fatalf("%+v", d)
	}
}

func TestAMDGPUSysfs(t *testing.T) {
	drm := t.TempDir()
	write := func(card, name, body string) {
		dir := filepath.Join(drm, card, "device")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("card0", "vendor", "0x8086\n") // Intel: ignored
	write("card1", "vendor", "0x1002\n")
	write("card1", "mem_info_vram_total", "17163091968\n")
	write("card1", "mem_info_vram_used", "1073741824\n")
	write("card2", "vendor", "0x1002\n") // APU carve-out: too small
	write("card2", "mem_info_vram_total", "536870912\n")
	d := amdgpuDevices(drm)
	if len(d) != 1 || d[0].Name != "Vulkan0" || d[0].Backend != "Vulkan" || d[0].TotalBytes != 17163091968 || d[0].FreeBytes != 17163091968-1<<30 {
		t.Fatalf("%+v", d)
	}
}

// TestAppleDevices: Metal's working set is two thirds of memory up to 36 GB
// (21.3 GiB on a 32 GB Mac, not 24) and three quarters above.
func TestAppleDevices(t *testing.T) {
	d := appleDevices(32 << 30)
	if len(d) != 1 || d[0].Kind != "unified" || d[0].TotalBytes != (32<<30)/3*2 {
		t.Fatalf("%+v", d)
	}
	if d := appleDevices(64 << 30); d[0].TotalBytes != 48<<30 {
		t.Fatalf("%+v", d)
	}
	if appleDevices(0) != nil {
		t.Fatal("unknown RAM must report no device")
	}
}
