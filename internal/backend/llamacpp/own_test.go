package llamacpp

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

func ownDevices() []llamabind.Device {
	return []llamabind.Device{
		{Name: "CPU0", Backend: "CPU", Type: llamabind.DeviceTypeCPU},
		{Name: "CUDA0", Backend: "CUDA", Type: llamabind.DeviceTypeGPU},
		{Name: "CUDA1", Backend: "CUDA", Type: llamabind.DeviceTypeGPU},
		{Name: "MTL0", Backend: "MTL", Type: llamabind.DeviceTypeIGPU},
		{Name: "RPC0", Backend: "RPC", Type: llamabind.DeviceTypeGPU},
	}
}

// TestSelectOwnDevices covers the name and order mapping the runtime's
// placement code hands to the own binding, including the CPU-only failure the
// GPU host cannot exercise here.
func TestSelectOwnDevices(t *testing.T) {
	all := ownDevices()
	got, err := selectOwnDevices(all, "CUDA1,CUDA0")
	if err != nil || len(got) != 2 || got[0].Name != "CUDA1" || got[1].Name != "CUDA0" {
		t.Fatalf("order: %v %v", got, err)
	}
	// An empty name list takes the first eligible device. CPU and RPC are
	// never eligible.
	got, err = selectOwnDevices(all, "")
	if err != nil || len(got) != 1 || got[0].Name != "CUDA0" {
		t.Fatalf("default: %v %v", got, err)
	}
	for _, name := range []string{"CPU0", "RPC0", "CUDA2"} {
		if _, err := selectOwnDevices(all, name); err == nil || !strings.Contains(err.Error(), "no matching local llama GPU") {
			t.Fatalf("%s: %v", name, err)
		}
	}
	if _, err := selectOwnDevices(all, "CUDA0,CUDA0"); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("duplicate: %v", err)
	}
	if _, err := selectOwnDevices(all, "CUDA0,MTL0"); err == nil || !strings.Contains(err.Error(), "multiple backends") {
		t.Fatalf("mixed backends: %v", err)
	}
	if _, err := selectOwnDevices(all, "CUDA0,"); err == nil {
		t.Fatal("accepted an empty device")
	}

	cpuOnly := all[:1]
	for _, name := range []string{"", "CUDA0"} {
		_, err := selectOwnDevices(cpuOnly, name)
		if err == nil || !strings.Contains(err.Error(), "found no") || !strings.Contains(err.Error(), "CPU only") {
			t.Fatalf("cpu only %q: %v", name, err)
		}
	}
}

// TestApplyOwnPlacement checks the model parameters: layers, main GPU, no split on one device, and
// layer, row or tensor split with the charged ratios on several.
func TestApplyOwnPlacement(t *testing.T) {
	one := []llamabind.Device{{Name: "CUDA0", FreeBytes: 64 << 20, TotalBytes: 64 << 20}}
	var p llamabind.ModelParams
	p.MainGPU = 4
	p.SplitMode = llamabind.SplitModeLayer
	applyOwnPlacement(&p, one, []float32{1}, 7, "row")
	if p.NGpuLayers != 7 || len(p.Devices) != 1 || p.MainGPU != 0 || p.SplitMode != llamabind.SplitModeNone || p.TensorSplit != nil {
		t.Fatalf("single: %+v", p)
	}

	two := []llamabind.Device{{Name: "CUDA0", Backend: "CUDA"}, {Name: "CUDA1", Backend: "CUDA"}}
	ratios := []float32{3, 2}
	applyOwnPlacement(&p, two, ratios, -1, "")
	if p.NGpuLayers != -1 || len(p.Devices) != 2 || p.SplitMode != llamabind.SplitModeLayer || len(p.TensorSplit) != 2 || p.TensorSplit[1] != 2 {
		t.Fatalf("layer split: %+v", p)
	}
	// Row split is SYCL-only in llama.cpp: CUDA falls back to layer instead
	// of failing in make_gpu_buft_list, SYCL gets the row split.
	if got := applyOwnPlacement(&p, two, ratios, -1, "row"); got != "layer" || p.SplitMode != llamabind.SplitModeLayer {
		t.Fatalf("row on CUDA: %s %+v", got, p)
	}
	sycl := []llamabind.Device{{Name: "SYCL0", Backend: "SYCL"}, {Name: "SYCL1", Backend: "SYCL"}}
	if got := applyOwnPlacement(&p, sycl, ratios, -1, "row"); got != "row" || p.SplitMode != llamabind.SplitModeRow {
		t.Fatalf("row split on SYCL: %s %+v", got, p)
	}
	vk := []llamabind.Device{{Name: "Vulkan0", Backend: "Vulkan"}, {Name: "Vulkan1", Backend: "Vulkan"}}
	if got := applyOwnPlacement(&p, vk, ratios, -1, "row"); got != "layer" || p.SplitMode != llamabind.SplitModeLayer {
		t.Fatalf("row on Vulkan: %s %+v", got, p)
	}
	if got := applyOwnPlacement(&p, two, ratios, -1, "tensor"); got != "tensor" || p.SplitMode != llamabind.SplitModeTensor || len(p.TensorSplit) != 2 || p.MainGPU != 0 {
		t.Fatalf("tensor split: %+v", p)
	}
	applyOwnPlacement(&p, one, []float32{1}, -1, "tensor")
	if p.SplitMode != llamabind.SplitModeNone || p.TensorSplit != nil {
		t.Fatalf("tensor on one device: %+v", p)
	}
}

// TestOwnReserveChargesAdapters keeps the device ledger consistent with the
// isolated worker and Metal planner: adapter bytes are allocated beside the
// weights and must be part of the charge.
func TestOwnReserveChargesAdapters(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, size int) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, make([]byte, size), 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	model := write("model.gguf", 1<<20)
	adapter := write("adapter.gguf", 1<<20)
	budget, err := memory.NewDeviceBudget(8, 1)
	if err != nil {
		t.Fatal(err)
	}
	reservation, err := ownReserve(model, []llamabind.Device{{Name: "CUDA0", FreeBytes: 64 << 20, TotalBytes: 64 << 20}}, []float32{1}, backend.Config{
		DeviceBudget: budget,
		Adapters:     []backend.LoRA{{Name: "a", Path: adapter}},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer reservation.Release()
	if got := reservation.Account().Status().Reserved; got != 2 {
		t.Fatalf("reserved %d MiB, want 2 (model + adapter)", got)
	}
}

func TestSelectTensorOverrides(t *testing.T) {
	all := []llamabind.Device{{Name: "CPU", Type: llamabind.DeviceTypeCPU}, {Name: "CUDA0", Type: llamabind.DeviceTypeGPU}, {Name: "CUDA1", Type: llamabind.DeviceTypeGPU}}
	got, err := selectTensorOverrides(all, []backend.TensorOverride{{Pattern: "exps", Device: "cpu"}, {Pattern: "output", Device: "CUDA1"}})
	if err != nil || len(got) != 2 || got[0].Device.Name != "CPU" || got[1].Device.Name != "CUDA1" || got[0].Pattern != "exps" {
		t.Fatal(got, err)
	}
	if _, err := selectTensorOverrides(all, []backend.TensorOverride{{Pattern: "x", Device: "CUDA7"}}); err == nil {
		t.Fatal("unknown device accepted")
	}
}
