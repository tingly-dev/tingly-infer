package llamacpp

import (
	"strings"
	"testing"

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
	// An empty name list follows the yzma path and takes the first eligible
	// device. CPU and RPC are never eligible.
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

// TestApplyOwnPlacement checks the model parameters match the yzma
// configureGroup decisions: layers, main GPU, no split on one device, and
// layer or row split with the charged ratios on several.
func TestApplyOwnPlacement(t *testing.T) {
	one := []llamabind.Device{{Name: "CUDA0"}}
	var p llamabind.ModelParams
	p.MainGPU = 4
	p.SplitMode = llamabind.SplitModeLayer
	applyOwnPlacement(&p, one, []float32{1}, 7, "row")
	if p.NGpuLayers != 7 || len(p.Devices) != 1 || p.MainGPU != 0 || p.SplitMode != llamabind.SplitModeNone || p.TensorSplit != nil {
		t.Fatalf("single: %+v", p)
	}

	two := []llamabind.Device{{Name: "CUDA0"}, {Name: "CUDA1"}}
	ratios := []float32{3, 2}
	applyOwnPlacement(&p, two, ratios, -1, "")
	if p.NGpuLayers != -1 || len(p.Devices) != 2 || p.SplitMode != llamabind.SplitModeLayer || len(p.TensorSplit) != 2 || p.TensorSplit[1] != 2 {
		t.Fatalf("layer split: %+v", p)
	}
	applyOwnPlacement(&p, two, ratios, -1, "row")
	if p.SplitMode != llamabind.SplitModeRow {
		t.Fatalf("row split: %+v", p)
	}
}
