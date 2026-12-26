package placement

import (
	"errors"
	"slices"
	"testing"
)

// fake builds a hand-made room; profiles_test.go runs the tiers on vdevice
// profiles.
func fake(name, backend string, free, capacity uint64) Room {
	return Room{Name: name, Backend: backend, FreeMiB: free, CapMiB: capacity}
}

func TestPlanTiers(t *testing.T) {
	cuda0 := fake("CUDA0", "CUDA", 8<<10, 10<<10)
	cuda1 := fake("CUDA1", "CUDA", 24<<10, 30<<10)
	vk := fake("Vulkan0", "Vulkan", 30<<10, 30<<10)
	small := Demand{LayerMiB: 4 << 10, KVMiB: 512, WorkspaceMiB: 256, Layers: 32}
	large := Demand{LayerMiB: 28 << 10, KVMiB: 1 << 10, WorkspaceMiB: 256, Layers: 32}

	p, err := Plan([]Room{cuda0, cuda1}, small, Policy{})
	if err != nil || p.Level != LevelDevice || !slices.Equal(p.Partition.Devices, []string{"CUDA1"}) || p.OffloadLayers != -1 {
		t.Fatal("one card with most free memory", p, err)
	}
	p, err = Plan([]Room{cuda0, cuda1}, small, Policy{Avoid: []string{"CUDA1"}})
	if err != nil || !slices.Equal(p.Partition.Devices, []string{"CUDA0"}) {
		t.Fatal("sibling avoidance", p, err)
	}
	p, err = Plan([]Room{cuda0, cuda1}, Demand{LayerMiB: 12 << 10, WorkspaceMiB: 256}, Policy{Avoid: []string{"CUDA1"}})
	if err != nil || !slices.Equal(p.Partition.Devices, []string{"CUDA1"}) {
		t.Fatal("avoidance is a preference", p, err)
	}
	p, err = Plan([]Room{cuda0, cuda1}, large, Policy{})
	if err != nil || p.Level != LevelMultiDevice || !slices.Equal(p.Partition.Devices, []string{"CUDA1", "CUDA0"}) ||
		!slices.Equal(p.Partition.Ratios, []uint64{24<<10 - 256, 8<<10 - 256}) || p.Partition.Kind != "layer" {
		t.Fatal("layer split by room", p, err)
	}
	if p.Shares[0] > cuda1.FreeMiB+1 || p.Shares[1] > cuda0.FreeMiB+1 {
		t.Fatal("share exceeds device", p.Shares)
	}
	// Backends are never mixed; a later backend is used when it holds the model.
	p, err = Plan([]Room{cuda0, vk}, large, Policy{})
	if err != nil || !slices.Equal(p.Partition.Devices, []string{"Vulkan0"}) {
		t.Fatal(p, err)
	}
	// Single device only: CUDA1 could hold it once emptied, so evict first,
	// and report that a lower tier exists.
	var nr *NoRoom
	_, err = Plan([]Room{cuda0, cuda1}, large, Policy{MaxLevel: LevelDevice})
	if !errors.As(err, &nr) || nr.Fallback {
		t.Fatal("device-only policy has no fallback", err)
	}
	_, err = Plan([]Room{cuda0, cuda1}, Demand{LayerMiB: 36 << 10, WorkspaceMiB: 256, Layers: 40}, Policy{})
	if !errors.As(err, &nr) || nr.Available != 32<<10-256 || nr.Backend != "CUDA" || len(nr.Devices) != 2 || !nr.Fallback {
		t.Fatal("eviction before degrading", err)
	}
}

func TestPlanPartialOffload(t *testing.T) {
	// 40 GiB of layers cannot fit 8+24 GiB even when empty: offload.
	d := Demand{LayerMiB: 40 << 10, KVMiB: 1 << 10, WorkspaceMiB: 256, Layers: 40}
	rooms := []Room{fake("CUDA0", "CUDA", 8<<10, 8<<10), fake("CUDA1", "CUDA", 24<<10, 24<<10)}
	p, err := Plan(rooms, d, Policy{})
	if err != nil || p.Level != LevelOffload || p.Partition.Kind != "layer" || len(p.Partition.Devices) != 2 {
		t.Fatal("multi-device partial offload", p, err)
	}
	if p.OffloadLayers <= 0 || p.OffloadLayers >= 40 || p.HostMiB == 0 {
		t.Fatal(p)
	}
	// The chosen depth fits and one more layer would not.
	room := uint64(8<<10-256) + 24<<10 - 256 - d.KVMiB
	if d.LayeredMiB(p.OffloadLayers) > room || d.LayeredMiB(p.OffloadLayers+1) <= room {
		t.Fatal("not the deepest offload", p.OffloadLayers, d.LayeredMiB(p.OffloadLayers), room)
	}
	var sum uint64
	for i, s := range p.Shares {
		sum += s
		if s > rooms[1-i].FreeMiB+1 {
			t.Fatal("share exceeds device", p.Shares)
		}
	}
	// Unknown layer count reports a fraction.
	d.Layers = 0
	p, err = Plan(rooms[1:], d, Policy{})
	if err != nil || p.Level != LevelOffload || p.OffloadLayers != 0 || p.Fraction <= 0 || p.Fraction >= 1 {
		t.Fatal("fractional offload", p, err)
	}
}

func TestPlanOffloadNeedsEviction(t *testing.T) {
	// Busy card: no layer fits now, but the empty card offloads layers.
	d := Demand{LayerMiB: 40 << 10, KVMiB: 512, WorkspaceMiB: 256, Layers: 40}
	rooms := []Room{fake("CUDA0", "CUDA", 600, 24<<10)}
	var nr *NoRoom
	if _, err := Plan(rooms, d, Policy{}); !errors.As(err, &nr) || !nr.Fallback {
		t.Fatal("evict before CPU", err)
	}
	p, err := Plan(rooms, d, Policy{NoEvict: true})
	if err != nil || p.Level != LevelCPU || p.HostMiB != d.LayerMiB+d.KVMiB {
		t.Fatal("degrade to CPU without victims", p, err)
	}
}

func TestPlanCPUAndErrors(t *testing.T) {
	d := Demand{LayerMiB: 4 << 10, WorkspaceMiB: 256, Layers: 32}
	p, err := Plan(nil, d, Policy{})
	if err != nil || p.Level != LevelCPU {
		t.Fatal("no device falls back to CPU", p, err)
	}
	if _, err := Plan(nil, d, Policy{MaxLevel: LevelOffload}); err == nil {
		t.Fatal("no device and no CPU must fail")
	}
	// Too big even when empty, offload disallowed: permanent error.
	big := Demand{LayerMiB: 40 << 10, WorkspaceMiB: 256, Layers: 32}
	var nr *NoRoom
	if _, err := Plan([]Room{fake("CUDA0", "CUDA", 8<<10, 10<<10)}, big, Policy{MaxLevel: LevelMultiDevice}); err == nil || errors.As(err, &nr) {
		t.Fatal(err)
	}
	if !LevelOffload.Worse(LevelDevice) || LevelDevice.Worse(LevelCPU) {
		t.Fatal("level order")
	}
}

func TestUsableAndShares(t *testing.T) {
	r := Usable(Device{Name: "CUDA0", Backend: "CUDA", FreeBytes: 10 << 30, TotalBytes: 20 << 30})
	if r.FreeMiB != 9216 || r.CapMiB != 18432 {
		t.Fatal(r)
	}
	if s := Shares(1000, 256, []uint64{3, 1}); !slices.Equal(s, []uint64{1006, 506}) {
		t.Fatal(s)
	}
	d := Demand{LayerMiB: 500, Layers: 24}
	if d.LayeredMiB(12) != 300 || d.LayeredMiB(-1) != 500 || d.LayeredMiB(24) != 500 {
		t.Fatal(d.LayeredMiB(12))
	}
}

func TestGGMLDeviceID(t *testing.T) {
	for _, c := range []struct{ bus, name, want string }{
		{"0000:C1:00.0", "CUDA0", "local/ggml/0000:c1:00.0"},
		{"", "MTL0", "local/ggml/mtl0"},
		{" ", "Vulkan1", "local/ggml/vulkan1"},
	} {
		if got := GGMLDeviceID(c.bus, c.name); got != c.want {
			t.Errorf("GGMLDeviceID(%q, %q) = %q, want %q", c.bus, c.name, got, c.want)
		}
	}
}
