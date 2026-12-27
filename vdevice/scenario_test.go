package vdevice

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProfilesLoad(t *testing.T) {
	names := Profiles()
	if len(names) != 9 {
		t.Fatalf("profiles: %v", names)
	}
	for _, name := range names {
		s, err := Profile(name)
		if err != nil {
			t.Fatal(err)
		}
		if s.Name != name || s.Description == "" {
			t.Errorf("%s: name %q, description %q", name, s.Name, s.Description)
		}
		sim, err := New(s)
		if err != nil {
			t.Fatal(name, err)
		}
		topo := sim.Topology()
		if len(topo.Nodes) != len(s.Nodes) || len(topo.Links) != len(s.Links) {
			t.Errorf("%s: topology %+v", name, topo)
		}
		for _, d := range topo.Devices {
			if d.Provider != Provider || !strings.HasPrefix(d.ID, d.Node+"/vdevice/") || d.FreeBytes == 0 || d.FreeBytes > d.TotalBytes {
				t.Errorf("%s: device %+v", name, d)
			}
		}
	}
	if _, err := Profile("8x-h100"); err == nil || !strings.Contains(err.Error(), "2x-rtx4090-pcie4") {
		t.Fatal(err)
	}
	// Profiles are fresh copies.
	a := MustProfile("2x-rtx4090-pcie4")
	a.Nodes[0].Devices[0].Memory = 1
	if MustProfile("2x-rtx4090-pcie4").Nodes[0].Devices[0].Memory != 24*GiB {
		t.Fatal("profile shared between callers")
	}
}

func TestProfileDeviceIDs(t *testing.T) {
	topo := MustNew(MustProfile("2x-rtx4090-pcie4")).Topology()
	var ids []string
	for _, d := range topo.Devices {
		ids = append(ids, d.ID)
	}
	want := "local/vdevice/cpu local/vdevice/0000:01:00.0 local/vdevice/0000:02:00.0"
	if strings.Join(ids, " ") != want {
		t.Fatal(ids)
	}
	if l := topo.Links[0]; l.A != "local/vdevice/0000:01:00.0" || l.Kind != "pcie" || l.Bandwidth != 25e9 || l.Source != "simulated" {
		t.Fatalf("%+v", l)
	}
	// The cluster profile has one MTL0 per node: bare names are ambiguous.
	mac := MustProfile("4x-mac-studio-tb5")
	if _, err := mac.resolve("MTL0"); err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatal(err)
	}
	for _, ref := range []string{"mac2/MTL0", "mac2/mtl0", "mac2/vdevice/mtl0"} {
		if r, err := mac.resolve(ref); err != nil || r != (devRef{1, 0}) {
			t.Fatal(ref, r, err)
		}
	}
	if r, err := mac.resolve("mac3/CPU"); err != nil || r != (devRef{2, -1}) {
		t.Fatal(r, err)
	}
}

func TestLoadExtendsAndStrict(t *testing.T) {
	s, err := Load([]byte(`
extends: 2x-rtx4090-pcie4
name: busy-4090s
seed: 7
faults:
  - {kind: external-alloc, device: CUDA1, bytes: 20GiB, at: 1m, for: 30s}
`))
	if err != nil {
		t.Fatal(err)
	}
	if s.Name != "busy-4090s" || s.Seed != 7 || len(s.Nodes[0].Devices) != 2 || len(s.Faults) != 1 || s.Extends != "2x-rtx4090-pcie4" {
		t.Fatalf("%+v", s)
	}
	if _, err := Load([]byte("nodes: [{ram: 8GiB, gpus: 2}]")); err == nil || !strings.Contains(err.Error(), "gpus") {
		t.Fatal("unknown field accepted", err)
	}
	if _, err := Load(nil); err == nil {
		t.Fatal("empty scenario accepted")
	}
	if _, err := Load([]byte("extends: nope")); err == nil {
		t.Fatal("unknown base accepted")
	}
	// JSON is YAML.
	if _, err := Load([]byte(`{"nodes":[{"ram":"8GiB","devices":[{"name":"Vulkan0","backend":"Vulkan","memory":"4GiB"}]}]}`)); err != nil {
		t.Fatal(err)
	}
}

func TestLoadFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "s.yaml")
	if err := os.WriteFile(path, []byte("extends: mac-m2pro-32g\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if s, err := LoadFile(path); err != nil || s.Name != "mac-m2pro-32g" {
		t.Fatal(s.Name, err)
	}
	if s, err := LoadFile("cpu-laptop-16g"); err != nil || s.Name != "cpu-laptop-16g" {
		t.Fatal(s.Name, err)
	}
	if _, err := LoadFile(filepath.Join(dir, "missing.yaml")); err == nil {
		t.Fatal("missing file accepted")
	}
}

func TestValidate(t *testing.T) {
	gpu := func(name string, mem Bytes) Device { return Device{Name: name, Backend: "CUDA", Memory: mem} }
	one := func(devs ...Device) Scenario { return Scenario{Nodes: []Node{{RAM: 16 * GiB, Devices: devs}}} }
	at := Duration(0)
	cases := map[string]Scenario{
		"no nodes":           {},
		"no ram":             {Nodes: []Node{{}}},
		"reserved ram":       {Nodes: []Node{{RAM: GiB, RAMReserved: GiB}}},
		"unnamed multi":      {Nodes: []Node{{RAM: GiB}, {ID: "b", RAM: GiB}}},
		"duplicate node":     {Nodes: []Node{{ID: "a", RAM: GiB}, {ID: "a", RAM: GiB}}},
		"duplicate device":   one(gpu("CUDA0", GiB), gpu("CUDA0", GiB)),
		"duplicate stable":   one(Device{Name: "A", Stable: "x", Backend: "CUDA", Memory: GiB}, Device{Name: "B", Stable: "x", Backend: "CUDA", Memory: GiB}),
		"reserved name":      one(gpu("CPU", GiB)),
		"slash name":         one(gpu("a/b", GiB)),
		"no backend":         one(Device{Name: "X", Memory: GiB}),
		"no memory":          one(gpu("CUDA0", 0)),
		"cpu kind":           one(Device{Name: "X", Backend: "CPU", Kind: KindCPU, Memory: GiB}),
		"negative factor":    one(Device{Name: "X", Backend: "CUDA", Memory: GiB, Allocator: Allocator{Factor: -1}}),
		"efficiency above 1": one(Device{Name: "X", Backend: "CUDA", Memory: GiB, Efficiency: Efficiency{Memory: 1.5}}),
		"negative timescale": {TimeScale: -1, Nodes: []Node{{RAM: GiB}}},
		"negative disk":      {Nodes: []Node{{RAM: GiB, Disk: -1}}},
		"NaN efficiency":     one(Device{Name: "X", Backend: "CUDA", Memory: GiB, Efficiency: Efficiency{Compute: math.NaN()}}),
		"infinite timescale": {TimeScale: math.Inf(1), Nodes: []Node{{RAM: GiB}}},
		"bad link end": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Links = []Link{{A: "CUDA0", B: "CUDA9", Kind: "pcie"}}
			return s
		}(),
		"self link": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Links = []Link{{A: "CUDA0", B: "CUDA0", Kind: "pcie"}}
			return s
		}(),
		"unsupported fault": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Faults = []Fault{{Kind: "slow-link", Device: "CUDA0", At: &at}}
			return s
		}(),
		"no trigger": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Faults = []Fault{{Kind: FaultDeviceLost, Device: "CUDA0"}}
			return s
		}(),
		"two triggers": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Faults = []Fault{{Kind: FaultDeviceLost, Device: "CUDA0", At: &at, AfterAllocs: 1}}
			return s
		}(),
		"lose cpu": func() Scenario {
			s := one()
			s.Faults = []Fault{{Kind: FaultDeviceLost, Device: "CPU", At: &at}}
			return s
		}(),
		"pressure on device": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Faults = []Fault{{Kind: FaultHostPressure, Device: "CUDA0", Bytes: GiB, At: &at}}
			return s
		}(),
		"external without bytes": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Faults = []Fault{{Kind: FaultExternalAlloc, Device: "CUDA0", At: &at}}
			return s
		}(),
		"oom with for": func() Scenario {
			s := one(gpu("CUDA0", GiB))
			s.Faults = []Fault{{Kind: FaultOOM, Device: "CUDA0", At: &at, For: Duration(1)}}
			return s
		}(),
	}
	for name, s := range cases {
		if err := s.Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
		if _, err := New(s); err == nil {
			t.Errorf("%s: New accepted", name)
		}
	}
	if err := one(gpu("CUDA0", GiB)).Validate(); err != nil {
		t.Fatal(err)
	}
	if err := (Scenario{}).Validate(); err == nil || errors.Is(err, ErrOutOfMemory) {
		t.Fatal(err)
	}
}

// TestMetalWorkingSet: a Mac profile with up to 36 GB offers Metal about
// two thirds of unified memory, as macOS's recommendedMaxWorkingSetSize
// (llama.cpp's MTL0 memory) does: 21.3 GiB on 32 GB. Regression:
// mac-m2pro-32g claimed 24 GiB (three quarters).
func TestMetalWorkingSet(t *testing.T) {
	checked := 0
	for _, name := range Profiles() {
		for _, n := range MustProfile(name).Nodes {
			if n.RAM > 36*GiB {
				continue
			}
			for _, d := range n.Devices {
				if d.Kind != KindUnified {
					continue
				}
				want := float64(n.RAM) * 2 / 3
				if got := float64(d.Memory); math.Abs(got-want) > 0.01*want {
					t.Errorf("%s: %s offers %s of %s RAM, want about %s", name, d.Name, d.Memory, n.RAM, Bytes(want))
				}
				checked++
			}
		}
	}
	if checked < 2 {
		t.Fatalf("checked %d small Macs, want mac-m2pro-32g and mac-m2max-32g", checked)
	}
}
