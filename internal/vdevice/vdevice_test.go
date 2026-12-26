package vdevice

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer/vdevice"
)

func TestLlamaDevicesAndProbe(t *testing.T) {
	sim := vdevice.MustNew(vdevice.MustProfile("homelab-mixed"))
	for node, want := range map[string]string{"": "CUDA0", "linux": "CUDA0", "mac": "MTL0", "laptop": ""} {
		gpus, err := LlamaDevices(sim, node)("ignored")
		if err != nil {
			t.Fatal(err)
		}
		var names string
		for _, g := range gpus {
			names += g.Name
		}
		if names != want {
			t.Fatalf("node %q: %+v", node, gpus)
		}
	}
	if _, err := sim.Alloc("linux/CUDA0", 4<<30, "m"); err != nil {
		t.Fatal(err)
	}
	gpus, _ := LlamaDevices(sim, "linux")("")
	if g := gpus[0]; g.Backend != "CUDA" || g.TotalBytes != 24<<30 || g.FreeBytes != 20<<30-500<<20 || g.Description == "" {
		t.Fatalf("%+v", g)
	}
	if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: "linux/CUDA0"}); err != nil {
		t.Fatal(err)
	}
	if gpus, _ := LlamaDevices(sim, "linux")(""); len(gpus) != 0 {
		t.Fatal("lost device still listed", gpus)
	}
	r, err := Probe(sim, "mac").Read()
	if err != nil || r.Total != 64<<30 || r.Available != 58<<30 || r.PSI != nil {
		t.Fatal(r, err)
	}
	if _, err := Probe(sim, "nowhere").Read(); err == nil {
		t.Fatal("unknown node accepted")
	}
}

func TestLlamaDevicesUnknownNode(t *testing.T) {
	sim := vdevice.MustNew(vdevice.MustProfile("homelab-mixed"))
	if _, err := LlamaDevices(sim, "linx")(""); err == nil {
		t.Fatal("unknown node listed no devices instead of failing")
	}
}

func TestSharedKeysFilesByPath(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "s.yaml")
	if err := os.WriteFile(path, []byte("extends: rtx4060-8g-32g\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	a, err := Shared("s.yaml")
	if err != nil {
		t.Fatal(err)
	}
	b, err := Shared(path)
	if err != nil || a != b {
		t.Fatal("one file, two Sims", err)
	}
	if _, err := Shared("8x-h100"); err == nil {
		t.Fatal("unknown profile accepted")
	}
}
