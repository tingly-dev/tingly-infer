package runtime

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

var updateVDeviceGolden = os.Getenv("TINGLY_UPDATE_GOLDEN") != ""

// vdeviceEvictionRun drives automatic placement on two simulated RTX 4090s
// through eviction, a multi-device split and the loss of one card, and
// returns the simulator trace.
func vdeviceEvictionRun(t *testing.T) []byte {
	t.Helper()
	sc, err := vdevice.Load([]byte(`
extends: 2x-rtx4090-pcie4
name: eviction-and-loss
faults:
  - {kind: device-lost, device: CUDA1, at: 10m}
`))
	if err != nil {
		t.Fatal(err)
	}
	var trace bytes.Buffer
	synctest.Test(t, func(t *testing.T) {
		gpus := newSimDevices(t, sc)
		opts := CPUOptions{Library: "lib", OffloadLayers: -1, Context: 512, Parallel: 1}
		m := placementManager(t, gpus, map[string]int64{"a": 14 * gib, "b": 14 * gib, "big": 36 * gib, "c": 20 * gib},
			ModelConfig{ID: "a", Options: opts},
			ModelConfig{ID: "b", Options: opts},
			ModelConfig{ID: "big", Options: opts},
			ModelConfig{ID: "c", Options: opts},
		)
		defer m.Close()
		use := func(id string) *managed {
			t.Helper()
			e := m.one(id)
			if _, err := m.acquire(t.Context(), e); err != nil {
				t.Fatalf("%s: %v", id, err)
			}
			return e
		}
		device := func(id string) string { return m.Status()[id].Runtime.Devices }

		// One model per card: CUDA1 reserves less, so it has more room first.
		a, b := use("a"), use("b")
		if device("a") != "CUDA1" || device("b") != "CUDA0" {
			t.Fatal("expected one model per card", device("a"), device("b"))
		}
		// big needs both cards. While a and b are leased nothing can be
		// evicted, so the planner degrades to a partial offload over the
		// room left on both cards.
		big := use("big")
		p := m.Status()["big"].Placement
		if p == nil || p.Level != "offload" || p.OffloadLayers <= 0 || p.OffloadLayers >= 16 || device("big") != "CUDA1,CUDA0" {
			t.Fatalf("expected a two-card partial offload: %q %+v", device("big"), p)
		}
		time.Sleep(time.Minute)
		m.release(a)
		m.release(b)
		m.release(big)

		// CUDA1 disappears; the next placement only sees CUDA0 and evicts
		// idle instances there to make room.
		time.Sleep(10 * time.Minute)
		if gpus.sim.Epoch() != 1 {
			t.Fatal("CUDA1 not lost")
		}
		c := use("c")
		st := m.Status()
		if device("c") != "CUDA0" || st["c"].Placement.Level != "device" || st["b"].State != "registered" || st["big"].State != "registered" {
			t.Fatalf("expected c alone on CUDA0 after evicting b and big: %q %+v", device("c"), st)
		}
		// a sat idle on CUDA1 when it was lost. Its next request finds the
		// placement stale, unloads it and places it again on what is left
		// (multi-gpu §3.5).
		if st["a"].State != "idle" || st["a"].Runtime.Devices != "CUDA1" {
			t.Fatalf("a before its next request: %s %q", st["a"].State, st["a"].Runtime.Devices)
		}
		m.release(c)
		use("a")
		if st := m.Status()["a"]; st.StaleUnloads != 1 || st.Runtime.Devices != "CUDA0" {
			t.Fatalf("a after its next request: %+v", st)
		}
		m.release(m.one("a"))
		if err := gpus.sim.WriteTrace(&trace); err != nil {
			t.Fatal(err)
		}
	})
	return trace.Bytes()
}

// TestVDeviceEvictionTrace checks determinism: two runs give the same trace,
// equal to the golden file (TINGLY_UPDATE_GOLDEN=1 rewrites it).
func TestVDeviceEvictionTrace(t *testing.T) {
	first, second := vdeviceEvictionRun(t), vdeviceEvictionRun(t)
	if !bytes.Equal(first, second) {
		t.Fatalf("trace not deterministic:\n%s\n---\n%s", first, second)
	}
	path := filepath.Join("testdata", "vdevice-eviction.jsonl")
	if updateVDeviceGolden {
		if err := os.WriteFile(path, first, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(first, want) {
		t.Fatalf("trace differs from %s (TINGLY_UPDATE_GOLDEN=1 to rewrite):\n%s", path, first)
	}
}

// TestVDeviceMemoryPressure feeds the pressure controller from simulated
// host memory: another process takes most of the RAM, idle models unload.
func TestVDeviceMemoryPressure(t *testing.T) {
	m := fakeManager(t, 0, "a", "b", "sticky")
	defer m.Close()
	path := sizedModelFile(t, 60)
	base := time.Unix(100, 0)
	for i, id := range []string{"a", "b", "sticky"} {
		e := loadTestModel(t, m, id)
		e.svc.config.Path = path
		e.status.LastRelease = base.Add(time.Duration(i) * time.Second)
	}
	m.one("sticky").svc.config.Persistent = true

	sim := vdevice.MustNew(vdevice.MustProfile("cpu-laptop-16g")) // 12 of 16 GiB available
	runner, err := m.configureMemoryPressure(pressurePolicy(), vdev.Probe(sim, ""), false)
	if err != nil {
		t.Fatal(err)
	}
	runner.tick(time.Unix(1000, 0))
	if s := m.Status(); s["a"].State != "idle" || m.MemoryPressureStatus().State != "normal" {
		t.Fatal("unloaded without pressure", s, m.MemoryPressureStatus())
	}
	// 1 GiB of 16 left: 6.25 percent is below low (10) but above critical (5).
	if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultHostPressure, Bytes: 11 * vdevice.GiB}); err != nil {
		t.Fatal(err)
	}
	runner.tick(time.Unix(1010, 0))
	s := m.Status()
	if s["a"].State != "registered" || s["b"].State != "registered" || s["sticky"].State != "idle" {
		t.Fatal("expected idle models unloaded and sticky kept", s)
	}
	if ps := m.MemoryPressureStatus(); ps.State != "pressure" || ps.UnloadsPressure != 2 {
		t.Fatalf("%+v", ps)
	}
}
