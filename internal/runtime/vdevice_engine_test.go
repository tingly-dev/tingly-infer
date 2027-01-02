package runtime

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/model/mlxfixture"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// simSpec is the tiny fixture tokenizer and template with a 16-layer
// geometry, enough for placement estimates and the simulated engine.
func simSpec(t *testing.T) model.Spec {
	t.Helper()
	dir := t.TempDir()
	if err := mlxfixture.Write(dir); err != nil {
		t.Fatal(err)
	}
	spec, err := model.ResolveMLX(dir, false, model.ResolveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	spec.MLX = nil
	spec.Info.ID, spec.Quantization = "sim-fixture", "Q4_K_M"
	spec.KV = model.KVGeometry{Blocks: 16, KVHeads: 8, KeyLength: 32, ValueLength: 32}
	return spec
}

// simManager serves configs from the real simulated engine on a registered
// Sim: placement, the device ledger, the endpoint and the engine all run; only
// the hardware is simulated.
func simManager(t *testing.T, sim *vdevice.Sim, sizes map[string]int64, configs ...ModelConfig) (*Manager, string) {
	t.Helper()
	ref := "test-" + strings.ReplaceAll(t.Name(), "/", "-")
	unregister, err := vdev.Register(ref, sim)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(unregister)
	m := &Manager{models: map[string]*service{}, open: loadEndpoint}
	for i := range configs {
		configs[i].Options.VDevice = ref
		if configs[i].Options.OffloadLayers == 0 {
			configs[i].Options.OffloadLayers = -1
		}
		if configs[i].Options.Context == 0 {
			configs[i].Options.Context = 512
		}
	}
	registerSized(t, m, simSpec(t), sizes, configs...)
	return m, ref
}

func simChat(m *Manager, id string) (contracts.Result, time.Duration, error) {
	start := time.Now()
	res, err := m.Chat(context.Background(), id, []contracts.Message{{Role: "user", Content: "hello"}}, contracts.ChatOptions{MaxTokens: 16}, nil)
	return res, time.Since(start), err
}

// TestVDeviceFallbackOrder runs the planner's tiers on two simulated RTX
// 4090s with the real engine: one card, idle eviction before a multi-card
// split, partial offload while everything is leased, and eviction before an
// oversized model would fall to the CPU.
func TestVDeviceFallbackOrder(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sim := vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4"))
		m, _ := simManager(t, sim, map[string]int64{"small": 8 * gib, "pair": 40 * gib, "medium": 20 * gib, "huge": 60 * gib},
			ModelConfig{ID: "small"}, ModelConfig{ID: "pair"}, ModelConfig{ID: "medium"}, ModelConfig{ID: "huge"})
		defer m.Close()
		level := func(id string) string {
			if p := m.Status()[id].Placement; p != nil {
				return p.Level
			}
			return ""
		}

		res, small, err := simChat(m, "small")
		if err != nil || res.CompletionTokens != 16 || level("small") != "device" || m.Status()["small"].Runtime.Devices != "CUDA1" {
			t.Fatalf("small: %+v %v level %s", res, err, level("small"))
		}
		// pair needs both cards; the idle small model is evicted first.
		if _, _, err := simChat(m, "pair"); err != nil || level("pair") != "multi-device" || m.Status()["small"].State != "registered" {
			t.Fatalf("pair: %v level %s small %s", err, level("pair"), m.Status()["small"].State)
		}
		// While pair is leased, medium can only partially offload.
		pair := m.one("pair")
		if _, err := m.acquire(t.Context(), pair); err != nil {
			t.Fatal(err)
		}
		_, slow, err := simChat(m, "medium")
		if err != nil || (level("medium") != "offload" && level("medium") != "cpu") {
			t.Fatalf("medium: %v level %s", err, level("medium"))
		}
		if slow <= small {
			t.Fatalf("an offloaded model (%v) should be slower than one on a card (%v)", slow, small)
		}
		m.release(pair)
		// Larger than both empty cards, and the cards are full: no layer
		// fits now, so the idle pair is evicted rather than falling to the
		// CPU, and huge partially offloads.
		if _, _, err := simChat(m, "huge"); err != nil || level("huge") != "offload" || m.Status()["pair"].State != "registered" {
			t.Fatalf("huge: %v level %s pair %s", err, level("huge"), m.Status()["pair"].State)
		}
		if s := m.Status()["huge"]; s.Runtime.Backend != "sim" {
			t.Fatalf("backend %q", s.Runtime.Backend)
		}
	})
}

// TestVDeviceHeterogeneousSplit splits by room on a 3090 + 4060 pair.
func TestVDeviceHeterogeneousSplit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sim := vdevice.MustNew(vdevice.MustProfile("rtx3090-rtx4060-pcie"))
		m, _ := simManager(t, sim, map[string]int64{"fits": 16 * gib, "split": 24 * gib},
			ModelConfig{ID: "fits"}, ModelConfig{ID: "split"})
		defer m.Close()
		if _, _, err := simChat(m, "fits"); err != nil || m.Status()["fits"].Runtime.Devices != "CUDA0" {
			t.Fatal("fits belongs on the 3090", err, m.Status()["fits"].Runtime)
		}
		if err := m.Unload("fits"); err != nil {
			t.Fatal(err)
		}
		if _, _, err := simChat(m, "split"); err != nil {
			t.Fatal(err)
		}
		s := m.Status()["split"]
		parts := strings.Split(s.Runtime.Split, ",")
		if s.Placement.Level != "multi-device" || len(parts) != 2 {
			t.Fatalf("%+v %+v", s.Runtime, s.Placement)
		}
		big, _ := strconv.Atoi(parts[0])
		little, _ := strconv.Atoi(parts[1])
		if s.Runtime.Devices != "CUDA0,CUDA1" || big < 2*little {
			t.Fatalf("split %s over %s should favour the 3090", s.Runtime.Split, s.Runtime.Devices)
		}
	})
}

// TestVDeviceOOMAndDeviceLoss covers an estimate that undershoots the
// driver and a card that disappears under a loaded model.
func TestVDeviceOOMAndDeviceLoss(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sc := vdevice.MustProfile("2x-rtx4090-pcie4")
		sc.Nodes[0].Devices[1].Allocator.Factor = 1.5 // CUDA1's driver needs 50% more than estimated
		sim := vdevice.MustNew(sc)
		m, _ := simManager(t, sim, map[string]int64{"a": 18 * gib, "b": 12 * gib},
			ModelConfig{ID: "a"}, ModelConfig{ID: "b"})
		defer m.Close()
		// a is placed on CUDA1 (more free), fits the estimate, but not the
		// simulated driver: the load fails and nothing leaks.
		_, _, err := simChat(m, "a")
		if !errors.Is(err, contracts.ErrBackend) || !errors.Is(err, vdevice.ErrOutOfMemory) && !strings.Contains(err.Error(), "out of device memory") {
			t.Fatal("expected a simulated OOM", err)
		}
		if d, _, _ := sim.Device("CUDA1"); d.UsedBytes != 0 {
			t.Fatal("failed load leaked", d.UsedBytes)
		}
		// b fits CUDA1 even with the inflated allocator.
		if _, _, err := simChat(m, "b"); err != nil || m.Status()["b"].Runtime.Devices != "CUDA1" {
			t.Fatal(err, m.Status()["b"].Runtime)
		}
		if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: "CUDA1"}); err != nil {
			t.Fatal(err)
		}
		// The Manager notices the epoch: b's placement lost its card, so b
		// is unloaded and placed again on CUDA0 (multi-gpu §3.5).
		if _, _, err := simChat(m, "b"); err != nil || m.Status()["b"].Runtime.Devices != "CUDA0" || m.Status()["b"].StaleUnloads != 1 {
			t.Fatal("b should move to CUDA0 after losing CUDA1", err, m.Status()["b"])
		}
		// a now only sees CUDA0, whose allocator is exact.
		if _, _, err := simChat(m, "a"); err != nil || m.Status()["a"].Runtime.Devices != "CUDA0" {
			t.Fatal(err, m.Status()["a"].Runtime)
		}
	})
}

// TestVDeviceEngineFaults drives the V2 engine faults through the Manager:
// a decode OOM fails one request and the instance keeps serving, a context
// OOM fails the request that claims a context, and a throttled card slows
// the next request.
func TestVDeviceEngineFaults(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sim := vdevice.MustNew(vdevice.MustProfile("rtx4060-8g-32g"))
		m, _ := simManager(t, sim, map[string]int64{"m": 2 * gib}, ModelConfig{ID: "m"})
		defer m.Close()
		if _, _, err := simChat(m, "m"); err != nil { // loads
			t.Fatal(err)
		}
		_, base, err := simChat(m, "m")
		if err != nil {
			t.Fatal(err)
		}
		for _, phase := range []string{vdevice.PhaseDecode, vdevice.PhaseContext} {
			if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultOOM, Device: "CUDA0", Phase: phase}); err != nil {
				t.Fatal(err)
			}
			if _, _, err := simChat(m, "m"); !errors.Is(err, contracts.ErrBackend) || !strings.Contains(err.Error(), "out of device memory") {
				t.Fatal(phase, err)
			}
			if _, _, err := simChat(m, "m"); err != nil {
				t.Fatal("no recovery after", phase, err)
			}
		}
		if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultThrottle, Device: "CUDA0", Factor: 0.25}); err != nil {
			t.Fatal(err)
		}
		_, slow, err := simChat(m, "m")
		if err != nil || slow < 3*base {
			t.Fatal(slow, base, err)
		}
		if st := m.Status()["m"]; st.Loads != 1 {
			t.Fatalf("faults restarted the instance: %+v", st)
		}
	})
}

// TestVDeviceMemoryPressurePolicy: with VDevice set, the pressure monitor
// reads the simulated host, so host-pressure faults are what it sees.
func TestVDeviceMemoryPressurePolicy(t *testing.T) {
	sim := vdevice.MustNew(vdevice.MustProfile("cpu-laptop-16g"))
	ref := "pressure-" + t.Name()
	unregister, err := vdev.Register(ref, sim)
	if err != nil {
		t.Fatal(err)
	}
	defer unregister()
	m := &Manager{models: map[string]*service{}, open: loadEndpoint}
	defer m.Close()
	p := DefaultMemoryPressurePolicy()
	p.Enabled, p.VDevice, p.Interval = true, ref, time.Hour
	if err := m.SetMemoryPressure(p); err != nil {
		t.Fatal(err)
	}
	if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultHostPressure, Bytes: 10 * vdevice.GiB}); err != nil {
		t.Fatal(err)
	}
	m.pressureMu.Lock()
	probe := m.pressure.probe
	m.pressureMu.Unlock()
	r, err := probe.Read()
	_, avail, _ := sim.Host("")
	if err != nil || r.Available != avail || r.Total != 16<<30 {
		t.Fatal(r, avail, err)
	}
	p.VDevice = "no-such-scenario"
	if err := m.SetMemoryPressure(p); err == nil {
		t.Fatal("unknown vdevice accepted")
	}
}

// TestVDeviceAutoSplitMode runs split mode auto end to end on the simulated
// engine: the NVLink pair of 3090s gets llama.cpp's tensor split (and decodes
// faster than a layer split), the PCIe 4090s keep layer with a reason.
func TestVDeviceAutoSplitMode(t *testing.T) {
	run := func(profile, mode string) (ManagedStatus, time.Duration) {
		var st ManagedStatus
		var took time.Duration
		synctest.Test(t, func(t *testing.T) {
			sim := vdevice.MustNew(vdevice.MustProfile(profile))
			cfg := ModelConfig{ID: "pair"}
			cfg.Options.SplitMode = mode
			m, _ := simManager(t, sim, map[string]int64{"pair": 36 * gib}, cfg)
			defer m.Close()
			var err error
			if _, took, err = simChat(m, "pair"); err != nil {
				t.Fatal(err)
			}
			st = m.Status()["pair"]
		})
		return st, took
	}
	nv, tensorTime := run("2x-rtx3090-nvlink", "auto")
	if nv.Placement == nil || nv.Placement.Level != "multi-device" || nv.Placement.SplitMode != "tensor" || nv.Runtime.SplitMode != "tensor" || !strings.Contains(nv.Placement.Reason, "fast link") {
		t.Fatalf("nvlink auto: %+v %+v", nv.Placement, nv.Runtime)
	}
	layer, layerTime := run("2x-rtx3090-nvlink", "")
	if layer.Placement.SplitMode != "layer" || layer.Placement.Reason != "" {
		t.Fatalf("default: %+v", layer.Placement)
	}
	if tensorTime >= layerTime {
		t.Fatalf("tensor split %v should beat layer split %v on NVLink", tensorTime, layerTime)
	}
	pcie, _ := run("2x-rtx4090-pcie4", "auto")
	if pcie.Placement.SplitMode != "layer" || !strings.Contains(pcie.Placement.Reason, "fast link") {
		t.Fatalf("pcie auto: %+v", pcie.Placement)
	}
}

// TestVDeviceRowSplitFallback: an explicit row request on simulated CUDA
// devices mirrors llama.cpp's row split support: only SYCL provides the
// split buffer, so CUDA falls back to layer and records why, while a SYCL
// scenario keeps the row split.
func TestVDeviceRowSplitFallback(t *testing.T) {
	run := func(sim *vdevice.Sim, devices string) ManagedStatus {
		var st ManagedStatus
		synctest.Test(t, func(t *testing.T) {
			cfg := ModelConfig{ID: "row"}
			cfg.Options.Devices = devices
			cfg.Options.SplitMode = "row"
			m, _ := simManager(t, sim, map[string]int64{"row": 36 * gib}, cfg)
			defer m.Close()
			if _, _, err := simChat(m, "row"); err != nil {
				t.Fatal(err)
			}
			st = m.Status()["row"]
		})
		return st
	}
	cuda := run(vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4")), "CUDA0,CUDA1")
	if cuda.Placement == nil || cuda.Placement.SplitMode != "layer" || cuda.Runtime.SplitMode != "layer" || !strings.Contains(cuda.Placement.Reason, "row split") || !strings.Contains(cuda.Placement.Reason, "llama.cpp splits layer") {
		t.Fatalf("row on CUDA: %+v, %+v", cuda.Placement, cuda.Runtime)
	}
	sc := vdevice.MustProfile("2x-rtx4090-pcie4")
	names := []string{"SYCL0", "SYCL1"}
	for i := range sc.Nodes[0].Devices {
		sc.Nodes[0].Devices[i].Name = names[i]
		sc.Nodes[0].Devices[i].Backend = "SYCL"
	}
	for i := range sc.Links {
		sc.Links[i].A, sc.Links[i].B = names[0], names[1]
	}
	sycl := run(vdevice.MustNew(sc), "SYCL0,SYCL1")
	if sycl.Placement == nil || sycl.Placement.SplitMode != "row" || sycl.Placement.Reason != "" {
		t.Fatalf("row on SYCL: %+v", sycl.Placement)
	}
}

// TestVDeviceStaleOnRelease: an instance busy when its card is lost keeps
// its lease (the in-flight request fails on its own); the release unloads it
// at once, returning its ledger and memory, and the next request places it
// on the remaining card. A device returning does not disturb placements that
// never used it.
func TestVDeviceStaleOnRelease(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sim := vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4"))
		m, _ := simManager(t, sim, map[string]int64{"a": 8 * gib, "b": 8 * gib}, ModelConfig{ID: "a"}, ModelConfig{ID: "b"})
		defer m.Close()
		if _, _, err := simChat(m, "b"); err != nil {
			t.Fatal(err)
		}
		e := m.one("a")
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		card := m.Status()["a"].Runtime.Devices
		other := map[string]string{"CUDA0": "CUDA1", "CUDA1": "CUDA0"}[card]
		if card == "" || m.Status()["b"].Runtime.Devices != other {
			t.Fatalf("expected one model per card: a %q, b %q", card, m.Status()["b"].Runtime.Devices)
		}
		if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: card}); err != nil {
			t.Fatal(err)
		}
		if st := m.Status()["a"]; st.State != "busy" && st.State != "ready" && st.Leases != 1 {
			t.Fatalf("a lost its lease: %+v", st)
		}
		m.release(e)
		if st := m.Status()["a"]; st.State != "registered" || st.StaleUnloads != 1 {
			t.Fatalf("a should unload on release: %+v", st)
		}
		if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceReturn, Device: card}); err != nil {
			t.Fatal(err)
		}
		if _, _, err := simChat(m, "b"); err != nil || m.Status()["b"].StaleUnloads != 0 {
			t.Fatal("b never used the lost card", err, m.Status()["b"])
		}
		if _, _, err := simChat(m, "a"); err != nil {
			t.Fatal(err)
		}
	})
}

// TestVDeviceStaleKeepsOtherLeases: a stale endpoint is never retired under
// another request's lease; only the last release (or a request that finds
// it unused) unloads it.
func TestVDeviceStaleKeepsOtherLeases(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sim := vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4"))
		m, _ := simManager(t, sim, map[string]int64{"a": 8 * gib}, ModelConfig{ID: "a"})
		defer m.Close()
		e := m.one("a")
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		card := m.Status()["a"].Runtime.Devices
		if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: card}); err != nil {
			t.Fatal(err)
		}
		// B leases while A still holds it: B gets the stale endpoint.
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
		m.retireStale(e, 0) // as a release would, racing B: must not retire
		m.release(e)        // A done; B still holds it
		if st := m.Status()["a"]; st.StaleUnloads != 0 || st.Runtime.Devices != card {
			t.Fatalf("retired under a live lease: %+v", st)
		}
		m.release(e) // B done: now it goes
		if st := m.Status()["a"]; st.StaleUnloads != 1 || st.State != "registered" {
			t.Fatalf("last release should retire: %+v", st)
		}
	})
}
