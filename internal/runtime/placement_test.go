package runtime

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

const gib = 1 << 30

func TestEstimateDemand(t *testing.T) {
	spec := model.Spec{KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
	d := estimateDemand(500<<20, spec, CPUOptions{Context: 512, Parallel: 2, Sessions: 1, GPULayers: -1})
	// 512 tokens * 12 KiB = 6 MiB per sequence, three sequences.
	if d.LayerMiB != 500 || d.KVMiB != 18 || d.WorkspaceMiB != 768 || d.Layers != 24 {
		t.Fatal(d)
	}
	d = estimateDemand(500<<20, spec, CPUOptions{Context: 512, GPULayers: 12})
	if d.LayerMiB != 300 || d.Layers != 0 {
		t.Fatal("partial offload estimate", d)
	}
}

// The same fake device holds a model with a q8_0 KV cache but not with f16:
// the admission estimate, not the weights, decides the placement.
func TestPlacementKVQuantization(t *testing.T) {
	// Nothing else is loaded: free equals the usable total, so eviction
	// cannot help and only the KV type decides between full and partial.
	gpus := []llamacpp.LlamaGPU{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 4860 << 20, TotalBytes: 4860 << 20}}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
	o := CPUOptions{Backend: "llama", GPULayers: -1, Context: 2048, Parallel: 1}
	// With f16 KV the full model does not fit: partial offload keeps some
	// layers on the host instead of failing.
	if got, err := placeOpts(gpus, nil, nil, 4*gib, spec, o); err != nil || got.GPUDevice != "CUDA0" || got.GPULayers <= 0 || got.GPULayers >= 24 {
		t.Fatal("f16 KV estimate should fall back to partial offload", got, err)
	}
	o.KVType = model.KVTypeQ8_0
	got, err := placeOpts(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA0" || got.GPULayers != -1 {
		t.Fatal(got, err)
	}
	d := estimateDemand(4*gib, spec, o)
	if d.KVMiB >= estimateDemand(4*gib, spec, CPUOptions{Context: 2048, Parallel: 1}).KVMiB {
		t.Fatal("quantized demand did not shrink", d)
	}
}

func TestPlace(t *testing.T) {
	gpus := []llamacpp.LlamaGPU{
		{Name: "CUDA0", Backend: "CUDA", FreeBytes: 10 * gib, TotalBytes: 12 * gib},
		{Name: "CUDA1", Backend: "CUDA", FreeBytes: 20 * gib, TotalBytes: 24 * gib},
	}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 32, KVHeads: 8, KeyLength: 128, ValueLength: 128}}
	o := CPUOptions{Backend: "llama", GPULayers: -1, Context: 2048, Parallel: 1}
	got, err := placeOpts(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA1" || got.GPUSplit != "" {
		t.Fatal(got, err)
	}
	// The allowed list from a device profile restricts candidates.
	got, err = placeOpts(gpus, []string{"CUDA0"}, nil, 4*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA0" {
		t.Fatal(got, err)
	}
	// Ledger reservations shrink a device's usable memory.
	b, _ := memory.NewVRAMBudget(12<<10, 512)
	o.VRAM = b
	got, err = placeOpts(gpus, nil, nil, 12*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA1,CUDA0" || got.GPUSplit == "" {
		t.Fatal(got, err)
	}
	if _, err := llamacpp.LayerRatios(got.GPUDevice, got.GPUSplit, got.GPULayers); err != nil {
		t.Fatal("placement produced invalid split", err)
	}
	o.VRAM = nil
	o.GPUSplitMode = "row"
	got, err = placeOpts(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.GPUSplitMode != "" {
		t.Fatal("row mode on one device", got, err)
	}
	got, err = placeOpts(gpus, nil, nil, 20*gib, spec, o)
	if err != nil || got.GPUSplitMode != "row" || got.GPUDevice != "CUDA1,CUDA0" {
		t.Fatal(got, err)
	}
	// Larger than both cards even when empty: partial offload over both,
	// not eviction.
	got, p, err := place(gpus, nil, nil, 40*gib, spec, o, false)
	if err != nil || p.Level != placement.LevelOffload || got.GPUDevice != "CUDA1,CUDA0" || got.GPULayers <= 0 || got.GPULayers >= 32 {
		t.Fatal("partial offload", got, p, err)
	}
	if _, err := llamacpp.LayerRatios(got.GPUDevice, got.GPUSplit, got.GPULayers); err != nil {
		t.Fatal(err)
	}
	// An explicit layer count fixes the depth: no offload tier.
	o.GPULayers = 32
	if _, _, err := place(gpus, nil, nil, 60*gib, spec, o, false); err == nil || errors.Is(err, ErrBusy) {
		t.Fatal("explicit depth must not degrade", err)
	}
	// Far beyond the cards: CPU only.
	o.GPULayers = -1
	got, p, err = place(gpus, nil, nil, 2000*gib, spec, o, false)
	if err != nil || p.Level != placement.LevelCPU || got.GPULayers != 0 || got.GPUDevice != "" || got.GPUSplitMode != "" {
		t.Fatal("CPU fallback", got, p, err)
	}
	// Unknown layer count: offload cannot be expressed, so CPU.
	got, p, err = place(gpus, nil, nil, 40*gib, model.Spec{}, o, false)
	if err != nil || p.Level != placement.LevelCPU || got.GPULayers != 0 || got.GPUDevice != "" {
		t.Fatal("unknown depth must not offload", got, p, err)
	}
	// No GPU at all: CPU as well.
	if got, p, err = place(nil, nil, nil, 4*gib, spec, o, false); err != nil || p.Level != placement.LevelCPU || got.GPULayers != 0 {
		t.Fatal(got, p, err)
	}
	// Busy cards that would hold the model when empty: evict first, with a
	// fallback recorded; degrade skips eviction.
	busy := []llamacpp.LlamaGPU{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 2 * gib, TotalBytes: 24 * gib}}
	var none *ErrNoPlacement
	if _, _, err := place(busy, nil, nil, 8*gib, spec, o, false); !errors.As(err, &none) || !none.Fallback || !errors.Is(err, ErrBusy) {
		t.Fatal(err)
	}
	got, p, err = place(busy, nil, nil, 8*gib, spec, o, true)
	if err != nil || p.Level != placement.LevelOffload || got.GPUDevice != "CUDA0" {
		t.Fatal("degrade", got, p, err)
	}
}

func placeOpts(gpus []llamacpp.LlamaGPU, allowed, avoid []string, fileBytes uint64, spec model.Spec, o CPUOptions) (CPUOptions, error) {
	o, _, err := place(gpus, allowed, avoid, fileBytes, spec, o, false)
	return o, err
}

func TestAutoPlacementPrecedence(t *testing.T) {
	for _, tc := range []struct {
		o    CPUOptions
		want bool
	}{
		{CPUOptions{Library: "lib", GPULayers: -1}, true},
		{CPUOptions{Library: "lib", GPULayers: 8}, true},
		{CPUOptions{Library: "lib", GPULayers: -1, GPUDevice: "CUDA0"}, false},
		{CPUOptions{Library: "lib"}, false},
		{CPUOptions{Library: "lib", GPULayers: -2}, false},
		{CPUOptions{GPULayers: -1}, false},
	} {
		if autoPlacement(tc.o) != tc.want {
			t.Error(tc.o, tc.want)
		}
	}
}

// simGPUs serves the Manager's device listing from a simulated cluster and
// counts enumerations, so tests can check when placement probes devices.
type simGPUs struct {
	sim   *vdevice.Sim
	list  func(string) ([]llamacpp.LlamaGPU, error)
	calls int
}

func newSimGPUs(t *testing.T, sc vdevice.Scenario) *simGPUs {
	t.Helper()
	sim, err := vdevice.New(sc)
	if err != nil {
		t.Fatal(err)
	}
	return &simGPUs{sim: sim, list: vdev.LlamaGPUs(sim, "")}
}

func (g *simGPUs) gpus(lib string) ([]llamacpp.LlamaGPU, error) {
	g.calls++
	return g.list(lib)
}

// cudaCards is one node with the given CUDA cards (GiB, no reservation) whose
// driver uses 10 percent less than the placement estimate.
func cudaCards(gibs ...vdevice.Bytes) vdevice.Scenario {
	node := vdevice.Node{RAM: 64 * vdevice.GiB}
	for i, g := range gibs {
		node.Devices = append(node.Devices, vdevice.Device{
			Name: "CUDA" + strconv.Itoa(i), Backend: "CUDA", Memory: g * vdevice.GiB,
			Allocator: vdevice.Allocator{Factor: 0.9},
		})
	}
	return vdevice.Scenario{Name: "test-cards", Nodes: []vdevice.Node{node}}
}

// placementManager registers configs whose Path field is ignored: each ID gets
// a sparse file of sizes[ID] bytes. Its fake llama loads charge the simulated
// devices with the placement estimate, so eviction makes room like a real
// device and the allocator factor sets the measured-vs-estimated gap.
func placementManager(t *testing.T, gpus *simGPUs, sizes map[string]int64, configs ...ModelConfig) *Manager {
	t.Helper()
	spec := model.Spec{KV: model.KVGeometry{Blocks: 16, KVHeads: 8, KeyLength: 32, ValueLength: 32}}
	m := &Manager{models: map[string]*service{}, gpus: gpus.gpus}
	sim := gpus.sim
	m.open = func(path string, spec model.Spec, o CPUOptions) (*endpoint, error) {
		st, err := os.Stat(path)
		if err != nil {
			return nil, err
		}
		id := strings.TrimSuffix(filepath.Base(path), ".gguf")
		ratios, _ := llamacpp.LayerRatios(o.GPUDevice, o.GPUSplit, o.GPULayers)
		var sum float32
		for _, r := range ratios {
			sum += r
		}
		d := estimateDemand(uint64(st.Size()), spec, o)
		var mem []backend.DeviceMemory
		var held []*vdevice.Allocation
		release := func() {
			for _, a := range held {
				a.Release()
			}
		}
		names := strings.Split(o.GPUDevice, ",")
		if o.GPUDevice == "" {
			names = nil // automatic placement chose the CPU
		}
		for i, name := range names {
			before, _, err := sim.Device(name)
			if err != nil {
				release()
				return nil, err
			}
			share := d.Total()
			if len(ratios) > 1 {
				share = demandShare(d, float64(ratios[i]/sum))
			}
			a, err := sim.Alloc(name, share<<20, id)
			if err != nil {
				release()
				return nil, err
			}
			held = append(held, a)
			after, _, _ := sim.Device(name)
			mem = append(mem, backend.DeviceMemory{Name: name, FreeBefore: before.FreeBytes, FreeAfter: after.FreeBytes, TotalBytes: after.TotalBytes})
		}
		ep := &endpoint{admission: scheduler.NewAdmission(max(1, o.Parallel), 0, 0), gpuDevice: o.GPUDevice, gpuSplit: o.GPUSplit}
		ep.placement = placementStatus(path, spec, o, mem)
		ep.close = func() error { release(); return nil }
		return ep, nil
	}
	registerSized(t, m, spec, sizes, configs...)
	return m
}

// registerSized adds configs to m, each with a sparse checkpoint file of
// sizes[ID] bytes standing in for its GGUF and the given spec.
func registerSized(t *testing.T, m *Manager, spec model.Spec, sizes map[string]int64, configs ...ModelConfig) {
	t.Helper()
	dir := t.TempDir()
	for _, cfg := range configs {
		cfg.Path = filepath.Join(dir, cfg.ID+".gguf")
		f, err := os.Create(cfg.Path)
		if err != nil {
			t.Fatal(err)
		}
		if err := f.Truncate(sizes[cfg.ID]); err != nil {
			t.Fatal(err)
		}
		f.Close()
		svc := &service{config: cfg}
		replicas := cfg.Replicas
		if len(replicas) == 0 {
			replicas = []Replica{{}}
		}
		for i, r := range replicas {
			e := &managed{svc: svc, index: i, options: r.apply(cfg.Options)}
			e.prepare = func() (loader, error) { return m.loader(e, cfg.Path, spec), nil }
			svc.replicas = append(svc.replicas, e)
			m.all = append(m.all, e)
		}
		m.models[cfg.ID] = svc
	}
}

func TestManagerAutoPlacement(t *testing.T) {
	gpus := newSimGPUs(t, cudaCards(8, 16))
	gpuOpts := CPUOptions{Library: "lib", GPULayers: -1, Context: 512, Parallel: 1}
	explicit := gpuOpts
	explicit.GPUDevice = "CUDA0"
	m := placementManager(t, gpus, map[string]int64{"auto": 6 * gib, "pinned": 6 * gib, "big": 12 * gib, "big2": 12 * gib, "huge": 30 * gib},
		ModelConfig{ID: "auto", Options: gpuOpts},
		ModelConfig{ID: "pinned", Options: explicit},
		ModelConfig{ID: "big", Options: gpuOpts},
		ModelConfig{ID: "big2", Options: gpuOpts},
		ModelConfig{ID: "huge", Options: gpuOpts},
	)
	defer m.Close()
	use := func(id string) (*managed, error) {
		e := m.one(id)
		_, err := m.acquire(t.Context(), e)
		return e, err
	}
	a, err := use("auto")
	if err != nil {
		t.Fatal(err)
	}
	s := m.Status()["auto"]
	if s.Runtime.GPUDevice != "CUDA1" || s.Placement == nil || !s.Placement.Auto || len(s.Placement.Devices) != 1 {
		t.Fatal("expected automatic placement on the larger card", s)
	}
	d := s.Placement.Devices[0]
	if d.EstimatedMiB == 0 || d.MeasuredMiB == 0 || d.MeasuredMiB >= d.EstimatedMiB || d.FreeBeforeMiB != 16<<10 {
		t.Fatal("estimate and measurement not recorded", d)
	}
	calls := gpus.calls
	// Explicit placement wins even though CUDA1 would be preferred.
	p, err := use("pinned")
	if err != nil {
		t.Fatal(err)
	}
	if s := m.Status()["pinned"]; s.Runtime.GPUDevice != "CUDA0" || s.Placement.Auto || gpus.calls != calls {
		t.Fatal("explicit placement overridden", s)
	}
	// A third model needs more than both cards have left. Both instances are
	// leased, so nothing may be evicted: it degrades to partial offload
	// instead of being rejected.
	big := m.one("big")
	if _, err := m.acquire(t.Context(), big); err != nil {
		t.Fatal("expected partial offload", err)
	}
	if s := m.Status()["big"]; s.Placement == nil || s.Placement.Level != "offload" || s.Placement.GPULayers <= 0 || s.Placement.GPULayers >= 16 {
		t.Fatal("expected partial offload", s.Placement)
	}
	m.release(big)
	// Once idle, LRU GPU instances are evicted and an equally large model
	// loads with every layer offloaded.
	m.release(a)
	m.release(p)
	big2 := m.one("big2")
	if _, err := m.acquire(t.Context(), big2); err != nil {
		t.Fatal(err)
	}
	defer m.release(big2)
	st := m.Status()
	if s := st["big2"].Placement; s == nil || !s.Auto || (s.Level != "device" && s.Level != "multi-device") {
		t.Fatal("expected eviction before degrading", s)
	}
	if st["auto"].Unloads+st["pinned"].Unloads+st["big"].Unloads == 0 {
		t.Fatal("nothing evicted", st)
	}
	// A model larger than both cards even when empty degrades without
	// evicting the idle ones.
	huge := m.one("huge")
	if _, err := m.acquire(t.Context(), huge); err != nil {
		t.Fatal(err)
	}
	defer m.release(huge)
	after := m.Status()
	unloads := func(st map[string]ManagedStatus) uint64 {
		return st["auto"].Unloads + st["pinned"].Unloads + st["big"].Unloads
	}
	if unloads(after) != unloads(st) {
		t.Fatal("oversized model evicted others", after)
	}
	if lv := after["huge"].Placement; lv == nil || (lv.Level != "offload" && lv.Level != "cpu") {
		t.Fatal("expected offload or CPU", lv)
	}
	if st["auto"].Placement == nil {
		t.Fatal("placement history lost on unload")
	}
}

// TestAutoPlacementCheckpoint loads real replicas without explicit devices.
// On heterogeneous cards compare placement.devices estimated_mib with
// measured_mib in the log; that comparison is still pending on real hardware.
func TestAutoPlacementCheckpoint(t *testing.T) {
	lib, path := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_QWEN")
	if os.Getenv("TINGLY_TEST_GPUS") != "1" || lib == "" || path == "" {
		t.Skip("set TINGLY_TEST_GPUS=1, YZMA_LIB and TINGLY_QWEN")
	}
	gpus, err := llamacpp.LlamaGPUs(lib)
	if err != nil || len(gpus) == 0 {
		t.Skip("no local llama GPU", err)
	}
	opts := CPUOptions{Library: lib, GPULayers: -1, Context: 512, Sessions: 1, GPUSplitMode: os.Getenv("TINGLY_INFER_GPU_SPLIT_MODE")}
	m, err := NewManager([]ModelConfig{{ID: "chat", Path: path, Options: opts, Replicas: make([]Replica, min(2, len(gpus))), Preload: true}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s := m.Status()["chat"]
	replicas := s.Replicas
	if replicas == nil {
		replicas = []ManagedStatus{s}
	}
	for i, r := range replicas {
		if r.Placement == nil || !r.Placement.Auto {
			t.Fatal(i, r)
		}
		for _, d := range r.Placement.Devices {
			t.Logf("replica %d %s estimated=%d measured=%d free %d->%d of %d MiB", i, d.Name, d.EstimatedMiB, d.MeasuredMiB, d.FreeBeforeMiB, d.FreeAfterMiB, d.TotalMiB)
		}
	}
	var next string
	run := m.route("chat")
	res, err := run(t.Context(), []contracts.Message{{Role: "user", Content: "Hello!"}}, contracts.ChatOptions{MaxTokens: 4}, nil, contracts.SessionRequest{Key: "new", Owner: "http:test", Publish: func(k string) { next = k }})
	if err != nil || res.Text == "" || next == "" {
		t.Fatal(res, err)
	}
}
