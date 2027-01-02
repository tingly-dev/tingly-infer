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
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

const gib = 1 << 30

func TestEstimateDemand(t *testing.T) {
	spec := model.Spec{KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
	d := estimateDemand(500<<20, spec, CPUOptions{Context: 512, Parallel: 2, Sessions: 1, OffloadLayers: -1})
	// 512 tokens * 12 KiB = 6 MiB per sequence, three sequences.
	if d.LayerMiB != 500 || d.KVMiB != 18 || d.WorkspaceMiB != 768 || d.Layers != 24 {
		t.Fatal(d)
	}
	d = estimateDemand(500<<20, spec, CPUOptions{Context: 512, OffloadLayers: 12})
	if d.LayerMiB != 300 || d.Layers != 0 {
		t.Fatal("partial offload estimate", d)
	}
}

// The same fake device holds a model with a q8_0 KV cache but not with f16:
// the admission estimate, not the weights, decides the placement.
func TestPlacementKVQuantization(t *testing.T) {
	// Nothing else is loaded: free equals the usable total, so eviction
	// cannot help and only the KV type decides between full and partial.
	gpus := []llamacpp.Device{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 4860 << 20, TotalBytes: 4860 << 20}}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
	o := CPUOptions{Backend: "llama", OffloadLayers: -1, Context: 2048, Parallel: 1}
	// With f16 KV the full model does not fit: partial offload keeps some
	// layers on the host instead of failing.
	if got, err := placeOpts(gpus, nil, nil, 4*gib, spec, o); err != nil || got.Devices != "CUDA0" || got.OffloadLayers <= 0 || got.OffloadLayers >= 24 {
		t.Fatal("f16 KV estimate should fall back to partial offload", got, err)
	}
	o.KVType = model.KVTypeQ8_0
	got, err := placeOpts(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.Devices != "CUDA0" || got.OffloadLayers != -1 {
		t.Fatal(got, err)
	}
	d := estimateDemand(4*gib, spec, o)
	if d.KVMiB >= estimateDemand(4*gib, spec, CPUOptions{Context: 2048, Parallel: 1}).KVMiB {
		t.Fatal("quantized demand did not shrink", d)
	}
}

func TestPlace(t *testing.T) {
	gpus := []llamacpp.Device{
		{Name: "CUDA0", Backend: "CUDA", FreeBytes: 10 * gib, TotalBytes: 12 * gib},
		{Name: "CUDA1", Backend: "CUDA", FreeBytes: 20 * gib, TotalBytes: 24 * gib},
	}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 32, KVHeads: 8, KeyLength: 128, ValueLength: 128}}
	o := CPUOptions{Backend: "llama", OffloadLayers: -1, Context: 2048, Parallel: 1}
	got, err := placeOpts(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.Devices != "CUDA1" || got.Split != "" {
		t.Fatal(got, err)
	}
	// The allowed list from a device profile restricts candidates.
	got, err = placeOpts(gpus, []string{"CUDA0"}, nil, 4*gib, spec, o)
	if err != nil || got.Devices != "CUDA0" {
		t.Fatal(got, err)
	}
	// Ledger reservations shrink a device's usable memory.
	b, _ := memory.NewDeviceBudget(12<<10, 512)
	o.DeviceBudget = b
	got, err = placeOpts(gpus, nil, nil, 12*gib, spec, o)
	if err != nil || got.Devices != "CUDA1,CUDA0" || got.Split == "" {
		t.Fatal(got, err)
	}
	if _, err := llamacpp.LayerRatios(got.Devices, got.Split, got.OffloadLayers); err != nil {
		t.Fatal("placement produced invalid split", err)
	}
	o.DeviceBudget = nil
	o.SplitMode = "row"
	got, err = placeOpts(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.SplitMode != "" {
		t.Fatal("row mode on one device", got, err)
	}
	// Row is SYCL-only in llama.cpp: on CUDA the planner falls back to
	// layer and records why.
	got, p, err := place(gpus, nil, nil, nil, 20*gib, spec, o, tensorDemand{}, false)
	if err != nil || got.SplitMode != placement.SplitLayer || got.Devices != "CUDA1,CUDA0" || !strings.Contains(p.Reason, "SYCL") {
		t.Fatal(got, p, err)
	}
	// Auto picks tensor only with a fast link between similar cards; these
	// two differ in size, so it stays layer and says why.
	o.SplitMode = placement.SplitAuto
	nv := []placement.Link{{A: "CUDA0", B: "CUDA1", Kind: placement.LinkNVLink}}
	got, p, err = place(gpus, nv, nil, nil, 20*gib, spec, o, tensorDemand{}, false)
	if err != nil || got.SplitMode != placement.SplitLayer || p.Reason == "" {
		t.Fatal("auto on dissimilar cards", got, p, err)
	}
	twins := []llamacpp.Device{
		{Name: "CUDA0", Backend: "CUDA", Description: "RTX 3090", FreeBytes: 20 * gib, TotalBytes: 24 * gib},
		{Name: "CUDA1", Backend: "CUDA", Description: "RTX 3090", FreeBytes: 20 * gib, TotalBytes: 24 * gib},
	}
	if got, p, err = place(twins, nv, nil, nil, 24*gib, spec, o, tensorDemand{}, false); err != nil || got.SplitMode != placement.SplitTensor || got.Split == "" {
		t.Fatal("auto on NVLink twins", got, p, err)
	}
	if got, _, err = place(twins, nil, nil, nil, 24*gib, spec, o, tensorDemand{}, false); err != nil || got.SplitMode != placement.SplitLayer {
		t.Fatal("auto without links", got, err)
	}
	// The architecture deny list wins over an explicit tensor request.
	o.SplitMode = placement.SplitTensor
	deny := spec
	deny.Architecture = "olmoe"
	if got, p, err = place(twins, nv, nil, nil, 24*gib, deny, o, tensorDemand{}, false); err != nil || got.SplitMode != placement.SplitLayer || !strings.Contains(p.Reason, "olmoe") {
		t.Fatal("tensor on an unsupported architecture", got, p, err)
	}
	o.SplitMode = "row"
	// Larger than both cards even when empty: partial offload over both,
	// not eviction.
	got, p, err = place(gpus, nil, nil, nil, 40*gib, spec, o, tensorDemand{}, false)
	if err != nil || p.Level != placement.LevelOffload || got.Devices != "CUDA1,CUDA0" || got.OffloadLayers <= 0 || got.OffloadLayers >= 32 {
		t.Fatal("partial offload", got, p, err)
	}
	if _, err := llamacpp.LayerRatios(got.Devices, got.Split, got.OffloadLayers); err != nil {
		t.Fatal(err)
	}
	// An explicit layer count fixes the depth: no offload tier.
	o.OffloadLayers = 32
	if _, _, err := place(gpus, nil, nil, nil, 60*gib, spec, o, tensorDemand{}, false); err == nil || errors.Is(err, ErrBusy) {
		t.Fatal("explicit depth must not degrade", err)
	}
	// Far beyond the cards: CPU only.
	o.OffloadLayers = -1
	got, p, err = place(gpus, nil, nil, nil, 2000*gib, spec, o, tensorDemand{}, false)
	if err != nil || p.Level != placement.LevelCPU || got.OffloadLayers != 0 || got.Devices != "" || got.SplitMode != "" {
		t.Fatal("CPU fallback", got, p, err)
	}
	// Unknown layer count: offload cannot be expressed, so CPU.
	got, p, err = place(gpus, nil, nil, nil, 40*gib, model.Spec{}, o, tensorDemand{}, false)
	if err != nil || p.Level != placement.LevelCPU || got.OffloadLayers != 0 || got.Devices != "" {
		t.Fatal("unknown depth must not offload", got, p, err)
	}
	// No GPU at all: CPU as well.
	if got, p, err = place(nil, nil, nil, nil, 4*gib, spec, o, tensorDemand{}, false); err != nil || p.Level != placement.LevelCPU || got.OffloadLayers != 0 {
		t.Fatal(got, p, err)
	}
	// Busy cards that would hold the model when empty: evict first, with a
	// fallback recorded; degrade skips eviction.
	busy := []llamacpp.Device{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 2 * gib, TotalBytes: 24 * gib}}
	var none *ErrNoPlacement
	if _, _, err := place(busy, nil, nil, nil, 8*gib, spec, o, tensorDemand{}, false); !errors.As(err, &none) || !none.Fallback || !errors.Is(err, ErrBusy) {
		t.Fatal(err)
	}
	got, p, err = place(busy, nil, nil, nil, 8*gib, spec, o, tensorDemand{}, true)
	if err != nil || p.Level != placement.LevelOffload || got.Devices != "CUDA0" {
		t.Fatal("degrade", got, p, err)
	}
}

func placeOpts(gpus []llamacpp.Device, allowed, avoid []string, fileBytes uint64, spec model.Spec, o CPUOptions) (CPUOptions, error) {
	o, _, err := place(gpus, nil, allowed, avoid, fileBytes, spec, o, tensorDemand{}, false)
	return o, err
}

func TestAutoPlacementPrecedence(t *testing.T) {
	for _, tc := range []struct {
		o    CPUOptions
		want bool
	}{
		{CPUOptions{Library: "lib", OffloadLayers: -1}, true},
		{CPUOptions{Library: "lib", OffloadLayers: 8}, true},
		{CPUOptions{Library: "lib", OffloadLayers: -1, Devices: "CUDA0"}, false},
		{CPUOptions{Library: "lib"}, false},
		{CPUOptions{Library: "lib", OffloadLayers: -2}, false},
		{CPUOptions{OffloadLayers: -1}, false},
	} {
		if autoPlacement(tc.o) != tc.want {
			t.Error(tc.o, tc.want)
		}
	}
}

// simDevices serves the Manager's device listing from a simulated cluster and
// counts enumerations, so tests can check when placement probes devices.
type simDevices struct {
	sim   *vdevice.Sim
	list  func(string) ([]llamacpp.Device, error)
	calls int
}

func newSimDevices(t *testing.T, sc vdevice.Scenario) *simDevices {
	t.Helper()
	sim, err := vdevice.New(sc)
	if err != nil {
		t.Fatal(err)
	}
	return &simDevices{sim: sim, list: vdev.LlamaDevices(sim, "")}
}

func (g *simDevices) devices(lib string) ([]llamacpp.Device, error) {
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
func placementManager(t *testing.T, gpus *simDevices, sizes map[string]int64, configs ...ModelConfig) *Manager {
	t.Helper()
	spec := model.Spec{KV: model.KVGeometry{Blocks: 16, KVHeads: 8, KeyLength: 32, ValueLength: 32}}
	m := &Manager{models: map[string]*service{}, devices: gpus.devices, provider: vdev.Provider(gpus.sim)}
	sim := gpus.sim
	m.open = func(path string, spec model.Spec, o CPUOptions) (*endpoint, error) {
		st, err := os.Stat(path)
		if err != nil {
			return nil, err
		}
		id := strings.TrimSuffix(filepath.Base(path), ".gguf")
		ratios, _ := llamacpp.LayerRatios(o.Devices, o.Split, o.OffloadLayers)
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
		names := strings.Split(o.Devices, ",")
		if o.Devices == "" {
			names = nil // automatic placement chose the CPU
		}
		for i, name := range names {
			before, _, err := sim.Device(name)
			if err != nil {
				release()
				return nil, err
			}
			share := deviceShares(d, ratios, len(ratios))[min(i, max(len(ratios), 1)-1)]
			a, err := sim.Alloc(name, share<<20, id)
			if err != nil {
				release()
				return nil, err
			}
			held = append(held, a)
			after, _, _ := sim.Device(name)
			mem = append(mem, backend.DeviceMemory{Name: name, FreeBefore: before.FreeBytes, FreeAfter: after.FreeBytes, TotalBytes: after.TotalBytes})
		}
		ep := &endpoint{admission: scheduler.NewAdmission(max(1, o.Parallel), 0, 0), deviceNames: o.Devices, splitWeights: o.Split}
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
	gpus := newSimDevices(t, cudaCards(8, 16))
	deviceOpts := CPUOptions{Library: "lib", OffloadLayers: -1, Context: 512, Parallel: 1}
	explicit := deviceOpts
	explicit.Devices = "CUDA0"
	m := placementManager(t, gpus, map[string]int64{"auto": 6 * gib, "pinned": 6 * gib, "big": 12 * gib, "big2": 12 * gib, "huge": 30 * gib},
		ModelConfig{ID: "auto", Options: deviceOpts},
		ModelConfig{ID: "pinned", Options: explicit},
		ModelConfig{ID: "big", Options: deviceOpts},
		ModelConfig{ID: "big2", Options: deviceOpts},
		ModelConfig{ID: "huge", Options: deviceOpts},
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
	if s.Runtime.Devices != "CUDA1" || s.Placement == nil || !s.Placement.Auto || len(s.Placement.Devices) != 1 {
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
	if s := m.Status()["pinned"]; s.Runtime.Devices != "CUDA0" || s.Placement.Auto || gpus.calls != calls {
		t.Fatal("explicit placement overridden", s)
	}
	// A third model needs more than both cards have left. Both instances are
	// leased, so nothing may be evicted: it degrades to partial offload
	// instead of being rejected.
	big := m.one("big")
	if _, err := m.acquire(t.Context(), big); err != nil {
		t.Fatal("expected partial offload", err)
	}
	if s := m.Status()["big"]; s.Placement == nil || s.Placement.Level != "offload" || s.Placement.OffloadLayers <= 0 || s.Placement.OffloadLayers >= 16 {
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
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_QWEN")
	if os.Getenv("TINGLY_TEST_DEVICES") != "1" || lib == "" || path == "" {
		testassets.Skip(t, "set TINGLY_TEST_DEVICES=1, YZMA_LIB and TINGLY_QWEN")
	}
	gpus, err := llamacpp.Devices(lib)
	if err != nil || len(gpus) == 0 {
		t.Skip("no local llama GPU", err)
	}
	opts := CPUOptions{Library: lib, OffloadLayers: -1, Context: 512, Sessions: 1, SplitMode: os.Getenv("TINGLY_INFER_SPLIT_MODE")}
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

// TestAppliedSplit reports the engine's split when llama.cpp cannot honour
// the request (row on Vulkan), and leaves matching or single-device status.
func TestAppliedSplit(t *testing.T) {
	p := &PlacementStatus{SplitMode: "row"}
	appliedSplit(p, "layer")
	if p.SplitMode != "layer" || !strings.Contains(p.Reason, "row split") {
		t.Fatal(p)
	}
	p = &PlacementStatus{SplitMode: "tensor", Reason: "auto: similar devices on a fast link"}
	appliedSplit(p, "tensor")
	appliedSplit(nil, "layer")
	appliedSplit(p, "")
	if p.SplitMode != "tensor" || !strings.HasPrefix(p.Reason, "auto") {
		t.Fatal(p)
	}
}

// TestRoomsStableDeviceIDs covers the ledger keyed by stable device ID: one
// card registered by CUDA and Vulkan is offered once (under CUDA) unless the
// allow-list names the Vulkan alias, both names read one ledger entry, and a
// per-device limit set by engine name bounds the vdevice card it names.
func TestRoomsStableDeviceIDs(t *testing.T) {
	card := placement.GGMLDeviceID("0000:01:00.0", "CUDA0")
	gpus := []llamacpp.Device{
		{ID: placement.GGMLDeviceID("0000:01:00.0", "Vulkan0"), BusID: "0000:01:00.0", Name: "Vulkan0", Backend: "Vulkan", FreeBytes: 10 * gib, TotalBytes: 10 * gib},
		{ID: card, BusID: "0000:01:00.0", Name: "CUDA0", Backend: "CUDA", FreeBytes: 10 * gib, TotalBytes: 10 * gib},
		{ID: placement.GGMLDeviceID("", "Vulkan1"), Name: "Vulkan1", Backend: "Vulkan", FreeBytes: 4 * gib, TotalBytes: 4 * gib},
	}
	budget, err := memory.NewDeviceBudget(8192, 256)
	if err != nil {
		t.Fatal(err)
	}
	got := rooms(gpus, nil, budget)
	if len(got) != 2 || got[0].Name != "CUDA0" || got[0].ID != "local/ggml/0000:01:00.0" || got[1].ID != "local/ggml/vulkan1" {
		t.Fatalf("rooms %+v", got)
	}
	// A CUDA reservation on the card shrinks the room offered as Vulkan0.
	res, err := memory.ReserveDevices(budget, []memory.DeviceCharge{{ID: card, Name: "CUDA0", FreeBytes: func() uint64 { return 10 * gib }, WeightMiB: 4096}})
	if err != nil {
		t.Fatal(err)
	}
	defer res.Release()
	got = rooms(gpus, []string{"Vulkan0"}, budget)
	if len(got) != 1 || got[0].Name != "Vulkan0" || got[0].FreeMiB != 8192-4096 {
		t.Fatalf("Vulkan0 alias did not see the CUDA reservation: %+v", got)
	}

	// vdevice: two cards with PCI ids; CUDA1 limited by name.
	sc := cudaCards(8, 16)
	sc.Nodes[0].Devices[0].Stable = "0000:01:00.0"
	sc.Nodes[0].Devices[1].Stable = "0000:02:00.0"
	sim := newSimDevices(t, sc)
	list, err := sim.devices("")
	if err != nil {
		t.Fatal(err)
	}
	if err := budget.SetDeviceLimit("CUDA1", 2048); err != nil {
		t.Fatal(err)
	}
	got = rooms(list, nil, budget)
	if len(got) != 2 || got[1].ID != "local/vdevice/0000:02:00.0" || got[1].FreeMiB != 2048 || got[1].CapMiB != 2048 || got[0].FreeMiB <= 2048 {
		t.Fatalf("vdevice rooms %+v", got)
	}
}
