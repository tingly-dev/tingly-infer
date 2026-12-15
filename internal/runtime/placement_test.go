package runtime

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

const gib = 1 << 30

func TestChoosePlacement(t *testing.T) {
	// Heterogeneous cards: 24 GiB and 8 GiB usable, plus a Vulkan view.
	devices := []gpuView{{"CUDA0", "CUDA", 8 << 10, 10 << 10}, {"CUDA1", "CUDA", 24 << 10, 30 << 10}, {"Vulkan0", "Vulkan", 30 << 10, 30 << 10}}
	small := demand{weights: 4 << 10, kv: 512, workspace: 256}
	c, err := choosePlacement(devices[:2], small, nil, true)
	if err != nil || !slices.Equal(c.names, []string{"CUDA1"}) || c.ratios != nil {
		t.Fatal("expected the card with most free memory", c, err)
	}
	// A sibling replica already uses CUDA1, so spread onto CUDA0.
	c, err = choosePlacement(devices[:2], small, []string{"CUDA1"}, true)
	if err != nil || !slices.Equal(c.names, []string{"CUDA0"}) {
		t.Fatal(c, err)
	}
	// Avoidance is a preference: fall back to a shared card when needed.
	c, err = choosePlacement(devices[:2], demand{weights: 12 << 10, workspace: 256}, []string{"CUDA1"}, true)
	if err != nil || !slices.Equal(c.names, []string{"CUDA1"}) {
		t.Fatal(c, err)
	}
	// Too large for one card: layer split in proportion to room after workspace.
	large := demand{weights: 28 << 10, kv: 1 << 10, workspace: 256}
	c, err = choosePlacement(devices[:2], large, nil, true)
	if err != nil || !slices.Equal(c.names, []string{"CUDA1", "CUDA0"}) || !slices.Equal(c.ratios, []uint64{24<<10 - 256, 8<<10 - 256}) {
		t.Fatal(c, err)
	}
	for i, share := range c.shares {
		if share > devices[1-i].FreeMiB+1 {
			t.Fatal("share exceeds device", c.shares)
		}
	}
	// Without an explicit layer count multi-device placement is not allowed.
	// CUDA1 alone could hold it once emptied, so this is ErrBusy (evictable).
	if _, err := choosePlacement(devices[:2], large, nil, false); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatal(err)
	}
	// With smaller cards nothing short of a split helps: a permanent error.
	if _, err := choosePlacement([]gpuView{{"CUDA0", "CUDA", 8 << 10, 10 << 10}, {"CUDA1", "CUDA", 20 << 10, 24 << 10}}, large, nil, false); err == nil || errors.Is(err, scheduler.ErrBusy) {
		t.Fatal(err)
	}
	// Backends are never mixed even when their sum would fit.
	if _, err := choosePlacement([]gpuView{{"CUDA0", "CUDA", 20 << 10, 0}, {"Vulkan0", "Vulkan", 20 << 10, 0}}, large, nil, true); err == nil {
		t.Fatal("mixed backends", err)
	}
	// Backends are tried in enumeration order; a later one is used only when
	// an earlier one cannot hold the model at all.
	c, err = choosePlacement([]gpuView{devices[0], devices[2]}, large, nil, true)
	if err != nil || !slices.Equal(c.names, []string{"Vulkan0"}) {
		t.Fatal(c, err)
	}
	// Insufficient memory reports ErrBusy with the best available group.
	var none *ErrNoPlacement
	// Insufficient free memory that eviction could fix reports ErrBusy with
	// the best group and the candidate devices.
	_, err = choosePlacement(devices[:2], demand{weights: 36 << 10, workspace: 256}, nil, true)
	if !errors.As(err, &none) || !errors.Is(err, ErrBusy) || none.Available != 32<<10-256 || none.Backend != "CUDA" || len(none.Devices) != 2 {
		t.Fatal(err)
	}
	// More than the devices hold even when empty is a permanent error.
	if _, err := choosePlacement(devices[:2], demand{weights: 40 << 10, workspace: 256}, nil, true); err == nil || errors.Is(err, ErrBusy) {
		t.Fatal(err)
	}
	if _, err := choosePlacement(nil, small, nil, true); err == nil || errors.Is(err, ErrBusy) {
		t.Fatal("no devices must be a configuration error", err)
	}
}

func TestEstimateDemand(t *testing.T) {
	spec := model.Spec{KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
	d := estimateDemand(500<<20, spec, CPUOptions{Context: 512, Parallel: 2, Sessions: 1, GPULayers: -1})
	// 512 tokens * 12 KiB = 6 MiB per sequence, three sequences.
	if d.weights != 500 || d.kv != 18 || d.workspace != 768 {
		t.Fatal(d)
	}
	d = estimateDemand(500<<20, spec, CPUOptions{Context: 512, GPULayers: 12})
	if d.weights != 300 {
		t.Fatal("partial offload estimate", d)
	}
}

// The same fake device holds a model with a q8_0 KV cache but not with f16:
// the admission estimate, not the weights, decides the placement.
func TestPlacementKVQuantization(t *testing.T) {
	gpus := []llamacpp.LlamaGPU{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 4860 << 20, TotalBytes: 6000 << 20}}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
	o := CPUOptions{Backend: "llama", GPULayers: -1, Context: 2048, Parallel: 1}
	if _, err := place(gpus, nil, nil, 4*gib, spec, o); err == nil {
		t.Fatal("f16 KV estimate should not fit")
	}
	o.KVType = model.KVTypeQ8_0
	got, err := place(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA0" {
		t.Fatal(got, err)
	}
	d := estimateDemand(4*gib, spec, o)
	if d.kv >= estimateDemand(4*gib, spec, CPUOptions{Context: 2048, Parallel: 1}).kv {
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
	got, err := place(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA1" || got.GPUSplit != "" {
		t.Fatal(got, err)
	}
	// The allowed list from a device profile restricts candidates.
	got, err = place(gpus, []string{"CUDA0"}, nil, 4*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA0" {
		t.Fatal(got, err)
	}
	// Ledger reservations shrink a device's usable memory.
	b, _ := memory.NewVRAMBudget(12<<10, 512)
	o.VRAM = b
	got, err = place(gpus, nil, nil, 12*gib, spec, o)
	if err != nil || got.GPUDevice != "CUDA1,CUDA0" || got.GPUSplit == "" {
		t.Fatal(got, err)
	}
	if _, err := llamacpp.LayerRatios(got.GPUDevice, got.GPUSplit, got.GPULayers); err != nil {
		t.Fatal("placement produced invalid split", err)
	}
	o.VRAM = nil
	o.GPUSplitMode = "row"
	got, err = place(gpus, nil, nil, 4*gib, spec, o)
	if err != nil || got.GPUSplitMode != "" {
		t.Fatal("row mode on one device", got, err)
	}
	got, err = place(gpus, nil, nil, 20*gib, spec, o)
	if err != nil || got.GPUSplitMode != "row" || got.GPUDevice != "CUDA1,CUDA0" {
		t.Fatal(got, err)
	}
	if _, err := place(gpus, nil, nil, 40*gib, spec, o); err == nil || errors.Is(err, ErrBusy) {
		t.Fatal("larger than both cards when empty must not evict", err)
	}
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

// placementManager loads fake llama endpoints. Free memory follows the
// estimates of loaded instances, so eviction makes room like a real device.
type fakeGPUs struct {
	total map[string]uint64
	used  map[string]uint64
	calls int
}

func (f *fakeGPUs) list(string) ([]llamacpp.LlamaGPU, error) {
	f.calls++
	var out []llamacpp.LlamaGPU
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for k := range f.total {
			if !yield(k) {
				return
			}
		}
	}) {
		out = append(out, llamacpp.LlamaGPU{Name: name, Backend: "CUDA", FreeBytes: (f.total[name] - f.used[name]) << 20, TotalBytes: f.total[name] << 20})
	}
	return out, nil
}

// placementManager registers configs whose Path field is ignored: each ID gets
// a sparse file of sizes[ID] bytes.
func placementManager(t *testing.T, gpus *fakeGPUs, sizes map[string]int64, configs ...ModelConfig) *Manager {
	t.Helper()
	spec := model.Spec{KV: model.KVGeometry{Blocks: 16, KVHeads: 8, KeyLength: 32, ValueLength: 32}}
	m := &Manager{models: map[string]*service{}, gpus: gpus.list}
	m.open = func(path string, spec model.Spec, o CPUOptions) (*endpoint, error) {
		st, err := os.Stat(path)
		if err != nil {
			return nil, err
		}
		var mem []backend.DeviceMemory
		ratios, _ := llamacpp.LayerRatios(o.GPUDevice, o.GPUSplit, o.GPULayers)
		var sum float32
		for _, r := range ratios {
			sum += r
		}
		d := estimateDemand(uint64(st.Size()), spec, o)
		for i, name := range strings.Split(o.GPUDevice, ",") {
			if _, ok := gpus.total[name]; !ok {
				return nil, errors.New("unknown device " + name)
			}
			before := gpus.total[name] - gpus.used[name]
			share := d.total()
			if len(ratios) > 1 {
				share = d.share(float64(ratios[i] / sum))
			}
			// Simulate the driver using 10 percent less than the estimate.
			gpus.used[name] += share * 9 / 10
			mem = append(mem, backend.DeviceMemory{Name: name, FreeBefore: before << 20, FreeAfter: (gpus.total[name] - gpus.used[name]) << 20, TotalBytes: gpus.total[name] << 20})
		}
		ep := &endpoint{admission: scheduler.NewAdmission(max(1, o.Parallel), 0, 0), gpuDevice: o.GPUDevice, gpuSplit: o.GPUSplit}
		ep.placement = placementStatus(path, spec, o, mem)
		ep.close = func() error {
			for _, d := range mem {
				gpus.used[d.Name] -= (d.FreeBefore - d.FreeAfter) >> 20
			}
			return nil
		}
		return ep, nil
	}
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
	return m
}

func TestManagerAutoPlacement(t *testing.T) {
	gpus := &fakeGPUs{total: map[string]uint64{"CUDA0": 8 << 10, "CUDA1": 16 << 10}, used: map[string]uint64{}}
	gpuOpts := CPUOptions{Library: "lib", GPULayers: -1, Context: 512, Parallel: 1}
	explicit := gpuOpts
	explicit.GPUDevice = "CUDA0"
	m := placementManager(t, gpus, map[string]int64{"auto": 6 * gib, "pinned": 6 * gib, "big": 12 * gib, "huge": 30 * gib},
		ModelConfig{ID: "auto", Options: gpuOpts},
		ModelConfig{ID: "pinned", Options: explicit},
		ModelConfig{ID: "big", Options: gpuOpts},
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
	// leased, so nothing may be evicted and the request is rejected.
	big := m.one("big")
	var none *ErrNoPlacement
	if _, err := m.acquire(t.Context(), big); !errors.As(err, &none) || !errors.Is(err, ErrBusy) {
		t.Fatal("expected placement pressure", err)
	}
	// Once idle, the LRU GPU instance is evicted and the model splits or fits.
	m.release(a)
	m.release(p)
	if _, err := m.acquire(t.Context(), big); err != nil {
		t.Fatal(err)
	}
	defer m.release(big)
	st := m.Status()
	// A model larger than both cards fails without evicting the idle one.
	huge := m.one("huge")
	if _, err := m.acquire(t.Context(), huge); err == nil || errors.Is(err, ErrBusy) {
		t.Fatal(err)
	}
	if after := m.Status(); after["auto"].Unloads+after["pinned"].Unloads != st["auto"].Unloads+st["pinned"].Unloads {
		t.Fatal("oversized model evicted others", after)
	}
	if st["auto"].Unloads+st["pinned"].Unloads == 0 || st["big"].Placement == nil || !st["big"].Placement.Auto {
		t.Fatal(st)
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
