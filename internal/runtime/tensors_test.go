package runtime

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"testing/synctest"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// moeGGUF writes a GGUF v3 file with f16 tensors of zero data: per block an
// attention weight of attn elements and three expert tensors of exp
// elements each.
func moeGGUF(t *testing.T, blocks int, attn, exp uint64) string {
	t.Helper()
	type tensor struct {
		name string
		n    uint64
	}
	var tensors []tensor
	for i := range blocks {
		b := "blk." + strconv.Itoa(i)
		tensors = append(tensors, tensor{b + ".attn_q.weight", attn},
			tensor{b + ".ffn_gate_exps.weight", exp}, tensor{b + ".ffn_up_exps.weight", exp}, tensor{b + ".ffn_down_exps.weight", exp})
	}
	tensors = append(tensors, tensor{"output.weight", attn})
	var buf bytes.Buffer
	w := func(v any) {
		if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { w(uint64(len(s))); buf.WriteString(s) }
	buf.WriteString("GGUF")
	w(uint32(3))
	w(uint64(len(tensors)))
	w(uint64(1))
	str("general.architecture")
	w(uint32(8))
	str("qwen3moe")
	var off uint64
	for _, tn := range tensors {
		str(tn.name)
		w(uint32(1))
		w(tn.n)
		w(uint32(1)) // f16
		w(off)
		off += (tn.n*2 + 31) / 32 * 32
	}
	for buf.Len()%32 != 0 {
		buf.WriteByte(0)
	}
	header := int64(buf.Len())
	path := filepath.Join(t.TempDir(), "moe.gguf")
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	// Sparse zero data: multi-GiB fixtures cost no disk.
	if err := os.Truncate(path, header+int64(off)); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestPlanTensors(t *testing.T) {
	path := moeGGUF(t, 4, 512, 1024) // 2 KiB per expert tensor, 6 KiB per block
	plan, err := planTensors(path, CPUOptions{CPUExperts: -1})
	if err != nil || len(plan.Rules) != 1 || plan.Rules[0] != (TensorOverride{Pattern: model.ExpertPattern, Device: "CPU"}) || plan.HostBytes != 4*6144 {
		t.Fatalf("%+v %v", plan, err)
	}
	plan, err = planTensors(path, CPUOptions{CPUExperts: 2})
	if err != nil || plan.Rules[0].Pattern != `^blk\.(1|3)`+model.ExpertPattern || plan.HostBytes != 2*6144 {
		t.Fatalf("%+v %v", plan, err)
	}
	// Explicit rules come first and the first match decides: block 0's
	// experts pinned to a GPU are not host bytes.
	plan, err = planTensors(path, CPUOptions{CPUExperts: -1, TensorOverrides: []TensorOverride{{Pattern: `^blk\.0\.`, Device: "CUDA1"}, {Pattern: `^output`, Device: "CPU"}}})
	if err != nil || len(plan.Rules) != 3 || plan.HostBytes != 3*6144+1024 {
		t.Fatalf("%+v %v", plan, err)
	}
	if plan, err := planTensors(path, CPUOptions{}); err != nil || plan.Rules != nil {
		t.Fatal(plan, err)
	}
	dense := moeGGUF(t, 0, 512, 0)
	if _, err := planTensors(dense, CPUOptions{CPUExperts: 1}); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	// The ledger charges the file minus the host bytes.
	st, _ := os.Stat(path)
	if got := partialWeightBytes(path, model.Spec{}, CPUOptions{OffloadLayers: -1, CPUExperts: -1}); got != uint64(st.Size())-4*6144 {
		t.Fatal(got, st.Size())
	}
	if td := tensorDemandFor(path, model.Spec{Info: model.Info{Experts: 8}}, CPUOptions{OffloadLayers: -1}); len(td.Experts) != 4 || td.Experts[3] != 6144 {
		t.Fatalf("%+v", td)
	}
}

func TestParseTensorOverride(t *testing.T) {
	r, err := ParseTensorOverride(`blk\.[0-9]=x=CUDA0`)
	if err != nil || r.Pattern != `blk\.[0-9]=x` || r.Device != "CUDA0" {
		t.Fatal(r, err)
	}
	for _, bad := range []string{"", "=CPU", "exps=", "a(=CPU", "x=CU DA"} {
		if _, err := ParseTensorOverride(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

// TestPlaceExpertTier: a MoE model too large for the card keeps every layer
// offloaded with some experts on the host, before a layer offload.
func TestPlaceExpertTier(t *testing.T) {
	gpus := []llamacpp.Device{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 12 * gib, TotalBytes: 12 * gib}}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 48, KVHeads: 4, KeyLength: 128, ValueLength: 128}}
	o := CPUOptions{Backend: "llama", OffloadLayers: -1, Context: 2048, Parallel: 1}
	experts := make([]uint64, 48)
	for i := range experts {
		experts[i] = 15 * gib / 48
	}
	got, p, err := place(gpus, nil, nil, nil, 17*gib, spec, o, tensorDemand{Experts: experts}, false)
	if err != nil || p.Level != placement.LevelOffload || got.OffloadLayers != -1 || got.CPUExperts <= 0 || got.CPUExperts >= 48 || p.HostMiB == 0 {
		t.Fatal(got, p, err)
	}
	// Explicit CPU experts fix the placement: the host bytes leave the
	// device demand and the model fits the card whole.
	o.CPUExperts = -1
	got, p, err = place(gpus, nil, nil, nil, 17*gib, spec, o, tensorDemand{HostBytes: 15 * gib, Explicit: true, Generic: true}, false)
	if err != nil || p.Level != placement.LevelDevice || got.CPUExperts != -1 {
		t.Fatal(got, p, err)
	}
	// A CPU fallback drops the rules.
	got, _, err = place(nil, nil, nil, nil, 17*gib, spec, o, tensorDemand{HostBytes: 15 * gib, Explicit: true, Generic: true}, false)
	if err != nil || got.CPUExperts != 0 || got.OffloadLayers != 0 {
		t.Fatal(got, err)
	}
}

// TestVDeviceExpertTier runs a mixture-of-experts checkpoint through the
// Manager on a simulated RTX 4060 8 GB: automatic placement keeps every
// layer on the card with some blocks' experts on the host, the status and
// the simulated allocations account the host share, and the model answers.
func TestVDeviceExpertTier(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sim := vdevice.MustNew(vdevice.MustProfile("rtx4060-8g-32g"))
		ref := "test-" + t.Name()
		unregister, err := vdev.Register(ref, sim)
		if err != nil {
			t.Fatal(err)
		}
		defer unregister()
		// ~0.75 GiB attention and ~9.4 GiB of experts over 16 blocks.
		path := moeGGUF(t, 16, 24<<20, 100<<20)
		spec := simSpec(t)
		spec.Experts, spec.ExpertsUsed = 64, 8
		m := &Manager{models: map[string]*service{}, open: loadEndpoint}
		cfg := ModelConfig{ID: "moe", Path: path, Options: CPUOptions{VDevice: ref, OffloadLayers: -1, Context: 512}}
		svc := &service{config: cfg}
		e := &managed{svc: svc, options: cfg.Options}
		e.prepare = func() (loader, error) { return m.loader(e, path, spec), nil }
		svc.replicas = []*managed{e}
		m.all = []*managed{e}
		m.models["moe"] = svc
		defer m.Close()
		if _, _, err := simChat(m, "moe"); err != nil {
			t.Fatal(err)
		}
		st := m.Status()["moe"]
		p := st.Placement
		if p == nil || p.Level != "offload" || p.OffloadLayers != -1 || p.CPUExperts <= 0 || p.CPUExperts >= 16 || p.HostMiB == 0 {
			t.Fatalf("%+v", p)
		}
		if _, avail, _ := sim.Host(""); avail == 0 {
			t.Fatal("host")
		}
	})
}

// TestExpertBytesFromTensorTable: with the exact tensor table the expert
// sizes come from the spec, and explicit CPU experts move the chosen layers'
// experts out of their blocks.
func TestExpertBytesFromTensorTable(t *testing.T) {
	w := &model.Weights{Output: 100 << 20}
	for range 4 {
		w.Blocks = append(w.Blocks, model.BlockWeights{Attention: 200 << 20, Experts: 800 << 20})
	}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 4, KVHeads: 4, KeyLength: 64, ValueLength: 64}, Weights: w, Info: model.Info{Experts: 16}}
	if got := expertBytes("/nonexistent", spec); len(got) != 4 || got[2] != 800<<20 {
		t.Fatal(got)
	}
	o := CPUOptions{Backend: "llama", OffloadLayers: -1, Context: 512, Parallel: 1, CPUExperts: 2}
	d := estimateDemand(0, spec, o)
	if !d.Exact() {
		t.Fatalf("not exact: %+v", d)
	}
	e := tensorDemand{Experts: expertBytes("", spec), Explicit: true}.apply(d, o)
	if !e.Exact() || e.LayerMiB != d.LayerMiB-1600 || e.HostMiB != d.HostMiB+1600 || e.BlockBytes[1] != 200<<20 || e.BlockBytes[0] != 1000<<20 {
		t.Fatalf("%+v -> %+v", d, e)
	}
}

// TestTensorRuleValidation: rules need a full offload, Go-only regex syntax
// is rejected, and a CPU replica drops the model's rules.
func TestTensorRuleValidation(t *testing.T) {
	spec := ownSpec()
	spec.Experts = 8
	base := CPUOptions{Backend: "llama", Library: "/l", Context: 512, OffloadLayers: -1, CPUExperts: -1}
	if _, err := base.resolve(spec); err != nil {
		t.Fatal(err)
	}
	partial := base
	partial.OffloadLayers = 12
	if _, err := partial.resolve(spec); err == nil {
		t.Fatal("cpu experts with a partial offload accepted")
	}
	if _, err := ParseTensorOverride("(?i)exps=CPU"); err == nil {
		t.Fatal("Go-only regex accepted")
	}
	zero := 0
	if o := (Replica{OffloadLayers: &zero}).apply(base); o.CPUExperts != 0 || o.TensorOverrides != nil {
		t.Fatal(o.CPUExperts)
	}
	four := 4
	if o := (Replica{CPUExperts: &four}).apply(base); o.CPUExperts != 4 {
		t.Fatal(o.CPUExperts)
	}
	// Explicit rules that no device holds fall back to the CPU.
	gpus := []llamacpp.Device{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 2 * gib, TotalBytes: 2 * gib}}
	got, p, err := place(gpus, nil, nil, nil, 20*gib, model.Spec{KV: model.KVGeometry{Blocks: 8, KVHeads: 4, KeyLength: 64, ValueLength: 64}}, base,
		tensorDemand{HostBytes: 5 * gib, Explicit: true, Generic: true}, false)
	if err != nil || p.Level != placement.LevelCPU || got.CPUExperts != 0 {
		t.Fatal(got.CPUExperts, p, err)
	}
}

// TestKVPlacementHost: the host KV cache leaves the device demand, so a
// model that overflows one card with its KV fits it whole; status reports
// the KV on the host; validation needs device offload.
func TestKVPlacementHost(t *testing.T) {
	spec := model.Spec{KV: model.KVGeometry{Blocks: 32, KVHeads: 8, KeyLength: 128, ValueLength: 128}}
	o := CPUOptions{Backend: "llama", OffloadLayers: -1, Context: 8192, Parallel: 4}
	gpus := []llamacpp.Device{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 12 * gib, TotalBytes: 12 * gib}}
	d := estimateDemand(9*gib, spec, o)
	if d.KVMiB < 2048 {
		t.Fatalf("fixture KV too small: %+v", d)
	}
	if _, p, err := place(gpus, nil, nil, nil, 9*gib, spec, o, tensorDemand{}, false); err != nil || p.Level == placement.LevelDevice {
		t.Fatal("device KV should not fit one card", p, err)
	}
	o.KVPlacement = KVPlacementHost
	got, p, err := place(gpus, nil, nil, nil, 9*gib, spec, o, tensorDemand{}, false)
	if err != nil || p.Level != placement.LevelDevice || got.KVPlacement != KVPlacementHost {
		t.Fatal(got.KVPlacement, p, err)
	}
	if h := estimateDemand(9*gib, spec, o); h.KVMiB != 0 || h.HostMiB < d.KVMiB {
		t.Fatalf("%+v", h)
	}
	if !o.config().KVOnHost {
		t.Fatal("backend flag")
	}
	c := EstimateCapacity(9*gib, spec, o)
	if !c.KVHost || c.TotalMiB != c.WeightsMiB+c.WorkspaceMiB || c.TotalBytes < c.KVBytes {
		t.Fatalf("capacity %+v", c)
	}
	if _, kv := DeviceParts(c, []uint64{1, 1}); kv[0] != 0 || kv[1] != 0 {
		t.Fatal("device KV share", kv)
	}
	if n, limited := FitCapacity(c, nil, []uint64{12 * 1024}, 1); n < 1 || limited != "token positions" {
		t.Fatal(n, limited)
	}
	cpu := CPUOptions{Backend: "llama", Library: "/l", Context: 512, KVPlacement: KVPlacementHost}
	if _, err := cpu.resolve(ownSpec()); err == nil {
		t.Fatal("host KV without offload accepted")
	}
	bad := CPUOptions{Backend: "llama", Library: "/l", Context: 512, OffloadLayers: -1, KVPlacement: "disk"}
	if _, err := bad.resolve(ownSpec()); err == nil {
		t.Fatal("unknown KV placement accepted")
	}
}

// TestPlaceCPUDropsDeviceBudget: when no device holds the model, the CPU
// fallback must not keep the device budget, which validation only accepts
// with device offload.
func TestPlaceCPUDropsDeviceBudget(t *testing.T) {
	budget, err := memory.NewDeviceBudget(24000, 256)
	if err != nil {
		t.Fatal(err)
	}
	spec := model.Spec{KV: model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}}
	o := CPUOptions{Backend: "llama", Library: "/l", OffloadLayers: -1, Context: 2048, Parallel: 1, DeviceBudget: budget}
	gpus := []llamacpp.Device{{Name: "CUDA0", Backend: "CUDA", FreeBytes: 200 << 20, TotalBytes: 200 << 20}}
	got, p, err := place(gpus, nil, nil, nil, 4*gib, spec, o, tensorDemand{}, true)
	if err != nil || p.Level != placement.LevelCPU {
		t.Fatal(p, err)
	}
	if got.DeviceBudget != nil {
		t.Fatal("CPU placement kept the device budget")
	}
	if _, err := got.resolve(ownSpec()); err != nil {
		t.Fatal(err)
	}
}

// TestSingleModelSimPlacement: a model opened without a Manager on a
// simulated machine gets automatic placement too, so a MoE model too big
// for the card takes the expert tier. Regression: Open loaded every layer
// on the first simulated card and failed with out of device memory unless
// -keep-alive routed it through the Manager.
func TestSingleModelSimPlacement(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sim := vdevice.MustNew(vdevice.MustProfile("rtx4060-8g-32g"))
		ref := "test-" + t.Name()
		unregister, err := vdev.Register(ref, sim)
		if err != nil {
			t.Fatal(err)
		}
		defer unregister()
		path := moeGGUF(t, 16, 24<<20, 100<<20) // ~10 GiB, an 8 GiB card
		spec := simSpec(t)
		spec.Experts, spec.ExpertsUsed = 64, 8
		opts := CPUOptions{VDevice: ref, OffloadLayers: -1, Context: 512}
		ep, err := loadSingle(path, spec, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer ep.close()
		p := ep.placement
		if p == nil || !p.Auto || p.Level != "offload" || p.CPUExperts <= 0 {
			t.Fatalf("%+v", p)
		}
		// Explicit devices keep the manual placement, which does not fit.
		manual := opts
		manual.Devices = "CUDA0"
		if ep, err := loadSingle(path, spec, manual); err == nil {
			ep.close()
			t.Fatal("whole model on the 8 GiB card loaded")
		}
	})
}

// TestOpenPlacesOnRealDevices: a model opened without a Manager on real
// llama devices gets the Manager's automatic placement, restricted to the
// profile's devices. Regression: Open put every layer on llama.cpp's
// default (or the profile's first) device, so a MoE model larger than the
// card failed instead of taking the expert tier unless -keep-alive routed
// it through the Manager.
func TestOpenPlacesOnRealDevices(t *testing.T) {
	gib := uint64(1 << 30)
	devices := []llamacpp.Device{
		{ID: "local/ggml/0000:01:00.0", Name: "CUDA0", Backend: "CUDA", FreeBytes: 8 * gib, TotalBytes: 8 * gib},
		{ID: "local/ggml/0000:02:00.0", Name: "CUDA1", Backend: "CUDA", FreeBytes: 6 * gib, TotalBytes: 6 * gib},
	}
	old := aloneDevices
	aloneDevices = func(string) ([]llamacpp.Device, error) { return devices[:1], nil }
	t.Cleanup(func() { aloneDevices = old })
	path := moeGGUF(t, 16, 24<<20, 100<<20) // ~10 GiB
	spec := simSpec(t)
	spec.Experts, spec.ExpertsUsed = 64, 8
	opts := CPUOptions{Library: "/l", OffloadLayers: -1, Context: 512}
	if !placesAlone(opts) {
		t.Fatal("automatic options not placed")
	}
	o, p, err := placeAlone(path, spec, opts)
	if err != nil {
		t.Fatal(err)
	}
	if p.Level != placement.LevelOffload || p.CPUExperts <= 0 || o.Devices != "CUDA0" || o.CPUExperts == 0 {
		t.Fatalf("placement %+v options devices=%q experts=%d", p, o.Devices, o.CPUExperts)
	}
	// Two cards that hold it together: a multi-device split, unless the
	// profile allows only one of them.
	aloneDevices = func(string) ([]llamacpp.Device, error) { return devices, nil }
	small := moeGGUF(t, 16, 24<<20, 75<<20) // ~7.8 GiB: too big for one card, fits two
	if _, p, err := placeAlone(small, spec, opts); err != nil || p.Level != placement.LevelMultiDevice {
		t.Fatalf("%+v %v", p, err)
	}
	only := opts
	only.AutoDevices = []string{"CUDA1"}
	if o, p, err := placeAlone(small, spec, only); err != nil || o.Devices != "CUDA1" || p.Level == placement.LevelMultiDevice {
		t.Fatalf("restricted: %q %+v %v", o.Devices, p, err)
	}
	for _, o := range []CPUOptions{
		{Library: "/l", OffloadLayers: -1, Devices: "CUDA0"}, // explicit devices
		{Library: "/l"},                    // CPU
		{OffloadLayers: -1},                // no llama library
		{Library: "/l", OffloadLayers: -2}, // Metal planner
	} {
		if placesAlone(o) {
			t.Errorf("%+v placed automatically", o)
		}
	}
}
