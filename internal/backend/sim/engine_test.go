package sim

import (
	"cmp"
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/model/mlxfixture"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// fixtureSpec is a tiny real tokenizer and template with a large model's
// geometry attached: the engine only needs the shape.
func fixtureSpec(t *testing.T) model.Spec {
	t.Helper()
	dir := t.TempDir()
	if err := mlxfixture.Write(dir); err != nil {
		t.Fatal(err)
	}
	spec, err := model.ResolveMLX(dir, false, model.ResolveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	spec.ID, spec.Quantization = "fixture", "Q8_0"
	spec.KV = model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64}
	return spec
}

// oneCard has exact figures so durations can be checked: 100 GB/s and
// 100 TFLOPS fully achieved, disk 1 GB/s.
func oneCard() vdevice.Scenario {
	return vdevice.Scenario{Nodes: []vdevice.Node{{RAM: 32 * vdevice.GiB, Disk: 1e9, Devices: []vdevice.Device{{
		Name: "CUDA0", Backend: "CUDA", Memory: 8 * vdevice.GiB, MemBandwidth: 100e9, TFLOPS: 100,
		Efficiency: vdevice.Efficiency{Memory: 1, Compute: 1},
	}}}}}
}

func load(t *testing.T, s *vdevice.Sim, spec model.Spec, cfg Config) *backend.Engine {
	t.Helper()
	cfg.Sim = s
	if cfg.Devices == nil {
		cfg.Devices, cfg.Shares = []string{"CUDA0"}, []uint64{2 << 30}
	}
	cfg.Layers, cfg.Context = int(spec.KV.Blocks), 4096
	if cfg.FileBytes == 0 {
		cfg.FileBytes = 1e9
	}
	if cfg.OffloadLayers == 0 && len(cfg.Devices) > 0 {
		cfg.OffloadLayers = -1
	}
	e, err := Load(spec, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func prompt(n int) []int {
	ids := make([]int, n)
	for i := range ids {
		ids[i] = 10 + i%200
	}
	return ids
}

func TestLoadTimingAndMemory(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(oneCard())
		start := time.Now()
		e := load(t, s, spec, Config{Tag: "m"})
		// 1 GB at 1 GB/s plus one device initialization.
		if got := time.Since(start); got != time.Second+deviceInit {
			t.Fatal("load took", got)
		}
		if e.Backend != Backend || e.Device != "CUDA0" || len(e.Memory) != 1 || e.Memory[0].FreeBefore-e.Memory[0].FreeAfter != 2<<30 {
			t.Fatalf("%+v", e)
		}
		e.Close()
		e.Close()
		if d, _, _ := s.Device("CUDA0"); d.UsedBytes != 0 {
			t.Fatal("close did not release", d.UsedBytes)
		}
	})
}

func TestDecodeTimingAndPrefixReuse(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(oneCard())
		e := load(t, s, spec, Config{})
		w := newWorkload(spec, 1e9, "")
		st := e.NewState()
		var got []int
		yield := func(i sampling.Result) error { got = append(got, i.ID); return nil }

		ids := prompt(3000)
		start := time.Now()
		reused, err := e.Chat.Decode(t.Context(), ids, 3, st, generation.Sampling{}, yield)
		if err != nil || reused != 0 || len(got) != 3 {
			t.Fatal(reused, err, got)
		}
		segs := []segment{{frac: 1, bw: 100e9, flops: 100e12}}
		want := w.prefill(segs, 3000, 0) + w.decode(segs, 3000) + w.decode(segs, 3001) + w.decode(segs, 3002)
		if took := time.Since(start); took != want {
			t.Fatalf("took %v, want %v", took, want)
		}
		// The same history plus a short follow-up reuses the cached prefix.
		next := append(append(append([]int{}, ids...), got...), 7, 8, 9, 10)
		start = time.Now()
		reused, err = e.Chat.Decode(t.Context(), next, 1, st, generation.Sampling{}, yield)
		if err != nil || reused != 3003 {
			t.Fatal(reused, err)
		}
		short := time.Since(start)
		fresh := e.NewState()
		start = time.Now()
		if _, err := e.Chat.Decode(t.Context(), next, 1, fresh, generation.Sampling{}, yield); err != nil {
			t.Fatal(err)
		}
		if full := time.Since(start); short >= full {
			t.Fatalf("prefix hit %v not faster than a cold prefill %v", short, full)
		}
		// Output is deterministic and avoids stop tokens.
		var a, b []int
		_, _ = e.Chat.Decode(t.Context(), ids, 5, nil, generation.Sampling{}, func(i sampling.Result) error { a = append(a, i.ID); return nil })
		stop := generation.Sampling{Params: sampling.Params{StopIDs: []int{a[1]}}}
		_, _ = e.Chat.Decode(t.Context(), ids, 5, nil, stop, func(i sampling.Result) error { b = append(b, i.ID); return nil })
		if a[0] != b[0] || b[1] == a[1] {
			t.Fatal(a, b)
		}
	})
}

func TestChatThroughTemplate(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		e := load(t, vdevice.MustNew(oneCard()), spec, Config{})
		res, err := e.Chat.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "hello there"}}, contracts.ChatOptions{MaxTokens: 8}, nil)
		if err != nil || res.CompletionTokens != 8 || res.FinishReason != "length" || res.Text == "" || res.PromptTokens == 0 {
			t.Fatalf("%+v %v", res, err)
		}
	})
}

func TestSharedDeviceSerializes(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(oneCard())
		a := load(t, s, spec, Config{Tag: "a", Shares: []uint64{1 << 30}, Devices: []string{"CUDA0"}})
		b := load(t, s, spec, Config{Tag: "b", Shares: []uint64{1 << 30}, Devices: []string{"CUDA0"}})
		run := func(e *backend.Engine) time.Duration {
			start := time.Now()
			if _, err := e.Chat.Decode(context.Background(), prompt(64), 20, nil, generation.Sampling{}, func(sampling.Result) error { return nil }); err != nil {
				t.Error(err)
			}
			return time.Since(start)
		}
		alone := run(a)
		var wg sync.WaitGroup
		var ta, tb time.Duration
		wg.Go(func() { ta = run(a) })
		wg.Go(func() { tb = run(b) })
		wg.Wait()
		if max(ta, tb) < alone*19/10 {
			t.Fatalf("two models on one card did not contend: alone %v, together %v/%v", alone, ta, tb)
		}
	})
}

func TestOffloadAndMultiDevice(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		sc := vdevice.MustProfile("2x-rtx4090-pcie4")
		s := vdevice.MustNew(sc)
		step := func(cfg Config) time.Duration {
			e := load(t, s, spec, cfg)
			defer e.Close()
			start := time.Now()
			if _, err := e.Chat.Decode(t.Context(), prompt(16), 1, nil, generation.Sampling{}, func(sampling.Result) error { return nil }); err != nil {
				t.Fatal(err)
			}
			return time.Since(start)
		}
		gb := uint64(1 << 30)
		one := step(Config{Devices: []string{"CUDA0"}, Shares: []uint64{gb}})
		two := step(Config{Devices: []string{"CUDA0", "CUDA1"}, Ratios: []float32{1, 1}, Shares: []uint64{gb, gb}})
		half := step(Config{Devices: []string{"CUDA0"}, Shares: []uint64{gb}, OffloadLayers: 12, HostBytes: 5e8})
		cpu := step(Config{Devices: []string{}, Shares: []uint64{}, HostBytes: 1e9})
		// A layer split pipelines: no faster for one stream, plus a hop.
		if two <= one {
			t.Fatalf("layer split %v should not beat one card %v for a single stream", two, one)
		}
		if !(one < half && half < cpu) {
			t.Fatalf("expected one card %v < half offload %v < cpu %v", one, half, cpu)
		}
		if _, avail, _ := s.Host(""); avail != uint64(120*vdevice.GiB) {
			t.Fatal("host bytes not returned", avail)
		}
	})
}

func TestFaults(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(oneCard())
		e := load(t, s, spec, Config{})
		if err := s.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: "CUDA0"}); err != nil {
			t.Fatal(err)
		}
		_, err := e.Chat.Decode(t.Context(), prompt(8), 2, nil, generation.Sampling{}, func(sampling.Result) error { return nil })
		if !errors.Is(err, contracts.ErrBackend) {
			t.Fatal("decode on a lost device", err)
		}
		if _, err := Load(spec, Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{1}, FileBytes: 1}); err == nil {
			t.Fatal("loaded on a lost device")
		}
		_ = s.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceReturn, Device: "CUDA0"})
		_ = s.Inject(vdevice.Fault{Kind: vdevice.FaultOOM, Device: "CUDA0"})
		if _, err := Load(spec, Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{1}, FileBytes: 1}); !errors.Is(err, contracts.ErrBackend) {
			t.Fatal("injected oom did not fail the load", err)
		}
		if d, _, _ := s.Device("CUDA0"); d.UsedBytes != 0 {
			t.Fatal("failed load leaked", d.UsedBytes)
		}
		// Cancellation while waiting for the device.
		e = load(t, s, spec, Config{})
		ctx, cancel := context.WithTimeout(t.Context(), time.Microsecond)
		defer cancel()
		if _, err := e.Chat.Decode(ctx, prompt(4000), 1, nil, generation.Sampling{}, func(sampling.Result) error { return nil }); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}
	})
}

func TestVRAMLedger(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(oneCard())
		budget, err := memory.NewDeviceBudget(4096, 256)
		if err != nil {
			t.Fatal(err)
		}
		e := load(t, s, spec, Config{DeviceBudget: budget, WeightMiB: []uint64{1000}})
		if st := e.Account.Status(); st.Reserved != 1000 {
			t.Fatalf("%+v", st)
		}
		st := e.NewState()
		if _, err := e.Chat.Decode(t.Context(), prompt(8), 1, st, generation.Sampling{}, func(sampling.Result) error { return nil }); err != nil {
			t.Fatal(err)
		}
		if r := e.Account.Status().Reserved; r != 1256 {
			t.Fatal("session context not leased", r)
		}
		st.Dispose()
		e.Close()
		if r := budget.Remaining(memory.DeviceRef{Name: "CUDA0"}); r != 4096 {
			t.Fatal("ledger not returned", r)
		}
		if _, err := Load(spec, Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{1}, FileBytes: 1, DeviceBudget: budget, WeightMiB: []uint64{5000}}); err == nil {
			t.Fatal("over-budget load accepted")
		}
	})
}

func TestReviewEdgeCases(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(oneCard())
		e := load(t, s, spec, Config{})
		st := e.NewState()
		if _, err := e.Chat.Decode(t.Context(), prompt(8), 1, st, generation.Sampling{}, func(sampling.Result) error { return nil }); err != nil {
			t.Fatal(err)
		}
		if _, err := e.Chat.Decode(t.Context(), nil, 1, st, generation.Sampling{}, func(sampling.Result) error { return nil }); !errors.Is(err, contracts.ErrBackend) {
			t.Fatal("empty prompt on a used state", err)
		}
		// A load that cannot fit fails before the modelled load time.
		start := time.Now()
		if _, err := Load(spec, Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{64 << 30}, FileBytes: 1e12}); err == nil || time.Since(start) != 0 {
			t.Fatal("oversized load", err, time.Since(start))
		}
		// Zero efficiencies fall back to the defaults instead of free work.
		segs, _ := segments([]vdevice.DeviceState{{ID: "g", MemBandwidth: 1e9, TFLOPS: 1}}, nil, 4, -1, vdevice.DeviceState{ID: "c"}, nil)
		if segs[0].bw != 0.7e9 || segs[0].flops != 0.5e12 {
			t.Fatalf("%+v", segs[0])
		}
	})
}

// splitShape is a dense model shape for the split-cost tests: blocks, KV
// heads x 128 head width and the Q4 file size.
func splitShape(t *testing.T, blocks, kvHeads uint64, file uint64) (model.Spec, uint64) {
	spec := fixtureSpec(t)
	spec.Quantization = "Q4_K_M"
	spec.KV = model.KVGeometry{Blocks: blocks, KVHeads: kvHeads, KeyLength: 128, ValueLength: 128}
	return spec, file
}

// TestAppliedSplitRowNeedsSYCL: llama.cpp implements the row split only on
// SYCL, so the simulator falls back to layer on CUDA and other backends.
func TestAppliedSplitRowNeedsSYCL(t *testing.T) {
	cuda := []vdevice.DeviceState{{Name: "CUDA0", Backend: "CUDA"}, {Name: "CUDA1", Backend: "CUDA"}}
	sycl := []vdevice.DeviceState{{Name: "SYCL0", Backend: "SYCL"}, {Name: "SYCL1", Backend: "SYCL"}}
	if got := appliedSplit("row", cuda); got != "layer" {
		t.Fatalf("row on CUDA = %q, want layer", got)
	}
	if got := appliedSplit("row", sycl); got != "row" {
		t.Fatalf("row on SYCL = %q, want row", got)
	}
	if got := appliedSplit("row", cuda[:1]); got != "row" {
		t.Fatalf("one device never falls back: %q", got)
	}
	if got := appliedSplit("tensor", cuda); got != "tensor" {
		t.Fatalf("tensor = %q", got)
	}
}

// splitPredict is one request's prediction on two cards of sc.
func splitPredict(t *testing.T, spec model.Spec, file uint64, sc vdevice.Scenario, devices []string, mode string) Prediction {
	t.Helper()
	s := vdevice.MustNew(sc)
	p, err := Predict(spec, Config{Sim: s, Devices: devices, Ratios: []float32{1, 1}, Shares: []uint64{0, 0},
		Layers: int(spec.KV.Blocks), OffloadLayers: -1, FileBytes: file, SplitMode: mode}, 512, 128)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// syclProfile is a copy of profile whose two CUDA cards become SYCL cards,
// for the row-split cost model: llama.cpp implements the row split only on
// SYCL.
func syclProfile(profile string) vdevice.Scenario {
	sc := vdevice.MustProfile(profile)
	renamed := map[string]string{}
	for i := range sc.Nodes[0].Devices {
		d := &sc.Nodes[0].Devices[i]
		name := strings.Replace(d.Name, "CUDA", "SYCL", 1)
		renamed[d.Name] = name
		d.Name, d.Backend = name, "SYCL"
	}
	for i := range sc.Links {
		sc.Links[i].A = cmp.Or(renamed[sc.Links[i].A], sc.Links[i].A)
		sc.Links[i].B = cmp.Or(renamed[sc.Links[i].B], sc.Links[i].B)
	}
	return sc
}

// TestTensorSplitCost: a tensor split reads each layer on both cards at once,
// so on NVLink a single stream decodes much faster than a layer split. On
// PCIe consumer cards every reduction is staged through host memory and
// synchronized, so the gain mostly vanishes, as ChooseSplit assumes (layer
// on PCIe); row pays more reductions than tensor. Regression: the PCIe
// reduction cost was a single 10 µs copy, which gave tensor 1.7-1.9x over
// layer on PCIe, the same as on NVLink.
func TestTensorSplitCost(t *testing.T) {
	for _, m := range []struct {
		name                string
		blocks, heads, file uint64
		minNVLink, maxPCIe  float64
	}{
		{"7b", 28, 4, 4_700_000_000, 1.5, 1.15},
		{"32b", 64, 8, 19_800_000_000, 1.5, 1.4},
	} {
		spec, file := splitShape(t, m.blocks, m.heads, m.file)
		gain := func(profile string) float64 {
			sc := vdevice.MustProfile(profile)
			devices := []string{"CUDA0", "CUDA1"}
			layer, tensor := splitPredict(t, spec, file, sc, devices, "layer"), splitPredict(t, spec, file, sc, devices, "tensor")
			row := splitPredict(t, spec, file, syclProfile(profile), []string{"SYCL0", "SYCL1"}, "row")
			if row.Decode <= tensor.Decode {
				t.Errorf("%s %s: row %v should cost more than tensor %v", m.name, profile, row.Decode, tensor.Decode)
			}
			return float64(layer.Decode) / float64(tensor.Decode)
		}
		nv, pcie := gain("2x-rtx3090-nvlink"), gain("2x-rtx4090-pcie4")
		t.Logf("%s: tensor/layer decode NVLink %.2fx, PCIe %.2fx", m.name, nv, pcie)
		if nv < m.minNVLink || pcie > m.maxPCIe || nv <= pcie {
			t.Errorf("%s: tensor over layer NVLink %.2fx (want >= %.2f), PCIe %.2fx (want <= %.2f)", m.name, nv, m.minNVLink, pcie, m.maxPCIe)
		}
	}
	spec := fixtureSpec(t)
	s := vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4"))
	if _, err := Load(spec, Config{Sim: s, Devices: []string{"CUDA0"}, Shares: []uint64{1 << 30}, SplitMode: "columns"}); err == nil {
		t.Fatal("unknown split mode accepted")
	}
}

// TestTensorSplitWithoutOffload: a row or tensor request with every layer on
// the CPU has no device stage and must not panic.
func TestTensorSplitWithoutOffload(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4"))
		e, err := Load(spec, Config{Sim: s, Devices: []string{"CUDA0", "CUDA1"}, Shares: []uint64{1 << 20, 1 << 20}, Layers: 24, OffloadLayers: 0, SplitMode: "tensor", FileBytes: 1e9, Context: 512})
		if err != nil {
			t.Fatal(err)
		}
		e.Close()
	})
}

// TestHostExpertsCost: experts read from host memory make a step slower than
// all weights on the card.
func TestHostExpertsCost(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(vdevice.MustProfile("rtx4060-8g-32g"))
		step := func(cfg Config) time.Duration {
			e := load(t, s, spec, cfg)
			defer e.Close()
			start := time.Now()
			if _, err := e.Chat.Decode(t.Context(), prompt(16), 4, nil, generation.Sampling{}, func(sampling.Result) error { return nil }); err != nil {
				t.Fatal(err)
			}
			return time.Since(start)
		}
		gb := uint64(1 << 30)
		all := step(Config{Devices: []string{"CUDA0"}, Shares: []uint64{gb}})
		experts := step(Config{Devices: []string{"CUDA0"}, Shares: []uint64{gb / 2}, HostBytes: 5e8, HostExpertBytes: 5e8})
		if experts <= all {
			t.Fatalf("host experts %v should be slower than all on the card %v", experts, all)
		}
	})
}

// TestKVOnHostCost: with the KV cache on the host a long-context decode
// step is slower than with the cache on the card.
func TestKVOnHostCost(t *testing.T) {
	spec := fixtureSpec(t)
	synctest.Test(t, func(t *testing.T) {
		s := vdevice.MustNew(vdevice.MustProfile("rtx4060-8g-32g"))
		step := func(cfg Config) time.Duration {
			e := load(t, s, spec, cfg)
			defer e.Close()
			start := time.Now()
			if _, err := e.Chat.Decode(t.Context(), prompt(1000), 8, nil, generation.Sampling{}, func(sampling.Result) error { return nil }); err != nil {
				t.Fatal(err)
			}
			return time.Since(start)
		}
		gb := uint64(1 << 30)
		device := step(Config{Devices: []string{"CUDA0"}, Shares: []uint64{gb}})
		host := step(Config{Devices: []string{"CUDA0"}, Shares: []uint64{gb}, KVOnHost: true})
		if host <= device {
			t.Fatalf("host KV %v should be slower than device KV %v", host, device)
		}
	})
}

// moeShape is a Qwen3-30B-A3B-like Q4 checkpoint: 48 blocks, 128 experts of
// which 8 are routed per token, 17 GB of the 18.4 GB file in routed experts.
func moeShape(t *testing.T) (model.Spec, uint64) {
	spec := fixtureSpec(t)
	spec.Quantization = "Q4_K_M"
	spec.KV = model.KVGeometry{Blocks: 48, KVHeads: 4, KeyLength: 128, ValueLength: 128}
	spec.Experts, spec.ExpertsUsed = 128, 8
	w := &model.Weights{Embedding: 300_000_000, Output: 300_000_000}
	for range 48 {
		w.Blocks = append(w.Blocks, model.BlockWeights{Attention: 16_000_000, Experts: 354_000_000, Other: 1_000_000})
	}
	spec.Weights = w
	return spec, 18_376_294_400
}

// TestMoEReadsRoutedExperts: a token reads only its routed experts, so a
// mixture-of-experts model decodes far faster than a dense one of the same
// size, and keeping the experts on the host (expert tier) beats a partial
// layer offload of the same device memory and the CPU alone. A long prompt
// touches nearly every expert. Regression: the roofline read every expert
// per token, which erased the expert tier's benefit.
func TestMoEReadsRoutedExperts(t *testing.T) {
	spec, file := moeShape(t)
	dense := spec
	dense.Experts, dense.ExpertsUsed = 0, 0
	predict := func(sp model.Spec, profile string, cfg Config) Prediction {
		t.Helper()
		cfg.Sim = vdevice.MustNew(vdevice.MustProfile(profile))
		cfg.Layers, cfg.FileBytes = 48, file
		cfg.Shares = make([]uint64, len(cfg.Devices))
		p, err := Predict(sp, cfg, 512, 64)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	card := Config{Devices: []string{"CUDA0"}, OffloadLayers: -1}
	moe, flat := predict(spec, "2x-rtx4090-pcie4", card), predict(dense, "2x-rtx4090-pcie4", card)
	if moe.DecodeTPS < 4*flat.DecodeTPS {
		t.Fatalf("MoE %.1f tok/s should be several times dense %.1f tok/s", moe.DecodeTPS, flat.DecodeTPS)
	}
	w := newWorkload(spec, file, model.KVTypeF16)
	if r1, r512 := w.read(1), w.read(512); r1 > 0.2*float64(file) || r512 < 0.95*float64(file) {
		t.Fatalf("bytes read: one token %.3g, 512 tokens %.3g of %d", r1, r512, file)
	}
	var experts uint64
	for _, b := range spec.Weights.Blocks {
		experts += b.Experts
	}
	tier := predict(spec, "rtx4060-8g-32g", Config{Devices: []string{"CUDA0"}, OffloadLayers: -1, HostExpertBytes: experts})
	partial := predict(spec, "rtx4060-8g-32g", Config{Devices: []string{"CUDA0"}, OffloadLayers: 17})
	cpu := predict(spec, "rtx4060-8g-32g", Config{})
	t.Logf("4090 MoE %.1f, dense %.1f; 4060 expert tier %.1f, partial %.1f, cpu %.1f tok/s", moe.DecodeTPS, flat.DecodeTPS, tier.DecodeTPS, partial.DecodeTPS, cpu.DecodeTPS)
	if !(tier.DecodeTPS > partial.DecodeTPS && tier.DecodeTPS > cpu.DecodeTPS) {
		t.Fatalf("expert tier %.1f tok/s should beat partial offload %.1f and CPU %.1f", tier.DecodeTPS, partial.DecodeTPS, cpu.DecodeTPS)
	}
}
