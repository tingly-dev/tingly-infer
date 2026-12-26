package runtime

import (
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// qwen05BWeights is the Qwen2.5-0.5B Q8_0 tensor table (read from the real
// checkpoint by model.ReadWeights): a tied 138 MiB embedding duplicated into
// the output layer and 24 identical blocks.
func qwen05BWeights() model.Spec {
	s := qwen05B()
	w := &model.Weights{Embedding: 144643072, Output: 144646656, Tied: true, Vocab: 151936, Embd: 896, FeedForward: 4864, Heads: 14}
	for range 24 {
		w.Blocks = append(w.Blocks, model.BlockWeights{Attention: 1954304, FFN: 13891584, Other: 7168})
	}
	s.Weights = w
	return s
}

func TestEstimateCapacityTensors(t *testing.T) {
	spec := qwen05BWeights()
	c := EstimateCapacity(qwen05BBytes, spec, CPUOptions{Context: 2048, Parallel: 2, OffloadLayers: -1})
	// Device weights: output layer + 24 blocks = 525120000 B; the embedding
	// stays on the host. Compute buffer: 4*512*(151936+4*896+2*4864) B.
	if c.WeightSource != "tensors" || c.WeightBytes != 525120000 || c.WeightsMiB != 501 || c.HostWeightBytes != 144643072 {
		t.Fatalf("weights %+v", c)
	}
	if c.WorkspaceMiBPerContext != 323 || c.WorkspaceMiB != 646 || c.TotalMiB != 501+c.KVMiB+646 {
		t.Fatalf("workspace %+v", c)
	}
	// An explicit partial offload of 5 keeps the output layer and 4 blocks.
	p := EstimateCapacity(qwen05BBytes, spec, CPUOptions{Context: 2048, Parallel: 1, OffloadLayers: 5})
	if p.WeightBytes != 144646656+4*15853056 || p.HostWeightBytes != 144643072+20*15853056 {
		t.Fatalf("partial %+v", p)
	}
	d := Demand(p, 0)
	if !d.Exact() || d.Layers != 4 || d.KVMiB != ceilDiv(p.KVMiB*4, 24) || d.LayerMiB != mib(p.WeightBytes) {
		t.Fatalf("partial demand %+v", d)
	}
	// Without a tensor table the file-size path is unchanged.
	f := EstimateCapacity(qwen05BBytes, qwen05B(), CPUOptions{Context: 2048, Parallel: 1, OffloadLayers: -1})
	if f.WeightSource != "file" || f.WeightsMiB != 645 || f.WorkspaceMiBPerContext != WorkspaceMiB {
		t.Fatalf("file %+v", f)
	}
	// A CPU load keeps the file-size accounting.
	if cpu := EstimateCapacity(qwen05BBytes, spec, CPUOptions{Context: 2048, Parallel: 1}); cpu.WeightSource != "file" {
		t.Fatal(cpu.WeightSource)
	}
}

func TestFitCapacityTensors(t *testing.T) {
	c := EstimateCapacity(qwen05BBytes, qwen05BWeights(), CPUOptions{Context: 1024, Parallel: 1, OffloadLayers: -1})
	w, kv := DeviceParts(c, []uint64{1, 1})
	// 25 device layers split 1:1: 13 blocks on the first device, 11 blocks
	// and the output layer on the second.
	if w[0] != mib(13*15853056) || w[1] != mib(11*15853056+144646656) || kv[0] <= kv[1] {
		t.Fatal(w, kv)
	}
	budget := []uint64{w[1] + c.WorkspacePerContext() + c.KVMiBPerSlot}
	if n, limited := FitCapacity(c, nil, budget, 1); n != 0 || limited != "memory" {
		t.Fatal("one device short of the whole model", n, limited)
	}
	if n, _ := FitCapacity(c, []uint64{1, 1}, []uint64{budget[0], budget[0]}, 1); n < 1 {
		t.Fatal("the split fits", n)
	}
	// A fixed partial depth charges only the offloaded blocks' KV.
	p := EstimateCapacity(qwen05BBytes, qwen05BWeights(), CPUOptions{Context: 1024, Parallel: 1, OffloadLayers: 7})
	if _, kv := DeviceParts(p, []uint64{1}); kv[0] < 0.24 || kv[0] > 0.26 {
		t.Fatal("partial KV share", kv)
	}
	// The ledger charges exact device weights for a full offload too.
	if got := partialWeightBytes("", qwen05BWeights(), CPUOptions{OffloadLayers: -1}); got != 525120000 {
		t.Fatal("ledger weights", got)
	}
}

// TestExactDemandOnVDeviceProfile places a 70B-class Q4 tensor table (80
// blocks of 560 MiB, a 1.1 GiB output head) on the simulated dual-4090
// profile: the depth and the split come from real layer sizes, every share
// stays within its card and matches llama.cpp's assignment.
func TestExactDemandOnVDeviceProfile(t *testing.T) {
	list, err := newSimDevices(t, vdevice.MustProfile("2x-rtx4090-pcie4")).devices("")
	if err != nil {
		t.Fatal(err)
	}
	spec := qwen05B()
	spec.KV.Blocks = 80
	w := &model.Weights{Embedding: 1 << 30, Output: 1100 << 20, Vocab: 128256, Embd: 8192, FeedForward: 28672}
	for range 80 {
		w.Blocks = append(w.Blocks, model.BlockWeights{Attention: 100 << 20, FFN: 460 << 20})
	}
	spec.Weights = w
	d := estimateDemand(0, spec, CPUOptions{Context: 4096, Parallel: 1, OffloadLayers: -1})
	if !d.Exact() || d.HostMiB != 1024 || d.LayerMiB != 1100+80*560 {
		t.Fatalf("demand %+v", d)
	}
	free := map[string]uint64{}
	var rooms []placement.Room
	var room uint64
	for _, g := range list {
		r := placement.Usable(placement.Device{Name: g.Name, Backend: g.Backend, FreeBytes: g.FreeBytes, TotalBytes: g.TotalBytes})
		rooms, free[r.Name], room = append(rooms, r), r.FreeMiB, room+r.FreeMiB-d.WorkspaceMiB
	}
	p, err := placement.Plan(rooms, d, placement.Policy{NoEvict: true})
	if err != nil || p.Level != placement.LevelOffload || len(p.Partition.Devices) != 2 {
		t.Fatal(p, err)
	}
	t.Logf("2x-rtx4090: offload %d of %d layers, devices %v ratios %v, shares %v MiB, host %d MiB",
		p.OffloadLayers, d.Layers+1, p.Partition.Devices, p.Partition.Ratios, p.Shares, p.HostMiB)
	got := d.DeviceMiB(p.OffloadLayers, p.Partition.Ratios)
	for i, s := range p.Shares {
		if s > free[p.Partition.Devices[i]] || got[i]+d.WorkspaceMiB > s {
			t.Fatalf("share %d: %v vs assignment %v, rooms %v", i, p.Shares, got, free)
		}
	}
	// Nearly all of both cards is used: one more layer would not fit.
	if d.LayeredMiB(p.OffloadLayers+1)+d.KVMiB+560 < room-560 || p.HostMiB != d.LayerMiB-d.LayeredMiB(p.OffloadLayers)+1024 {
		t.Fatal("offload shallower than the cards allow", p.OffloadLayers, room)
	}
}
