package placement

import (
	"errors"
	"strings"
	"testing"
)

func TestChooseSplit(t *testing.T) {
	cuda := []Room{{Name: "CUDA0", Backend: "CUDA", Description: "RTX 3090", FreeMiB: 20000}, {Name: "CUDA1", Backend: "CUDA", Description: "RTX 3090", FreeMiB: 21000}}
	nv := []Link{{A: "CUDA1", B: "CUDA0", Kind: LinkNVLink}}
	if k, _ := ChooseSplit(cuda[:1], SplitTensor, nv, ""); k != "none" {
		t.Fatal("one device", k)
	}
	if k, r := ChooseSplit(cuda, SplitAuto, nv, ""); k != SplitTensor || r == "" {
		t.Fatal(k, r)
	}
	// Unnamed but fast link counts; slow named PCIe does not.
	if k, _ := ChooseSplit(cuda, SplitAuto, []Link{{A: "CUDA0", B: "CUDA1", Bandwidth: 64e9}}, ""); k != SplitTensor {
		t.Fatal(k)
	}
	if k, r := ChooseSplit(cuda, SplitAuto, []Link{{A: "CUDA0", B: "CUDA1", Kind: LinkPCIe, Bandwidth: 25e9}}, ""); k != SplitLayer || !strings.Contains(r, "fast link") {
		t.Fatal(k, r)
	}
	// Different cards are not similar even with similar memory.
	mixed := []Room{cuda[0], {Name: "CUDA1", Backend: "CUDA", Description: "RTX 4090", FreeMiB: 20000}}
	if k, r := ChooseSplit(mixed, SplitAuto, nv, ""); k != SplitLayer || !strings.Contains(r, "dissimilar") {
		t.Fatal(k, r)
	}
	// Row needs a backend split buffer (SYCL only): CUDA and Vulkan fall
	// back to layer with a reason instead of failing at model load.
	if k, r := ChooseSplit(cuda, SplitRow, nv, ""); k != SplitLayer || !strings.Contains(r, "SYCL") {
		t.Fatal(k, r)
	}
	vk := []Room{{Name: "Vulkan0", Backend: "Vulkan", FreeMiB: 8000}, {Name: "Vulkan1", Backend: "Vulkan", FreeMiB: 8000}}
	if k, r := ChooseSplit(vk, SplitRow, nil, ""); k != SplitLayer || !strings.Contains(r, "SYCL") {
		t.Fatal(k, r)
	}
	sycl := []Room{{Name: "SYCL0", Backend: "SYCL", FreeMiB: 8000}, {Name: "SYCL1", Backend: "SYCL", FreeMiB: 8000}}
	if k, r := ChooseSplit(sycl, SplitRow, nil, ""); k != SplitRow || r != "" {
		t.Fatal(k, r)
	}
	mixedBackend := []Room{sycl[0], {Name: "CUDA0", Backend: "CUDA", FreeMiB: 8000}}
	if k, r := ChooseSplit(mixedBackend, SplitRow, nil, ""); k != SplitLayer || !strings.Contains(r, "one backend") {
		t.Fatal(k, r)
	}
	if k, _ := ChooseSplit(vk, SplitTensor, nil, ""); k != SplitTensor {
		t.Fatal(k)
	}
	if k, r := ChooseSplit(cuda, SplitTensor, nil, TensorSupport("olmoe", 0)); k != SplitLayer || !strings.Contains(r, "olmoe") {
		t.Fatal(k, r)
	}
	if TensorSupport("qwen3", 0) != "" || TensorSupport("qwen3", 2) == "" {
		t.Fatal("tensor support")
	}
	for _, m := range []string{"", "layer", "row", "tensor", "auto"} {
		if !ValidSplitMode(m) {
			t.Fatal(m)
		}
	}
	if ValidSplitMode("Row") || ValidSplitMode("none") {
		t.Fatal("invalid mode accepted")
	}
}

func TestParseNvidiaTopo(t *testing.T) {
	out := []byte("\t\x1b[4mGPU0\tGPU1\tGPU2\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n" +
		"GPU0\t X \tNV4\tSYS\tPHB\t0-15\t0\t\tN/A\n" +
		"GPU1\tNV4\t X \tPIX\tSYS\t0-15\t0\t\tN/A\n" +
		"GPU2\tSYS\tPIX\t X \tSYS\t0-15\t0\t\tN/A\n\nLegend:\n  X    = Self\n  NV#  = Connection traversing a bonded set of # NVLinks\n")
	links := ParseNvidiaTopo(out, "")
	if len(links) != 3 || links[0] != (Link{A: "CUDA0", B: "CUDA1", Kind: LinkNVLink, Bandwidth: 100e9}) || links[1].Kind != LinkPCIe || links[2].A != "CUDA1" || links[2].B != "CUDA2" {
		t.Fatalf("%+v", links)
	}
	// CUDA_VISIBLE_DEVICES=1,2 renumbers GPU1 and GPU2 to CUDA0 and CUDA1.
	links = ParseNvidiaTopo(out, "1,2")
	if len(links) != 1 || links[0].A != "CUDA0" || links[0].B != "CUDA1" || links[0].Kind != LinkPCIe {
		t.Fatalf("%+v", links)
	}
	if ParseNvidiaTopo(out, "GPU-abc") != nil {
		t.Fatal("UUID visibility must disable the mapping")
	}
}

// TestExactDemandSplitMode: the exact per-layer planner honours the split
// mode too, with proportional shares for row and tensor.
func TestExactDemandSplitMode(t *testing.T) {
	d := Demand{Layers: 8, KVMiB: 800, WorkspaceMiB: 100, OutputBytes: 500 << 20}
	for range 8 {
		d.BlockBytes = append(d.BlockBytes, 1500<<20)
	}
	d.LayerMiB = 8*1500 + 500
	rooms := []Room{{Name: "CUDA0", Backend: "CUDA", Description: "RTX 3090", FreeMiB: 9000}, {Name: "CUDA1", Backend: "CUDA", Description: "RTX 3090", FreeMiB: 9000}}
	nv := []Link{{A: "CUDA0", B: "CUDA1", Kind: LinkNVLink}}
	for mode, want := range map[string]string{"": SplitLayer, SplitAuto: SplitTensor} {
		p, err := Plan(rooms, d, Policy{SplitMode: mode, Links: nv})
		if err != nil || p.Level != LevelMultiDevice || p.Partition.Kind != want {
			t.Fatalf("%q: %+v %v", mode, p, err)
		}
		if want != SplitLayer && (p.Shares[0] > 9000 || p.Shares[1] > 9000 || p.Shares[0]+p.Shares[1] < d.LayerMiB+d.KVMiB) {
			t.Fatalf("%q shares %v", mode, p.Shares)
		}
	}
	// Row on CUDA falls back to layer with a reason; SYCL honours it with
	// proportional shares.
	p, err := Plan(rooms, d, Policy{SplitMode: SplitRow, Links: nv})
	if err != nil || p.Level != LevelMultiDevice || p.Partition.Kind != SplitLayer || !strings.Contains(p.Reason, "SYCL") {
		t.Fatalf("row on CUDA: %+v %v", p, err)
	}
	sycl := []Room{{Name: "SYCL0", Backend: "SYCL", Description: "some card", FreeMiB: 9000}, {Name: "SYCL1", Backend: "SYCL", Description: "some card", FreeMiB: 9000}}
	p, err = Plan(sycl, d, Policy{SplitMode: SplitRow})
	if err != nil || p.Level != LevelMultiDevice || p.Partition.Kind != SplitRow || p.Reason != "" {
		t.Fatalf("row on SYCL: %+v %v", p, err)
	}
	if p.Shares[0] > 9000 || p.Shares[1] > 9000 || p.Shares[0]+p.Shares[1] < d.LayerMiB+d.KVMiB {
		t.Fatalf("row shares %v", p.Shares)
	}
	// Exact partial offload keeps layer under auto.
	rooms[0].FreeMiB, rooms[1].FreeMiB = 4000, 4000
	p, err = Plan(rooms, d, Policy{SplitMode: SplitAuto, Links: nv})
	if err != nil || p.Level != LevelOffload || p.Partition.Kind != SplitLayer {
		t.Fatalf("%+v %v", p, err)
	}
}

func TestExpertTierMinimal(t *testing.T) {
	rooms := []Room{{Name: "CUDA0", Backend: "CUDA", FreeMiB: 10000}}
	d := Demand{LayerMiB: 11500, KVMiB: 500, Layers: 8, ExpertBytes: []uint64{1000 << 20, 1000 << 20, 1000 << 20, 1000 << 20, 1000 << 20, 1000 << 20, 1000 << 20, 1000 << 20}}
	p, err := Plan(rooms, d, Policy{})
	if err != nil || p.CPUExperts != 2 || p.HostMiB != 2000 || p.Shares[0] != 10000 || p.Level != LevelOffload {
		t.Fatalf("%+v %v", p, err)
	}
	// Like layer offload, a busy device takes more host experts now rather
	// than evicting for a better split; only a full fit asks for eviction.
	rooms[0].CapMiB, rooms[0].FreeMiB = 10000, 5000
	if p, err := Plan(rooms, d, Policy{}); err != nil || p.CPUExperts != 7 {
		t.Fatalf("%+v %v", p, err)
	}
	// Too busy for even all experts on the host: eviction is requested
	// because the expert tier would fit on the empty device.
	rooms[0].FreeMiB = 3000
	var nr *NoRoom
	if _, err := Plan(rooms, d, Policy{}); !errors.As(err, &nr) || !nr.Fallback {
		t.Fatal(err)
	}
}

// TestExpertTierExact: with exact per-layer sizes the expert tier removes
// the chosen layers' experts from their blocks and lays the rest out like
// llama.cpp, over two cards when one is not enough.
func TestExpertTierExact(t *testing.T) {
	d := Demand{Layers: 8, KVMiB: 400, WorkspaceMiB: 100, OutputBytes: 300 << 20, HostMiB: 200}
	for range 8 {
		d.BlockBytes = append(d.BlockBytes, 2000<<20)
		d.ExpertBytes = append(d.ExpertBytes, 1800<<20)
	}
	d.LayerMiB = 8*2000 + 300
	rooms := []Room{{Name: "CUDA0", Backend: "CUDA", FreeMiB: 6000}, {Name: "CUDA1", Backend: "CUDA", FreeMiB: 6000}}
	p, err := Plan(rooms, d, Policy{})
	if err != nil || p.Level != LevelOffload || p.OffloadLayers != -1 || len(p.Partition.Devices) != 2 || p.Partition.Kind != SplitLayer {
		t.Fatalf("%+v %v", p, err)
	}
	// 16.3 GiB of layers in 2 x 5.9 GiB: at least three layers' experts go.
	if p.CPUExperts < 3 || p.HostMiB != uint64(p.CPUExperts)*1800+200 || p.Shares[0] > 6000 || p.Shares[1] > 6000 {
		t.Fatalf("%+v", p)
	}
	one, err := Plan(rooms[:1], d, Policy{})
	if err != nil || one.CPUExperts <= p.CPUExperts || len(one.Partition.Devices) != 1 {
		t.Fatalf("%+v %v", one, err)
	}
}
