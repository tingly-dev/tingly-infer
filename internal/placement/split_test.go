package placement

import (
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
	// Row needs a split buffer: Vulkan falls back to layer.
	vk := []Room{{Name: "Vulkan0", Backend: "Vulkan", FreeMiB: 8000}, {Name: "Vulkan1", Backend: "Vulkan", FreeMiB: 8000}}
	if k, r := ChooseSplit(vk, SplitRow, nil, ""); k != SplitLayer || r == "" {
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
	for mode, want := range map[string]string{"": SplitLayer, SplitAuto: SplitTensor, SplitRow: SplitRow} {
		p, err := Plan(rooms, d, Policy{SplitMode: mode, Links: nv})
		if err != nil || p.Level != LevelMultiDevice || p.Partition.Kind != want {
			t.Fatalf("%q: %+v %v", mode, p, err)
		}
		if want != SplitLayer && (p.Shares[0] > 9000 || p.Shares[1] > 9000 || p.Shares[0]+p.Shares[1] < d.LayerMiB+d.KVMiB) {
			t.Fatalf("%q shares %v", mode, p.Shares)
		}
	}
	// Exact partial offload keeps layer under auto.
	rooms[0].FreeMiB, rooms[1].FreeMiB = 4000, 4000
	p, err := Plan(rooms, d, Policy{SplitMode: SplitAuto, Links: nv})
	if err != nil || p.Level != LevelOffload || p.Partition.Kind != SplitLayer {
		t.Fatalf("%+v %v", p, err)
	}
}
