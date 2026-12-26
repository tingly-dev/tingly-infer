package placement

import (
	"slices"
	"testing"
)

// exact builds a demand with per-layer sizes in MiB.
func exact(blocks []uint64, output, kv, workspace uint64) Demand {
	d := Demand{KVMiB: kv, WorkspaceMiB: workspace, Layers: len(blocks), OutputBytes: output << 20}
	var sum uint64
	for _, b := range blocks {
		d.BlockBytes = append(d.BlockBytes, b<<20)
		sum += b
	}
	d.LayerMiB = sum + output
	return d
}

func TestDeviceMiBFollowsLlamaAssignment(t *testing.T) {
	// Four 100 MiB blocks, a 300 MiB output layer, 40 MiB KV (10 per block).
	d := exact([]uint64{100, 100, 100, 100}, 300, 40, 0)
	// n=5 (all): layers b0 b1 b2 b3 out at j/5 = 0 .2 .4 .6 .8 against
	// cumulative splits .5, 1: b0..b2 on device 0, b3 and output on device 1.
	if got := d.DeviceMiB(5, []uint64{1, 1}); !slices.Equal(got, []uint64{330, 410}) {
		t.Fatal("split", got)
	}
	// n=2: the output layer goes first, then the last block.
	if d.LayeredMiB(1) != 300 || d.LayeredMiB(2) != 400 || d.LayeredMiB(5) != 700 || d.LayeredMiB(9) != 700 || d.LayeredMiB(0) != 0 || d.LayeredMiB(-1) != 700 {
		t.Fatal("layered", d.LayeredMiB(1), d.LayeredMiB(2))
	}
	if got := d.DeviceMiB(2, nil); !slices.Equal(got, []uint64{410}) {
		t.Fatal("partial KV follows its layer", got)
	}
	// The approximate demand divides proportionally and keeps all KV.
	approx := Demand{LayerMiB: 700, KVMiB: 40, Layers: 4}
	if got := approx.DeviceMiB(5, []uint64{1, 1}); !slices.Equal(got, []uint64{370, 370}) {
		t.Fatal("approximate", got)
	}
}

func TestPlanExactLayers(t *testing.T) {
	// 32 blocks of 200 MiB and a 2 GiB output head (a large vocabulary).
	blocks := make([]uint64, 32)
	for i := range blocks {
		blocks[i] = 200
	}
	d := exact(blocks, 2048, 512, 256)
	d.HostMiB = 1024

	// Full offload on one 12 GiB card: the exact total fits.
	p, err := Plan([]Room{fake("CUDA0", "CUDA", 12<<10, 12<<10)}, d, Policy{})
	if err != nil || p.Level != LevelDevice || p.Shares[0] != d.Total() {
		t.Fatal(p, err)
	}
	// Partial offload: n counts the output layer, and the chosen depth is
	// the deepest that fits.
	room := Room{Name: "CUDA0", Backend: "CUDA", FreeMiB: 5 << 10, CapMiB: 5 << 10}
	p, err = Plan([]Room{room}, d, Policy{NoEvict: true})
	if err != nil || p.Level != LevelOffload {
		t.Fatal(p, err)
	}
	fits := func(n int) bool { return d.DeviceMiB(n, nil)[0]+d.WorkspaceMiB <= room.FreeMiB }
	if !fits(p.OffloadLayers) || fits(p.OffloadLayers+1) {
		t.Fatal("not the deepest offload", p.OffloadLayers)
	}
	// 4864 MiB after the workspace holds the 2048 MiB output layer and 13
	// blocks of 216 MiB (200 weights + 16 KV) = 4856 MiB.
	if p.OffloadLayers != 14 || p.HostMiB != d.LayerMiB-d.LayeredMiB(14)+1024 {
		t.Fatal("depth", p.OffloadLayers, p.HostMiB)
	}
	// The CPU tier keeps the embeddings too.
	p, err = Plan(nil, d, Policy{})
	if err != nil || p.HostMiB != d.LayerMiB+d.KVMiB+1024 {
		t.Fatal(p, err)
	}
}

func TestPlanExactSplitAvoidsOverflow(t *testing.T) {
	// Proportional ratios would put the 3 GiB output layer on the small
	// last card; the planner falls back to whole layers in order.
	blocks := make([]uint64, 10)
	for i := range blocks {
		blocks[i] = 500
	}
	d := exact(blocks, 3072, 0, 256)
	rooms := []Room{fake("CUDA0", "CUDA", 6<<10, 6<<10), fake("CUDA1", "CUDA", 3500, 3500)}
	if got := d.DeviceMiB(d.Layers+1, []uint64{6<<10 - 256, 3500 - 256}); got[1]+256 <= 3500 {
		t.Fatal("test premise: proportional split should overflow CUDA1", got)
	}
	p, err := Plan(rooms, d, Policy{})
	if err != nil || p.Level != LevelMultiDevice || len(p.Shares) != 2 {
		t.Fatal(p, err)
	}
	for i, s := range p.Shares {
		if s > rooms[i].FreeMiB {
			t.Fatal("share exceeds device", p.Shares, p.Partition)
		}
	}
	// Ratios are layer counts summing to every device layer.
	if p.Partition.Ratios[0]+p.Partition.Ratios[1] != uint64(d.Layers+1) {
		t.Fatal("ratios", p.Partition.Ratios)
	}
	got := d.DeviceMiB(d.Layers+1, p.Partition.Ratios)
	if got[0]+256 != p.Shares[0] || got[1]+256 != p.Shares[1] {
		t.Fatal("shares disagree with DeviceMiB", got, p.Shares)
	}
}
