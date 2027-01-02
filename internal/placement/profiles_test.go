package placement_test

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/placement"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

func rooms(t *testing.T, sim *vdevice.Sim, node string) []placement.Room {
	t.Helper()
	devices, err := vdev.PlacementDevices(sim, node)
	if err != nil {
		t.Fatal(err)
	}
	var out []placement.Room
	for _, d := range devices {
		out = append(out, placement.Usable(d))
	}
	return out
}

func model(gib uint64) placement.Demand {
	return placement.Demand{LayerMiB: gib << 10, KVMiB: 512, WorkspaceMiB: 256, Layers: 32}
}

// TestPlanOnProfiles runs the tiers on the built-in vdevice profiles, whose
// reserved memory, heterogeneous cards and unified memory the hand-made
// rooms above do not cover.
func TestPlanOnProfiles(t *testing.T) {
	for _, tc := range []struct {
		profile, node string
		gib           uint64
		level         placement.Level
		devices       []string
	}{
		{"cpu-laptop-16g", "", 4, placement.LevelCPU, nil},
		{"rtx4060-8g-32g", "", 4, placement.LevelDevice, []string{"CUDA0"}},
		{"rtx4060-8g-32g", "", 12, placement.LevelOffload, []string{"CUDA0"}},
		{"2x-rtx4090-pcie4", "", 16, placement.LevelDevice, []string{"CUDA1"}}, // CUDA1 reserves less
		{"2x-rtx4090-pcie4", "", 36, placement.LevelMultiDevice, []string{"CUDA1", "CUDA0"}},
		{"2x-rtx4090-pcie4", "", 50, placement.LevelOffload, []string{"CUDA1", "CUDA0"}},
		{"rtx3090-rtx4060-pcie", "", 20, placement.LevelDevice, []string{"CUDA0"}},
		{"rtx3090-rtx4060-pcie", "", 26, placement.LevelMultiDevice, []string{"CUDA0", "CUDA1"}},
		{"2x-rtx3090-nvlink", "", 40, placement.LevelMultiDevice, []string{"CUDA1", "CUDA0"}},
		{"mac-m2pro-32g", "", 16, placement.LevelDevice, []string{"MTL0"}},
		{"mac-m2pro-32g", "", 30, placement.LevelOffload, []string{"MTL0"}},
		{"4x-mac-studio-tb5", "mac3", 300, placement.LevelDevice, []string{"MTL0"}},
		{"homelab-mixed", "laptop", 4, placement.LevelCPU, nil},
	} {
		sim := vdevice.MustNew(vdevice.MustProfile(tc.profile))
		p, err := placement.Plan(rooms(t, sim, tc.node), model(tc.gib), placement.Policy{})
		if err != nil || p.Level != tc.level || !slices.Equal(p.Partition.Devices, tc.devices) {
			t.Errorf("%s %d GiB: got %s %v (%v), want %s %v", tc.profile, tc.gib, p.Level, p.Partition.Devices, err, tc.level, tc.devices)
			continue
		}
		if tc.level == placement.LevelMultiDevice && tc.profile == "rtx3090-rtx4060-pcie" && p.Partition.Ratios[0] < 2*p.Partition.Ratios[1] {
			t.Errorf("heterogeneous split should favour the 3090: %v", p.Partition.Ratios)
		}
		if tc.level == placement.LevelOffload && (p.OffloadLayers <= 0 || p.OffloadLayers >= 32) {
			t.Errorf("%s %d GiB: offload layers %d", tc.profile, tc.gib, p.OffloadLayers)
		}
	}
}

// TestPlanFollowsSimulatedFaults: live free memory, not capacity, decides,
// and a lost card leaves the plan.
func TestPlanFollowsSimulatedFaults(t *testing.T) {
	sim := vdevice.MustNew(vdevice.MustProfile("2x-rtx4090-pcie4"))
	// Another process takes most of CUDA1: a 16 GiB model goes to CUDA0.
	if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultExternalAlloc, Device: "CUDA1", Bytes: 20 * vdevice.GiB}); err != nil {
		t.Fatal(err)
	}
	p, err := placement.Plan(rooms(t, sim, ""), model(16), placement.Policy{})
	if err != nil || !slices.Equal(p.Partition.Devices, []string{"CUDA0"}) {
		t.Fatal(p, err)
	}
	// The external memory is not ours to evict: a 36 GiB model would fit
	// both cards if they were empty, so the planner asks for eviction...
	var nr *placement.NoRoom
	if _, err := placement.Plan(rooms(t, sim, ""), model(36), placement.Policy{}); !errors.As(err, &nr) || !nr.Fallback {
		t.Fatal("expected an eviction request with a fallback", err)
	}
	// ...and with nothing to evict it degrades to a partial offload.
	if p, err := placement.Plan(rooms(t, sim, ""), model(36), placement.Policy{NoEvict: true}); err != nil || p.Level != placement.LevelOffload {
		t.Fatal(p, err)
	}
	// Losing CUDA1 leaves one card: 36 GiB no longer fits even when empty.
	if err := sim.Inject(vdevice.Fault{Kind: vdevice.FaultDeviceLost, Device: "CUDA1"}); err != nil {
		t.Fatal(err)
	}
	p, err = placement.Plan(rooms(t, sim, ""), model(36), placement.Policy{})
	if err != nil || p.Level != placement.LevelOffload || !slices.Equal(p.Partition.Devices, []string{"CUDA0"}) {
		t.Fatal(p, err)
	}
}

// TestSplitModesOnProfiles checks the split-mode rules on the multi-GPU
// profiles: auto runs tensor-parallel only on the NVLink pair of identical
// cards, explicit tensor is honoured on CUDA, row falls back to layer
// because llama.cpp implements it only on SYCL, and models llama.cpp
// cannot split by tensor fall back to layer with a reason.
func TestSplitModesOnProfiles(t *testing.T) {
	for _, tc := range []struct {
		profile, mode, noTensor string
		kind                    string
		reason                  bool
	}{
		{"2x-rtx3090-nvlink", "", "", placement.SplitLayer, false},
		{"2x-rtx3090-nvlink", placement.SplitAuto, "", placement.SplitTensor, true},
		{"2x-rtx3090-nvlink", placement.SplitAuto, placement.TensorSupport("deepseek2", 0), placement.SplitLayer, true},
		{"2x-rtx4090-pcie4", placement.SplitAuto, "", placement.SplitLayer, true},
		{"2x-rtx4090-pcie4", placement.SplitTensor, "", placement.SplitTensor, false},
		{"2x-rtx4090-pcie4", placement.SplitRow, "", placement.SplitLayer, true},
		{"2x-rtx4090-pcie4", placement.SplitTensor, placement.TensorSupport("llama", 1), placement.SplitLayer, true},
		{"rtx3090-rtx4060-pcie", placement.SplitAuto, "", placement.SplitLayer, true},
		{"rtx3090-rtx4060-pcie", placement.SplitTensor, "", placement.SplitTensor, false},
	} {
		sim := vdevice.MustNew(vdevice.MustProfile(tc.profile))
		gib := uint64(36)
		if tc.profile == "rtx3090-rtx4060-pcie" {
			gib = 26
		}
		policy := placement.Policy{SplitMode: tc.mode, Links: vdev.Links(sim, ""), NoTensor: tc.noTensor}
		p, err := placement.Plan(rooms(t, sim, ""), model(gib), policy)
		if err != nil || p.Level != placement.LevelMultiDevice || p.Partition.Kind != tc.kind || (p.Reason != "") != tc.reason {
			t.Errorf("%s %q: got %s %s %q (%v), want %s", tc.profile, tc.mode, p.Level, p.Partition.Kind, p.Reason, err, tc.kind)
		}
		if tc.mode == placement.SplitRow && !strings.Contains(p.Reason, "SYCL") {
			t.Errorf("%s row fallback reason %q does not name SYCL", tc.profile, p.Reason)
		}
	}
	// A model that fits one card never splits, whatever the mode.
	sim := vdevice.MustNew(vdevice.MustProfile("2x-rtx3090-nvlink"))
	p, err := placement.Plan(rooms(t, sim, ""), model(8), placement.Policy{SplitMode: placement.SplitTensor})
	if err != nil || p.Level != placement.LevelDevice || p.Partition.Kind != "none" {
		t.Fatal(p, err)
	}
	// Partial offload keeps layer under auto; an explicit tensor request
	// carries over to the offloaded device group.
	for mode, want := range map[string]string{placement.SplitAuto: placement.SplitLayer, placement.SplitTensor: placement.SplitTensor} {
		p, err = placement.Plan(rooms(t, sim, ""), model(60), placement.Policy{SplitMode: mode, Links: vdev.Links(sim, "")})
		if err != nil || p.Level != placement.LevelOffload || p.Partition.Kind != want {
			t.Errorf("offload %s: %+v %v", mode, p, err)
		}
	}
}

// TestPlanSweepOnProfiles plans a range of dense model sizes on every
// profile and node: tiers never improve as the model grows, and the whole
// table matches testdata/vdevice-sweep.txt (TINGLY_UPDATE_GOLDEN=1 rewrites
// it), so a planner change shows as a diff across all simulated machines.
func TestPlanSweepOnProfiles(t *testing.T) {
	rank := map[placement.Level]int{placement.LevelDevice: 0, placement.LevelMultiDevice: 1, placement.LevelOffload: 2, placement.LevelCPU: 3}
	var table strings.Builder
	for _, profile := range vdevice.Profiles() {
		sc := vdevice.MustProfile(profile)
		for n := range sc.Nodes {
			node := sc.NodeID(n)
			sim := vdevice.MustNew(sc)
			best := 0
			for _, gib := range []uint64{1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 400, 512} {
				p, err := placement.Plan(rooms(t, sim, node), model(gib), placement.Policy{})
				if err != nil {
					t.Fatalf("%s/%s %d GiB: %v", profile, node, gib, err)
				}
				if rank[p.Level] < best {
					t.Errorf("%s/%s: %d GiB fits %s, better than a smaller model", profile, node, gib, p.Level)
				}
				best = max(best, rank[p.Level])
				fmt.Fprintf(&table, "%-22s %-8s %4d GiB  %-13s devices=%-12s ratios=%v layers=%d host=%d\n",
					profile, node, gib, p.Level, strings.Join(p.Partition.Devices, ","), p.Partition.Ratios, p.OffloadLayers, p.HostMiB)
			}
		}
	}
	path := filepath.Join("testdata", "vdevice-sweep.txt")
	if os.Getenv("TINGLY_UPDATE_GOLDEN") != "" {
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(table.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) != table.String() {
		t.Fatalf("sweep differs from %s (TINGLY_UPDATE_GOLDEN=1 to rewrite):\n%s", path, table.String())
	}
}

// TestExpertTierOnProfiles: a MoE model that does not fit keeps attention
// and every layer on the devices and moves the fewest blocks' experts to the
// host, before any layer offload; a dense model of the same size still
// offloads layers.
func TestExpertTierOnProfiles(t *testing.T) {
	moe := func(gib, expertGiB uint64) placement.Demand {
		d := model(gib)
		d.Layers = 48
		for range 48 {
			d.ExpertBytes = append(d.ExpertBytes, expertGiB<<30/48)
		}
		return d
	}
	for _, tc := range []struct {
		profile string
		d       placement.Demand
		devices []string
	}{
		{"rtx4060-8g-32g", moe(17, 15), []string{"CUDA0"}},            // Qwen3-30B-A3B Q4_K_M class
		{"2x-rtx4090-pcie4", moe(60, 56), []string{"CUDA1", "CUDA0"}}, // 100B-class MoE
		{"mac-m2pro-32g", moe(30, 27), []string{"MTL0"}},
	} {
		sim := vdevice.MustNew(vdevice.MustProfile(tc.profile))
		p, err := placement.Plan(rooms(t, sim, ""), tc.d, placement.Policy{})
		if err != nil || p.Level != placement.LevelOffload || p.OffloadLayers != -1 || p.CPUExperts <= 0 || p.CPUExperts >= 48 || !slices.Equal(p.Partition.Devices, tc.devices) {
			t.Errorf("%s: %+v %v", tc.profile, p, err)
			continue
		}
		var dev uint64
		for _, s := range p.Shares {
			dev += s
		}
		// Host plus devices hold the whole model; each device stays in room.
		if want := tc.d.Total() - p.HostMiB + uint64(len(p.Shares)-1)*tc.d.WorkspaceMiB; dev < want || dev > want+uint64(len(p.Shares)) {
			t.Errorf("%s: host %d + devices %d, want devices %d", tc.profile, p.HostMiB, dev, want)
		}
		if p.HostMiB != (uint64(p.CPUExperts)*tc.d.ExpertBytes[0]+1<<20-1)>>20 {
			t.Errorf("%s: host %d for %d blocks", tc.profile, p.HostMiB, p.CPUExperts)
		}
		for i, r := range rooms(t, sim, "") {
			for j, name := range p.Partition.Devices {
				if r.Name == name && p.Shares[j] > r.FreeMiB {
					t.Errorf("%s: %s share %d > room %d (%d)", tc.profile, name, p.Shares[j], r.FreeMiB, i)
				}
			}
		}
		dense := tc.d
		dense.ExpertBytes = nil
		if q, err := placement.Plan(rooms(t, sim, ""), dense, placement.Policy{}); err != nil || q.Level != placement.LevelOffload || q.CPUExperts != 0 || q.OffloadLayers <= 0 {
			t.Errorf("%s dense: %+v %v", tc.profile, q, err)
		}
	}
	// Experts larger than the room even with every expert on the host:
	// layer offload takes over.
	sim := vdevice.MustNew(vdevice.MustProfile("rtx4060-8g-32g"))
	d := moe(30, 10)
	if p, err := placement.Plan(rooms(t, sim, ""), d, placement.Policy{}); err != nil || p.CPUExperts != 0 || p.OffloadLayers <= 0 {
		t.Fatal(p, err)
	}
}

func TestSpreadExperts(t *testing.T) {
	blocks := []int{1, 2, 3, 4, 5, 6, 7, 8}
	if got := placement.SpreadExperts(2, blocks); !slices.Equal(got, []int{3, 7}) {
		t.Fatal(got)
	}
	if got := placement.SpreadExperts(9, blocks); !slices.Equal(got, blocks) {
		t.Fatal(got)
	}
	if placement.SpreadExperts(0, blocks) != nil {
		t.Fatal("zero")
	}
}
