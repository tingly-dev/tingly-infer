package runtime

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

// qwen05B is the Qwen2.5-0.5B Q8_0 shape used by the shipped example: 24
// layers, 2 KV heads of 64 elements each.
func qwen05B() model.Spec {
	return model.Spec{
		Info: model.Info{ID: "qwen2.5-0.5b-instruct", Architecture: "qwen2", Quantization: "Q8_0"},
		KV:   model.KVGeometry{Blocks: 24, KVHeads: 2, KeyLength: 64, ValueLength: 64},
	}
}

const qwen05BBytes = 675710816

func TestEstimateCapacityGolden(t *testing.T) {
	// Per-token bytes come from ggml block sizes, not half/quarter estimates.
	tokens := map[model.KVType]uint64{
		model.KVTypeF16:  12288,
		model.KVTypeQ8_0: 6528,
		model.KVTypeQ4_0: 3456,
	}
	for kv, per := range tokens {
		o := CPUOptions{Context: 512, Parallel: 1, KVType: kv}
		c := EstimateCapacity(qwen05BBytes, qwen05B(), o)
		if c.KVBytesPerToken != per {
			t.Errorf("%s bytes/token = %d, want %d", kv, c.KVBytesPerToken, per)
		}
		if c.KVBytesPerSlot != per*512 {
			t.Errorf("%s bytes/slot = %d, want %d", kv, c.KVBytesPerSlot, per*512)
		}
		if c.WeightsMiB != 645 || c.WorkspaceMiB != 256 || c.TotalBytes == 0 {
			t.Errorf("%s estimate = %+v", kv, c)
		}
	}
	// Slot MiB is rounded up per slot before multiplying, matching admission.
	for _, tc := range []struct {
		context int
		kv      model.KVType
		slotMiB uint64
		total   uint64
	}{
		{512, model.KVTypeF16, 6, 645 + 6 + 256},
		{512, model.KVTypeQ8_0, 4, 645 + 4 + 256},
		{512, model.KVTypeQ4_0, 2, 645 + 2 + 256},
		{2048, model.KVTypeF16, 24, 645 + 24 + 256},
		{2048, model.KVTypeQ8_0, 13, 645 + 13 + 256},
		{8192, model.KVTypeF16, 96, 645 + 96 + 256},
	} {
		c := EstimateCapacity(qwen05BBytes, qwen05B(), CPUOptions{Context: tc.context, Parallel: 1, KVType: tc.kv})
		if c.KVMiBPerSlot != tc.slotMiB || c.TotalMiB != tc.total {
			t.Errorf("context %d %s = slot %d total %d, want %d/%d", tc.context, tc.kv, c.KVMiBPerSlot, c.TotalMiB, tc.slotMiB, tc.total)
		}
	}
	// Parallel and sessions each allocate a full padded context.
	c := EstimateCapacity(qwen05BBytes, qwen05B(), CPUOptions{Context: 2048, Parallel: 2, Sessions: 1, KVType: model.KVTypeF16})
	if c.Slots != 3 || c.Contexts != 3 || c.KVMiB != 72 || c.WorkspaceMiB != 768 || c.TotalMiB != 645+72+768 {
		t.Fatalf("three contexts = %+v", c)
	}
}

func TestEstimateCapacityPartialOffloadAndComponents(t *testing.T) {
	spec := qwen05B()
	spec.Projector = model.Component{Role: model.RoleProjector, Size: 4096}
	dir := t.TempDir()
	adapter := filepath.Join(dir, "adapter.gguf")
	if err := os.WriteFile(adapter, make([]byte, 1000), 0600); err != nil {
		t.Fatal(err)
	}
	o := CPUOptions{Context: 512, Parallel: 1, OffloadLayers: 12, KVType: model.KVTypeF16,
		Adapters: []backend.LoRA{{Name: "tone", Path: adapter, SHA256: strings.Repeat("a", 64)}}}
	c := EstimateCapacity(qwen05BBytes, spec, o)
	// Partial offload keeps 12/24 layers with a 20 percent slack, then the
	// projector and adapter files are charged whole.
	if c.WeightBytes != 405426490 || c.ProjectorBytes != 4096 || c.AdapterBytes != 1000 {
		t.Fatalf("components = %+v", c)
	}
	if c.WeightsMiB != 387+1 || c.ResidentWeightBytes != c.WeightBytes+5096 {
		t.Fatalf("weights = %+v", c)
	}
}

func TestFitCapacity(t *testing.T) {
	c := EstimateCapacity(qwen05BBytes, qwen05B(), CPUOptions{Context: 2048, Parallel: 1})
	for _, tc := range []struct {
		name     string
		devices  int
		replicas int
		budget   uint64
		slots    int
		limited  string
	}{
		{"token bound", 1, 1, 8192, 4, "token positions"},
		{"memory bound", 1, 1, 1000, 1, "memory"},
		{"weights only", 1, 1, 500, 0, "memory"},
		{"unknown budget", 1, 1, 0, 4, "token positions (budget unknown)"},
		{"two devices", 2, 1, 1000, 2, "memory"},
		{"two replicas share", 1, 2, 8192, 4, "token positions"},
	} {
		ratios, budgets := evenSplit(tc.devices, tc.budget)
		slots, limited := FitCapacity(c, ratios, budgets, tc.replicas)
		if slots != tc.slots || limited != tc.limited {
			t.Errorf("%s: %d/%q, want %d/%q", tc.name, slots, limited, tc.slots, tc.limited)
		}
	}
	small := EstimateCapacity(qwen05BBytes, qwen05B(), CPUOptions{Context: 512, Parallel: 1})
	if slots, limited := FitCapacity(small, nil, []uint64{8192}, 1); slots != 16 || limited != "token positions" {
		t.Fatalf("512-window slots = %d/%q", slots, limited)
	}
	// A batched adapter request holds a private context per parallel slot;
	// those extra contexts consume the budget but are not requested slots.
	adapter := EstimateCapacity(qwen05BBytes, qwen05B(), CPUOptions{Context: 512, Parallel: 2, Batch: true,
		Adapters: []backend.LoRA{{Name: "tone", Path: "/missing"}}})
	if adapter.Contexts != 4 || adapter.Slots != 2 {
		t.Fatalf("adapter contexts = %+v", adapter)
	}
	if slots, limited := FitCapacity(adapter, nil, []uint64{1432}, 1); slots != 1 || limited != "memory" {
		t.Fatalf("adapter slots = %d/%q", slots, limited)
	}
}

// Heterogeneous devices: the split follows the planner's ratios, so the small
// card is not charged half the weights as an even split would.
func TestFitCapacityRatios(t *testing.T) {
	c := EstimateCapacity(qwen05BBytes, qwen05B(), CPUOptions{Context: 2048, Parallel: 1})
	even, _ := FitCapacity(c, []uint64{1, 1}, []uint64{3000, 450}, 1)
	byRoom, _ := FitCapacity(c, []uint64{3000 - 256, 450 - 256}, []uint64{3000, 450}, 1)
	if even != 0 || byRoom == 0 {
		t.Fatalf("even %d, by room %d", even, byRoom)
	}
	if _, limited := FitCapacity(c, []uint64{1}, []uint64{}, 1); limited != "token positions (budget unknown)" {
		t.Fatal(limited)
	}
}

func evenSplit(devices int, budget uint64) (ratios, budgets []uint64) {
	if budget == 0 {
		return nil, nil
	}
	for range devices {
		ratios = append(ratios, 1)
		budgets = append(budgets, budget)
	}
	return ratios, budgets
}

func TestSuggestSlots(t *testing.T) {
	for _, tc := range []struct{ slots, p, s, x int }{
		{0, 0, 0, 0}, {1, 1, 0, 0}, {4, 4, 0, 0}, {5, 4, 1, 0},
		{13, 4, 8, 1}, {20, 4, 8, 8}, {64, 4, 8, 8},
	} {
		p, s, x := SuggestSlots(tc.slots)
		if p != tc.p || s != tc.s || x != tc.x {
			t.Errorf("SuggestSlots(%d) = %d,%d,%d", tc.slots, p, s, x)
		}
	}
}

func TestValidateCapacityLimits(t *testing.T) {
	if err := ValidateCapacity(2048, 4, 0, 0, 0); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		context, parallel, sessions, prefix, extra int
		want                                       string
	}{
		{8192, 4, 0, 0, 0, "32768"},
		{2048, 0, 0, 0, 0, "parallel"},
		{2048, 1, 9, 0, 0, "sessions"},
		{2048, 1, 0, 9, 0, "prefix"},
		{4096, 2, 0, 0, 1, "12288"},
		{100, 1, 0, 0, 0, "context"},
	} {
		err := ValidateCapacity(tc.context, tc.parallel, tc.sessions, tc.prefix, tc.extra)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%+v: %v", tc, err)
		}
	}
}
