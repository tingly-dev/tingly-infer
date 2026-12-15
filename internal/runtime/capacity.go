package runtime

import (
	"fmt"
	"os"

	"github.com/tingly-dev/tingly-infer/internal/model"
)

// MaxTokenPositions is the per-model KV position budget shared by option
// resolution and preflight planning. Every context the instance allocates
// consumes Context positions from the same 8192-position budget.
const MaxTokenPositions = 8192

// MaxCapacitySlots bounds a legal decomposition: parallel ≤ 4, sessions ≤ 8
// and prefix slots ≤ 8.
const MaxCapacitySlots = 4 + 8 + 8

// WorkspaceMiB is the per-context compute allowance charged to every device.
// It is an initial admission guess, not a measurement of ggml scratch memory.
const WorkspaceMiB = 256

// CapacityEstimate is the admission arithmetic for one text instance before it
// is spread over devices. Byte fields are the exact inputs; the MiB fields are
// the rounded amounts placement, Metal planning and Status charge.
type CapacityEstimate struct {
	Context             int    `json:"context"`
	FileBytes           uint64 `json:"file_bytes"`
	WeightBytes         uint64 `json:"weight_bytes"`
	ProjectorBytes      uint64 `json:"projector_bytes"`
	AdapterBytes        uint64 `json:"adapter_bytes"`
	ResidentWeightBytes uint64 `json:"resident_weight_bytes"`
	KVBytesPerToken     uint64 `json:"kv_bytes_per_token"`
	KVBytesPerSlot      uint64 `json:"kv_bytes_per_slot"`
	Slots               int    `json:"slots"`
	Contexts            int    `json:"contexts"`
	KVBytes             uint64 `json:"kv_bytes"`
	WorkspaceBytes      uint64 `json:"workspace_bytes"`
	TotalBytes          uint64 `json:"total_bytes"`
	WeightsMiB          uint64 `json:"weights_mib"`
	KVMiBPerSlot        uint64 `json:"kv_mib_per_slot"`
	KVMiB               uint64 `json:"kv_mib"`
	WorkspaceMiB        uint64 `json:"workspace_mib"`
	TotalMiB            uint64 `json:"total_mib"`
}

// ValidateCapacity applies the per-model limits shared by option resolution
// and preflight planning. extra counts KV contexts beyond
// parallel+sessions+prefix slots, such as the private contexts batched adapter
// requests allocate.
func ValidateCapacity(context, parallel, sessions, prefixSlots, extra int) error {
	positions := parallel + sessions + prefixSlots + extra
	switch {
	case parallel < 1 || parallel > 4:
		return fmt.Errorf("parallel must be 1..4")
	case context < 128 || context > 8192:
		return fmt.Errorf("context must be 128..8192")
	case sessions < 0 || sessions > 8:
		return fmt.Errorf("sessions must be 0..8")
	case prefixSlots < 0 || prefixSlots > 8:
		return fmt.Errorf("prefix cache requires 1..8 slots and a minimum below the context window")
	case positions*context > MaxTokenPositions:
		return fmt.Errorf("per-model capacity %d exceeds %d token positions", positions*context, MaxTokenPositions)
	}
	return nil
}

// EstimateCapacity applies the same formulas as placement, Metal planning and
// Status.KV: the checkpoint file after partial offload plus projector and
// adapter files, KV at the configured ggml block size over a 256-token padded
// window, and a workspace per context. Adapter paths are stat'd; a missing
// file contributes nothing, which the loader reports separately.
func EstimateCapacity(fileBytes uint64, spec model.Spec, o CPUOptions) CapacityEstimate {
	context := o.Context
	if context <= 0 {
		context = model.DefaultContext
	}
	slots := o.Parallel + o.Sessions + o.PrefixSlots
	if slots == 0 {
		slots = 1
	}
	contexts := slots
	if o.Batch && len(o.Adapters) > 0 {
		// A batched adapter request holds a private context next to the
		// shared batch context, matching options.normalized.
		contexts += o.Parallel
	}
	weightBytes := fileBytes
	if o.GPULayers > 0 && spec.KV.Blocks > 0 && uint64(o.GPULayers) < spec.KV.Blocks {
		// Partial offload: approximate repeating layers with 20 percent slack.
		weightBytes = min(weightBytes, (weightBytes*6*uint64(o.GPULayers)+5*spec.KV.Blocks-1)/(5*spec.KV.Blocks))
	}
	var projectorBytes, adapterBytes uint64
	if spec.Projector.Size > 0 {
		projectorBytes = uint64(spec.Projector.Size)
	}
	for _, a := range o.Adapters {
		if st, err := os.Stat(a.Path); err == nil && st.Mode().IsRegular() && st.Size() > 0 {
			adapterBytes += uint64(st.Size())
		}
	}
	resident := weightBytes + projectorBytes + adapterBytes

	// weightsMiB mirrors the historic placement estimate: round the checkpoint
	// first, then apply partial offload, then add projector and adapters whole.
	weightsMiB := mib(fileBytes)
	if o.GPULayers > 0 && spec.KV.Blocks > 0 && uint64(o.GPULayers) < spec.KV.Blocks {
		weightsMiB = min(weightsMiB, (weightsMiB*6*uint64(o.GPULayers)+5*spec.KV.Blocks-1)/(5*spec.KV.Blocks))
	}
	weightsMiB += mib(projectorBytes + adapterBytes)

	perToken := spec.KV.BytesPerToken(o.KVType)
	perSlotBytes := uint64((context+255)&^255) * perToken
	perSlotMiB := mib(perSlotBytes)
	kvBytes := perSlotBytes * uint64(contexts)
	workspaceBytes := uint64(WorkspaceMiB) << 20 * uint64(contexts)
	return CapacityEstimate{
		Context:             context,
		FileBytes:           fileBytes,
		WeightBytes:         weightBytes,
		ProjectorBytes:      projectorBytes,
		AdapterBytes:        adapterBytes,
		ResidentWeightBytes: resident,
		KVBytesPerToken:     perToken,
		KVBytesPerSlot:      perSlotBytes,
		Slots:               slots,
		Contexts:            contexts,
		KVBytes:             kvBytes,
		WorkspaceBytes:      workspaceBytes,
		TotalBytes:          resident + kvBytes + workspaceBytes,
		WeightsMiB:          weightsMiB,
		KVMiBPerSlot:        perSlotMiB,
		KVMiB:               perSlotMiB * uint64(contexts),
		WorkspaceMiB:        WorkspaceMiB * uint64(contexts),
		TotalMiB:            weightsMiB + perSlotMiB*uint64(contexts) + WorkspaceMiB*uint64(contexts),
	}
}

// FitCapacity reports how many full-window contexts fit one device budget when
// the instance is spread over devices and replicas share each device's budget.
// Private contexts beyond parallel+sessions+prefix slots (batched adapter
// requests) are held constant: they consume the budget without counting as
// requested contexts. limited is "token positions" when the 8192-position
// budget is the binding constraint, "memory" when the budget is, and "token
// positions (budget unknown)" when budgetMiB is zero.
func FitCapacity(c CapacityEstimate, devices, replicas int, budgetMiB uint64) (slots int, limited string) {
	if devices < 1 {
		devices = 1
	}
	if replicas < 1 {
		replicas = 1
	}
	extras := max(c.Contexts-c.Slots, 0)
	tokenSlots := MaxTokenPositions/c.Context - extras
	if budgetMiB == 0 {
		return min(max(tokenSlots, 0), MaxCapacitySlots), "token positions (budget unknown)"
	}
	// Layer split divides sizes, while every device keeps a full workspace per
	// context, matching demand.share and the VRAM ledger.
	weights := ceilDiv(c.WeightsMiB, uint64(devices))
	perContext := ceilDiv(c.KVMiBPerSlot, uint64(devices)) + WorkspaceMiB
	shared := uint64(replicas) * weights
	if shared >= budgetMiB {
		return 0, "memory"
	}
	contexts := int((budgetMiB - shared) / (uint64(replicas) * perContext))
	if contexts <= extras {
		return 0, "memory"
	}
	memorySlots := contexts - extras
	if memorySlots < tokenSlots {
		return min(memorySlots, MaxCapacitySlots), "memory"
	}
	return min(max(tokenSlots, 0), MaxCapacitySlots), "token positions"
}

// SuggestSlots decomposes a context count into the configuration that keeps
// the most requests concurrent: parallel first, then sessions, then prefix
// slots, each within its limit.
func SuggestSlots(slots int) (parallel, sessions, prefixSlots int) {
	slots = min(max(slots, 0), MaxCapacitySlots)
	parallel = min(slots, 4)
	sessions = min(slots-parallel, 8)
	prefixSlots = min(slots-parallel-sessions, 8)
	return parallel, sessions, prefixSlots
}

func ceilDiv(n, d uint64) uint64 {
	if d == 0 {
		return 0
	}
	return (n + d - 1) / d
}

func mib(bytes uint64) uint64 { return (bytes + 1<<20 - 1) >> 20 }
