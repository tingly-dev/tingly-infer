package runtime

import (
	"fmt"
	"os"
	"slices"

	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
)

// MaxTokenPositions is the per-model KV position budget shared by option
// resolution and preflight planning. Every context the instance allocates
// consumes Context positions from the same 8192-position budget.
const MaxTokenPositions = 8192

// MaxCapacitySlots bounds a legal decomposition: parallel ≤ 4, sessions ≤ 8
// and prefix slots ≤ 8.
const MaxCapacitySlots = 4 + 8 + 8

// WorkspaceMiB is the minimum per-context compute allowance charged to every
// device. ComputeMiB raises it for models whose tensor table shows a larger
// compute buffer. Both are admission estimates, not measurements of ggml
// scratch memory; Status compares them with measured_mib.
const WorkspaceMiB = 256

// ComputeUbatch is the micro-batch the compute-buffer estimate assumes:
// llama.cpp's default n_ubatch, above the 256 tokens a text context uses, so
// batched contexts stay covered.
const ComputeUbatch = 512

// ComputeMiB estimates one llama.cpp context's compute buffer from the tensor
// table: F32 activations of one micro-batch through the widest graph nodes,
// 4 B x ubatch x (n_vocab + 4 n_embd + 2 n_ff). The logits row (n_vocab)
// dominates for small models. It assumes flash attention, which b13865
// enables automatically on GPU backends, so the KQ score matrix is not
// counted. It never returns less than WorkspaceMiB; without a tensor table
// it returns WorkspaceMiB.
func ComputeMiB(w *model.Weights, context int) uint64 {
	if w == nil || w.Vocab == 0 || w.Embd == 0 {
		return WorkspaceMiB
	}
	ub := uint64(min(max(context, 1), ComputeUbatch))
	return max(WorkspaceMiB, mib(4*ub*(w.Vocab+4*w.Embd+2*w.FeedForward)))
}

// exactWeights reports whether spec's tensor table matches its layer count,
// so EstimateCapacity can size weights per layer.
func exactWeights(spec model.Spec) bool {
	w := spec.Weights
	return w != nil && len(w.Blocks) > 0 && (spec.KV.Blocks == 0 || uint64(len(w.Blocks)) == spec.KV.Blocks)
}

// CapacityEstimate is the admission arithmetic for one text instance before it
// is spread over devices. Byte fields are the exact inputs; the MiB fields are
// the rounded amounts placement, Metal planning and Status charge.
type CapacityEstimate struct {
	Context   int    `json:"context"`
	FileBytes uint64 `json:"file_bytes"`
	// WeightBytes is the checkpoint weight a device load places on devices:
	// with a tensor table, the output layer and the offloaded repeating
	// layers (token embeddings stay on the host); otherwise the file size
	// after the 20 percent slack partial-offload approximation.
	WeightBytes uint64 `json:"weight_bytes"`
	// HostWeightBytes is the checkpoint weight left in host memory, known
	// only with a tensor table: embeddings plus layers not offloaded.
	HostWeightBytes uint64 `json:"host_weight_bytes,omitempty"`
	// WeightSource is "tensors" when sized from the GGUF tensor table and
	// "file" when estimated from the file size.
	WeightSource        string `json:"weight_source"`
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
	// WorkspaceMiBPerContext is ComputeMiB for this model and context.
	WorkspaceMiBPerContext uint64 `json:"workspace_mib_per_context"`
	TotalMiB               uint64 `json:"total_mib"`
	// KVHost is set when the KV cache stays in host memory (KVPlacement
	// host with device offload): the KV counts in TotalBytes but not in
	// TotalMiB or any device's share.
	KVHost bool `json:"kv_host,omitempty"`

	weights       *model.Weights // exact per-layer sizes, nil for "file"
	offloadLayers int            // the n_gpu_layers WeightBytes covers; <0 all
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
	weightBytes, hostBytes, source := fileBytes, uint64(0), "file"
	partial := o.OffloadLayers > 0 && spec.KV.Blocks > 0 && uint64(o.OffloadLayers) < spec.KV.Blocks
	var weights *model.Weights
	if exactWeights(spec) && o.OffloadLayers != 0 {
		weights, source = spec.Weights, "tensors"
		weightBytes = weights.DeviceBytes()
		if o.OffloadLayers > 0 {
			weightBytes = weights.LayeredBytes(o.OffloadLayers)
		}
		hostBytes = weights.Embedding + weights.DeviceBytes() - weightBytes
	} else if partial {
		// Partial offload: approximate repeating layers with 20 percent slack.
		weightBytes = min(weightBytes, (weightBytes*6*uint64(o.OffloadLayers)+5*spec.KV.Blocks-1)/(5*spec.KV.Blocks))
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
	resident := weightBytes + hostBytes + projectorBytes + adapterBytes

	// weightsMiB mirrors the historic placement estimate: round the checkpoint
	// first, then apply partial offload, then add projector and adapters whole.
	weightsMiB := mib(fileBytes)
	if weights != nil {
		weightsMiB = mib(weightBytes)
	} else if partial {
		weightsMiB = min(weightsMiB, (weightsMiB*6*uint64(o.OffloadLayers)+5*spec.KV.Blocks-1)/(5*spec.KV.Blocks))
	}
	weightsMiB += mib(projectorBytes + adapterBytes)

	perToken := spec.KV.BytesPerToken(o.KVType)
	perSlotBytes := uint64((context+255)&^255) * perToken
	perSlotMiB := mib(perSlotBytes)
	kvBytes := perSlotBytes * uint64(contexts)
	workspace := ComputeMiB(spec.Weights, context)
	if spec.Weights != nil && !exactWeights(spec) {
		workspace = WorkspaceMiB
	}
	workspaceBytes := workspace << 20 * uint64(contexts)
	kvHost := o.KVPlacement == KVPlacementHost && (o.OffloadLayers == -1 || o.OffloadLayers > 0)
	deviceKV := perSlotMiB * uint64(contexts)
	if kvHost {
		deviceKV = 0
	}
	return CapacityEstimate{
		KVHost:                 kvHost,
		HostWeightBytes:        hostBytes,
		WeightSource:           source,
		WorkspaceMiBPerContext: workspace,
		weights:                weights,
		offloadLayers:          o.OffloadLayers,
		Context:                context,
		FileBytes:              fileBytes,
		WeightBytes:            weightBytes,
		ProjectorBytes:         projectorBytes,
		AdapterBytes:           adapterBytes,
		ResidentWeightBytes:    resident,
		KVBytesPerToken:        perToken,
		KVBytesPerSlot:         perSlotBytes,
		Slots:                  slots,
		Contexts:               contexts,
		KVBytes:                kvBytes,
		WorkspaceBytes:         workspaceBytes,
		TotalBytes:             resident + kvBytes + workspaceBytes,
		WeightsMiB:             weightsMiB,
		KVMiBPerSlot:           perSlotMiB,
		KVMiB:                  perSlotMiB * uint64(contexts),
		WorkspaceMiB:           workspace * uint64(contexts),
		TotalMiB:               weightsMiB + deviceKV + workspace*uint64(contexts),
	}
}

// FitCapacity reports how many full-window contexts fit when one instance is
// split over devices by ratios (the layer weights the placement planner
// returns; empty means one device) and replicas share each device's budget.
// budgets holds one usable MiB figure per device; empty means unknown. Private
// contexts beyond parallel+sessions+prefix slots (batched adapter requests)
// are held constant: they consume the budget without counting as requested
// contexts. limited is "token positions" when the 8192-position budget is the
// binding constraint, "memory" when a device budget is, and "token positions
// (budget unknown)" when budgets is empty.
func FitCapacity(c CapacityEstimate, ratios []uint64, budgets []uint64, replicas int) (slots int, limited string) {
	if replicas < 1 {
		replicas = 1
	}
	extras := max(c.Contexts-c.Slots, 0)
	tokenSlots := MaxTokenPositions/c.Context - extras
	if len(budgets) == 0 {
		return min(max(tokenSlots, 0), MaxCapacitySlots), "token positions (budget unknown)"
	}
	if len(ratios) == 0 {
		ratios = []uint64{1}
	}
	var sum uint64
	for _, r := range ratios {
		sum += r
	}
	weights, kvShare := DeviceParts(c, ratios)
	contexts := -1
	for i := range ratios {
		budget := budgets[min(i, len(budgets)-1)]
		// Layer split divides sizes, while every device keeps a full
		// workspace per context, matching the planner and the device ledger.
		perContext := uint64(float64(c.KVMiBPerSlot)*kvShare[i]+0.999999) + c.WorkspacePerContext()
		shared := uint64(replicas) * weights[i]
		if shared >= budget {
			return 0, "memory"
		}
		n := int((budget - shared) / (uint64(replicas) * perContext))
		if contexts < 0 || n < contexts {
			contexts = n
		}
	}
	if contexts <= extras {
		return 0, "memory"
	}
	memorySlots := contexts - extras
	if memorySlots < tokenSlots {
		return min(memorySlots, MaxCapacitySlots), "memory"
	}
	return min(max(tokenSlots, 0), MaxCapacitySlots), "token positions"
}

// WorkspacePerContext is the compute allowance charged per context on every
// device.
func (c CapacityEstimate) WorkspacePerContext() uint64 {
	if c.WorkspaceMiBPerContext == 0 {
		return WorkspaceMiB
	}
	return c.WorkspaceMiBPerContext
}

// DeviceParts splits an estimate's weights (MiB, projector and adapters
// included) and KV (as a fraction per device) over a layer split. With a
// tensor table it follows llama.cpp's layer assignment; otherwise sizes
// divide by ratio.
func DeviceParts(c CapacityEstimate, ratios []uint64) (weights []uint64, kv []float64) {
	var sum uint64
	for _, r := range ratios {
		sum += r
	}
	fixed := mib(c.ProjectorBytes + c.AdapterBytes)
	weights, kv = make([]uint64, len(ratios)), make([]float64, len(ratios))
	if c.weights != nil {
		d := Demand(c, 0)
		layers := d.Layers + 1
		w := placement.Demand{BlockBytes: d.BlockBytes, OutputBytes: d.OutputBytes, Layers: d.Layers}.DeviceMiB(layers, ratios)
		one := placement.Demand{BlockBytes: d.BlockBytes, OutputBytes: d.OutputBytes, Layers: d.Layers, KVMiB: 1 << 20}.DeviceMiB(layers, ratios)
		// A fixed partial depth keeps only d.Layers of the blocks, so
		// their KV is that share of the whole model's per-slot KV.
		scale := float64(d.Layers) / float64(len(c.weights.Blocks))
		for i := range ratios {
			weights[i] = w[i] + ceilDiv(fixed*ratios[i], sum)
			kv[i] = float64(one[i]-w[i]) / float64(1<<20) * scale
		}
	} else {
		for i, r := range ratios {
			weights[i] = ceilDiv(c.WeightsMiB*r, sum)
			kv[i] = float64(r) / float64(sum)
		}
	}
	if c.KVHost {
		clear(kv)
	}
	return weights, kv
}

// Demand converts an estimate to the device planner's demand. blocks is the
// repeating layer count, passed when the planner may choose the offload depth
// (OffloadLayers -1) and zero when the depth is fixed or unknown. With a
// tensor table the demand carries exact per-layer sizes; a fixed partial
// depth n keeps only the output layer and the last n-1 repeating layers (and
// their KV), so a full placement of the demand is exactly that offload.
func Demand(c CapacityEstimate, blocks uint64) placement.Demand {
	d := layerDemand(c, blocks)
	if c.KVHost {
		d.HostMiB += d.KVMiB
		d.KVMiB = 0
	}
	return d
}

// layerDemand is Demand with the KV on the devices.
func layerDemand(c CapacityEstimate, blocks uint64) placement.Demand {
	fixed := mib(c.ProjectorBytes + c.AdapterBytes)
	if w := c.weights; w != nil {
		all := w.BlockBytes()
		n := len(all) + 1
		if c.offloadLayers > 0 {
			n = min(c.offloadLayers, n)
		}
		keep := all[len(all)-(n-1):]
		kv := c.KVMiB
		if n-1 < len(all) {
			kv = ceilDiv(c.KVMiB*uint64(n-1), uint64(len(all)))
		}
		return placement.Demand{
			LayerMiB: c.WeightsMiB - min(fixed, c.WeightsMiB), FixedMiB: fixed,
			KVMiB: kv, WorkspaceMiB: c.WorkspaceMiB, Layers: len(keep),
			BlockBytes: keep, OutputBytes: w.OutputBytes(), HostMiB: mib(c.HostWeightBytes),
		}
	}
	return placement.Demand{
		LayerMiB: c.WeightsMiB - min(fixed, c.WeightsMiB), FixedMiB: fixed,
		KVMiB: c.KVMiB, WorkspaceMiB: c.WorkspaceMiB, Layers: int(blocks),
	}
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

// WithHostExperts is c with the routed experts of blocks kept in host
// memory (CPU experts, the expert tier): they leave the device weights,
// and so every device's share, and join the host weights. With a tensor
// table only blocks the offload puts on devices count; without one (or
// with nil blocks, for generic CPU tensor overrides) hostBytes, the rules'
// total, leaves the file-size weights.
func (c CapacityEstimate) WithHostExperts(blocks []int, hostBytes uint64) CapacityEstimate {
	moved := hostBytes
	if w := c.weights; w != nil && blocks != nil {
		n := len(w.Blocks)
		first := 0 // first offloaded block
		if c.offloadLayers > 0 {
			first = n - min(max(c.offloadLayers-1, 0), n)
		}
		clone := *w
		clone.Blocks = slices.Clone(w.Blocks)
		moved = 0
		for _, b := range blocks {
			if b >= first && b < n {
				moved += clone.Blocks[b].Experts
				clone.Blocks[b].Experts = 0
			}
		}
		c.weights = &clone
	}
	moved = min(moved, c.WeightBytes)
	if moved == 0 {
		return c
	}
	before := c.WeightsMiB
	c.WeightBytes -= moved
	c.HostWeightBytes += moved
	if c.weights != nil {
		c.WeightsMiB = mib(c.WeightBytes) + mib(c.ProjectorBytes+c.AdapterBytes)
	} else {
		c.WeightsMiB -= min(mib(moved), c.WeightsMiB)
	}
	c.TotalMiB -= min(before-c.WeightsMiB, c.TotalMiB)
	return c
}

// HostTensorBytes is what explicit tensor rules (CPUExperts,
// TensorOverrides to the CPU) keep in host memory, from the checkpoint's
// tensor table; zero without rules or when the table cannot be read.
func HostTensorBytes(path string, o CPUOptions) uint64 {
	plan, err := planTensors(path, o)
	if err != nil {
		return 0
	}
	return plan.HostBytes
}
