package runtime

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// DevicePlacement compares the admission estimate with GGML free memory
// observed around loading. Measured is FreeBefore-FreeAfter and only covers
// weights and contexts created during load, not KV created on demand.
type DevicePlacement struct {
	ID            string `json:"id,omitempty"` // stable device ID
	Name          string `json:"name"`
	EstimatedMiB  uint64 `json:"estimated_mib"`
	FreeBeforeMiB uint64 `json:"free_before_mib"`
	FreeAfterMiB  uint64 `json:"free_after_mib"`
	MeasuredMiB   uint64 `json:"measured_mib"`
	TotalMiB      uint64 `json:"total_mib"`
}

// PlacementStatus records how one llama GPU instance was placed.
type PlacementStatus struct {
	Auto bool `json:"auto"`
	// Level is the automatic fit tier: device, multi-device or offload.
	Level         string `json:"level,omitempty"`
	OffloadLayers int    `json:"offload_layers,omitempty"`
	SplitMode     string `json:"split_mode,omitempty"`
	Split         string `json:"split,omitempty"`
	// Reason explains the automatic split-mode choice or why a requested
	// row or tensor split fell back to layer.
	Reason  string            `json:"reason,omitempty"`
	Devices []DevicePlacement `json:"devices"`
}

// estimateDemand is the planner demand for the resolved options. With an
// explicit partial offload the checkpoint is already scaled to its layers;
// with -1 the planner may scale it itself.
func estimateDemand(fileBytes uint64, spec model.Spec, o CPUOptions) placement.Demand {
	var blocks uint64
	if o.OffloadLayers == -1 {
		blocks = spec.KV.Blocks
	}
	return Demand(EstimateCapacity(fileBytes, spec, o), blocks)
}

// partialWeightBytes is the checkpoint share an offload of o.OffloadLayers
// keeps on devices, or zero to charge the whole file. With a tensor table it
// is the exact device weight of any offload (-1 or N), which leaves token
// embeddings on the host; otherwise only a partial offload is scaled. The
// device ledger charges it instead of the whole file.
func partialWeightBytes(path string, spec model.Spec, o CPUOptions) uint64 {
	if exactWeights(spec) && (o.OffloadLayers == -1 || o.OffloadLayers > 0) {
		return EstimateCapacity(0, spec, CPUOptions{OffloadLayers: o.OffloadLayers}).WeightBytes
	}
	if o.OffloadLayers <= 0 || spec.KV.Blocks == 0 || uint64(o.OffloadLayers) >= spec.KV.Blocks {
		return 0
	}
	st, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return EstimateCapacity(uint64(st.Size()), spec, CPUOptions{OffloadLayers: o.OffloadLayers}).WeightBytes
}

// deviceShares is each of n devices' estimate when every layer of d is
// offloaded with llama.cpp tensor_split ratios (nil or a mismatched length
// splits evenly), including a full workspace per device. One device holds
// d.Total().
func deviceShares(d placement.Demand, ratios []float32, n int) []uint64 {
	if n <= 1 {
		return []uint64{d.Total()}
	}
	weights := make([]uint64, n)
	for i := range weights {
		weights[i] = 1
		if len(ratios) == n {
			weights[i] = uint64(float64(ratios[i])*1e6 + 0.5)
		}
	}
	return d.SplitShares(weights)
}

// ErrNoPlacement reports that no allowed device group can hold an automatic
// placement now, but evicting idle models on Devices could help. It wraps
// ErrBusy so that the Manager may evict an idle GPU model. Fallback is true
// when a lower tier (partial offload or CPU) fits without eviction; the
// Manager uses it once no idle victim is left.
type ErrNoPlacement struct {
	Required, Available uint64
	Backend             string
	Devices             []string // candidates; evicting elsewhere cannot help
	Fallback            bool
}

func (e *ErrNoPlacement) Error() string {
	return fmt.Sprintf("%s: automatic placement needs %d MiB, largest %s group offers %d MiB", scheduler.ErrBusy, e.Required, e.Backend, e.Available)
}
func (e *ErrNoPlacement) Unwrap() error { return scheduler.ErrBusy }

// autoPlacement reports whether the Manager should choose devices itself.
// Explicit devices, CPU loads and the Metal planner always take precedence.
func autoPlacement(o CPUOptions) bool {
	return o.backendName() == "llama" && o.Devices == "" && o.OffloadLayers != 0 && o.OffloadLayers != metal.Auto
}

// rooms converts a driver snapshot to planner rooms, applying the driver
// margin, the allow-list and the device ledger. One card enumerated by two
// backends (CUDA0 and Vulkan0 with one PCI bus id) is offered once, under
// the vendor backend, and the ledger is read by its stable ID.
func rooms(gpus []llamacpp.Device, allowed []string, budget *memory.DeviceBudget) []placement.Room {
	var candidates []llamacpp.Device
	for _, g := range gpus {
		if len(allowed) == 0 || slices.Contains(allowed, g.Name) {
			candidates = append(candidates, g)
		}
	}
	var out []placement.Room
	for _, g := range llamacpp.Unique(candidates) {
		r := placement.Usable(placement.Device{ID: g.ID, Name: g.Name, Backend: g.Backend, Description: g.Description, FreeBytes: g.FreeBytes, TotalBytes: g.TotalBytes})
		if budget != nil {
			ref := memory.DeviceRef{ID: g.ID, Name: g.Name}
			r.FreeMiB = min(r.FreeMiB, budget.Remaining(ref))
			r.CapMiB = min(r.CapMiB, budget.DeviceLimit(ref))
		}
		out = append(out, r)
	}
	return out
}

// place resolves Devices, Split, SplitMode and, for -1, OffloadLayers from
// current free memory using the shared planner: one device, several devices
// of one backend, partial offload, then CPU. links are the known device
// interconnects the split-mode rules weigh. degrade skips eviction and takes
// the best tier that fits now. It returns the chosen placement for Status.
func place(gpus []llamacpp.Device, links []placement.Link, allowed, avoid []string, fileBytes uint64, spec model.Spec, o CPUOptions, degrade bool) (CPUOptions, placement.Placement, error) {
	d := estimateDemand(fileBytes, spec, o)
	policy := placement.Policy{Avoid: avoid, NoEvict: degrade, SplitMode: o.SplitMode, Links: links,
		NoTensor: placement.TensorSupport(spec.Architecture, spec.Hadamard)}
	if o.OffloadLayers != -1 {
		// An explicit layer count fixes the depth: choose devices only.
		policy.MaxLevel = placement.LevelMultiDevice
	}
	p, err := placement.Plan(rooms(gpus, allowed, o.DeviceBudget), d, policy)
	if err != nil {
		var nr *placement.NoRoom
		if errors.As(err, &nr) {
			return o, p, &ErrNoPlacement{Required: nr.Required, Available: nr.Available, Backend: nr.Backend, Devices: nr.Devices, Fallback: nr.Fallback}
		}
		return o, p, err
	}
	if p.Level == placement.LevelOffload && p.OffloadLayers <= 0 {
		// Without a layer count llama.cpp cannot be told how deep to
		// offload; run on the CPU rather than overfill the device.
		p = placement.Placement{Level: placement.LevelCPU, Partition: placement.Partition{Kind: "none"}, HostMiB: d.LayerMiB + d.FixedMiB + d.KVMiB}
	}
	switch p.Level {
	case placement.LevelCPU:
		o.OffloadLayers, o.Devices, o.Split, o.SplitMode = 0, "", "", ""
		return o, p, nil
	case placement.LevelOffload:
		o.OffloadLayers = p.OffloadLayers
	}
	o.Devices = strings.Join(p.Partition.Devices, ",")
	o.Split = ""
	o.SplitMode = ""
	if len(p.Partition.Devices) > 1 {
		o.SplitMode = p.Partition.Kind
	}
	if len(p.Partition.Ratios) > 1 {
		parts := make([]string, len(p.Partition.Ratios))
		for i, r := range p.Partition.Ratios {
			parts[i] = strconv.FormatUint(r, 10)
		}
		o.Split = strings.Join(parts, ",")
	}
	return o, p, nil
}

// appliedSplit records the split mode the engine actually used when it
// differs from the request (row on a backend without a split buffer).
func appliedSplit(p *PlacementStatus, applied string) {
	if p == nil || applied == "" || applied == p.SplitMode {
		return
	}
	if p.Reason == "" {
		p.Reason = fmt.Sprintf("%s split is not available on these devices; llama.cpp splits %s", p.SplitMode, applied)
	}
	p.SplitMode = applied
}

// placementStatus combines the estimate for the resolved options with the
// driver snapshots taken by the backend. It returns nil for CPU loads.
func placementStatus(path string, spec model.Spec, o CPUOptions, mem []backend.DeviceMemory) *PlacementStatus {
	if len(mem) == 0 {
		return nil
	}
	p := &PlacementStatus{SplitMode: o.backendSplitMode(), Split: o.Split, OffloadLayers: o.OffloadLayers}
	if len(mem) > 1 && p.SplitMode == "" {
		p.SplitMode = placement.SplitLayer
	}
	var size uint64
	if st, err := os.Stat(path); err == nil {
		size = uint64(st.Size())
	}
	d := estimateDemand(size, spec, o)
	ratios, err := llamacpp.LayerRatios(o.Devices, o.Split, o.OffloadLayers)
	if err != nil || len(ratios) != len(mem) {
		ratios = nil
	}
	shares := deviceShares(d, ratios, len(mem))
	for i, m := range mem {
		p.Devices = append(p.Devices, DevicePlacement{
			ID: m.ID, Name: m.Name, EstimatedMiB: shares[i], TotalMiB: m.TotalBytes >> 20,
			FreeBeforeMiB: m.FreeBefore >> 20, FreeAfterMiB: m.FreeAfter >> 20,
			MeasuredMiB: (m.FreeBefore - min(m.FreeAfter, m.FreeBefore)) >> 20,
		})
	}
	return p
}
