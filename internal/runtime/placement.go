package runtime

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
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
	Reason string `json:"reason,omitempty"`
	// HostMiB estimates weights kept in host memory by partial offload, CPU
	// experts or CPU tensor overrides; CPUExperts is the resolved
	// CPUOptions.CPUExperts (-1 every expert).
	HostMiB    uint64 `json:"host_mib,omitempty"`
	CPUExperts int    `json:"cpu_experts,omitempty"`
	// KVPlacement is "host" when the KV cache stays in host memory; KVMiB
	// is then its estimate, counted in HostMiB as well.
	KVPlacement string            `json:"kv_placement,omitempty"`
	KVMiB       uint64            `json:"kv_mib,omitempty"`
	Devices     []DevicePlacement `json:"devices"`
}

// estimateDemand is the planner demand for the resolved options. With an
// explicit partial offload the checkpoint is already scaled to its layers;
// with -1 the planner may scale it itself.
// A host KV cache (KVPlacement host) moves the KV share off the devices.
func estimateDemand(fileBytes uint64, spec model.Spec, o CPUOptions) placement.Demand {
	var blocks uint64
	if o.OffloadLayers == -1 {
		blocks = spec.KV.Blocks
	}
	return Demand(EstimateCapacity(fileBytes, spec, o), blocks)
}

// partialWeightBytes is the checkpoint share kept on devices, or zero to
// charge the whole file. With a tensor table it is the exact device weight
// of any offload (-1 or N), which leaves token embeddings on the host;
// otherwise only a partial offload is scaled. CPU experts and CPU tensor
// overrides are subtracted (for a file-size partial offload this overcounts
// the host part of tensors in already-CPU layers). The device ledger charges
// it instead of the whole file.
func partialWeightBytes(path string, spec model.Spec, o CPUOptions) uint64 {
	var host uint64
	if o.CPUExperts != 0 || len(o.TensorOverrides) > 0 {
		if plan, err := planTensors(path, o); err == nil {
			host = plan.HostBytes
		}
	}
	var device uint64
	switch partial := o.OffloadLayers > 0 && spec.KV.Blocks > 0 && uint64(o.OffloadLayers) < spec.KV.Blocks; {
	case exactWeights(spec) && (o.OffloadLayers == -1 || o.OffloadLayers > 0):
		device = EstimateCapacity(0, spec, CPUOptions{OffloadLayers: o.OffloadLayers}).WeightBytes
	case partial || host > 0:
		st, err := os.Stat(path)
		if err != nil {
			return 0
		}
		device = uint64(st.Size())
		if partial {
			device = EstimateCapacity(device, spec, CPUOptions{OffloadLayers: o.OffloadLayers}).WeightBytes
		}
	default:
		return 0
	}
	if host == 0 {
		return device
	}
	return max(device-min(host, device), 1)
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
	// Devices come from the llama.cpp library or a simulated machine; without
	// either there is nothing to enumerate.
	return o.backendName() == "llama" && (o.Library != "" || o.VDevice != "") &&
		o.Devices == "" && o.OffloadLayers != 0 && o.OffloadLayers != metal.Auto
}

// placesAlone reports whether a model opened without a Manager resolves
// automatic placement: llama on real devices (a library) or a simulated
// machine, layers offloaded without explicit devices (the Manager places
// the same cases).
func placesAlone(o CPUOptions) bool {
	return autoPlacement(o)
}

// Device enumeration and link probes for placeAlone; tests replace them.
var (
	aloneDevices = llamacpp.Devices
	aloneNVLinks = placement.ProbeNVLinks
)

// placeAlone resolves automatic placement for one model with the Manager's
// planner on current free memory, restricted to o.AutoDevices when set. It
// takes the best tier that fits now (there is nothing to evict).
func placeAlone(path string, spec model.Spec, opts CPUOptions) (CPUOptions, *placement.Placement, error) {
	o, err := opts.resolve(spec)
	if err != nil {
		return opts, nil, err
	}
	st, err := os.Stat(path)
	if err != nil {
		return opts, nil, err
	}
	list := aloneDevices
	var sim *vdevice.Sim
	switch {
	case o.VDevice != "":
		if sim, err = vdev.Shared(o.VDevice); err != nil {
			return opts, nil, err
		}
		list = vdev.LlamaDevices(sim, "")
	case o.Isolation != nil:
		// Keep llama.cpp out of the host when the instance is isolated.
		list = func(lib string) ([]llamacpp.Device, error) { return probeDevices(lib, o.Isolation) }
	}
	gpus, err := list(o.Library)
	if err != nil {
		return opts, nil, err
	}
	var links []placement.Link
	if o.SplitMode == placement.SplitAuto && len(gpus) > 1 {
		switch {
		case sim != nil:
			links = vdev.Links(sim, "")
		case slices.ContainsFunc(gpus, func(g llamacpp.Device) bool { return strings.EqualFold(g.Backend, "CUDA") }):
			links = aloneNVLinks()
		}
	}
	o, chosen, err := place(gpus, links, o.AutoDevices, nil, uint64(st.Size()), spec, o, tensorDemandFor(path, spec, o), true)
	if err != nil {
		return opts, nil, err
	}
	if chosen.Level == placement.LevelCPU {
		applog.Warn(context.Background(), "automatic placement chose the CPU", "model", spec.ID, "library", o.Library, "devices", len(gpus), "allowed", o.AutoDevices)
	}
	return o, &chosen, nil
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

// tensorDemand is what the checkpoint's tensor directory adds to the
// planner demand: the routed-expert bytes of each layer, and the bytes
// explicit rules (CPUExperts, TensorOverrides) keep on the host.
type tensorDemand struct {
	Experts   []uint64 // routed expert bytes per layer; nil for dense models
	HostBytes uint64
	Explicit  bool // CPUExperts or TensorOverrides are set
	Generic   bool // TensorOverrides are set: only their total is known
}

// expertBytes is the routed-expert size of each layer: from the exact
// tensor table when the spec has one, otherwise read from the file.
func expertBytes(path string, spec model.Spec) []uint64 {
	if spec.Experts == 0 {
		return nil
	}
	if exactWeights(spec) {
		out := make([]uint64, len(spec.Weights.Blocks))
		for i, b := range spec.Weights.Blocks {
			out[i] = b.Experts
		}
		return out
	}
	sizes, err := model.TensorSizes(path)
	if err != nil {
		return nil
	}
	return model.ExpertBlocks(sizes)
}

// tensorDemandFor reads the tensor directory when it matters: explicit
// rules, or a mixture-of-experts model the planner may offload with
// OffloadLayers -1. Errors leave the file-size estimate in place.
func tensorDemandFor(path string, spec model.Spec, o CPUOptions) tensorDemand {
	t := tensorDemand{Explicit: o.CPUExperts != 0 || len(o.TensorOverrides) > 0, Generic: len(o.TensorOverrides) > 0}
	if t.Explicit {
		if plan, err := planTensors(path, o); err == nil {
			t.HostBytes = plan.HostBytes
		}
	}
	if o.OffloadLayers == -1 && !t.Generic {
		t.Experts = expertBytes(path, spec)
	}
	return t
}

// TensorDemand adjusts a planner demand for the checkpoint's tensor rules
// and routed experts exactly as automatic placement does, for the plan
// command and setup.
func TensorDemand(path string, spec model.Spec, o CPUOptions, d placement.Demand) placement.Demand {
	return tensorDemandFor(path, spec, o).apply(d, o)
}

// apply moves explicit host bytes out of the device demand, or describes
// the experts for the expert tier. CPUExperts alone on an exact demand
// removes the chosen layers' experts from their blocks, as the backend's
// rule does; generic overrides only subtract their total and drop the
// per-layer sizes.
func (t tensorDemand) apply(d placement.Demand, o CPUOptions) placement.Demand {
	if t.Explicit {
		if !t.Generic && len(t.Experts) > 0 && (!d.Exact() || len(t.Experts) == d.Layers) {
			d.ExpertBytes = t.Experts
			chosen := d.ExpertLayers()
			if o.CPUExperts > 0 {
				chosen = placement.SpreadExperts(o.CPUExperts, chosen)
			}
			e, host := d.WithHostExperts(chosen)
			e.HostMiB += mib(host)
			return e
		}
		if t.HostBytes > 0 {
			d.LayerMiB -= min(mib(t.HostBytes), d.LayerMiB)
			d.HostMiB += mib(t.HostBytes)
			d.BlockBytes, d.OutputBytes = nil, 0
		}
		return d
	}
	if o.OffloadLayers == -1 && (!d.Exact() || len(t.Experts) == d.Layers) {
		d.ExpertBytes = t.Experts
	}
	return d
}

// place resolves Devices, Split, SplitMode and, for -1, OffloadLayers from
// current free memory using the shared planner: one device, several devices
// of one backend, partial offload, then CPU. links are the known device
// interconnects the split-mode rules weigh. degrade skips eviction and takes
// the best tier that fits now. It returns the chosen placement for Status.
func place(gpus []llamacpp.Device, links []placement.Link, allowed, avoid []string, fileBytes uint64, spec model.Spec, o CPUOptions, td tensorDemand, degrade bool) (CPUOptions, placement.Placement, error) {
	d := td.apply(estimateDemand(fileBytes, spec, o), o)
	policy := placement.Policy{Avoid: avoid, NoEvict: degrade, SplitMode: o.SplitMode, Links: links,
		NoTensor: placement.TensorSupport(spec.Architecture, spec.Hadamard)}
	explicit := o.CPUExperts != 0 || len(o.TensorOverrides) > 0
	if o.OffloadLayers != -1 || explicit {
		// An explicit layer count fixes the depth, and explicit tensor rules
		// fix what stays on the host: choose devices only.
		policy.MaxLevel = placement.LevelMultiDevice
	}
	p, err := placement.Plan(rooms(gpus, allowed, o.DeviceBudget), d, policy)
	if err != nil {
		var nr *placement.NoRoom
		if errors.As(err, &nr) {
			return o, p, &ErrNoPlacement{Required: nr.Required, Available: nr.Available, Backend: nr.Backend, Devices: nr.Devices, Fallback: nr.Fallback}
		}
		if !explicit || o.OffloadLayers != -1 {
			return o, p, err
		}
		// The rules do not fit any device group even when empty: run on
		// the CPU like any other model that no device holds.
		p = placement.Placement{Level: placement.LevelCPU, Partition: placement.Partition{Kind: "none"}, HostMiB: d.LayerMiB + d.FixedMiB + d.KVMiB + d.HostMiB}
	}
	if p.Level == placement.LevelOffload && (p.OffloadLayers == 0 || p.OffloadLayers < 0 && p.CPUExperts == 0) {
		// Without a layer count llama.cpp cannot be told how deep to
		// offload; run on the CPU rather than overfill the device.
		p = placement.Placement{Level: placement.LevelCPU, Partition: placement.Partition{Kind: "none"}, HostMiB: d.LayerMiB + d.FixedMiB + d.KVMiB}
	}
	switch p.Level {
	case placement.LevelCPU:
		// Every weight is on the host: tensor rules have nothing to move.
		o.OffloadLayers, o.Devices, o.Split, o.SplitMode = 0, "", "", ""
		o.CPUExperts, o.TensorOverrides, o.KVPlacement = 0, nil, ""
		// The device budget charges device memory only and is rejected
		// without device offload.
		o.DeviceBudget = nil
		return o, p, nil
	case placement.LevelOffload:
		o.OffloadLayers = p.OffloadLayers
		if p.CPUExperts > 0 {
			o.CPUExperts = p.CPUExperts
			if p.CPUExperts >= len(d.ExpertLayers()) {
				o.CPUExperts = -1
			}
		}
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
// differs from the request (row on a backend without a split buffer). It
// reports whether the placement was changed.
func appliedSplit(p *PlacementStatus, applied string) bool {
	if p == nil || applied == "" || applied == p.SplitMode {
		return false
	}
	if p.Reason == "" {
		p.Reason = placement.SplitFallbackReason(p.SplitMode, applied)
	}
	p.SplitMode = applied
	return true
}

// deviceDemand is the demand the resolved options leave on the devices and
// the weight bytes kept in host memory (partial offload, CPU experts, CPU
// tensor overrides).
func deviceDemand(path string, size uint64, spec model.Spec, o CPUOptions) (placement.Demand, uint64) {
	d := estimateDemand(size, spec, o)
	if o.CPUExperts != 0 || len(o.TensorOverrides) > 0 {
		d = tensorDemandFor(path, spec, o).apply(d, o)
	}
	device := partialWeightBytes(path, spec, o)
	if device == 0 || device >= size {
		return d, 0
	}
	return d, size - device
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
	d, host := deviceDemand(path, size, spec, o)
	p.HostMiB = mib(host)
	p.CPUExperts = o.CPUExperts
	if o.KVPlacement == KVPlacementHost {
		kv := o
		kv.KVPlacement = ""
		p.KVPlacement, p.KVMiB = KVPlacementHost, estimateDemand(size, spec, kv).KVMiB
		p.HostMiB += p.KVMiB
	}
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
