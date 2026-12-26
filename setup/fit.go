package setup

import (
	"fmt"
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	runtimepkg "github.com/tingly-dev/tingly-infer/internal/runtime"
)

// DeviceFit is the device side of a plan: the devices considered, the placement
// the shared planner recommends (the same function the Manager runs at load
// time) and its tier. The final placement is still decided at load time,
// because free memory changes with other models.
type DeviceFit struct {
	// Level is the tier; empty means unknown (a GPU profile without device
	// memory figures).
	Level infer.FitLevel
	// Placement is the recommended layout: devices, split ratios and GPU
	// layers. OffloadLayers is 0 with a Fraction when the layer count is unknown
	// before installation.
	Placement infer.Placement
	Devices   []infer.Device
	// NeedMiB is the whole-instance footprint at the default context;
	// OfferMiB the most one device offers now.
	NeedMiB, OfferMiB uint64
	// Estimated is true when the KV cache is an allowance rather than
	// computed from the GGUF header (before installation).
	Estimated bool
	Reason    string
}

// FitVerdict is the one status TB's model card shows.
type FitVerdict string

const (
	FitOK           FitVerdict = "ok"           // runs on the accelerator, or on a CPU-only host with enough RAM
	FitSlow         FitVerdict = "slow"         // runs with layers on the CPU, or CPU only on a GPU host
	FitTight        FitVerdict = "tight"        // runs but RAM is below the recommendation
	FitInsufficient FitVerdict = "insufficient" // not enough memory
	FitUnknown      FitVerdict = "unknown"
)

// Fit merges the RAM and device memory judgements into one verdict.
type Fit struct {
	Level   infer.FitLevel
	Verdict FitVerdict
	Summary string
}

// kvAllowanceMiB stands in for the KV cache before the GGUF header is
// available: an eighth of the weights, between 64 MiB and 1 GiB. It covers
// the default 2048-token window of the catalog models with room to spare.
func kvAllowanceMiB(weightsMiB uint64) uint64 {
	return min(max(weightsMiB/8, 64), 1024)
}

func mibOf(bytes int64) uint64 {
	if bytes <= 0 {
		return 0
	}
	return (uint64(bytes) + 1<<20 - 1) >> 20
}

// planDevices estimates the device fit of a catalog model before
// installation, from its pinned file sizes. target is the planned runtime
// target; a CPU build (for example sd.cpp without a CUDA build) runs on the
// CPU whatever devices exist.
func planDevices(m *catalog.Model, h Host, target string) DeviceFit {
	var weights, fixed uint64
	for _, f := range m.Files {
		switch f.Role {
		case catalog.RoleWeights, catalog.RoleDiffusion:
			weights += mibOf(f.Size)
		default:
			fixed += mibOf(f.Size)
		}
	}
	d := placement.Demand{LayerMiB: weights, FixedMiB: fixed, KVMiB: kvAllowanceMiB(weights), WorkspaceMiB: runtimepkg.WorkspaceMiB}
	policy := placement.Policy{NoEvict: true}
	switch m.Hardware {
	case catalog.HardwareSpeech:
		return DeviceFit{Level: infer.FitCPU, Placement: infer.Placement{Level: infer.FitCPU}, Devices: h.Devices,
			NeedMiB: d.Total(), Estimated: true, Reason: "whisper.cpp runs on the CPU"}
	case catalog.HardwareImage, catalog.HardwareMLX:
		if m.Hardware == catalog.HardwareImage && strings.HasSuffix(target, "-"+ProfileCPU) {
			return DeviceFit{Level: infer.FitCPU, Placement: infer.Placement{Level: infer.FitCPU, HostMiB: d.LayerMiB + d.FixedMiB}, Devices: h.Devices,
				NeedMiB: d.Total(), Estimated: true, Reason: "no GPU build of the image runtime for this profile"}
		}
		// sd.cpp and MLX use one device and cannot offload layers.
		policy.MaxLevel = placement.LevelDevice
		d.KVMiB = 0
		d.WorkspaceMiB = 1024
	}
	fit := fitDevices(d, h, policy)
	fit.Estimated = true
	return fit
}

// fitDevices runs the shared planner over the host's devices.
func fitDevices(d placement.Demand, h Host, policy placement.Policy) DeviceFit {
	fit := DeviceFit{Devices: h.Devices, NeedMiB: d.Total()}
	if h.Profile == ProfileCPU || h.Profile == "" {
		fit.Level, fit.Placement = infer.FitCPU, infer.Placement{Level: infer.FitCPU, HostMiB: d.LayerMiB + d.FixedMiB + d.KVMiB}
		fit.Reason = "cpu profile"
		return fit
	}
	if len(h.Devices) == 0 {
		fit.Reason = "device memory unknown for the " + h.Profile + " profile"
		return fit
	}
	var rooms []placement.Room
	for _, dev := range h.Devices {
		r := placement.Usable(dev)
		fit.OfferMiB = max(fit.OfferMiB, r.FreeMiB)
		rooms = append(rooms, r)
	}
	p, err := placement.Plan(rooms, d, policy)
	if err != nil {
		if policy.MaxLevel == placement.LevelDevice {
			// Single-device runtimes fall back to the CPU build.
			fit.Level, fit.Placement = infer.FitCPU, infer.Placement{Level: infer.FitCPU, HostMiB: d.LayerMiB + d.FixedMiB + d.KVMiB}
			fit.Reason = err.Error()
			return fit
		}
		fit.Level, fit.Reason = infer.FitInsufficient, err.Error()
		return fit
	}
	fit.Level, fit.Placement = p.Level, p
	return fit
}

// mergeFit combines the RAM verdict with the device tier. On a unified
// memory host the device figures already come from RAM.
func mergeFit(ram catalog.RAMFit, dev DeviceFit, h Host) Fit {
	f := Fit{Level: dev.Level}
	gpuHost := h.Profile != ProfileCPU && h.Profile != ""
	ramVerdict := func() FitVerdict {
		switch ram.Verdict {
		case catalog.RAMOK:
			return FitOK
		case catalog.RAMTight:
			return FitTight
		case catalog.RAMInsufficient:
			return FitInsufficient
		}
		return FitUnknown
	}()
	devices := strings.Join(dev.Placement.Partition.Devices, ", ")
	switch dev.Level {
	case infer.FitDevice, infer.FitMultiDevice:
		f.Verdict = FitOK
		if ramVerdict == FitInsufficient || ramVerdict == FitTight {
			// Weights are staged through host memory while loading.
			f.Verdict = FitTight
		}
		if dev.Level == infer.FitMultiDevice {
			f.Summary = fmt.Sprintf("runs on %d GPUs (%s)", len(dev.Placement.Partition.Devices), devices)
		} else {
			f.Summary = "runs on " + devices
		}
	case infer.FitOffload:
		f.Verdict = FitSlow
		if ramVerdict == FitInsufficient {
			f.Verdict = FitInsufficient
		}
		f.Summary = fmt.Sprintf("runs partly on the CPU (about %.0f%% of layers on %s), slower", dev.Placement.Fraction*100, devices)
		if dev.Placement.CPUExperts > 0 {
			f.Summary = fmt.Sprintf("runs on %s with some MoE experts on the CPU, slower", devices)
		}
	case infer.FitCPU:
		f.Verdict = ramVerdict
		f.Summary = "runs on the CPU"
		if gpuHost && f.Verdict == FitOK {
			f.Verdict = FitSlow
			f.Summary = "CPU only, slower"
		}
	case infer.FitInsufficient:
		f.Verdict = FitInsufficient
		f.Summary = "not enough memory"
	default:
		// Unknown device memory: fall back to the RAM verdict.
		f.Verdict = ramVerdict
		f.Summary = "device memory unknown; " + string(ram.Verdict) + " RAM"
	}
	if f.Verdict == FitInsufficient && dev.Level != infer.FitInsufficient {
		f.Summary = "not enough memory: " + ram.Describe()
	}
	return f
}

// DeviceFit computes the device fit of the installed model from its GGUF
// header at the default context, using the same estimate and planner as the
// Manager. host supplies the devices; pass a host with Devices from
// RuntimeDevices for exact free memory. Models without a GGUF checkpoint
// (MLX, image, speech) return the pre-install estimate.
func (r *Result) DeviceFit(host Host) (DeviceFit, error) {
	if r == nil || r.Path == "" {
		return DeviceFit{}, fmt.Errorf("setup: no installed model")
	}
	host = host.detect().resolved()
	switch r.Model.Hardware {
	case catalog.HardwareSpeech, catalog.HardwareImage, catalog.HardwareMLX:
		target := ""
		if rt, ok := r.Runtime(runtimeForHardware(r.Model.Hardware)); ok {
			target = rt.Target
		}
		return planDevices(&r.Model, host, target), nil
	}
	desc, err := model.Describe(r.Path)
	if err != nil {
		return DeviceFit{}, fmt.Errorf("setup: describe %s: %w", r.Path, err)
	}
	var projector int64
	if r.Projector != "" {
		if info, err := model.ResolveProjector(r.Projector); err == nil {
			projector = info.Size
		}
	}
	spec := model.Spec{KV: desc.KV, Weights: desc.Weights, Info: model.Info{Projector: model.Component{Size: projector}, Architecture: desc.Architecture, Experts: desc.Experts}}
	o := runtimepkg.CPUOptions{Context: min(model.DefaultContext, max(desc.Context, 128)), Parallel: 1, OffloadLayers: -1}
	c := runtimepkg.EstimateCapacity(uint64(desc.FileBytes), spec, o)
	// A MoE checkpoint may reach the expert tier (routed experts on the host).
	d := runtimepkg.TensorDemand(r.Path, spec, o, runtimepkg.Demand(c, desc.KV.Blocks))
	return fitDevices(d, host, placement.Policy{NoEvict: true}), nil
}
