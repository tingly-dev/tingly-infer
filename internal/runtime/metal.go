package runtime

import (
	"fmt"
	"os"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/device/metal"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

var unified metal.Ledger

// MetalPlan reports automatic estimates. Manual offload has no automatic plan.
func (r *Runtime) MetalPlan() (metal.Plan, bool) {
	return r.ep.metalPlan, r.ep.metalPlan.Layers != 0
}

func planMetal(path string, s model.Spec, o *CPUOptions) (metal.Plan, func(), error) {
	devices, err := llamacpp.LlamaGPUs(o.Library)
	if err != nil {
		return metal.Plan{}, nil, err
	}
	for _, gpu := range devices {
		if !metal.Matches(gpu.Backend) || (o.GPUDevice != "" && gpu.Name != o.GPUDevice) {
			continue
		}
		ram, err := metal.PhysicalBytes()
		if err != nil {
			return metal.Plan{}, nil, err
		}
		st, err := os.Stat(path)
		if err != nil {
			return metal.Plan{}, nil, err
		}
		// Adapter buffers are tiny but are allocated next to the weights.
		size := uint64(st.Size())
		for _, a := range o.Adapters {
			if as, err := os.Stat(a.Path); err == nil {
				size += uint64(as.Size())
			}
		}
		// Adapter requests use a private KV context, so batched mode can hold
		// the shared batch context alongside up to Parallel private ones.
		sequences := o.Parallel + o.Sessions + o.PrefixSlots
		if o.Batch && len(o.Adapters) > 0 {
			sequences += o.Parallel
		}
		p, release, err := unified.Reserve(metal.Request{PhysicalBytes: ram, TotalBytes: gpu.TotalBytes, FreeBytes: gpu.FreeBytes, FileBytes: size, Blocks: s.KV.Blocks, KVBytesPerToken: s.KV.BytesPerToken(o.KVType), Window: o.Context, Sequences: sequences})
		if err != nil {
			return metal.Plan{}, nil, err
		}
		o.VRAM, err = memory.NewVRAMBudget(p.GPU, p.Context)
		if err != nil {
			release()
			return metal.Plan{}, nil, err
		}
		o.GPULayers, o.GPUDevice = p.Layers, gpu.Name
		return p, release, nil
	}
	return metal.Plan{}, nil, fmt.Errorf("automatic offload requires a matching Metal device (%q)", o.GPUDevice)
}
