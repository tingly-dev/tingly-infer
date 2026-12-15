package llamacpp

import (
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/memory"
)

// LlamaGPU describes a local GGML device. Memory is a snapshot before loading.
type LlamaGPU struct {
	Name                  string
	Backend               string
	Description           string
	FreeBytes, TotalBytes uint64
	handle                llama.GGMLBackendDevice
}

// LlamaGPUs loads the same trusted dynamic libraries used by Open.
// SupportsGpuOffload alone is insufficient because RPC can also enable it.
func LlamaGPUs(lib string) ([]LlamaGPU, error) {
	if err := initLlama(lib); err != nil {
		return nil, err
	}
	var devices []LlamaGPU
	if !llama.SupportsGpuOffload() {
		return devices, nil
	}
	for i := range llama.GGMLBackendDeviceCount() {
		d := llama.GGMLBackendDeviceGet(i)
		kind := llama.GGMLBackendDevType(d)
		if kind != llama.GGMLBackendDeviceTypeGPU && kind != llama.GGMLBackendDeviceTypeIGPU {
			continue
		}
		reg := llama.GGMLBackendRegName(llama.GGMLBackendDeviceBackendReg(d))
		if strings.EqualFold(reg, "RPC") {
			continue
		}
		free, total := llama.GGMLBackendDeviceMemory(d)
		devices = append(devices, LlamaGPU{Name: llama.GGMLBackendDeviceName(d), Description: llama.GGMLBackendDeviceDescription(d), Backend: reg, FreeBytes: free, TotalBytes: total, handle: d})
	}
	return devices, nil
}

func selectGPU(devices []LlamaGPU, name string) (LlamaGPU, error) {
	for _, d := range devices {
		if name == "" || d.Name == name {
			return d, nil
		}
	}
	return LlamaGPU{}, fmt.Errorf("no matching local llama GPU (%q), check -list-gpus and -lib", name)
}

// LayerRatios returns relative weights in device order, defaulting to equal shares.
func LayerRatios(names, ratios string, layers int) ([]float32, error) {
	ids := strings.Split(names, ",")
	if len(ids) == 1 {
		if ratios != "" {
			return nil, errors.New("gpu-split requires multiple devices")
		}
		return []float32{1}, nil
	}
	if layers == 0 || layers < -1 {
		return nil, errors.New("multiple devices require explicit GPU offload")
	}
	parts := strings.Split(ratios, ",")
	if ratios != "" && len(parts) != len(ids) {
		return nil, errors.New("one split weight required per device")
	}
	seen := map[string]bool{}
	weights := make([]float32, len(ids))
	var sum float32
	for i, id := range ids {
		if id == "" || strings.TrimSpace(id) != id || seen[id] {
			return nil, fmt.Errorf("empty, invalid or duplicate device %q", id)
		}
		seen[id] = true
		weights[i] = 1
		if ratios != "" {
			n, err := strconv.ParseFloat(parts[i], 32)
			if err != nil || !(n > 0) || math.IsInf(n, 0) {
				return nil, fmt.Errorf("invalid split weight %q", parts[i])
			}
			weights[i] = float32(n)
		}
		next := sum + weights[i]
		if next == sum || math.IsInf(float64(next), 0) {
			return nil, errors.New("split weights out of range")
		}
		sum = next
	}
	return weights, nil
}

func configureGPU(p *llama.ModelParams, device llama.GGMLBackendDevice, layers int) ([]llama.GGMLBackendDevice, error) {
	return configureGroup(p, []LlamaGPU{{handle: device}}, layers, nil, "")
}

// ValidSplitMode accepts the llama.cpp multi-device modes exposed by Infer.
// Row splitting is llama.cpp's own implementation; Infer only selects it.
func ValidSplitMode(mode string) bool { return mode == "" || mode == "layer" || mode == "row" }

func configureGroup(p *llama.ModelParams, group []LlamaGPU, layers int, ratios []float32, mode string) ([]llama.GGMLBackendDevice, error) {
	if !ValidSplitMode(mode) {
		return nil, fmt.Errorf("unknown split mode %q", mode)
	}
	list := make([]llama.GGMLBackendDevice, len(group)+1)
	for i, d := range group {
		if d.handle == 0 || d.Backend != group[0].Backend {
			return nil, errors.New("expected local GPU handles from one backend")
		}
		list[i] = d.handle
	}
	if err := p.SetDevices(list); err != nil {
		return nil, err
	}
	p.SplitMode = llama.SplitModeNone
	p.TensorSplit = nil
	if len(group) > 1 {
		if len(ratios) < len(group) {
			return nil, errors.New("missing device weights")
		}
		p.SplitMode = llama.SplitModeLayer
		if mode == "row" {
			p.SplitMode = llama.SplitModeRow
		}
		p.TensorSplit = &ratios[0]
	}
	p.MainGpu = 0 // index within the selected, NULL-terminated list
	p.NGpuLayers = int32(layers)
	if layers == -1 {
		p.NGpuLayers = 65535
	}
	return list, nil
}

// measureFrom snapshots GGML free memory for the selected devices now and
// returns a function that completes the snapshot after loading.
func measureFrom(group []LlamaGPU) func() []backend.DeviceMemory {
	out := make([]backend.DeviceMemory, len(group))
	for i, gpu := range group {
		free, total := llama.GGMLBackendDeviceMemory(gpu.handle)
		out[i] = backend.DeviceMemory{Name: gpu.Name, FreeBefore: free, TotalBytes: total}
	}
	return func() []backend.DeviceMemory {
		for i, gpu := range group {
			out[i].FreeAfter, _ = llama.GGMLBackendDeviceMemory(gpu.handle)
		}
		return out
	}
}

func loadLlamaWeights(path string, o backend.Config) (llama.Model, string, *memory.Reservation, func() []backend.DeviceMemory, error) {
	p := llama.ModelDefaultParams()
	if o.GPULayers == 0 {
		p.SetCPUOnly()
		model, err := llama.ModelLoadFromFile(path, p)
		return model, "", nil, nil, err
	}
	devices, err := LlamaGPUs(o.Library)
	if err != nil {
		return 0, "", nil, nil, err
	}
	ratios, err := LayerRatios(o.GPUDevice, o.GPUSplit, o.GPULayers)
	if err != nil {
		return 0, "", nil, nil, err
	}
	names := strings.Split(o.GPUDevice, ",")
	group := make([]LlamaGPU, len(names))
	for i, name := range names {
		group[i], err = selectGPU(devices, name)
		if err != nil {
			return 0, "", nil, nil, err
		}
		names[i] = group[i].Name
	}
	label := strings.Join(names, ",")
	if len(group) > 1 {
		// llama_model_params.tensor_split is sized to llama_max_devices().
		n := llama.MaxDevices()
		if n < uint64(len(group)) || n > 65536 {
			return 0, "", nil, nil, fmt.Errorf("invalid device count for llama maximum %d", n)
		}
		split := make([]float32, n)
		copy(split, ratios)
		ratios = split
	}
	list, err := configureGroup(&p, group, o.GPULayers, ratios, o.GPUSplitMode)
	if err != nil {
		return 0, "", nil, nil, err
	}
	var weights *memory.Reservation
	if o.VRAM != nil {
		info, err := os.Stat(path)
		if err != nil {
			return 0, "", nil, nil, err
		}
		size := uint64(info.Size())
		// Adapter buffers are allocated alongside the weights and follow the
		// same layer placement; add their file bytes to the estimate.
		for _, a := range o.Adapters {
			if as, err := os.Stat(a.Path); err == nil {
				size += uint64(as.Size())
			}
		}
		if o.GPUWeightMiB > 0 {
			size = o.GPUWeightMiB << 20
		}
		var total float64
		for _, r := range ratios {
			total += float64(r)
		}
		charges := make([]memory.DeviceCharge, len(group))
		for i, gpu := range group {
			charges[i] = memory.DeviceCharge{Name: gpu.Name, WeightMiB: uint64(math.Ceil(float64(size) * float64(ratios[i]) / total / (1 << 20))), FreeBytes: func() uint64 { free, _ := llama.GGMLBackendDeviceMemory(gpu.handle); return free }}
		}
		weights, err = memory.ReserveDevices(o.VRAM, charges)
		if err != nil {
			return 0, "", nil, nil, err
		}
	}
	// SetDevices stores a uintptr, so retain the backing array across the FFI call.
	var pin runtime.Pinner
	pin.Pin(&list[0])
	if p.TensorSplit != nil {
		pin.Pin(p.TensorSplit)
	}
	defer pin.Unpin()
	measure := measureFrom(group)
	model, err := llama.ModelLoadFromFile(path, p)
	if err != nil {
		weights.Release()
		return 0, "", nil, nil, fmt.Errorf("load on %s: %w", label, err)
	}
	return model, label, weights, measure, nil
}
