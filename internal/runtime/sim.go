package runtime

import (
	"os"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/backend/sim"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// loadSim stands a simulated engine in for llama.cpp. The placement already
// chosen (automatically by the Manager or by explicit devices) decides which
// simulated devices hold which share, using the same estimates as the
// planner and the device ledger; the simulator's allocators decide how much
// that really costs. See .design/vdevice.md.
func loadSim(path string, spec model.Spec, opts CPUOptions) (*endpoint, error) {
	opts.Backend = "llama"
	opts, err := opts.resolve(spec)
	if err != nil {
		return nil, err
	}
	cfg, opts, err := simConfig(path, spec, opts)
	if err != nil {
		return nil, err
	}
	cfg.Worker, cfg.Accounted = opts.simWorker, opts.simWorker
	started := time.Now()
	engine, err := sim.Load(spec, cfg)
	if err != nil {
		return nil, err
	}
	opts.stage("sim_load", time.Since(started), false)
	ep, err := newEndpoint(engine, opts)
	if err != nil {
		engine.Close()
		return nil, err
	}
	ep.placement = placementStatus(path, spec, opts, engine.Memory)
	if appliedSplit(ep.placement, cfg.SplitMode) {
		ep.splitMode = cfg.SplitMode
	}
	return ep, nil
}

// simConfig turns resolved options into the simulated placement: devices,
// layer ratios and each device's share of the estimated demand. It fills in
// llama.cpp's default device when layers are offloaded without devices.
func simConfig(path string, spec model.Spec, opts CPUOptions) (sim.Config, CPUOptions, error) {
	s, err := vdev.Shared(opts.VDevice)
	if err != nil {
		return sim.Config{}, opts, err
	}
	return simConfigOn(s, path, spec, opts)
}

// SimConfig is the simulated placement serving would load for opts on s:
// the same devices, layer ratios, per-device shares (weights, KV and
// workspace), host bytes, CPU experts and host KV. vdevice predict uses it
// to check the fit and model the speed without loading. Devices may name
// devices on other nodes (node/NAME).
func SimConfig(s *vdevice.Sim, path string, spec model.Spec, opts CPUOptions) (sim.Config, error) {
	opts.Backend = "llama"
	if opts.VDevice == "" {
		opts.VDevice = "custom" // validated as a simulated instance; s is the machine
	}
	opts, err := opts.resolve(spec)
	if err != nil {
		return sim.Config{}, err
	}
	cfg, _, err := simConfigOn(s, path, spec, opts)
	return cfg, err
}

func simConfigOn(s *vdevice.Sim, path string, spec model.Spec, opts CPUOptions) (sim.Config, CPUOptions, error) {
	st, err := os.Stat(path)
	if err != nil {
		return sim.Config{}, opts, err
	}
	size := uint64(st.Size())
	var devices []string
	if opts.OffloadLayers != 0 {
		if opts.Devices != "" {
			devices = strings.Split(opts.Devices, ",")
		} else if gpus, _ := vdev.LlamaDevices(s, "")(""); len(gpus) > 0 {
			devices = []string{gpus[0].Name} // llama.cpp's default device
			opts.Devices = gpus[0].Name
		}
	}
	ratios, err := llamacpp.LayerRatios(opts.Devices, opts.Split, opts.OffloadLayers)
	if err != nil {
		return sim.Config{}, opts, err
	}
	if len(devices) > 1 && len(ratios) != len(devices) {
		// No split given (or one that does not match): llama.cpp splits evenly.
		ratios = make([]float32, len(devices))
		for i := range ratios {
			ratios[i] = 1
		}
	}
	var sum float32
	for _, r := range ratios {
		sum += r
	}
	d, _ := deviceDemand(path, size, spec, opts)
	splitMode := opts.backendSplitMode()
	if splitMode == placement.SplitRow && !simRowSupported(s, devices) {
		// llama.cpp implements the row split only on SYCL; mirror the
		// planner and the llama backend and fall back to layer here.
		splitMode = placement.SplitLayer
	}
	cfg := sim.Config{
		Sim: s, Devices: devices, Ratios: ratios, Layers: int(spec.KV.Blocks), OffloadLayers: opts.OffloadLayers, SplitMode: splitMode,
		FileBytes: size, KVType: opts.KVType, Context: opts.Context, DeviceBudget: opts.DeviceBudget, Tag: spec.ID, Batch: opts.Batch,
	}
	gpuWeights := size
	if len(devices) == 0 {
		gpuWeights = 0
	} else if p := partialWeightBytes(path, spec, opts); p > 0 {
		gpuWeights = p
	}
	cfg.HostBytes = size - min(size, gpuWeights)
	if len(devices) > 0 {
		tensors, err := planTensors(path, opts)
		if err != nil {
			return sim.Config{}, opts, err
		}
		cfg.HostExpertBytes = min(tensors.HostBytes, cfg.HostBytes)
		if opts.KVPlacement == KVPlacementHost {
			kv := opts
			kv.KVPlacement = ""
			cfg.KVOnHost = true
			cfg.HostBytes += estimateDemand(size, spec, kv).KVMiB << 20
		}
	}
	shares := deviceShares(d, ratios, len(devices))
	for i := range devices {
		ratio := 1.0
		if len(ratios) > 1 {
			ratio = float64(ratios[i] / sum)
		}
		cfg.Shares = append(cfg.Shares, shares[i]<<20)
		cfg.WeightMiB = append(cfg.WeightMiB, uint64(float64(mib(gpuWeights))*ratio+0.999999))
	}
	return cfg, opts, nil
}

// simRowSupported reports whether every selected simulated device is on a
// backend llama.cpp implements the row split on (SYCL). Devices resolve by
// node/NAME or by plain NAME; unknown names leave the request unchanged so
// the simulator reports them.
func simRowSupported(s *vdevice.Sim, devices []string) bool {
	if len(devices) < 2 {
		return true
	}
	for _, name := range devices {
		for _, d := range s.Topology().Devices {
			if d.Kind == vdevice.KindCPU {
				continue
			}
			if name != d.Node+"/"+d.Name && (strings.Contains(name, "/") || name != d.Name) {
				continue
			}
			if !placement.RowSupported(d.Backend) {
				return false
			}
		}
	}
	return true
}
