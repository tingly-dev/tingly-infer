package main

// plan estimates whether a model fits a device and how many full-window
// contexts it can hold, without loading weights or a native library. It reuses
// the admission formulas in internal/runtime (EstimateCapacity, FitCapacity)
// and the bounded GGUF header reader in internal/model.Describe.

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/model"
	planner "github.com/tingly-dev/tingly-infer/internal/placement"
	runtimepkg "github.com/tingly-dev/tingly-infer/internal/runtime"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/profile"
)

// planSchema is bumped only when the JSON field set changes incompatibly.
const planSchema = 1

type planResult struct {
	Command        string       `json:"command"`
	Schema         int          `json:"schema"`
	Kind           string       `json:"kind"`
	Error          string       `json:"error,omitempty"`
	Model          planModel    `json:"model"`
	Request        planRequest  `json:"request"`
	Assumptions    []string     `json:"assumptions"`
	Devices        []planDevice `json:"devices"`
	Summary        planSummary  `json:"summary"`
	Recommendation string       `json:"recommendation"`
	RAM            *planRAM     `json:"ram,omitempty"`
	// Placement is the automatic placement the Manager would choose on the
	// detected devices, from the same planner. Absent for explicit devices
	// and theoretical plans.
	Placement *planner.Placement `json:"placement,omitempty"`
	Image     *planImage         `json:"image,omitempty"`
}

type planModel struct {
	ID             string `json:"id,omitempty"`
	Name           string `json:"name,omitempty"`
	Architecture   string `json:"architecture,omitempty"`
	Quantization   string `json:"quantization,omitempty"`
	FileBytes      uint64 `json:"file_bytes,omitempty"`
	MaxContext     int    `json:"max_context,omitempty"`
	Blocks         uint64 `json:"blocks,omitempty"`
	ProjectorBytes uint64 `json:"projector_bytes,omitempty"`
	AdapterBytes   uint64 `json:"adapter_bytes,omitempty"`
	// WeightSource is "tensors" when weights come from the GGUF tensor
	// table and "file" when estimated from the file size.
	WeightSource string          `json:"weight_source,omitempty"`
	Components   []planComponent `json:"components,omitempty"`
}

type planComponent struct {
	Role         string `json:"role"`
	Format       string `json:"format,omitempty"`
	Architecture string `json:"architecture,omitempty"`
	Bytes        int64  `json:"bytes"`
}

type planRequest struct {
	Context       int    `json:"context,omitempty"`
	Contexts      int    `json:"contexts,omitempty"`
	Parallel      int    `json:"parallel"`
	Sessions      int    `json:"sessions"`
	PrefixSlots   int    `json:"prefix_slots"`
	KVType        string `json:"kv_type,omitempty"`
	OffloadLayers int    `json:"offload_layers"`
	Replicas      int    `json:"replicas"`
	Devices       int    `json:"devices"`
	BudgetMiB     uint64 `json:"budget_mib,omitempty"`
}

type planDevice struct {
	Name            string `json:"name"`
	Theoretical     bool   `json:"theoretical"`
	WeightsBytes    uint64 `json:"weights_bytes"`
	ProjectorBytes  uint64 `json:"projector_bytes"`
	AdapterBytes    uint64 `json:"adapter_bytes"`
	KVBytesPerToken uint64 `json:"kv_bytes_per_token"`
	KVBytesPerSlot  uint64 `json:"kv_bytes_per_slot"`
	KVBytes         uint64 `json:"kv_bytes"`
	WorkspaceBytes  uint64 `json:"workspace_bytes"`
	TotalBytes      uint64 `json:"total_bytes"`
	TotalMiB        uint64 `json:"total_mib"`
	BudgetMiB       uint64 `json:"budget_mib"`
	BudgetSource    string `json:"budget_source"`
	MaxSlots        int    `json:"max_slots"`
	LimitedBy       string `json:"limited_by,omitempty"`
}

type planSummary struct {
	Unit      string `json:"unit"`
	Requested int    `json:"requested"`
	Maximum   int    `json:"maximum"`
	Fits      bool   `json:"fits"`
	LimitedBy string `json:"limited_by,omitempty"`
	// HostMiB is what one replica keeps in host memory: everything on the
	// CPU, otherwise the weights and KV left on the host.
	// HostAvailableMiB is the simulated host's free memory, when the plan
	// runs on a vdevice profile (the fit then checks it).
	HostMiB          uint64 `json:"host_mib,omitempty"`
	HostAvailableMiB uint64 `json:"host_available_mib,omitempty"`
}

type planImage struct {
	Width                int    `json:"width"`
	Height               int    `json:"height"`
	MaxWidth             int    `json:"max_width"`
	MaxHeight            int    `json:"max_height"`
	WorkingSetMiBPerMP   int    `json:"working_set_mib_per_megapixel"`
	WeightsMiB           uint64 `json:"weights_mib"`
	DefaultWorkingSetMiB uint64 `json:"default_working_set_mib"`
	DefaultTotalMiB      uint64 `json:"default_total_mib"`
	MaxWorkingSetMiB     uint64 `json:"max_working_set_mib"`
	MaxTotalMiB          uint64 `json:"max_total_mib"`
	MaxReplicas          int    `json:"max_replicas"`
}

// deviceView is one candidate device. FreeMiB is zero when the device was not
// observed (no llama.cpp library); Theoretical then reports that its name is
// informational.
type deviceView struct {
	Name        string
	Backend     string
	FreeMiB     uint64 // usable now, after the driver margin
	CapMiB      uint64 // usable when empty, after the driver margin
	Theoretical bool
}

// planDevices is the candidate set with the split the runtime would use.
// Auto is true when no -devices or -device-count was given and devices were detected:
// the shared planner then chooses devices and ratios like the Manager.
type planDevices struct {
	views  []deviceView
	auto   bool
	ratios []uint64 // layer split weights, nil for even
}

func runPlan(args []string, out io.Writer) error {
	var opts infer.CPUOptions
	fs, svc := newOperatorFlags("plan", out, &opts)
	modelPath := fs.String("model", "", "GGUF checkpoint, or a model ID with -config")
	configPath := fs.String("config", "", "InferenceService YAML or JSON file")
	id := fs.String("id", "", "plan only this model ID from -config")
	image := fs.Bool("image", false, "plan a diffusion model: -model is the diffusion file, or -config image entries")
	devices := fs.String("devices", "", "comma-separated device names; informational without a llama.cpp library")
	deviceCount := fs.Int("device-count", 0, "identical theoretical devices to plan (default 1; ignored when -devices is set)")
	replicas := fs.Int("replicas", 1, "instances sharing each device budget")
	reserve := fs.Uint64("reserve-mib", 0, "per-device budget in MiB (default: detected free memory, else unknown)")
	prefixSlots := fs.Int("prefix-slots", 0, "independent automatic KV prefix slots (0..8)")
	asJSON := fs.Bool("json", false, "emit a stable machine-readable report")
	fs.StringVar(&opts.SplitMode, "split-mode", "", "multi-device split to plan: layer (default), row (SYCL only; falls back to layer), tensor or auto")
	fs.IntVar(&opts.CPUExperts, "cpu-experts", 0, "MoE models: routed experts of -1 all or N blocks in host memory")
	fs.StringVar(&opts.KVPlacement, "kv-placement", "", "KV cache placement: device (default) or host")
	fs.Usage = func() {
		fmt.Fprintln(out, "usage: tingly-infer plan (-model FILE | -config FILE) [options]")
		fmt.Fprintln(out, "Estimates weights, KV and workspace per device without loading weights.")
		fmt.Fprintln(out, "Common options: -context 2048 -parallel 1 -sessions 0 -kv-type f16")
		fmt.Fprintln(out, "                -devices cuda0,cuda1 -device-count 2 -replicas 1 -reserve-mib 8192 -json")
		fs.PrintDefaults()
	}
	if err := parseOperatorFlags(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *configPath == "" && *modelPath == "" {
		fs.Usage()
		return errors.New("plan requires -model FILE or -config FILE")
	}
	if *configPath != "" && *modelPath != "" && *id == "" {
		// With a config file, -model names an entry rather than a path.
		*id = *modelPath
	}
	if *replicas < 1 || *replicas > infer.MaxReplicas {
		return fmt.Errorf("plan: replicas must be 1..%d", infer.MaxReplicas)
	}
	if *configPath == "" && *id != "" {
		return errors.New("plan: -id requires -config")
	}
	explicit := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { explicit[f.Name] = true })
	if explicit["prefix-slots"] {
		opts.PrefixSlots = *prefixSlots
	}
	if *configPath != "" && !explicit["replicas"] {
		*replicas = 0 // use each entry's replica count
	}
	// A device plan assumes every layer is offloaded unless the operator says
	// otherwise. CPU-sized weights would otherwise understate the footprint.
	if !explicit["offload-layers"] && (*devices != "" || *deviceCount > 0 || *reserve > 0 || opts.VDevice != "") {
		opts.OffloadLayers = -1
	}

	var configs []infer.ModelConfig
	if *configPath != "" {
		_, entries, err := readServiceConfig(*configPath, fs)
		if err != nil {
			return fmt.Errorf("config %s: %w", *configPath, err)
		}
		if err := applyDigestCacheFile(&opts, svc.digestCacheFile); err != nil {
			return err
		}
		configs, err = resolveModelsWith(*configPath, entries, opts, svc.pinned, nil)
		if err != nil {
			return fmt.Errorf("config %s: %w", *configPath, err)
		}
	} else {
		if err := applyDigestCacheFile(&opts, svc.digestCacheFile); err != nil {
			return err
		}
		if *image {
			m := infer.ImageModel{Diffusion: *modelPath}
			configs = []infer.ModelConfig{{Image: &m, Options: opts}}
		} else {
			configs = []infer.ModelConfig{{Path: *modelPath, Options: opts}}
		}
	}

	views, err := discoverPlanDevices(*devices, *deviceCount, planLibrary(svc.lib), opts.VDevice)
	if err != nil {
		return err
	}
	// FitCapacity needs one budget per device. Explicit -reserve-mib wins;
	// otherwise use the smallest detected free amount, and report the budget as
	// unknown only when no device was observed.
	effectiveBudget, budgetKnown := planBudget(views, *reserve)
	cat, _ := catalog.Load()
	totalMem, availMem, memOK := hostMemory()
	if opts.VDevice != "" {
		// The simulated machine's host memory, not this one's.
		sim, err := vdev.Shared(opts.VDevice)
		if err != nil {
			return fmt.Errorf("plan: %w", err)
		}
		totalMem, availMem, err = sim.Host("")
		memOK = err == nil
	}

	var results []planResult
	for i := range configs {
		cfg := &configs[i]
		if *id != "" && !planMatches(cfg.ID, i, *id) {
			continue
		}
		if *image && cfg.Image == nil {
			continue
		}
		r := *replicas
		if r == 0 {
			r = max(1, len(cfg.Replicas))
		}
		var res planResult
		if cfg.Image != nil {
			res, err = buildImagePlan(cfg, r, views, *reserve, effectiveBudget, budgetKnown)
		} else if cfg.Speech != nil {
			res, err = buildSpeechPlan(cfg, r, effectiveBudget)
		} else {
			res, err = buildTextPlan(cfg, r, views, *reserve, effectiveBudget, budgetKnown, *devices == "" && *deviceCount == 0)
		}
		if err != nil {
			return err
		}
		res.RAM = planRAMGuidance(cat, cfg.ID, configModelPath(cfg), totalMem, availMem, memOK)
		if opts.VDevice != "" {
			res.Assumptions = append(res.Assumptions, "devices are simulated (vdevice "+opts.VDevice+"), not this machine's")
			if memOK {
				hostFit(&res, availMem>>20, r)
			}
		}
		results = append(results, res)
	}
	if len(results) == 0 {
		if *id != "" {
			return fmt.Errorf("plan: no model matches %q", *id)
		}
		return errors.New("plan: the configuration declares no matching model")
	}

	failed := false
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	for i, res := range results {
		if *asJSON {
			if err := enc.Encode(res); err != nil {
				return err
			}
		} else {
			if i > 0 {
				fmt.Fprintln(out)
			}
			printPlan(out, res)
		}
		if !res.Summary.Fits {
			failed = true
		}
	}
	if failed {
		return exitStatus(1)
	}
	return nil
}

// hostFit checks a text plan's host memory against the simulated host's
// free memory: replicas each keep Summary.HostMiB there. A real host's free
// memory moves with everything else running, so only RAM guidance is given
// for it.
func hostFit(res *planResult, availableMiB uint64, replicas int) {
	if res.Kind != "text" || res.Error != "" {
		return
	}
	res.Summary.HostAvailableMiB = availableMiB
	need := res.Summary.HostMiB * uint64(max(replicas, 1))
	if need <= availableMiB || !res.Summary.Fits {
		return
	}
	res.Summary.Fits, res.Summary.Maximum, res.Summary.LimitedBy = false, 0, "host memory"
	res.Recommendation = fmt.Sprintf("does not fit: needs %d MiB of host memory, %d MiB available on the simulated host", need, availableMiB)
}

// planMatches accepts a configured ID, or the "models[i]" label validate uses
// for an entry without an ID.
func planMatches(id string, index int, want string) bool {
	return id == want || id == "" && want == fmt.Sprintf("models[%d]", index)
}

// planLibrary resolves the service library setting like startup does. "none"
// disables native discovery; "auto" expands to the platform pack when present.
func planLibrary(lib string) string {
	if lib == "none" {
		return ""
	}
	if lib == "auto" {
		if resolved, err := profile.Library(deviceProfile, lib, false); err == nil {
			return resolved
		}
		return ""
	}
	return lib
}

// discoverPlanDevices returns the devices to report. Names are informational
// when no llama.cpp library was configured or discovered; the caller still
// prints estimates, marked theoretical.
// With vdevice set, the devices come from that simulated machine instead.
func discoverPlanDevices(names string, count int, lib, vdevice string) ([]deviceView, error) {
	if names == "" && count == 0 {
		count = -1 // every detected device; the planner chooses among them
	}
	var detected []infer.Device
	discovered := false
	if vdevice != "" {
		sim, err := vdev.Shared(vdevice)
		if err != nil {
			return nil, fmt.Errorf("plan: %w", err)
		}
		list, err := vdev.PlacementDevices(sim, "")
		if err != nil {
			return nil, fmt.Errorf("plan: %w", err)
		}
		if len(list) == 0 && names == "" {
			// A CPU-only simulated machine: plan for the host, not for a
			// theoretical device of unknown size.
			return nil, nil
		}
		detected, discovered = list, true
	} else if lib != "" && lib != "auto" {
		list, err := infer.LlamaDevices(lib)
		if err != nil {
			return nil, fmt.Errorf("plan: list devices from %s: %w", lib, err)
		}
		detected, discovered = list, true
	}
	var views []deviceView
	if names != "" {
		seen := map[string]bool{}
		for _, name := range strings.Split(names, ",") {
			if name == "" || seen[name] {
				return nil, fmt.Errorf("plan: empty or duplicate device %q", name)
			}
			seen[name] = true
			view := deviceView{Name: name, Theoretical: true}
			for _, d := range detected {
				if d.Name == name {
					r := planner.Usable(planner.Device{Name: d.Name, Backend: d.Backend, FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes})
					view.Theoretical, view.Backend, view.FreeMiB, view.CapMiB = false, d.Backend, r.FreeMiB, r.CapMiB
				}
			}
			if discovered && view.Theoretical {
				var available []string
				for _, d := range detected {
					available = append(available, fmt.Sprintf("%s [%s]", d.Name, d.Backend))
				}
				return nil, fmt.Errorf("plan: no device %q (detected %s)", name, strings.Join(available, ", "))
			}
			views = append(views, view)
		}
	} else {
		if count < 0 && len(detected) > 0 {
			count = len(detected)
		}
		if count <= 0 {
			count = 1
		}
		if len(detected) > 0 && count > len(detected) {
			count = len(detected)
		}
		if len(detected) == 0 {
			for i := 0; i < count; i++ {
				views = append(views, deviceView{Name: fmt.Sprintf("device%d", i), Theoretical: true})
			}
		} else {
			for _, d := range detected[:count] {
				r := planner.Usable(planner.Device{Name: d.Name, Backend: d.Backend, FreeBytes: d.FreeBytes, TotalBytes: d.TotalBytes})
				views = append(views, deviceView{Name: d.Name, Backend: d.Backend, FreeMiB: r.FreeMiB, CapMiB: r.CapMiB})
			}
		}
	}
	return views, nil
}

// buildTextPlan applies the shared admission estimator to one instance.
func buildTextPlan(cfg *infer.ModelConfig, replicas int, views []deviceView, reserve, effectiveBudget uint64, budgetKnown, auto bool) (planResult, error) {
	o := cfg.Options
	if o.Context == 0 {
		o.Context = model.DefaultContext
	}
	if o.Parallel == 0 {
		o.Parallel = 1
	}
	res := planResult{
		Command: "plan", Schema: planSchema, Kind: "text",
		Model:   planModel{ID: cfg.ID, Name: filepath.Base(cfg.Path)},
		Request: planRequest{Context: o.Context, Parallel: o.Parallel, Sessions: o.Sessions, PrefixSlots: o.PrefixSlots, KVType: o.KVType.String(), OffloadLayers: o.OffloadLayers, Replicas: replicas, Devices: len(views), BudgetMiB: effectiveBudget},
	}
	desc, err := model.Describe(cfg.Path)
	if err != nil {
		return res, fmt.Errorf("plan %s: %w", cfg.Path, err)
	}
	if desc.Name != "" {
		res.Model.Name = desc.Name
	}
	res.Model.Architecture = desc.Architecture
	res.Model.Quantization = desc.Quantization
	res.Model.FileBytes = uint64(desc.FileBytes)
	res.Model.MaxContext = desc.Context
	res.Model.Blocks = desc.KV.Blocks
	if desc.EmbeddingOnly {
		return buildEmbeddingPlan(res, desc, replicas, views, reserve, effectiveBudget, budgetKnown), nil
	}
	var projectorBytes uint64
	if o.MMProj != "" {
		info, err := model.ResolveProjector(o.MMProj)
		if err != nil {
			return res, fmt.Errorf("plan %s: projector %s: %w", cfg.Path, o.MMProj, err)
		}
		projectorBytes = uint64(info.Size)
	}
	// The options are already resolved by the config loader; only the limits
	// that shape the token-position budget are re-checked here.
	if err := runtimepkg.ValidateCapacity(o.Context, o.Parallel, o.Sessions, o.PrefixSlots, extraContexts(o)); err != nil {
		return planInfeasible(res, err.Error())
	}
	if o.Context > desc.Context {
		return planInfeasible(res, fmt.Sprintf("context %d exceeds the model window %d", o.Context, desc.Context))
	}
	spec := model.Spec{KV: desc.KV, Weights: desc.Weights, Info: model.Info{Projector: model.Component{Size: int64(projectorBytes)}, Architecture: desc.Architecture, Experts: desc.Experts, Hadamard: desc.Hadamard}}
	if len(views) == 0 {
		// No device (a CPU-only machine): everything runs on the host.
		o.OffloadLayers, o.CPUExperts, o.KVPlacement = 0, 0, ""
		res.Request.OffloadLayers = 0
	}
	c := runtimepkg.EstimateCapacity(uint64(desc.FileBytes), spec, o)
	if c.KVBytesPerToken == 0 {
		return res, fmt.Errorf("plan %s: GGUF header lacks attention geometry; cannot estimate KV", cfg.Path)
	}
	var ratios []uint64
	tier := 0 // blocks whose experts the expert tier keeps on the host
	observed := len(views) > 0 && !views[0].Theoretical
	if auto && observed && o.OffloadLayers != 0 {
		// The same planner the Manager runs at load time, on current free
		// memory: one device, several of one backend, partial offload, CPU.
		var blocks uint64
		if o.OffloadLayers == -1 {
			blocks = desc.KV.Blocks
		}
		policy := planner.Policy{NoEvict: true, SplitMode: o.SplitMode, NoTensor: planner.TensorSupport(desc.Architecture, desc.Hadamard)}
		if o.SplitMode == planner.SplitAuto {
			// Simulated devices carry their own topology; real CUDA cards
			// report theirs through nvidia-smi.
			// The first node, as discoverPlanDevices lists its devices.
			if o.VDevice != "" {
				sim, err := vdev.Shared(o.VDevice)
				if err != nil {
					return res, fmt.Errorf("plan %s: %w", cfg.Path, err)
				}
				policy.Links = vdev.Links(sim, "")
			} else {
				policy.Links = planner.ProbeNVLinks()
			}
		}
		if o.OffloadLayers != -1 {
			policy.MaxLevel = planner.LevelMultiDevice
		}
		var rooms []planner.Room
		for _, v := range views {
			r := planner.Room{Name: v.Name, Backend: v.Backend, FreeMiB: v.FreeMiB, CapMiB: v.CapMiB}
			if reserve > 0 {
				r.FreeMiB, r.CapMiB = reserve, reserve
			}
			rooms = append(rooms, r)
		}
		base := runtimepkg.Demand(c, blocks)
		demand := runtimepkg.TensorDemand(cfg.Path, spec, o, base)
		if p, err := planner.Plan(rooms, demand, policy); err == nil {
			res.Placement = &p
			if p.Level != planner.LevelCPU {
				var chosen []deviceView
				for _, name := range p.Partition.Devices {
					for _, v := range views {
						if v.Name == name {
							chosen = append(chosen, v)
						}
					}
				}
				views, ratios = chosen, p.Partition.Ratios
				res.Request.Devices = len(views)
				if p.OffloadLayers > 0 {
					o.OffloadLayers = p.OffloadLayers
					res.Request.OffloadLayers = p.OffloadLayers
					c = runtimepkg.EstimateCapacity(uint64(desc.FileBytes), spec, o)
				}
				tier = p.CPUExperts
			}
		}
	} else if o.Split != "" && len(views) > 1 {
		ratios = splitRatios(o.Split, len(views))
	}
	// Host experts (explicit rules or the expert tier) leave every
	// device's weights, as the planner's demand already does.
	c = planHostExperts(c, cfg.Path, desc, o, tier)
	res.Request.Contexts = c.Contexts
	res.Model.ProjectorBytes = c.ProjectorBytes
	res.Model.AdapterBytes = c.AdapterBytes
	res.Assumptions = textAssumptions(c, views)
	res.Model.WeightSource = c.WeightSource
	res.Devices = textDevices(c, views, ratios, reserve)
	var budgets []uint64
	if budgetKnown {
		for _, v := range views {
			if reserve > 0 {
				budgets = append(budgets, reserve)
			} else {
				budgets = append(budgets, v.FreeMiB)
			}
		}
	}
	if len(ratios) == 0 {
		for range views {
			ratios = append(ratios, 1)
		}
	}
	maximum, limited := runtimepkg.FitCapacity(c, ratios, budgets, replicas)
	for i := range res.Devices {
		res.Devices[i].MaxSlots, res.Devices[i].LimitedBy = maximum, limited
	}
	res.Summary = planSummary{Unit: "context", Requested: c.Slots, Maximum: maximum, Fits: c.Slots <= maximum, LimitedBy: limited}
	switch {
	case len(views) == 0 || o.OffloadLayers == 0:
		res.Summary.HostMiB = mibBytes(c.TotalBytes)
	case res.Placement != nil && res.Placement.Level == planner.LevelCPU:
		res.Summary.HostMiB = res.Placement.HostMiB + c.WorkspaceMiB
	default:
		res.Summary.HostMiB = mibBytes(c.HostWeightBytes)
		if c.KVHost {
			res.Summary.HostMiB += c.KVMiB
		}
	}
	res.Recommendation = textRecommendation(res, c)
	if o.OffloadLayers != 0 && (o.CPUExperts != 0 || len(o.TensorOverrides) > 0) && c.HostWeightBytes > 0 {
		res.Recommendation += fmt.Sprintf("; %s in host memory (~%d MiB of host weights)", hostRulesText(o), mibBytes(c.HostWeightBytes))
	}
	if p := res.Placement; p != nil {
		res.Recommendation += "; automatic placement: " + describePlacement(*p)
	}
	return res, nil
}

// planHostExperts moves what stays in host memory under explicit tensor
// rules (o.CPUExperts, CPU tensor overrides) or the expert tier (tier
// blocks) out of the devices' weights, so the per-device rows and the fit
// see the same device demand as the planner. The blocks follow the
// backend's rule: every expert block, or n spread over them.
func planHostExperts(c runtimepkg.CapacityEstimate, path string, desc model.Descriptor, o infer.CPUOptions, tier int) runtimepkg.CapacityEstimate {
	if o.OffloadLayers == 0 {
		return c
	}
	n := o.CPUExperts
	if n == 0 {
		n = tier
	}
	var blocks []int
	if desc.Weights != nil && n != 0 {
		for i, b := range desc.Weights.Blocks {
			if b.Experts > 0 {
				blocks = append(blocks, i)
			}
		}
		if n > 0 && n < len(blocks) {
			blocks = planner.SpreadExperts(n, blocks)
		}
	}
	if len(o.TensorOverrides) > 0 || (o.CPUExperts != 0 && blocks == nil) {
		// Generic rules: only their total is known.
		return c.WithHostExperts(nil, runtimepkg.HostTensorBytes(path, o))
	}
	if blocks == nil {
		return c
	}
	return c.WithHostExperts(blocks, 0)
}

// hostRulesText names explicit host rules for the recommendation.
func hostRulesText(o infer.CPUOptions) string {
	switch {
	case len(o.TensorOverrides) > 0:
		return "CPU tensor overrides keep their tensors"
	case o.CPUExperts < 0:
		return "routed experts of every block"
	default:
		return fmt.Sprintf("routed experts of %d blocks", o.CPUExperts)
	}
}

// buildSpeechPlan sizes one whisper model. It runs on the CPU in a supervised
// worker, so there is no KV cache or device placement to estimate.
func buildSpeechPlan(cfg *infer.ModelConfig, replicas int, effectiveBudget uint64) (planResult, error) {
	spec, err := infer.DescribeSpeechModel(*cfg)
	if err != nil {
		return planResult{}, fmt.Errorf("plan speech: %w", err)
	}
	res := planResult{
		Command: "plan", Schema: planSchema, Kind: "speech",
		Model:   planModel{ID: cfg.ID, Name: filepath.Base(spec.Path), FileBytes: uint64(spec.Size)},
		Request: planRequest{Replicas: replicas, Devices: 1, BudgetMiB: effectiveBudget},
		Assumptions: []string{
			"whisper.cpp model: weights = ggml file size",
			"one supervised worker process per replica; no KV cache, device placement or prefetch",
			"CPU runtime; a GPU build may use a different footprint",
		},
		Summary:        planSummary{Unit: "replica", Requested: replicas, Maximum: -1, Fits: true},
		Recommendation: fmt.Sprintf("runs in a supervised worker; weights %s", humanMiB(uint64(spec.Size))),
	}
	return res, nil
}

func extraContexts(o infer.CPUOptions) int {
	if o.Batch && len(o.Adapters) > 0 {
		return o.Parallel
	}
	return 0
}

// buildEmbeddingPlan reports an encoder-only checkpoint. It has no KV cache,
// so only its weights are sized; a config that also serves chat models must
// not fail because of it.
func buildEmbeddingPlan(res planResult, desc model.Descriptor, replicas int, views []deviceView, reserve, effectiveBudget uint64, budgetKnown bool) planResult {
	res.Kind = "embedding"
	res.Request.Contexts = 0
	res.Assumptions = []string{
		"encoder-only model: weights only, no KV cache or per-context workspace",
		"weights = GGUF file size",
	}
	theoretical := false
	for _, v := range views {
		theoretical = theoretical || v.Theoretical
	}
	if theoretical {
		res.Assumptions = append(res.Assumptions, "estimates are theoretical: no native library or device was queried")
	}
	perDevice := ceilDiv(uint64(desc.FileBytes), uint64(len(views)))
	for _, v := range views {
		budget := reserve
		if budget == 0 {
			budget = v.FreeMiB
		}
		res.Devices = append(res.Devices, planDevice{
			Name: v.Name, Theoretical: v.Theoretical, WeightsBytes: perDevice,
			TotalBytes: perDevice, TotalMiB: mibBytes(perDevice),
			BudgetMiB: budget, BudgetSource: budgetSource(reserve, v),
		})
	}
	maxReplicas := -1
	if budgetKnown {
		maxReplicas = min(len(views)*int(effectiveBudget/max(mibBytes(perDevice), 1)), infer.MaxReplicas)
	}
	res.Summary = planSummary{Unit: "replica", Requested: replicas, Maximum: maxReplicas, Fits: maxReplicas < 0 || replicas <= maxReplicas, LimitedBy: "memory"}
	switch {
	case maxReplicas < 0:
		res.Recommendation = fmt.Sprintf("budget unknown: each replica needs %d MiB of weights", mibBytes(perDevice))
	case replicas <= maxReplicas:
		res.Recommendation = fmt.Sprintf("fits %d %s; no KV cache to size", replicas, plural("replica", replicas))
	default:
		res.Recommendation = fmt.Sprintf("does not fit: %d %s fit the budget", maxReplicas, plural("replica", maxReplicas))
	}
	return res
}

func planInfeasible(res planResult, reason string) (planResult, error) {
	res.Error = reason
	res.Assumptions = []string{}
	res.Devices = []planDevice{}
	res.Summary = planSummary{Unit: "context", Requested: res.Request.Parallel + res.Request.Sessions + res.Request.PrefixSlots, Fits: false}
	res.Recommendation = "infeasible: " + reason
	return res, nil
}

func textAssumptions(c runtimepkg.CapacityEstimate, views []deviceView) []string {
	weights := "weights = GGUF file size; partial offload approximates layers with 20% slack"
	split := "weights and KV follow the layer split: automatic placement uses the room left after workspaces (as the Manager), -split its weights, otherwise even; every device charges a full workspace per context"
	workspace := "workspace = 256 MiB per allocated context per device"
	if c.WeightSource == "tensors" {
		weights = "weights = GGUF tensor table: the output layer and offloaded blocks on devices (llama.cpp offloads the output layer first), token embeddings on the host"
		split = "layers follow llama.cpp's tensor_split assignment (contiguous layers by ratio, output layer on the last device) and KV follows its layer: automatic placement uses the room left after workspaces (as the Manager), -split its weights, otherwise even; every device charges a full workspace per context"
		workspace = fmt.Sprintf("workspace = estimated compute buffer, 4 B x %d x (n_vocab + 4 n_embd + 2 n_ff), at least 256 MiB: %d MiB per allocated context per device", runtimepkg.ComputeUbatch, c.WorkspacePerContext())
	}
	assumptions := []string{
		weights,
		"projector and LoRA adapter files are charged whole",
		"KV = padded context (multiples of 256) x blocks x (row(K) + row(V)) using ggml block sizes: f16 64 B, q8_0 34 B, q4_0 18 B per 32 elements",
		workspace,
		"device budget is admission arithmetic; driver overhead, CUDA contexts and temporary ggml buffers are not included",
		split,
	}
	theoretical := false
	for _, v := range views {
		theoretical = theoretical || v.Theoretical
	}
	if theoretical {
		assumptions = append(assumptions, "estimates are theoretical: no native library or device was queried")
	}
	return assumptions
}

func textDevices(c runtimepkg.CapacityEstimate, views []deviceView, ratios []uint64, reserve uint64) []planDevice {
	var sum uint64
	for _, r := range ratios {
		sum += r
	}
	out := make([]planDevice, 0, len(views))
	split := ratios
	if len(split) != len(views) || sum == 0 {
		split = make([]uint64, len(views))
		for i := range split {
			split[i] = 1
		}
	}
	weightsMiB, kvShare := runtimepkg.DeviceParts(c, split)
	for i, v := range views {
		deviceBudget := reserve
		if deviceBudget == 0 {
			deviceBudget = v.FreeMiB
		}
		// part scales a size by this device's share of the layer split.
		r, total := uint64(1), uint64(len(views))
		if len(ratios) == len(views) && sum > 0 {
			r, total = ratios[i], sum
		}
		part := func(n uint64) uint64 { return ceilDiv(n*r, total) }
		weightBytes, kvPart := part(c.WeightBytes), part
		if c.WeightSource == "tensors" {
			// Per-layer split: the output layer sits on the last device, so
			// weights and KV do not follow the ratio.
			fixedMiB := ceilDiv((c.ProjectorBytes+c.AdapterBytes+1<<20-1)>>20*r, total)
			weightBytes = (weightsMiB[i] - min(fixedMiB, weightsMiB[i])) << 20
			kvPart = func(n uint64) uint64 { return uint64(float64(n)*kvShare[i] + 0.999999) }
		}
		if c.KVHost {
			kvPart = func(uint64) uint64 { return 0 }
		}
		totalBytes := weightBytes + part(c.ProjectorBytes+c.AdapterBytes) + kvPart(c.KVBytesPerSlot)*uint64(c.Contexts) + c.WorkspaceBytes
		out = append(out, planDevice{
			Name:            v.Name,
			Theoretical:     v.Theoretical,
			WeightsBytes:    weightBytes,
			ProjectorBytes:  part(c.ProjectorBytes),
			AdapterBytes:    part(c.AdapterBytes),
			KVBytesPerToken: kvPart(c.KVBytesPerToken),
			KVBytesPerSlot:  kvPart(c.KVBytesPerSlot),
			KVBytes:         kvPart(c.KVBytesPerSlot) * uint64(c.Contexts),
			WorkspaceBytes:  c.WorkspaceBytes,
			TotalBytes:      totalBytes,
			TotalMiB:        weightsMiB[i] + uint64(float64(c.KVMiBPerSlot)*kvShare[i]+0.999999)*uint64(c.Contexts) + c.WorkspacePerContext()*uint64(c.Contexts),
			BudgetMiB:       deviceBudget,
			BudgetSource:    budgetSource(reserve, v),
		})
	}
	return out
}

// splitRatios converts -split weights to integer ratios; invalid input
// falls back to an even split, which option validation reports separately.
func splitRatios(split string, n int) []uint64 {
	parts := strings.Split(split, ",")
	if len(parts) != n {
		return nil
	}
	out := make([]uint64, n)
	for i, p := range parts {
		f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil || !(f > 0) || f > 1e9 {
			return nil
		}
		out[i] = max(1, uint64(f*1000+0.5))
	}
	return out
}

func budgetSource(reserve uint64, v deviceView) string {
	switch {
	case reserve > 0:
		return "reserve-mib"
	case !v.Theoretical:
		return "device free"
	default:
		return "unknown"
	}
}

// planBudget returns the per-device budget used for fitting and whether it is
// actually known. A detected device that reports zero free memory is a known
// zero; only an unobserved (theoretical) device leaves the budget unknown.
func planBudget(views []deviceView, reserve uint64) (uint64, bool) {
	if reserve > 0 {
		return reserve, true
	}
	var lowest uint64
	observed := false
	for _, v := range views {
		if v.Theoretical {
			continue
		}
		if !observed || v.FreeMiB < lowest {
			lowest = v.FreeMiB
		}
		observed = true
	}
	return lowest, observed
}

// describePlacement renders a planner result in one line.
func describePlacement(p planner.Placement) string {
	switch p.Level {
	case planner.LevelCPU:
		return "cpu only"
	case planner.LevelOffload:
		if p.CPUExperts > 0 {
			return fmt.Sprintf("experts of %d blocks on the host (~%d MiB), every layer on %s", p.CPUExperts, p.HostMiB, strings.Join(p.Partition.Devices, ","))
		}
		depth := fmt.Sprintf("%d offload layers", p.OffloadLayers)
		if p.OffloadLayers <= 0 {
			depth = fmt.Sprintf("%.0f%% of layers", p.Fraction*100)
		}
		return fmt.Sprintf("partial offload, %s on %s, ~%d MiB on the host", depth, strings.Join(p.Partition.Devices, ","), p.HostMiB)
	}
	s := string(p.Level) + " on " + strings.Join(p.Partition.Devices, ",")
	if len(p.Partition.Ratios) > 1 {
		parts := make([]string, len(p.Partition.Ratios))
		for i, r := range p.Partition.Ratios {
			parts[i] = strconv.FormatUint(r, 10)
		}
		s += " " + p.Partition.Kind + " split " + strings.Join(parts, ",")
	}
	if p.Reason != "" {
		s += " (" + p.Reason + ")"
	}
	return s
}

func textRecommendation(res planResult, c runtimepkg.CapacityEstimate) string {
	if !res.Summary.Fits {
		return fmt.Sprintf("does not fit as requested: %d of %d contexts fit each replica; lower -parallel/-sessions/-prefix-slots to %d", res.Summary.Maximum, res.Summary.Requested, res.Summary.Maximum)
	}
	limit := ""
	if res.Summary.Maximum > res.Summary.Requested {
		limit = fmt.Sprintf("; headroom for %d", res.Summary.Maximum-res.Summary.Requested)
	}
	perContext := float64(c.TotalMiB)
	if len(res.Devices) > 0 && c.Contexts > 0 {
		perContext = float64(res.Devices[0].TotalMiB) / float64(c.Contexts)
	}
	return fmt.Sprintf("fits %d %s per replica%s (%s, %.1f MiB per context)", c.Slots, plural("context", c.Slots), limit, res.Summary.LimitedBy, perContext)
}

// buildImagePlan estimates a diffusion model from its component files. sd.cpp
// admits one generation at a time per replica, so the report counts replicas
// rather than KV contexts.
func buildImagePlan(cfg *infer.ModelConfig, replicas int, views []deviceView, reserve, effectiveBudget uint64, budgetKnown bool) (planResult, error) {
	spec, err := runtimepkg.DescribeImageModel(*cfg)
	if err != nil {
		return planResult{}, fmt.Errorf("plan image: %w", err)
	}
	res := planResult{
		Command: "plan", Schema: planSchema, Kind: "image",
		Model:   planModel{ID: spec.ID, Architecture: "image"},
		Request: planRequest{Replicas: replicas, Devices: len(views), BudgetMiB: effectiveBudget},
	}
	var weightsMiB, componentBytes uint64
	for _, f := range spec.Files {
		res.Model.Components = append(res.Model.Components, planComponent{Role: f.Role, Format: f.Format, Architecture: f.Architecture, Bytes: f.Size})
		componentBytes += uint64(f.Size)
		weightsMiB += mibBytes(uint64(f.Size))
	}
	defaultTotal := spec.EstimateMiB(spec.Defaults.Width, spec.Defaults.Height)
	maxTotal := spec.EstimateMiB(spec.Defaults.MaxWidth, spec.Defaults.MaxHeight)
	res.Model.FileBytes = componentBytes
	res.Image = &planImage{
		Width: spec.Defaults.Width, Height: spec.Defaults.Height,
		MaxWidth: spec.Defaults.MaxWidth, MaxHeight: spec.Defaults.MaxHeight,
		WorkingSetMiBPerMP:   spec.Defaults.WorkingSetMiBPerMP,
		WeightsMiB:           weightsMiB,
		DefaultWorkingSetMiB: defaultTotal - min(weightsMiB, defaultTotal),
		DefaultTotalMiB:      defaultTotal,
		MaxWorkingSetMiB:     maxTotal - min(weightsMiB, maxTotal),
		MaxTotalMiB:          maxTotal,
		MaxReplicas:          -1,
	}
	res.Devices = imageDevices(views, reserve, maxTotal)
	res.Assumptions = []string{
		"weights = sum of component file sizes, each rounded up to MiB",
		"working set = working_set_mib_per_megapixel x width x height / 1,000,000",
		"admission reserves the largest request (max width x max height), not the default size",
		"sd.cpp serves one generation at a time per replica; components are not split across devices",
	}
	if budgetKnown {
		perDevice := effectiveBudget / max(maxTotal, 1)
		res.Image.MaxReplicas = len(views) * int(perDevice)
	}
	maximum := res.Image.MaxReplicas
	fits := maximum < 0 || replicas <= maximum
	res.Summary = planSummary{Unit: "replica", Requested: replicas, Maximum: maximum, Fits: fits, LimitedBy: "memory"}
	switch {
	case maximum < 0:
		res.Recommendation = fmt.Sprintf("budget unknown: one replica reserves %d MiB; set -reserve-mib to check replicas", maxTotal)
	case fits:
		res.Recommendation = fmt.Sprintf("fits %d %s; one replica reserves %d MiB", replicas, plural("replica", replicas), maxTotal)
	default:
		res.Recommendation = fmt.Sprintf("does not fit: %d %s fit a %d MiB budget; lower -replicas or raise -reserve-mib", maximum, plural("replica", maximum), maxTotal)
	}
	return res, nil
}

func imageDevices(views []deviceView, reserve uint64, totalMiB uint64) []planDevice {
	out := make([]planDevice, 0, len(views))
	for _, v := range views {
		deviceBudget := reserve
		if deviceBudget == 0 {
			deviceBudget = v.FreeMiB
		}
		out = append(out, planDevice{Name: v.Name, Theoretical: v.Theoretical, TotalBytes: totalMiB << 20, TotalMiB: totalMiB, BudgetMiB: deviceBudget, BudgetSource: budgetSource(reserve, v)})
	}
	return out
}

func printPlan(out io.Writer, res planResult) {
	fmt.Fprintf(out, "plan: %s model %s\n", res.Kind, displayPlanModel(res.Model))
	if res.Error != "" {
		fmt.Fprintf(out, "  request context=%d parallel=%d sessions=%d prefix-slots=%d kv=%s replicas=%d devices=%d\n",
			res.Request.Context, res.Request.Parallel, res.Request.Sessions, res.Request.PrefixSlots, res.Request.KVType, res.Request.Replicas, res.Request.Devices)
		fmt.Fprintf(out, "plan: infeasible: %s\n", res.Error)
		return
	}
	if res.RAM != nil {
		fmt.Fprintf(out, "  memory: %s\n", res.RAM.Guidance)
	}
	switch res.Kind {
	case "image":
		printImagePlan(out, res)
	case "speech":
		printSpeechPlan(out, res)
	case "embedding":
		printEmbeddingPlan(out, res)
	default:
		printTextPlan(out, res)
	}
	fmt.Fprintln(out, "assumptions:")
	for _, a := range res.Assumptions {
		fmt.Fprintf(out, "  - %s\n", a)
	}
	maximum := fmt.Sprint(res.Summary.Maximum)
	if res.Summary.Maximum < 0 {
		fmt.Fprintf(out, "summary: %d %s requested; fit unknown\n", res.Summary.Requested, plural(res.Summary.Unit, res.Summary.Requested))
	} else {
		fmt.Fprintf(out, "summary: %d %s requested, %s fit; %s\n", res.Summary.Requested, plural(res.Summary.Unit, res.Summary.Requested), maximum, res.Summary.LimitedBy)
	}
	if res.Summary.HostAvailableMiB > 0 {
		fmt.Fprintf(out, "host: %d MiB per replica, %d MiB available on the simulated host\n", res.Summary.HostMiB, res.Summary.HostAvailableMiB)
	}
	fmt.Fprintf(out, "recommendation: %s\n", res.Recommendation)
}

func plural(unit string, n int) string {
	if n == 1 {
		return unit
	}
	return unit + "s"
}

func printEmbeddingPlan(out io.Writer, res planResult) {
	fmt.Fprintf(out, "  architecture %s, quantization %s, weights %s (%d B)\n", res.Model.Architecture, res.Model.Quantization, humanMiB(res.Model.FileBytes), res.Model.FileBytes)
	fmt.Fprintf(out, "  request replicas=%d devices=%d; encoder-only, no KV cache\n", res.Request.Replicas, res.Request.Devices)
	for _, d := range res.Devices {
		budget := "unknown"
		if d.BudgetSource != "unknown" {
			budget = fmt.Sprintf("%d MiB, %s", d.BudgetMiB, d.BudgetSource)
		}
		state := "observed"
		if d.Theoretical {
			state = "theoretical"
		}
		fmt.Fprintf(out, "device %s (%s, budget %s): weights %d B (%d MiB)\n", d.Name, state, budget, d.WeightsBytes, d.TotalMiB)
	}
}

func printTextPlan(out io.Writer, res planResult) {
	fmt.Fprintf(out, "  architecture %s, quantization %s, weights %s (%d B)\n", res.Model.Architecture, res.Model.Quantization, humanMiB(res.Model.FileBytes), res.Model.FileBytes)
	fmt.Fprintf(out, "  request context=%d parallel=%d sessions=%d prefix-slots=%d kv=%s offload-layers=%d replicas=%d devices=%d\n",
		res.Request.Context, res.Request.Parallel, res.Request.Sessions, res.Request.PrefixSlots, res.Request.KVType, res.Request.OffloadLayers, res.Request.Replicas, res.Request.Devices)
	for _, d := range res.Devices {
		budget := "unknown"
		if d.BudgetSource != "unknown" {
			budget = fmt.Sprintf("%d MiB, %s", d.BudgetMiB, d.BudgetSource)
		}
		state := "observed"
		if d.Theoretical {
			state = "theoretical"
		}
		fmt.Fprintf(out, "device %s (%s, budget %s):\n", d.Name, state, budget)
		fmt.Fprintf(out, "  weights %d B | projector %d B | adapters %d B\n", d.WeightsBytes, d.ProjectorBytes, d.AdapterBytes)
		fmt.Fprintf(out, "  KV %d B/token, %d B/slot x %d %s = %d B\n", d.KVBytesPerToken, d.KVBytesPerSlot, res.Request.Contexts, plural("context", res.Request.Contexts), d.KVBytes)
		fmt.Fprintf(out, "  workspace %s | total %d MiB\n", humanMiB(d.WorkspaceBytes), d.TotalMiB)
		fmt.Fprintf(out, "  max contexts %d", d.MaxSlots)
		if d.LimitedBy != "" {
			fmt.Fprintf(out, " (limited by %s)", d.LimitedBy)
		}
		fmt.Fprintln(out)
	}
}

func printSpeechPlan(out io.Writer, res planResult) {
	fmt.Fprintf(out, "  weights %s (%d B), %d replica(s)\n", humanMiB(res.Model.FileBytes), res.Model.FileBytes, res.Request.Replicas)
	fmt.Fprintf(out, "  CPU whisper.cpp worker; no KV cache or device placement\n")
}

func printImagePlan(out io.Writer, res planResult) {
	for _, c := range res.Model.Components {
		arch := ""
		if c.Architecture != "" {
			arch = ", " + c.Architecture
		}
		fmt.Fprintf(out, "  component %-10s %s (%s%s)\n", c.Role, humanMiB(uint64(c.Bytes)), c.Format, arch)
	}
	if res.Image == nil {
		return
	}
	img := res.Image
	fmt.Fprintf(out, "  default %dx%d (max %dx%d), working set %d MiB/megapixel\n", img.Width, img.Height, img.MaxWidth, img.MaxHeight, img.WorkingSetMiBPerMP)
	fmt.Fprintf(out, "  weights %d MiB + default working set %d MiB = %d MiB\n", img.WeightsMiB, img.DefaultWorkingSetMiB, img.DefaultTotalMiB)
	fmt.Fprintf(out, "  admission reserves the largest request: %d MiB + %d MiB = %d MiB\n", img.WeightsMiB, img.MaxWorkingSetMiB, img.MaxTotalMiB)
	for _, d := range res.Devices {
		budget := "unknown"
		if d.BudgetSource != "unknown" {
			budget = fmt.Sprintf("%d MiB, %s", d.BudgetMiB, d.BudgetSource)
		}
		state := "observed"
		if d.Theoretical {
			state = "theoretical"
		}
		fmt.Fprintf(out, "device %s (%s, budget %s): one replica reserves %d MiB\n", d.Name, state, budget, d.TotalMiB)
	}
	if img.MaxReplicas >= 0 {
		fmt.Fprintf(out, "  max replicas %d\n", img.MaxReplicas)
	}
}

func displayPlanModel(m planModel) string {
	name := m.Name
	if name == "" {
		name = m.ID
	}
	if name == "" {
		name = "model"
	}
	if m.ID != "" && m.ID != name {
		return fmt.Sprintf("%s (%s)", name, m.ID)
	}
	return name
}

func humanMiB(bytes uint64) string {
	return fmt.Sprintf("%.1f MiB", float64(bytes)/float64(1<<20))
}

func mibBytes(bytes uint64) uint64 { return (bytes + 1<<20 - 1) >> 20 }

func ceilDiv(n, d uint64) uint64 {
	if d == 0 {
		return 0
	}
	return (n + d - 1) / d
}
