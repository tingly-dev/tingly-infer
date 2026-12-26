package setup

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// Runtime identifies one pinned native runtime.
type Runtime string

const (
	RuntimeLlama   Runtime = "llama"
	RuntimeWhisper Runtime = "whisper"
	RuntimeSDCPP   Runtime = "sdcpp"
	RuntimeMLX     Runtime = "mlx"
)

// States reported for files and runtimes by Ensure, Doctor and Status.
const (
	StatePresent     = "present"
	StateFetched     = "fetched"
	StateInstalled   = "installed"
	StateSkipped     = "skipped"
	StateMissing     = "missing"
	StateMismatch    = "mismatch"
	StateInvalid     = "invalid"
	StateOutdated    = "outdated"
	StateUnsupported = "unsupported"
)

// FilePlan describes one pinned model file. RelPath is relative to
// Options.Dir; Path is inside the Hugging Face repository.
type FilePlan struct {
	Role     string
	RelPath  string
	Repo     string
	Revision string
	Path     string
	Size     int64
	SHA256   string
}

// RuntimeAsset is one pinned archive or wheel a runtime installs.
type RuntimeAsset struct {
	Name   string
	Size   int64
	SHA256 string
}

// RuntimePlan describes the native runtime a model needs on a host. RelDir is
// relative to Options.LibDir, for example b13368/linux-amd64-cpu for llama.cpp
// or sdcpp/master-1247-bb5af6a/linux-amd64-cpu for stable-diffusion.cpp.
type RuntimePlan struct {
	Runtime Runtime
	Version string
	Target  string
	RelDir  string
	// Required is true for the runtime a model needs to run on this host.
	Required bool
	// Supported is false when no pinned build exists for the target platform.
	Supported bool
	// Reason explains why the runtime is unsupported.
	Reason string
	// Note records an installation caveat, for example that the MLX runtime
	// builds libmlxc from source.
	Note   string
	Assets []RuntimeAsset
}

// ModelPlan is everything needed to run one catalog model on a host: the pinned
// files, their sizes and the runtime libraries for the target platform. Plan
// performs no network or filesystem work.
type ModelPlan struct {
	Model    catalog.Model
	Host     Host
	Files    []FilePlan
	Runtimes []RuntimePlan
	RAM      catalog.RAMFit
	// Device is the device side: devices, recommended placement and tier.
	Device DeviceFit
	// Fit merges RAM and device memory into the one verdict a model card shows.
	Fit      Fit
	Warnings []string
}

// Plan describes modelName (or the catalog default) for host. It uses the
// embedded catalog. A zero Host detects the running host.
func Plan(ctx context.Context, modelName string, host Host) (*ModelPlan, error) {
	cat, err := catalog.Load()
	if err != nil {
		return nil, err
	}
	return PlanFromCatalog(ctx, cat, modelName, host)
}

// PlanFromCatalog is Plan with an explicit catalog, for tests and callers with
// their own pinned table.
func PlanFromCatalog(ctx context.Context, cat *catalog.Catalog, modelName string, host Host) (*ModelPlan, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if cat == nil {
		var err error
		cat, err = catalog.Load()
		if err != nil {
			return nil, err
		}
	}
	var model *catalog.Model
	if modelName == "" {
		var err error
		model, err = cat.DefaultModel()
		if err != nil {
			return nil, err
		}
	} else {
		var ok bool
		model, ok = cat.Get(modelName)
		if !ok {
			return nil, fmt.Errorf("setup: unknown model %q (available: %s)", modelName, strings.Join(cat.Names(), ", "))
		}
	}
	if host.zero() {
		host = DetectHost()
	} else {
		host = host.detect().resolved()
	}
	p := &ModelPlan{
		Model: *model,
		Host:  host,
		RAM:   model.CheckRAM(host.TotalRAM, host.AvailableRAM, host.RAMKnown),
	}
	for _, f := range model.Files {
		p.Files = append(p.Files, FilePlan{
			Role: f.Role, RelPath: filepath.Join("models", model.Name, f.Dest),
			Repo: f.Repo, Revision: f.Revision, Path: f.Path,
			Size: f.Size, SHA256: f.SHA256,
		})
	}
	if kind := runtimeForHardware(model.Hardware); kind != "" {
		rt, err := PlanRuntime(kind, host)
		if err != nil {
			return nil, err
		}
		rt.Required = runtimeRequired(model.Hardware)
		if !rt.Supported {
			msg := rt.Reason
			if rt.Note != "" {
				msg += "; " + rt.Note
			}
			p.Warnings = append(p.Warnings, msg+"; continuing without it")
		}
		p.Runtimes = append(p.Runtimes, rt)
	}
	if p.RAM.Verdict == catalog.RAMInsufficient || p.RAM.Verdict == catalog.RAMTight {
		p.Warnings = append(p.Warnings, "memory: "+p.RAM.Describe())
	}
	target := ""
	if len(p.Runtimes) > 0 {
		target = p.Runtimes[0].Target
	}
	p.Device = planDevices(model, host, target)
	p.Fit = mergeFit(p.RAM, p.Device, host)
	return p, nil
}

// runtimeForHardware maps a catalog hardware class to the native runtime it
// needs beyond GoInfer. Speech uses whisper.cpp, image uses
// stable-diffusion.cpp, MLX directories use the mlx-c runtime, and the rest
// use llama.cpp.
// runtimeRequired reports whether a model class cannot run without its native
// runtime. CPU and embedding models may fall back to GoInfer when llama.cpp is
// absent, so their runtime is installed by default but optional for Doctor.
func runtimeRequired(hw catalog.Hardware) bool {
	switch hw {
	case catalog.HardwareCPU, catalog.HardwareEmbedding:
		return false
	}
	return true
}

func runtimeForHardware(hw catalog.Hardware) Runtime {
	switch hw {
	case catalog.HardwareSpeech:
		return RuntimeWhisper
	case catalog.HardwareImage:
		return RuntimeSDCPP
	case catalog.HardwareMLX:
		return RuntimeMLX
	default:
		return RuntimeLlama
	}
}

// cpuFallback keeps whisper.cpp and stable-diffusion.cpp on their CPU build
// when no build is pinned for the GPU profile, so a CUDA host still gets a
// working speech or image runtime.
func cpuFallback[T any](target string, h Host, assets func(string) (T, bool)) string {
	if h.Profile == ProfileCPU {
		return target
	}
	if _, ok := assets(target); ok {
		return target
	}
	cpu := h.GOOS + "-" + h.GOARCH + "-" + ProfileCPU
	if _, ok := assets(cpu); ok {
		return cpu
	}
	return target
}

// PlanRuntime describes the pinned runtime libraries for kind on host without
// checking what is installed. An unsupported target is reported with
// Supported=false and a Reason rather than an error.
func PlanRuntime(kind Runtime, host Host) (RuntimePlan, error) {
	h := host.resolved()
	target := h.GOOS + "-" + h.GOARCH + "-" + h.Profile
	switch kind {
	case RuntimeLlama:
		rt := RuntimePlan{
			Runtime: kind, Version: llamapack.Version, Target: target,
			RelDir: filepath.Join(llamapack.Version, target),
		}
		if assets, ok := llamapack.AssetsFor(target); ok {
			rt.Supported = true
			for _, a := range assets {
				rt.Assets = append(rt.Assets, RuntimeAsset{Name: a.Name, Size: a.Size, SHA256: a.SHA256})
			}
		} else {
			rt.Reason = "no pinned llama.cpp runtime for " + target
		}
		return rt, nil
	case RuntimeWhisper:
		target = cpuFallback(target, h, whisperpack.AssetsFor)
		rt := RuntimePlan{
			Runtime: kind, Version: whisperpack.Version, Target: target,
			RelDir: filepath.Join("whisper", whisperpack.Version, target),
		}
		if assets, ok := whisperpack.AssetsFor(target); ok {
			rt.Supported = true
			for _, a := range assets {
				rt.Assets = append(rt.Assets, RuntimeAsset{Name: a.Name, Size: a.Size, SHA256: a.SHA256})
			}
		} else {
			rt.Reason = "no pinned whisper.cpp runtime for " + target
			if h.GOOS == "darwin" {
				rt.Note = "whisper.cpp publishes no macOS shared library; build the pinned source as described in LLAMA.md"
			}
		}
		return rt, nil
	case RuntimeSDCPP:
		target = cpuFallback(target, h, sdcpppack.AssetsFor)
		rt := RuntimePlan{
			Runtime: kind, Version: sdcpppack.Version, Target: target,
			RelDir: filepath.Join("sdcpp", sdcpppack.Version, target),
		}
		if assets, ok := sdcpppack.AssetsFor(target); ok {
			rt.Supported = true
			for _, a := range assets {
				rt.Assets = append(rt.Assets, RuntimeAsset{Name: a.Name, Size: a.Size, SHA256: a.SHA256})
			}
		} else {
			rt.Reason = "no pinned stable-diffusion.cpp runtime for " + target
		}
		return rt, nil
	case RuntimeMLX:
		mlxTarget := h.GOOS + "-" + h.GOARCH
		rt := RuntimePlan{
			Runtime: kind, Version: mlxpack.Version, Target: mlxTarget,
			RelDir: filepath.Join("mlx", mlxpack.Version, mlxTarget),
		}
		if mlxpack.SupportsTarget(mlxTarget) {
			rt.Supported = true
			rt.Note = "libmlxc.dylib is built from source or supplied by the caller"
			if assets, ok := mlxpack.AssetsFor(mlxTarget); ok {
				for _, a := range assets {
					rt.Assets = append(rt.Assets, RuntimeAsset{Name: a.Name, Size: a.Size, SHA256: a.SHA256})
				}
			}
		} else {
			rt.Reason = "no pinned MLX runtime for " + mlxTarget + "; MLX is provisioned for macOS arm64 only"
		}
		return rt, nil
	}
	return RuntimePlan{}, fmt.Errorf("setup: unknown runtime %q", kind)
}
