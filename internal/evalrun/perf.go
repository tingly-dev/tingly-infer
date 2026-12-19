package evalrun

import (
	"errors"
	"os"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/eval"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

// planPerf resolves the local performance track for the unified entry point.
func (p *planner) planPerf() (PerfPlan, error) {
	var pp PerfPlan
	switch p.opts.Engine {
	case EngineAuto, EngineCPU, EngineLlama, EngineMetal:
	case EngineSDCPP:
		return pp, usagef("the performance track supports auto, cpu, llama or metal (not sdcpp); run quality image suites with --suite image")
	case EngineMLX:
		return pp, usagef("--perf is for the cpu/llama performance track; ENGINE=mlx runs the MLX benchmark directly")
	default:
		return pp, usagef("unknown engine %q", p.opts.Engine)
	}
	modelInput := strings.TrimSpace(p.opts.Model)
	if modelInput == "" {
		if p.cat == nil {
			return pp, unavailable("no catalog available for the default performance model")
		}
		def, err := p.cat.DefaultModel()
		if err != nil {
			return pp, unavailable("performance model: %v", err)
		}
		modelInput = def.Name
	}
	pp.ModelArg = modelInput
	ropts := eval.ResolveOptions{
		Pull:     p.opts.Pull && !p.opts.Offline,
		Offline:  p.opts.Offline,
		DryRun:   p.opts.DryRun,
		Endpoint: p.opts.Endpoint,
		Logf:     p.note,
	}
	ref, err := p.deps.ResolveModel(p.ctx, modelInput, nil, ropts)
	if err != nil {
		if eval.IsModelNotFound(err) || errors.Is(err, os.ErrNotExist) {
			return pp, unavailable("%v", err)
		}
		return pp, err
	}
	pp.Model = ref

	engine := p.opts.Engine
	var lib string
	switch engine {
	case EngineAuto, "":
		// Keep the existing eval-perf auto behavior: use llama.cpp when a
		// usable library is already installed, otherwise GoInfer CPU. Auto
		// never installs a library just for the performance track.
		found, perr := p.probeLlamaLibrary()
		if perr != nil {
			return pp, perr
		}
		if found != "" {
			engine, lib = EngineLlama, found
			p.note("performance auto selected llama.cpp (%s)", found)
		} else {
			engine = EngineCPU
			p.note("performance auto selected GoInfer CPU (no llama.cpp runtime installed)")
		}
	case EngineCPU:
		engine = EngineCPU
	case EngineLlama, EngineMetal:
		engine = EngineLlama
		l, lerr := p.llamaLibrary()
		if lerr != nil {
			return pp, unavailable("%v", lerr)
		}
		lib = l
	}

	args := []string{"-model", ref.Path, "-engine", engine}
	if engine == EngineLlama {
		args = append(args, "-lib", lib)
	} else {
		args = append(args, "-lib", "none")
	}
	if ref.Catalog != "" {
		args = append(args, "-name", ref.Catalog)
	}
	if p.opts.PerfOptions.Out != "" {
		args = append(args, "-out", p.opts.PerfOptions.Out)
	}
	if p.opts.PerfOptions.Compare != "" {
		args = append(args, "-compare", p.opts.PerfOptions.Compare)
	}
	args = append(args, p.opts.PerfOptions.Extra...)

	pp.Enabled = true
	pp.Engine = engine
	pp.Library = lib
	pp.Args = args
	return pp, nil
}

// probeLlamaLibrary checks for an already installed llama.cpp runtime without
// installing or repairing anything. It mirrors evalperf's auto resolution:
// explicit or environment paths that are unusable are errors, while a missing
// managed pack returns "".
func (p *planner) probeLlamaLibrary() (string, error) {
	explicit := strings.TrimSpace(p.opts.Library)
	if explicit == "none" {
		return "", nil
	}
	if explicit != "" && explicit != "auto" {
		if usableLlamaDir(explicit, p.deps.Platform.GOOS) {
			return explicit, nil
		}
		return "", usagef("llama.cpp library directory %q is not usable (use LIB=auto for auto-detection or LIB=none to disable)", explicit)
	}
	for _, key := range []string{"LLAMA_LIB", "YZMA_LIB", "INFER_LIB"} {
		if v := p.envGet(key); v != "" && v != "auto" {
			if v == "none" {
				return "", nil
			}
			if usableLlamaDir(v, p.deps.Platform.GOOS) {
				return v, nil
			}
			return "", usagef("%s=%q is not a usable llama.cpp library directory; fix %s or unset it for auto-detection", key, v, key)
		}
	}
	for _, profile := range llamaProfiles(p.deps.Platform, EngineAuto, p.opts.Profile) {
		target := p.deps.Platform.target(profile)
		if _, ok := llamapack.AssetsFor(target); !ok {
			continue
		}
		dir := llamapack.DirIn(p.root, target)
		if _, err := os.Stat(dir); err != nil {
			continue
		}
		if p.deps.VerifyLlama(p.root, target) == nil {
			return shortDisplayPath(dir), nil
		}
	}
	return "", nil
}
