// Package evalrun plans and orchestrates the unified evaluation and benchmark
// entry point behind `tingly-infer eval` and `task eval`.
//
// It resolves per-suite models and engines, auto-detects the host platform and
// installed runtime libraries (llama.cpp, stable-diffusion.cpp, MLX), and
// prepares missing pinned assets when allowed. The actual quality suite
// execution stays in internal/eval and the performance measurement stays in
// internal/evalperf; this package only decides what can run on this host and
// builds the concrete plans.
package evalrun

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/eval"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/mlxpack"
	"github.com/tingly-dev/tingly-infer/internal/sdcpppack"
)

// Engine names accepted by the unified entry point.
const (
	EngineAuto  = "auto"
	EngineCPU   = "cpu"
	EngineLlama = "llama"
	EngineMetal = "metal"
	EngineSDCPP = "sdcpp"
	EngineMLX   = "mlx"
)

// DefaultMLXModel is the pinned reference model used when ENGINE=mlx is
// requested without MODEL. Its revision comes from the committed reference in
// script/mlxexport/refs when present, so an auto-download is always pinned.
const DefaultMLXModel = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

// Platform is the host target the planner resolves libraries for. Tests
// substitute other platforms to exercise macOS/Windows/CPU/Metal/MLX paths.
type Platform struct {
	GOOS   string
	GOARCH string
}

// HostPlatform returns the running host's platform.
func HostPlatform() Platform { return Platform{GOOS: runtime.GOOS, GOARCH: runtime.GOARCH} }

func (p Platform) target(profile string) string {
	return p.GOOS + "-" + p.GOARCH + "-" + profile
}

func (p Platform) String() string { return p.GOOS + "/" + p.GOARCH }

// UnavailableError reports that the requested evaluation cannot run in this
// environment (missing model, runtime library or unsupported platform). The
// CLI maps it to exit status 3.
type UnavailableError struct{ Msg string }

func (e *UnavailableError) Error() string { return e.Msg }

func unavailable(format string, args ...any) error {
	return &UnavailableError{Msg: fmt.Sprintf(format, args...)}
}

// UsageError reports invalid option combinations that are the caller's fault.
type UsageError struct{ Msg string }

func (e *UsageError) Error() string { return e.Msg }

func usagef(format string, args ...any) error {
	return &UsageError{Msg: fmt.Sprintf(format, args...)}
}

// SkipKind classifies why a suite did not run.
type SkipKind int

const (
	// SkipNone means the suite is runnable.
	SkipNone SkipKind = iota
	// SkipOptional means the suite deliberately skips (for example an unset
	// adapter override); it keeps the historical exit status 0.
	SkipOptional
	// SkipUnavailable means a model, library or engine needed by the suite is
	// missing on this host.
	SkipUnavailable
)

// Options configures one unified evaluation run.
type Options struct {
	Suites    []*eval.Suite
	AllSuites bool // suite selection was "all" (catalog mismatch skips apply)
	Model     string
	Engine    string
	Profile   string
	Library   string
	HTTP      bool
	Perf      bool
	Offline   bool
	Pull      bool
	DryRun    bool
	Endpoint  string

	PerfOptions PerfOptions
	MLXOptions  MLXOptions
}

// PerfOptions carries performance-track flags from the CLI.
type PerfOptions struct {
	Out      string
	Compare  string
	Extra    []string
	OutGiven bool
}

// MLXOptions carries MLX benchmark flags and environment fallbacks.
type MLXOptions struct {
	Model    string
	Revision string
	Device   string
	Out      string
	Prompts  string
	Steps    int
	Endpoint string
}

// Deps holds the host and side-effect seams. Zero fields use production
// defaults; tests replace them to exercise other platforms and fake installs.
type Deps struct {
	Platform        Platform
	Root            string // repository root for managed libs and helper scripts
	LookupEnv       func(string) string
	Logf            func(format string, args ...any)
	ResolveModel    func(context.Context, string, []eval.ModelHint, eval.ResolveOptions) (eval.ModelRef, error)
	CatalogIdentity func(context.Context, string, []eval.ModelHint) string
	InstallLlama    func(ctx context.Context, root, target string) (string, error)
	InstallSDCPP    func(ctx context.Context, root, target string) (string, error)
	InstallMLX      func(ctx context.Context, root string) (string, error)
	VerifyLlama     func(root, target string) error
	VerifySDCPP     func(dir, target string) error
	VerifyMLX       func(dir string) error
	ResolveMLXModel func(ctx context.Context, spec, revision, endpoint string, pull, offline bool, progress func(hfcache.Progress)) (string, error)
}

func (d *Deps) fill() {
	if d.Platform.GOOS == "" {
		d.Platform = HostPlatform()
	}
	if d.Root == "" {
		d.Root = eval.RepoRoot("")
	}
	if d.LookupEnv == nil {
		d.LookupEnv = os.Getenv
	}
	if d.Logf == nil {
		d.Logf = func(string, ...any) {}
	}
	if d.ResolveModel == nil {
		d.ResolveModel = eval.ResolveModelWithOptions
	}
	if d.CatalogIdentity == nil {
		d.CatalogIdentity = eval.CatalogIdentity
	}
	if d.VerifyLlama == nil {
		d.VerifyLlama = func(root, target string) error { return llamapack.Check(root, target) }
	}
	if d.VerifySDCPP == nil {
		d.VerifySDCPP = sdcpppack.Verify
	}
	if d.VerifyMLX == nil {
		d.VerifyMLX = mlxpack.Verify
	}
	if d.InstallLlama == nil {
		d.InstallLlama = defaultInstallLlama(d.Logf)
	}
	if d.InstallSDCPP == nil {
		d.InstallSDCPP = defaultInstallSDCPP(d.Logf)
	}
	if d.InstallMLX == nil {
		d.InstallMLX = defaultInstallMLX(d.Logf)
	}
	if d.ResolveMLXModel == nil {
		d.ResolveMLXModel = resolveMLXHF
	}
}

// SuitePlan is the resolution result for one quality suite.
type SuitePlan struct {
	Suite      *eval.Suite
	ModelArg   string
	Model      eval.ModelRef
	Engine     string // cpu, llama, sdcpp or http
	Backend    string // cpu or llama for eval.OpenProcessEngine
	Library    string
	SkipReason string
	SkipKind   SkipKind
}

// PerfPlan is the resolved local performance evaluation.
type PerfPlan struct {
	Enabled  bool
	Engine   string // cpu or llama
	Library  string
	ModelArg string
	Model    eval.ModelRef
	Args     []string
}

// MLXPlan is the resolved MLX Go-graph benchmark.
type MLXPlan struct {
	Enabled  bool
	Dir      string
	Command  []string
	Env      map[string]string
	Unset    []string
	Out      string
	ModelDir string
	Device   string
	Notes    []string
}

// Plan is everything BuildPlan decided.
type Plan struct {
	Suites           []SuitePlan
	RequestedCatalog string
	Perf             PerfPlan
	MLX              MLXPlan
	Notes            []string
	DryRun           bool
}

type planner struct {
	opts Options
	deps *Deps
	ctx  context.Context
	cat  *catalog.Catalog
	root string
	env  func(string) string
	logf func(string, ...any)

	llamaDone bool
	llamaPath string
	llamaErr  error
	llamaPlan bool // planned in dry-run

	sdcppDone bool
	sdcppPath string
	sdcppErr  error
	sdcppPlan bool

	mlxDone bool
	mlxPath string
	mlxErr  error
	mlxPlan bool
}

func (p *planner) envGet(key string) string {
	if p.env == nil {
		return ""
	}
	return strings.TrimSpace(p.env(key))
}

func (p *planner) note(format string, args ...any) {
	p.deps.Logf(format, args...)
}

// BuildPlan resolves suites, engines, models and libraries for the host.
func BuildPlan(ctx context.Context, opts Options, deps Deps) (*Plan, error) {
	if opts.Engine == "" {
		opts.Engine = EngineAuto
	}
	switch opts.Engine {
	case EngineAuto, EngineCPU, EngineLlama, EngineMetal, EngineSDCPP, EngineMLX:
	default:
		return nil, usagef("unknown engine %q: use auto, cpu, llama, metal, sdcpp or mlx", opts.Engine)
	}
	deps.fill()
	if opts.HTTP {
		switch opts.Engine {
		case EngineAuto:
		default:
			return nil, usagef("--engine cannot be used with --http")
		}
		if strings.TrimSpace(opts.Profile) != "" {
			return nil, usagef("--profile cannot be used with --http")
		}
		if opts.Perf {
			return nil, usagef("the performance track cannot be used with --http")
		}
	}
	if opts.Perf && opts.Engine == EngineSDCPP {
		return nil, usagef("the performance track supports auto, cpu, llama or metal (not sdcpp); run quality image suites with --suite image")
	}
	if opts.Perf && opts.Engine == EngineMLX {
		return nil, usagef("--perf is for the cpu/llama performance track; ENGINE=mlx runs the MLX benchmark directly")
	}
	cat, _ := catalog.Load()
	p := &planner{opts: opts, deps: &deps, ctx: ctx, cat: cat, root: deps.Root, env: deps.LookupEnv, logf: deps.Logf}
	plan := &Plan{DryRun: opts.DryRun}

	// Resolve the requested catalog identity once, mirroring the original CLI:
	// an explicit --model matching a catalog pin skips suites for other catalog
	// models only under --suite all.
	if opts.Model != "" {
		for _, s := range opts.Suites {
			if s.Models.Catalog != "" {
				plan.RequestedCatalog = deps.CatalogIdentity(ctx, opts.Model, nil)
				break
			}
		}
	}
	skipCatalog := ""
	if opts.AllSuites {
		skipCatalog = plan.RequestedCatalog
	}

	for _, s := range opts.Suites {
		sp, err := p.planSuite(s, skipCatalog)
		if err != nil {
			return nil, err
		}
		plan.Suites = append(plan.Suites, sp)
	}

	// MLX is performance-only; quality suites were skipped above.
	if opts.Engine == EngineMLX {
		mp, err := p.planMLX()
		if err != nil {
			return nil, err
		}
		plan.MLX = mp
		for _, note := range mp.Notes {
			p.note("%s", note)
			plan.Notes = append(plan.Notes, note)
		}
		return plan, nil
	}

	if opts.Perf {
		pp, err := p.planPerf()
		if err != nil {
			return nil, err
		}
		plan.Perf = pp
	}
	return plan, nil
}

func (p *planner) planSuite(s *eval.Suite, skipCatalog string) (SuitePlan, error) {
	sp := SuitePlan{Suite: s}
	// A deliberate suite-level skip (for example an unset adapter override)
	// keeps the historical exit status 0 and never triggers model resolution.
	if reason := s.SkipReason(); reason != "" {
		sp.SkipReason, sp.SkipKind = reason, SkipOptional
		return sp, nil
	}
	if skipCatalog != "" && s.Models.Catalog != "" && s.Models.Catalog != skipCatalog {
		sp.SkipReason = fmt.Sprintf("suite needs catalog model %q, current --model resolves to %q; pass --model %s or select the suite explicitly", s.Models.Catalog, skipCatalog, s.Models.Catalog)
		sp.SkipKind = SkipOptional
		return sp, nil
	}

	modelInput, modelSkip := suiteModelInput(s, p.opts.Model, p.env)
	if p.opts.HTTP {
		sp.Engine = "http"
		sp.ModelArg = modelInput
		if modelInput != "" {
			// Local identity is optional over HTTP: never pull for it and
			// never fail on a miss. Explicit overrides still error in the
			// caller's HTTP identity path if unusable.
			ref, err := p.deps.ResolveModel(p.ctx, modelInput, []eval.ModelHint{s.Models}, eval.ResolveOptions{Offline: true})
			switch {
			case err == nil:
				sp.Model = ref
			case eval.IsModelOverride(err):
				if eval.IsModelNotFound(err) {
					return sp, unavailable("%v", err)
				}
				return sp, err
			}
		}
		return sp, nil
	}

	if p.cat != nil {
		for _, name := range []string{s.Models.Catalog, modelInput} {
			if name == "" {
				continue
			}
			if m, ok := p.cat.Get(name); ok && m.Hardware == catalog.HardwareSpeech {
				sp.SkipReason = "speech models are transcribed by task whisper:transcribe; eval has no transcription engine"
				sp.SkipKind = SkipUnavailable
				return sp, nil
			}
		}
	}

	reqEngine, reqReason := classifySuite(s, p.cat)
	engine, engineSkip := effectiveEngine(p.opts.Engine, reqEngine, reqReason)
	if engineSkip != "" {
		sp.SkipReason, sp.SkipKind = engineSkip, SkipUnavailable
		return sp, nil
	}
	if modelSkip != "" {
		sp.SkipReason, sp.SkipKind = modelSkip, SkipUnavailable
		return sp, nil
	}
	sp.Engine = engine
	sp.Backend = "cpu"
	if engine == EngineLlama {
		sp.Backend = "llama"
	}
	sp.ModelArg = modelInput

	ropts := eval.ResolveOptions{
		Pull:     p.opts.Pull && !p.opts.Offline,
		Offline:  p.opts.Offline,
		DryRun:   p.opts.DryRun,
		Endpoint: p.opts.Endpoint,
		Logf:     p.note,
	}
	ref, err := p.deps.ResolveModel(p.ctx, modelInput, []eval.ModelHint{s.Models}, ropts)
	if err != nil {
		// An explicit --model is the caller's direct reference: report it as a
		// hard error (exit 3 when unavailable) instead of quietly skipping.
		if p.opts.Model != "" || eval.IsModelOverride(err) {
			if eval.IsModelNotFound(err) {
				return sp, unavailable("%v", err)
			}
			return sp, err
		}
		sp.SkipReason, sp.SkipKind = err.Error(), SkipUnavailable
		return sp, nil
	}
	sp.Model = ref

	switch engine {
	case EngineLlama:
		lib, lerr := p.llamaLibrary()
		if lerr != nil {
			sp.SkipReason, sp.SkipKind = lerr.Error(), SkipUnavailable
			return sp, nil
		}
		sp.Library = lib
	case EngineSDCPP:
		lib, lerr := p.sdcppLibrary()
		if lerr != nil {
			sp.SkipReason, sp.SkipKind = lerr.Error(), SkipUnavailable
			return sp, nil
		}
		sp.Library = lib
	}
	return sp, nil
}

func suiteModelInput(s *eval.Suite, explicit string, env func(string) string) (input, skipReason string) {
	if strings.TrimSpace(explicit) != "" {
		return strings.TrimSpace(explicit), ""
	}
	if s.Models.Catalog != "" {
		return s.Models.Catalog, ""
	}
	if s.Models.Env != "" && env != nil {
		if v := strings.TrimSpace(env(s.Models.Env)); v != "" {
			return s.Models.Env, ""
		}
	}
	return "", fmt.Sprintf("suite %q has no catalog model hint and %s is not set; pass --model <catalog|path>", s.Name, envHint(s))
}

func envHint(s *eval.Suite) string {
	if s.Models.Env != "" {
		return s.Models.Env
	}
	return "no model env hint"
}

// classifySuite decides the default engine a suite needs on auto. It reads
// only suite content and catalog hardware, never the suite name.
func classifySuite(s *eval.Suite, cat *catalog.Catalog) (engine, reason string) {
	if s.Models.AdapterEnv != "" || s.Models.Adapter != "" {
		return EngineLlama, "LoRA adapter hint"
	}
	if s.Models.ProjectorEnv != "" {
		return EngineLlama, "projector hint"
	}
	hasImage, hasEmbed, hasMedia := false, false, ""
	for i := range s.Cases {
		c := &s.Cases[i]
		switch c.KindName() {
		case "image":
			hasImage = true
		case "embed":
			hasEmbed = true
		}
		for _, m := range c.Messages {
			for _, b := range m.Content.Blocks {
				if (b.Type == "image" || b.Type == "audio") && hasMedia == "" {
					hasMedia = b.Type
				}
			}
		}
	}
	if hasImage {
		return EngineSDCPP, "image case"
	}
	if hasEmbed {
		return EngineLlama, "embedding case"
	}
	if hasMedia != "" {
		return EngineLlama, hasMedia + " content block"
	}
	if cat != nil && s.Models.Catalog != "" {
		if m, ok := cat.Get(s.Models.Catalog); ok {
			switch m.Hardware {
			case catalog.HardwareImage:
				return EngineSDCPP, "catalog image model"
			case catalog.HardwareEmbedding:
				return EngineLlama, "embedding model"
			case catalog.HardwareVision:
				return EngineLlama, "vision model"
			case catalog.HardwareAudio:
				return EngineLlama, "audio model"
			case catalog.HardwareGPU:
				return EngineLlama, "GPU-class model"
			}
		}
	}
	return EngineCPU, "GoInfer CPU"
}

func effectiveEngine(requested, reqEngine, reqReason string) (engine, skipReason string) {
	switch requested {
	case "", EngineAuto:
		return reqEngine, ""
	case EngineCPU:
		if reqEngine == EngineCPU {
			return EngineCPU, ""
		}
		return "", fmt.Sprintf("suite needs the %s engine (%s); requested ENGINE=cpu", reqEngine, reqReason)
	case EngineLlama, EngineMetal:
		if reqEngine == EngineSDCPP {
			return "", fmt.Sprintf("suite needs the sdcpp engine (%s); requested ENGINE=%s", reqReason, requested)
		}
		return EngineLlama, ""
	case EngineSDCPP:
		if reqEngine != EngineSDCPP {
			return "", fmt.Sprintf("suite needs the %s engine (%s); requested ENGINE=sdcpp", reqEngine, reqReason)
		}
		return EngineSDCPP, ""
	case EngineMLX:
		return "", "MLX engine runs the MLX performance benchmark; quality suites need cpu, llama or sdcpp"
	default:
		return "", fmt.Sprintf("unknown engine %q", requested)
	}
}

// --- library resolution -------------------------------------------------

func llamaProfiles(platform Platform, requested, profile string) []string {
	if profile != "" {
		return []string{profile}
	}
	if requested == EngineMetal {
		return []string{"metal"}
	}
	switch platform.GOOS {
	case "darwin":
		if platform.GOARCH == "arm64" {
			return []string{"metal", "cpu"}
		}
	case "linux", "windows":
		if platform.GOARCH == "amd64" || platform.GOARCH == "arm64" {
			return []string{"cpu", "amd", "cuda"}
		}
	}
	return []string{"cpu"}
}

func sdcppProfiles(platform Platform, requested, profile string) []string {
	if profile != "" {
		return []string{profile}
	}
	if requested == EngineMetal {
		return []string{"metal"}
	}
	switch platform.GOOS {
	case "darwin":
		if platform.GOARCH == "arm64" {
			return []string{"metal", "cpu"}
		}
	case "linux", "windows":
		if platform.GOARCH == "amd64" || platform.GOARCH == "arm64" {
			return []string{"cpu", "amd"}
		}
	}
	return []string{"cpu"}
}

func llamaLibraryName(goos string) string {
	switch goos {
	case "darwin":
		return "libllama.dylib"
	case "windows":
		return "llama.dll"
	default:
		return "libllama.so"
	}
}

func sdcppLibraryName(goos string) string {
	switch goos {
	case "darwin":
		return "libstable-diffusion.dylib"
	case "windows":
		return "stable-diffusion.dll"
	default:
		return "libstable-diffusion.so"
	}
}

func usableLlamaDir(path, goos string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.IsDir() {
		return false
	}
	inner, err := os.Stat(filepath.Join(path, llamaLibraryName(goos)))
	return err == nil && inner.Mode().IsRegular()
}

func usableLibraryPath(path, file string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	if !info.IsDir() {
		return info.Mode().IsRegular()
	}
	inner, err := os.Stat(filepath.Join(path, file))
	return err == nil && inner.Mode().IsRegular()
}

func usableMLXLibrary(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	if !info.IsDir() {
		return info.Mode().IsRegular()
	}
	for _, name := range []string{"libmlxc.dylib", "libmlxc.so"} {
		if inner, err := os.Stat(filepath.Join(path, name)); err == nil && inner.Mode().IsRegular() {
			return true
		}
	}
	return false
}

// shortDisplayPath prefers a path relative to the working directory so
// managed library paths in fingerprints match the historical relative form.
func shortDisplayPath(path string) string {
	if path == "" || !filepath.IsAbs(path) {
		return path
	}
	cwd, err := os.Getwd()
	if err != nil {
		return path
	}
	rel, err := filepath.Rel(cwd, path)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return path
	}
	return rel
}

func absPath(root, p string) string {
	if filepath.IsAbs(p) {
		return filepath.Clean(p)
	}
	if root == "" {
		root = "."
	}
	abs, err := filepath.Abs(filepath.Join(root, p))
	if err != nil {
		return p
	}
	return abs
}

func (p *planner) llamaLibrary() (string, error) {
	if p.llamaDone {
		return p.llamaPath, p.llamaErr
	}
	p.llamaDone = true
	p.llamaPath, p.llamaErr = p.resolveLlamaLibrary()
	return p.llamaPath, p.llamaErr
}

func (p *planner) resolveLlamaLibrary() (string, error) {
	explicit := strings.TrimSpace(p.opts.Library)
	if explicit == "none" {
		return "", errors.New("llama.cpp runtime is disabled by LIB=none; set --library/LIB to a llama.cpp directory or LIB=auto")
	}
	if explicit != "" && explicit != "auto" {
		if usableLlamaDir(explicit, p.deps.Platform.GOOS) {
			return explicit, nil
		}
		return "", fmt.Errorf("llama.cpp library directory %q is not usable (expected %s inside); fix LIB or use LIB=auto", explicit, llamaLibraryName(p.deps.Platform.GOOS))
	}
	for _, key := range []string{"LLAMA_LIB", "YZMA_LIB", "INFER_LIB"} {
		if v := p.envGet(key); v != "" && v != "auto" {
			if v == "none" {
				return "", fmt.Errorf("llama.cpp runtime is disabled by %s=none", key)
			}
			if usableLlamaDir(v, p.deps.Platform.GOOS) {
				return v, nil
			}
			return "", fmt.Errorf("%s=%q is not a usable llama.cpp library directory (expected %s inside); fix %s or unset it for auto-detection", key, v, llamaLibraryName(p.deps.Platform.GOOS), key)
		}
	}

	profiles := llamaProfiles(p.deps.Platform, p.opts.Engine, p.opts.Profile)
	var lastErr string
	for _, profile := range profiles {
		target := p.deps.Platform.target(profile)
		if _, ok := llamapack.AssetsFor(target); !ok {
			if lastErr == "" {
				lastErr = fmt.Sprintf("no pinned llama.cpp runtime for %s", target)
			}
			continue
		}
		dir := llamapack.DirIn(p.root, target)
		if _, err := os.Stat(dir); err == nil {
			if verr := p.deps.VerifyLlama(p.root, target); verr == nil {
				p.note("using installed llama.cpp runtime %s", shortDisplayPath(dir))
				return shortDisplayPath(dir), nil
			} else if p.opts.Pull && !p.opts.Offline {
				if p.opts.DryRun {
					p.note("dry-run: would repair llama.cpp runtime in %s (%v)", dir, verr)
					return shortDisplayPath(dir), nil
				}
				p.note("repairing llama.cpp runtime in %s (%v)", dir, verr)
				if _, ierr := p.deps.InstallLlama(p.ctx, p.root, target); ierr != nil {
					return "", fmt.Errorf("repair llama.cpp runtime %s: %w", target, ierr)
				}
				if verr2 := p.deps.VerifyLlama(p.root, target); verr2 != nil {
					return "", fmt.Errorf("verify repaired llama.cpp runtime %s: %w", dir, verr2)
				}
				return shortDisplayPath(dir), nil
			} else {
				return "", fmt.Errorf("llama.cpp runtime in %s failed verification: %v (remove it and run task llama:fetch TARGET=%s, or allow auto-fetch)", dir, verr, target)
			}
		}
		// Missing candidate: remember the first supported one for install.
		if p.opts.Pull && !p.opts.Offline {
			if p.opts.DryRun {
				p.note("dry-run: would install pinned llama.cpp runtime %s into %s", target, dir)
				return shortDisplayPath(dir), nil
			}
			p.note("installing pinned llama.cpp runtime %s into %s", target, dir)
			if _, ierr := p.deps.InstallLlama(p.ctx, p.root, target); ierr != nil {
				return "", fmt.Errorf("install llama.cpp runtime %s: %w", target, ierr)
			}
			if verr := p.deps.VerifyLlama(p.root, target); verr != nil {
				return "", fmt.Errorf("verify llama.cpp runtime %s: %w", dir, verr)
			}
			return shortDisplayPath(dir), nil
		}
		lastErr = fmt.Sprintf("llama.cpp runtime is not installed at %s; run task llama:fetch TARGET=%s, set LIB, or allow auto-fetch (PULL=1, not offline)", dir, target)
	}
	if lastErr == "" {
		lastErr = fmt.Sprintf("no llama.cpp runtime is available for %s", p.deps.Platform)
	}
	return "", errors.New(lastErr)
}

func (p *planner) sdcppLibrary() (string, error) {
	if p.sdcppDone {
		return p.sdcppPath, p.sdcppErr
	}
	p.sdcppDone = true
	p.sdcppPath, p.sdcppErr = p.resolveSDCPPLibrary()
	return p.sdcppPath, p.sdcppErr
}

func (p *planner) resolveSDCPPLibrary() (string, error) {
	explicit := strings.TrimSpace(p.opts.Library)
	if explicit == "none" {
		return "", errors.New("stable-diffusion.cpp runtime is disabled by LIB=none; set --library/LIB to the stable-diffusion.cpp directory or library file, or LIB=auto")
	}
	if explicit != "" && explicit != "auto" {
		if usableLibraryPath(explicit, sdcppLibraryName(p.deps.Platform.GOOS)) {
			return explicit, nil
		}
		return "", fmt.Errorf("stable-diffusion.cpp library %q is not usable (expected %s inside or a shared library file); fix LIB or use LIB=auto", explicit, sdcppLibraryName(p.deps.Platform.GOOS))
	}
	if v := p.envGet("SDCPP_LIB"); v != "" && v != "auto" {
		if v == "none" {
			return "", errors.New("stable-diffusion.cpp runtime is disabled by SDCPP_LIB=none")
		}
		if usableLibraryPath(v, sdcppLibraryName(p.deps.Platform.GOOS)) {
			return v, nil
		}
		return "", fmt.Errorf("SDCPP_LIB=%q is not a usable stable-diffusion.cpp library; fix SDCPP_LIB or unset it for auto-detection", v)
	}

	profiles := sdcppProfiles(p.deps.Platform, p.opts.Engine, p.opts.Profile)
	var lastErr string
	for _, profile := range profiles {
		target := p.deps.Platform.target(profile)
		if !sdcpppack.SupportsTarget(target) {
			if lastErr == "" {
				lastErr = fmt.Sprintf("no pinned stable-diffusion.cpp runtime for %s", target)
			}
			continue
		}
		dir := filepath.Join(p.root, sdcpppack.Dir(target))
		if _, err := os.Stat(dir); err == nil {
			if verr := p.deps.VerifySDCPP(dir, target); verr == nil {
				p.note("using installed stable-diffusion.cpp runtime %s", shortDisplayPath(dir))
				return shortDisplayPath(dir), nil
			} else if p.opts.Pull && !p.opts.Offline {
				if p.opts.DryRun {
					p.note("dry-run: would repair stable-diffusion.cpp runtime in %s (%v)", dir, verr)
					return shortDisplayPath(dir), nil
				}
				p.note("repairing stable-diffusion.cpp runtime in %s (%v)", dir, verr)
				if _, ierr := p.deps.InstallSDCPP(p.ctx, p.root, target); ierr != nil {
					return "", fmt.Errorf("repair stable-diffusion.cpp runtime %s: %w", target, ierr)
				}
				if verr2 := p.deps.VerifySDCPP(dir, target); verr2 != nil {
					return "", fmt.Errorf("verify repaired stable-diffusion.cpp runtime %s: %w", dir, verr2)
				}
				return shortDisplayPath(dir), nil
			} else {
				return "", fmt.Errorf("stable-diffusion.cpp runtime in %s failed verification: %v (remove it and run task sdcpp:fetch TARGET=%s, or allow auto-fetch)", dir, verr, target)
			}
		}
		if p.opts.Pull && !p.opts.Offline {
			if p.opts.DryRun {
				p.note("dry-run: would install pinned stable-diffusion.cpp runtime %s into %s", target, dir)
				return shortDisplayPath(dir), nil
			}
			p.note("installing pinned stable-diffusion.cpp runtime %s into %s", target, dir)
			if _, ierr := p.deps.InstallSDCPP(p.ctx, p.root, target); ierr != nil {
				return "", fmt.Errorf("install stable-diffusion.cpp runtime %s: %w", target, ierr)
			}
			if verr := p.deps.VerifySDCPP(dir, target); verr != nil {
				return "", fmt.Errorf("verify stable-diffusion.cpp runtime %s: %w", dir, verr)
			}
			return shortDisplayPath(dir), nil
		}
		lastErr = fmt.Sprintf("stable-diffusion.cpp runtime is not installed at %s; run task sdcpp:fetch TARGET=%s, set LIB/SDCPP_LIB, or allow auto-fetch (PULL=1, not offline)", dir, target)
	}
	if lastErr == "" {
		lastErr = fmt.Sprintf("no stable-diffusion.cpp runtime is available for %s", p.deps.Platform)
	}
	return "", errors.New(lastErr)
}

// --- installation helpers -----------------------------------------------

func defaultInstallLlama(logf func(string, ...any)) func(ctx context.Context, root, target string) (string, error) {
	return func(ctx context.Context, root, target string) (string, error) {
		res, err := llamapack.Install(ctx, target, llamapack.InstallOptions{LibDir: filepath.Join(root, "lib"), Logf: logf})
		return res.Dir, err
	}
}

func runScript(ctx context.Context, logf func(string, ...any), root, script string, args ...string) error {
	full := filepath.Join(root, "script", script)
	if _, err := os.Stat(full); err != nil {
		return fmt.Errorf("helper script %s not found under %s; run from the repository or install the runtime with the matching task (llama:fetch, sdcpp:fetch, mlx:fetch)", full, root)
	}
	cmd := exec.CommandContext(ctx, "go", append([]string{"run", "./script/" + script}, args...)...)
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	for _, line := range strings.Split(strings.TrimRight(string(out), "\n"), "\n") {
		if strings.TrimSpace(line) != "" {
			logf("%s", line)
		}
	}
	if err != nil {
		return fmt.Errorf("go run ./script/%s %s: %w", script, strings.Join(args, " "), err)
	}
	return nil
}

func defaultInstallSDCPP(logf func(string, ...any)) func(ctx context.Context, root, target string) (string, error) {
	return func(ctx context.Context, root, target string) (string, error) {
		if err := runScript(ctx, logf, root, "sdcpp", target); err != nil {
			return "", err
		}
		return filepath.Join(root, sdcpppack.Dir(target)), nil
	}
}

func defaultInstallMLX(logf func(string, ...any)) func(ctx context.Context, root string) (string, error) {
	return func(ctx context.Context, root string) (string, error) {
		if err := runScript(ctx, logf, root, "mlx"); err != nil {
			return "", err
		}
		return filepath.Join(root, mlxpack.Dir("darwin-arm64")), nil
	}
}

// RunMLX executes a planned MLX benchmark through `go test`. It creates the
// output directory and merges the plan's environment overrides over the
// current environment, unsetting conflicting variables.
func RunMLX(ctx context.Context, root string, plan MLXPlan, stdout, stderr interface{ Write([]byte) (int, error) }) error {
	if !plan.Enabled {
		return nil
	}
	if plan.Out != "" {
		if dir := filepath.Dir(plan.Out); dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return err
			}
		}
	}
	if len(plan.Command) == 0 {
		return errors.New("mlx benchmark command is empty")
	}
	cmd := exec.CommandContext(ctx, plan.Command[0], plan.Command[1:]...)
	cmd.Dir = root
	cmd.Env = MergeEnv(os.Environ(), plan.Env, plan.Unset)
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	return cmd.Run()
}

// MergeEnv applies overrides and unsets to base.
func MergeEnv(base []string, overrides map[string]string, unset []string) []string {
	drop := map[string]bool{}
	for _, k := range unset {
		drop[k] = true
	}
	for k := range overrides {
		drop[k] = true
	}
	out := make([]string, 0, len(base)+len(overrides))
	for _, entry := range base {
		key, _, _ := strings.Cut(entry, "=")
		if drop[key] {
			continue
		}
		out = append(out, entry)
	}
	for k, v := range overrides {
		out = append(out, k+"="+v)
	}
	return out
}
