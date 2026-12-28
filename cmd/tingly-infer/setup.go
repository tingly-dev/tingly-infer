package main

// setup is the first-run path for a user who downloaded a binary: install the
// pinned native runtime, pull one starter model, write a service file, plan
// the host and print the exact serve and curl commands. It is idempotent — a
// second run checks what exists, verifies digests and downloads nothing.
//
// The planning, downloads and runtime installers live in the public setup
// package so an embedding app can run the same resource scaffolding in-process.

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
	"github.com/tingly-dev/tingly-infer/setup"
)

const (
	setupSchema = 1
	setupPort   = 18191
)

type setupReport struct {
	Command  string         `json:"command"`
	Schema   int            `json:"schema"`
	OK       bool           `json:"ok"`
	DryRun   bool           `json:"dry_run,omitempty"`
	Error    string         `json:"error,omitempty"`
	Dir      string         `json:"dir"`
	Model    setupModelInfo `json:"model"`
	RAM      setupRAM       `json:"ram"`
	Runtime  setupRuntime   `json:"runtime"`
	Endpoint string         `json:"endpoint"`
	Cache    []string       `json:"cache"`
	Files    []setupFile    `json:"files"`
	Config   string         `json:"config"`
	Commands setupCommands  `json:"commands"`
	Plan     string         `json:"plan,omitempty"`
	Device   *setupDevice   `json:"device,omitempty"`
	Warnings []string       `json:"warnings,omitempty"`
}

// setupDevice is the GPU side of the plan, reported for GPU profiles only.
type setupDevice struct {
	Profile   string           `json:"profile"`
	Detected  bool             `json:"detected"`
	Devices   []infer.Device   `json:"devices,omitempty"`
	Level     string           `json:"level,omitempty"`
	Placement *infer.Placement `json:"placement,omitempty"`
	Verdict   string           `json:"verdict"`
	Summary   string           `json:"summary"`
}

type setupModelInfo struct {
	Name              string `json:"name"`
	Title             string `json:"title"`
	License           string `json:"license"`
	Hardware          string `json:"hardware"`
	Bytes             int64  `json:"bytes"`
	MinRAMGiB         int    `json:"min_ram_gib"`
	RecommendedRAMGiB int    `json:"recommended_ram_gib"`
}

// setupRAM reports host memory against the catalog entry's guidance.
type setupRAM struct {
	HostTotalGiB     float64 `json:"host_total_gib,omitempty"`
	HostAvailableGiB float64 `json:"host_available_gib,omitempty"`
	Verdict          string  `json:"verdict"`
	Guidance         string  `json:"guidance"`
}

type setupRuntime struct {
	Version string `json:"version"`
	Target  string `json:"target"`
	Dir     string `json:"dir,omitempty"`
	State   string `json:"state"` // present, installed, skipped, planned
}

type setupFile struct {
	Role   string `json:"role"`
	Dest   string `json:"dest"`
	Source string `json:"source"`
	Bytes  int64  `json:"bytes"`
	State  string `json:"state"` // present, fetched
}

type setupCommands struct {
	Serve      string `json:"serve,omitempty"`
	Curl       string `json:"curl,omitempty"`
	Transcribe string `json:"transcribe,omitempty"`
}

// setupDeps isolates the side effects so tests can run the whole flow without
// a network, a native library or the real plan printer.
type setupDeps struct {
	catalog    *catalog.Catalog
	ensure     func(ctx context.Context, plan *setup.ModelPlan, opts setup.Options) (*setup.Result, error)
	plan       func(configPath string, out io.Writer) error
	hostMemory func() (total, available uint64, ok bool)
	goos       string
	goarch     string
	profile    string
	stdout     io.Writer
	stdin      io.Reader
	isTTY      func() bool
}

func defaultSetupDeps(out io.Writer) setupDeps {
	return setupDeps{
		ensure: setup.Ensure,
		plan: func(configPath string, w io.Writer) error {
			return runPlan([]string{"-config", configPath}, w)
		},
		hostMemory: hostMemory,
		goos:       runtime.GOOS,
		goarch:     runtime.GOARCH,
		profile:    deviceProfile,
		stdout:     out,
		stdin:      os.Stdin,
		isTTY:      stdinIsTerminal,
	}
}

func stdinIsTerminal() bool {
	info, err := os.Stdin.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

func runSetup(args []string, out io.Writer) error {
	return runSetupWith(args, defaultSetupDeps(out))
}

func runSetupWith(args []string, deps setupDeps) error {
	fs := flag.NewFlagSet("setup", flag.ContinueOnError)
	fs.SetOutput(deps.stdout)
	yes := fs.Bool("yes", false, "run without prompting")
	modelName := fs.String("model", "", "catalog model to install (default: catalog default)")
	dir := fs.String("dir", "", "install directory (default: $TINGLY_INFER_DIR or ~/.tingly-infer)")
	endpoint := fs.String("endpoint", "", "Hugging Face endpoint or mirror for this run")
	offline := fs.Bool("offline", false, "use only local caches for model files and runtime archives")
	noLib := fs.Bool("no-lib", false, "skip installing the native runtime")
	noConfig := fs.Bool("no-config", false, "fetch the model and runtime without writing or checking service.yaml (for installing extra models)")
	dryRun := fs.Bool("dry-run", false, "show the model, files and RAM guidance without downloading or writing")
	asJSON := fs.Bool("json", false, "emit a machine-readable report")
	profileFlag := fs.String("profile", deps.profile, "acceleration profile: cpu, cuda, amd, metal, or auto to detect the GPU")
	fs.Usage = func() {
		fmt.Fprintln(deps.stdout, "usage: tingly-infer setup [--model NAME] [--dir DIR] [--profile auto] [--yes] [--json] [--dry-run] [--no-lib] [--no-config]")
		fs.PrintDefaults()
	}
	if err := parseOperatorFlags(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}

	cat := deps.catalog
	if cat == nil {
		var err error
		if cat, err = catalog.Load(); err != nil {
			return err
		}
	}
	root, err := resolveSetupDir(*dir, !*dryRun)
	if err != nil {
		return err
	}
	ctx := context.Background()
	if deps.hostMemory == nil {
		deps.hostMemory = hostMemory
	}
	totalMem, availMem, memOK := deps.hostMemory()
	profile := *profileFlag
	if profile == "auto" {
		profile = "" // setup detects the GPU on the running platform
	}
	plan, err := setup.PlanFromCatalog(ctx, cat, *modelName, setup.Host{
		GOOS: deps.goos, GOARCH: deps.goarch, Profile: profile,
		TotalRAM: totalMem, AvailableRAM: availMem, RAMKnown: memOK,
	})
	if err != nil {
		return err
	}
	model := &plan.Model

	endpointValue := strings.TrimSpace(*endpoint)
	if endpointValue == "" {
		endpointValue = modelfetch.Endpoint()
	}
	report := setupReport{
		Command: "setup", Schema: setupSchema, Dir: root,
		Endpoint: modelfetch.RedactEndpoint(endpointValue),
		Cache:    hfcache.DefaultCacheDirs(),
		Model: setupModelInfo{
			Name: model.Name, Title: model.Title, License: model.License,
			Hardware: string(model.Hardware), Bytes: model.TotalBytes(),
			MinRAMGiB: model.MinRAMGiB, RecommendedRAMGiB: model.RecommendedRAMGiB,
		},
		RAM: setupRAM{
			HostTotalGiB: plan.RAM.HostTotalGiB, HostAvailableGiB: plan.RAM.HostAvailableGiB,
			Verdict: string(plan.RAM.Verdict), Guidance: plan.RAM.Describe(),
		},
		Warnings: append([]string(nil), plan.Warnings...),
	}
	if plan.Host.Profile != setup.ProfileCPU {
		report.Device = &setupDevice{
			Profile: plan.Host.Profile, Detected: plan.Host.ProfileDetected, Devices: plan.Device.Devices,
			Level: string(plan.Device.Level), Verdict: string(plan.Fit.Verdict), Summary: plan.Fit.Summary,
		}
		if plan.Device.Level != "" {
			report.Device.Placement = &plan.Device.Placement
		}
	}
	if len(plan.Runtimes) > 0 {
		report.Runtime = setupRuntime{Version: plan.Runtimes[0].Version, Target: plan.Runtimes[0].Target}
	}
	fail := func(err error) error {
		report.OK = false
		report.Error = err.Error()
		if *asJSON {
			encodeJSONReport(deps.stdout, report)
			return exitStatus(1)
		}
		fmt.Fprintf(deps.stdout, "setup: %s\n", err)
		return exitStatus(1)
	}

	if !*asJSON {
		printSetupHeader(deps.stdout, report, model, plan, *noLib)
	}
	if *dryRun {
		return finishSetupDryRun(deps, plan, root, *noLib, *asJSON, &report)
	}
	if !*yes && deps.isTTY != nil && deps.isTTY() {
		promptOut := deps.stdout
		if *asJSON {
			// Keep stdout a single JSON document; ask on the terminal instead.
			promptOut = os.Stderr
		}
		ok, err := confirm(promptOut, deps.stdin)
		if err != nil {
			return err
		}
		if !ok {
			fmt.Fprintln(deps.stdout, "setup: aborted")
			return nil
		}
	}

	var progress func(setup.Event)
	if !*asJSON {
		progress = func(ev setup.Event) {
			if ev.Stage != setup.StageRuntime {
				return
			}
			switch ev.Action {
			case setup.ActionCached:
				fmt.Fprintf(deps.stdout, "  using verified archive: %s\n", ev.Dest)
			case setup.ActionDownloaded:
				fmt.Fprintf(deps.stdout, "  downloaded %s (%d B)\n", ev.Path, ev.Total)
			}
		}
	}
	ensure := deps.ensure
	if ensure == nil {
		ensure = setup.Ensure
	}
	res, err := ensure(ctx, plan, setup.Options{
		Dir: root, Endpoint: endpointValue, Offline: *offline,
		SkipRuntimes: *noLib, Progress: progress,
	})
	if err != nil {
		if errors.Is(err, setup.ErrOffline) {
			if *offline {
				err = fmt.Errorf("%w; drop --offline, pre-seed HF_HUB_CACHE, or set HF_ENDPOINT to a mirror and retry", err)
			} else {
				err = fmt.Errorf("%w; set HF_ENDPOINT (for example https://hf-mirror.com) and retry, or pass --offline with a populated cache", err)
			}
		}
		return fail(err)
	}

	// Report the runtime and model files from the resolved result.
	var modelRuntime *setup.RuntimeResult
	if len(res.Runtimes) > 0 {
		modelRuntime = &res.Runtimes[0]
		report.Runtime.State = modelRuntime.State
		if modelRuntime.State == setup.StatePresent || modelRuntime.State == setup.StateInstalled {
			report.Runtime.Dir = modelRuntime.Dir
		}
	}
	if *noLib {
		report.Runtime.State = setup.StateSkipped
		report.Warnings = append(report.Warnings, "no native runtime installed (--no-lib); GGUF models need llama.cpp and image needs stable-diffusion.cpp before they can serve (there is no pure-Go engine)")
		if !*asJSON {
			fmt.Fprintln(deps.stdout, "runtime: skipped (--no-lib)")
		}
	} else if modelRuntime != nil {
		if !*asJSON {
			switch modelRuntime.State {
			case setup.StatePresent, setup.StateInstalled:
				fmt.Fprintf(deps.stdout, "runtime: %s %s\n", modelRuntime.State, modelRuntime.Dir)
			default:
				fmt.Fprintf(deps.stdout, "runtime: skipped (no pinned build for %s)\n", modelRuntime.Target)
			}
		}
	}
	if model.Hardware == catalog.HardwareImage && (modelRuntime == nil || modelRuntime.State == setup.StateSkipped) {
		report.Warnings = append(report.Warnings, "sd-turbo consumes the stable-diffusion.cpp runtime, which setup did not install")
	}
	if model.Hardware == catalog.HardwareSpeech && *noLib {
		report.Warnings = append(report.Warnings, "speech models use the whisper.cpp runtime; install it with `task whisper:fetch`")
	}

	for i, pf := range plan.Files {
		fr := res.Files[i]
		report.Files = append(report.Files, setupFile{
			Role: pf.Role, Dest: fr.Path, Bytes: pf.Size, State: fr.State,
			Source: fmt.Sprintf("%s@%s %s", pf.Repo, shortDigest(pf.Revision), pf.Path),
		})
	}
	if !*asJSON {
		for _, f := range report.Files {
			verb := f.State
			if verb == "present" {
				verb = "present (verified)"
			}
			fmt.Fprintf(deps.stdout, "model: %s %s (%d B) <- %s\n", verb, filepath.Base(f.Dest), f.Bytes, f.Source)
		}
	}

	// Starter service file. Transcription models are not chat models: they
	// have no InferenceService yet, so setup prints the transcribe command
	// instead of writing a configuration the server would reject.
	if *noConfig {
		// Fetch-only: leave an existing service.yaml (written for another
		// model) alone, so several models can be installed in one directory.
	} else if model.Hardware == catalog.HardwareMLX {
		// The InferenceService file has no field for the mlx backend yet, so
		// a starter config would point the llama path at a
		// safetensors file. Embedding apps serve MLX through the Go API.
		report.Warnings = append(report.Warnings, "MLX models are served through the Go API on macOS arm64 (setup.Ensure, Result.ModelConfig, infer.NewManager); the service file does not select the mlx backend yet, so setup wrote none")
	} else if model.Hardware == catalog.HardwareSpeech {
		lib := ""
		if modelRuntime != nil {
			lib = res.RuntimeDir(setup.RuntimeWhisper)
		}
		report.Commands = setupCommands{Transcribe: speechCommand(model.Name, root, lib)}
		if !*asJSON {
			fmt.Fprintf(deps.stdout, "transcribe: %s\n", report.Commands.Transcribe)
		}
	} else {
		library := ""
		imageLibrary := ""
		if modelRuntime != nil {
			switch model.Hardware {
			case catalog.HardwareImage:
				imageLibrary = res.RuntimeDir(setup.RuntimeSDCPP)
			default:
				library = res.RuntimeDir(setup.RuntimeLlama)
			}
		}
		if library == "" {
			library = "none"
		}
		configPath := filepath.Join(root, "service.yaml")
		offloadLayers := 0
		if library != "none" {
			// The same offload request the Go API gets from ModelConfig.
			if cfg, err := res.ModelConfig(""); err == nil {
				offloadLayers = cfg.Options.OffloadLayers
			}
		}
		configText := renderService(model, library, imageLibrary, offloadLayers)
		state, err := writeStarterService(configPath, configText)
		if err != nil {
			return fail(err)
		}
		report.Config = configPath
		report.Commands = setupCommands{
			Serve: fmt.Sprintf("tingly-infer -config %s", shellQuote(configPath)),
			Curl:  setupCurl(model),
		}
		if !*asJSON {
			fmt.Fprintf(deps.stdout, "config: %s %s\n", state, configPath)
		}

		// Capacity plan for this host.
		if deps.plan != nil {
			var planOut strings.Builder
			planErr := deps.plan(configPath, &planOut)
			if planOut.Len() > 0 {
				report.Plan = planOut.String()
				if !*asJSON {
					for _, line := range strings.Split(strings.TrimRight(planOut.String(), "\n"), "\n") {
						fmt.Fprintf(deps.stdout, "  %s\n", line)
					}
				}
			}
			if planErr != nil {
				var status exitStatus
				if errors.As(planErr, &status) {
					report.Warnings = append(report.Warnings, "the model does not fit this host as configured; lower runtime.context or choose a smaller model")
				} else {
					return fail(fmt.Errorf("plan: %w", planErr))
				}
			}
		}
	}

	report.OK = true
	if *asJSON {
		encodeJSONReport(deps.stdout, report)
		return nil
	}
	switch {
	case report.Commands.Transcribe != "":
		fmt.Fprintf(deps.stdout, "\nready. transcribe with:\n  %s\n", report.Commands.Transcribe)
	case report.Commands.Serve == "":
		fmt.Fprintf(deps.stdout, "\nready.\n")
	default:
		fmt.Fprintf(deps.stdout, "\nready. serve with:\n  %s\n", report.Commands.Serve)
	}
	if len(report.Warnings) > 0 {
		fmt.Fprintln(deps.stdout, "\nwarnings:")
		for _, w := range report.Warnings {
			fmt.Fprintf(deps.stdout, "  - %s\n", w)
		}
	}
	if report.Commands.Curl != "" {
		fmt.Fprintf(deps.stdout, "\nthen send a request:\n  %s\n", report.Commands.Curl)
	}
	return nil
}

// speechCommand is the phase-1 transcription entry point for a catalog model.
func speechCommand(name, root, lib string) string {
	prefix := "TINGLY_INFER_DIR=" + shellQuote(root)
	if lib != "" {
		prefix += " WHISPER_LIB=" + shellQuote(lib)
	}
	return fmt.Sprintf("%s task whisper:transcribe MODEL=%s AUDIO=benchmark/media/audio-quick-brown-fox.wav", prefix, name)
}

// resolveSetupDir resolves the install directory from the flag, the
// TINGLY_INFER_DIR environment variable and the home directory. create makes
// the directory; doctor resolves it without touching the filesystem.
func resolveSetupDir(flagDir string, create bool) (string, error) {
	dir := strings.TrimSpace(flagDir)
	if dir == "" {
		dir = strings.TrimSpace(os.Getenv("TINGLY_INFER_DIR"))
	}
	if dir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("cannot locate the home directory (%v); pass --dir DIR", err)
		}
		dir = filepath.Join(home, ".tingly-infer")
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", fmt.Errorf("--dir %s: %w", dir, err)
	}
	if create {
		if err := os.MkdirAll(abs, 0o755); err != nil {
			return "", fmt.Errorf("create %s: %w", abs, err)
		}
	}
	return abs, nil
}

// runtimeLabel names a runtime kind for human output.
func runtimeLabel(kind setup.Runtime) string {
	switch kind {
	case setup.RuntimeLlama:
		return "llama.cpp"
	case setup.RuntimeWhisper:
		return "whisper.cpp"
	case setup.RuntimeSDCPP:
		return "stable-diffusion.cpp"
	case setup.RuntimeMLX:
		return "MLX"
	}
	return string(kind)
}

func printSetupHeader(out io.Writer, report setupReport, model *catalog.Model, plan *setup.ModelPlan, noLib bool) {
	fmt.Fprintln(out, "tingly-infer setup")
	fmt.Fprintf(out, "  model    %s  %s\n", model.Name, model.Title)
	fmt.Fprintf(out, "  size     %s (%d file(s))\n", hfcache.HumanBytes(model.TotalBytes()), len(model.Files))
	fmt.Fprintf(out, "  license  %s\n", model.License)
	fmt.Fprintf(out, "  hardware %s\n", model.Hardware)
	fmt.Fprintf(out, "  memory   %s\n", report.RAM.Guidance)
	fmt.Fprintf(out, "  dir      %s\n", report.Dir)
	fmt.Fprintf(out, "  endpoint %s (cache %s)\n", report.Endpoint, strings.Join(report.Cache, ", "))
	if d := report.Device; d != nil {
		var names []string
		for _, dev := range d.Devices {
			names = append(names, fmt.Sprintf("%s %s %d MiB free", dev.Name, dev.ID, dev.FreeBytes>>20))
		}
		fmt.Fprintf(out, "  gpu      %s (detected %v): %s [%s]\n", d.Profile, d.Detected, d.Summary, strings.Join(names, "; "))
	}
	if len(plan.Runtimes) == 0 {
		fmt.Fprintf(out, "  runtime  %s (skipped)\n", report.Runtime.Target)
		return
	}
	rt := plan.Runtimes[0]
	label := runtimeLabel(rt.Runtime)
	switch {
	case noLib:
		fmt.Fprintf(out, "  runtime  %s (skipped)\n", rt.Target)
	case !rt.Supported:
		fmt.Fprintf(out, "  runtime  %s (%s; no pinned build)\n", rt.Target, label)
	default:
		fmt.Fprintf(out, "  runtime  %s (%s %s)\n", rt.Target, label, rt.Version)
	}
	fmt.Fprintln(out)
}

// finishSetupDryRun reports what setup would do without installing a runtime,
// downloading weights, creating directories or writing the service file.
func finishSetupDryRun(deps setupDeps, plan *setup.ModelPlan, root string, noLib, asJSON bool, report *setupReport) error {
	model := &plan.Model
	report.DryRun = true
	if model.Hardware == catalog.HardwareSpeech {
		report.Commands = setupCommands{Transcribe: speechCommand(model.Name, root, "")}
	} else {
		report.Config = filepath.Join(root, "service.yaml")
		report.Commands = setupCommands{
			Serve: fmt.Sprintf("tingly-infer -config %s", shellQuote(report.Config)),
			Curl:  setupCurl(model),
		}
	}
	var rt setup.RuntimePlan
	hasRuntime := len(plan.Runtimes) > 0
	if hasRuntime {
		rt = plan.Runtimes[0]
	}
	switch {
	case !hasRuntime:
		report.Runtime.State = "skipped"
	case noLib:
		report.Runtime.State = "skipped"
		report.Warnings = append(report.Warnings, "no native runtime installed (--no-lib); GGUF models need llama.cpp and image needs stable-diffusion.cpp before they can serve (there is no pure-Go engine)")
	case !rt.Supported:
		report.Runtime.State = "skipped"
	default:
		status := setup.CheckRuntime(rt, setup.Options{Dir: root})
		if status.State == setup.StatePresent {
			report.Runtime.State = "present"
			report.Runtime.Dir = status.Dir
		} else {
			report.Runtime.State = "planned"
			report.Runtime.Dir = filepath.Join(root, "lib", rt.RelDir)
		}
	}
	if model.Hardware == catalog.HardwareImage && report.Runtime.State == "skipped" {
		report.Warnings = append(report.Warnings, "sd-turbo consumes the stable-diffusion.cpp runtime, which this host cannot install")
	}
	for _, f := range plan.Files {
		dest := filepath.Join(root, f.RelPath)
		state := "missing"
		if info, err := os.Stat(dest); err == nil {
			if info.Size() == f.Size {
				state = "present"
			} else {
				state = "mismatch"
			}
		}
		report.Files = append(report.Files, setupFile{
			Role: f.Role, Dest: dest, Bytes: f.Size, State: state,
			Source: fmt.Sprintf("%s@%s %s", f.Repo, shortDigest(f.Revision), f.Path),
		})
	}
	report.OK = true
	if asJSON {
		encodeJSONReport(deps.stdout, report)
		return nil
	}
	switch report.Runtime.State {
	case "planned":
		fmt.Fprintf(deps.stdout, "runtime: would install %s %s into %s\n", runtimeLabel(rt.Runtime), rt.Version, report.Runtime.Dir)
	case "present":
		fmt.Fprintf(deps.stdout, "runtime: present %s\n", report.Runtime.Dir)
	case "skipped":
		if noLib {
			fmt.Fprintln(deps.stdout, "runtime: skipped (--no-lib)")
		} else if hasRuntime && !rt.Supported {
			fmt.Fprintf(deps.stdout, "runtime: skipped (no pinned build for %s)\n", rt.Target)
		} else {
			fmt.Fprintf(deps.stdout, "runtime: skipped (no pinned build for %s)\n", report.Runtime.Target)
		}
	}
	for _, f := range report.Files {
		switch f.State {
		case "present":
			fmt.Fprintf(deps.stdout, "model: present %s (%d B; size matches, dry-run does not hash) <- %s\n", filepath.Base(f.Dest), f.Bytes, f.Source)
		case "mismatch":
			fmt.Fprintf(deps.stdout, "model: existing %s has the wrong size; setup would refuse to overwrite it\n", filepath.Base(f.Dest))
		default:
			fmt.Fprintf(deps.stdout, "model: would fetch %s (%d B) <- %s\n", filepath.Base(f.Dest), f.Bytes, f.Source)
		}
	}
	if report.Commands.Transcribe != "" {
		fmt.Fprintf(deps.stdout, "transcribe: %s\n", report.Commands.Transcribe)
	} else {
		fmt.Fprintf(deps.stdout, "config: would write %s\n", report.Config)
	}
	fmt.Fprintln(deps.stdout, "dry-run: nothing was installed, downloaded or written")
	if len(report.Warnings) > 0 {
		fmt.Fprintln(deps.stdout, "\nwarnings:")
		for _, w := range report.Warnings {
			fmt.Fprintf(deps.stdout, "  - %s\n", w)
		}
	}
	return nil
}

func confirm(out io.Writer, in io.Reader) (bool, error) {
	fmt.Fprint(out, "Proceed? [Y/n] ")
	if in == nil {
		return true, nil
	}
	var line string
	if _, err := fmt.Fscanln(in, &line); err != nil && !errors.Is(err, io.EOF) {
		return false, nil
	}
	switch strings.ToLower(strings.TrimSpace(line)) {
	case "", "y", "yes":
		return true, nil
	}
	return false, nil
}

func writeStarterService(path, content string) (string, error) {
	data, err := os.ReadFile(path)
	switch {
	case err == nil:
		if string(data) == content {
			return "unchanged", nil
		}
		return "", fmt.Errorf("%s already exists and differs; move it aside to regenerate it", path)
	case !os.IsNotExist(err):
		return "", err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".service-*.yaml")
	if err != nil {
		return "", err
	}
	name := tmp.Name()
	if _, err := tmp.WriteString(content); err != nil {
		tmp.Close()
		os.Remove(name)
		return "", err
	}
	// CreateTemp uses 0600; the service file holds no secrets and matching the
	// usual 0644 keeps a system-wide install readable by the serving user.
	if err := tmp.Chmod(0o644); err != nil {
		tmp.Close()
		os.Remove(name)
		return "", err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(name)
		return "", err
	}
	if err := os.Rename(name, path); err != nil {
		os.Remove(name)
		return "", err
	}
	return "wrote", nil
}

// renderService writes a starter InferenceService file with paths relative to
// the file and the pinned source plan, so `pull` can re-fetch the same bytes.
// offloadLayersLine requests GPU offload in the starter service for a GPU
// runtime; a CPU runtime writes nothing.
func offloadLayersLine(n int) string {
	if n == 0 {
		return ""
	}
	return fmt.Sprintf("    offloadLayers: %d\n", n)
}

func renderService(m *catalog.Model, library, imageLibrary string, offloadLayers int) string {
	var b strings.Builder
	context := 2048
	if m.Hardware == catalog.HardwareEmbedding {
		context = 512
	}
	fmt.Fprintf(&b, `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata:
  name: tingly-infer
spec:
  server:
    port: %d
    timeout: 3m
  runtime:
    library: %s
    context: %d
%s  resources:
    maxLoaded: 1
  models:
`, setupPort, yamlScalar(library), context, offloadLayersLine(offloadLayers))
	primary, _ := m.Primary()
	if m.Hardware == catalog.HardwareImage {
		fmt.Fprintf(&b, `    - id: %s
      image:
        diffusion: models/%s/%s
`, m.Name, m.Name, primary.Dest)
		if imageLibrary != "" {
			fmt.Fprintf(&b, "        library: %s\n", yamlScalar(imageLibrary))
		}
		fmt.Fprintf(&b, `        source:
          diffusion:
            repo: %s
            revision: %s
            file: %s
            sha256: %s
            size: %d
`, primary.Repo, primary.Revision, primary.Path, primary.SHA256, primary.Size)
		return b.String()
	}
	fmt.Fprintf(&b, `    - id: %s
      path: models/%s/%s
      source:
        repo: %s
        revision: %s
        file: %s
        sha256: %s
        size: %d
`, m.Name, m.Name, primary.Dest, primary.Repo, primary.Revision, primary.Path, primary.SHA256, primary.Size)
	if projector, ok := m.Projector(); ok {
		fmt.Fprintf(&b, `      mmproj: models/%s/%s
      mmprojSource:
        repo: %s
        revision: %s
        file: %s
        sha256: %s
        size: %d
`, m.Name, projector.Dest, projector.Repo, projector.Revision, projector.Path, projector.SHA256, projector.Size)
	}
	fmt.Fprintf(&b, `      lifecycle:
        preload: false
        keepAlive: 5m
`)
	return b.String()
}

func yamlScalar(s string) string {
	if s == "" {
		return `""`
	}
	plain := true
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '/' || r == '.' || r == '_' || r == '-') {
			plain = false
			break
		}
	}
	if plain && s != "none" && s != "auto" && s != "true" && s != "false" && s != "null" {
		return s
	}
	return strconv.Quote(s)
}

// shellQuote renders a path for a copy-pasteable shell command, so a directory
// containing spaces or shell metacharacters survives the round trip.
func shellQuote(s string) string {
	if s == "" {
		return "''"
	}
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || strings.ContainsRune("/._-+:,@%=", r)) {
			return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
		}
	}
	return s
}

func setupCurl(m *catalog.Model) string {
	base := fmt.Sprintf("curl -sS http://127.0.0.1:%d", setupPort)
	switch m.Hardware {
	case catalog.HardwareEmbedding:
		return base + `/v1/embeddings -H 'Content-Type: application/json' -d '{"model":"` + m.Name + `","input":"Hello!"}'`
	case catalog.HardwareImage:
		return base + `/v1/images/generations -H 'Content-Type: application/json' -d '{"model":"` + m.Name + `","prompt":"a lovely cat","size":"256x256","steps":1,"response_format":"b64_json"}'`
	case catalog.HardwareSpeech:
		// Phase 1 has no HTTP transcription endpoint; setup prints the CLI
		// command instead.
		return ""
	default:
		return base + `/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"` + m.Name + `","messages":[{"role":"user","content":"Hello!"}]}'`
	}
}

func encodeJSONReport(out io.Writer, v any) {
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}
