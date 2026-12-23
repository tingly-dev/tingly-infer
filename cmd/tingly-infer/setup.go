package main

// setup is the first-run path for a user who downloaded a binary: install the
// pinned llama.cpp runtime, pull one starter model, write a service file, plan
// the host and print the exact serve and curl commands. It is idempotent — a
// second run checks what exists, verifies digests and downloads nothing.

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

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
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
	Warnings []string       `json:"warnings,omitempty"`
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
	catalog        *catalog.Catalog
	installRuntime func(ctx context.Context, target, root string, logf func(string, ...any)) (present bool, dir string, err error)
	fetch          func(ctx context.Context, reqs []modelfetch.Request, progress func(modelfetch.Progress)) ([]modelfetch.Result, error)
	plan           func(configPath string, out io.Writer) error
	hostMemory     func() (total, available uint64, ok bool)
	goos, goarch   string
	profile        string
	stdout         io.Writer
	stdin          io.Reader
	isTTY          func() bool
}

func defaultSetupDeps(out io.Writer) setupDeps {
	return setupDeps{
		installRuntime: installRuntimeDefault,
		fetch: func(ctx context.Context, reqs []modelfetch.Request, progress func(modelfetch.Progress)) ([]modelfetch.Result, error) {
			return modelfetch.FetchMany(ctx, reqs, progress)
		},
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

func installRuntimeDefault(_ context.Context, target, root string, logf func(string, ...any)) (bool, string, error) {
	dir := llamapack.DirIn(root, target)
	if llamapack.Check(root, target) == nil {
		return true, dir, nil
	}
	_, err := llamapack.Install(target, llamapack.InstallOptions{Root: root, Logf: logf})
	return false, dir, err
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
	offline := fs.Bool("offline", false, "use only the local HF cache for model files; the pinned llama.cpp runtime still installs from cache or network")
	noLib := fs.Bool("no-lib", false, "skip the llama.cpp runtime install")
	dryRun := fs.Bool("dry-run", false, "show the model, files and RAM guidance without downloading or writing")
	asJSON := fs.Bool("json", false, "emit a machine-readable report")
	fs.Usage = func() {
		fmt.Fprintln(deps.stdout, "usage: tingly-infer setup [--model NAME] [--dir DIR] [--yes] [--json] [--dry-run]")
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
	var model *catalog.Model
	if *modelName == "" {
		var err error
		if model, err = cat.DefaultModel(); err != nil {
			return err
		}
	} else {
		var ok bool
		if model, ok = cat.Get(*modelName); !ok {
			return fmt.Errorf("setup: unknown model %q (available: %s)", *modelName, strings.Join(cat.Names(), ", "))
		}
	}

	root, err := resolveSetupDir(*dir, !*dryRun)
	if err != nil {
		return err
	}
	endpointValue := strings.TrimSpace(*endpoint)
	if endpointValue == "" {
		endpointValue = modelfetch.Endpoint()
	}
	displayEndpoint := modelfetch.RedactEndpoint(endpointValue)
	if deps.hostMemory == nil {
		deps.hostMemory = hostMemory
	}
	totalMem, availMem, memOK := deps.hostMemory()
	fit := model.CheckRAM(totalMem, availMem, memOK)
	report := setupReport{
		Command: "setup", Schema: setupSchema, Dir: root, Endpoint: displayEndpoint,
		Cache: hfcache.DefaultCacheDirs(),
		Model: setupModelInfo{
			Name: model.Name, Title: model.Title, License: model.License,
			Hardware: string(model.Hardware), Bytes: model.TotalBytes(),
			MinRAMGiB: model.MinRAMGiB, RecommendedRAMGiB: model.RecommendedRAMGiB,
		},
		RAM: setupRAM{
			HostTotalGiB: fit.HostTotalGiB, HostAvailableGiB: fit.HostAvailableGiB,
			Verdict: string(fit.Verdict), Guidance: fit.Describe(),
		},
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

	target := deps.goos + "-" + deps.goarch + "-" + deps.profile
	runtimeVersion := llamapack.Version
	if model.Hardware == catalog.HardwareSpeech {
		runtimeVersion = whisperpack.Version
	}
	report.Runtime = setupRuntime{Version: runtimeVersion, Target: target}
	if fit.Verdict == catalog.RAMInsufficient || fit.Verdict == catalog.RAMTight {
		report.Warnings = append(report.Warnings, "memory: "+report.RAM.Guidance)
	}

	if !*asJSON {
		printSetupHeader(deps.stdout, report, model, target, *noLib)
	}
	if *dryRun {
		return finishSetupDryRun(deps, model, root, target, *noLib, *asJSON, &report)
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

	// 1. Runtime. A clean installation is left untouched.
	var libDir string
	if model.Hardware == catalog.HardwareSpeech {
		if whisperpack.SupportsTarget(target) && whisperpack.Verify(whisperpack.Dir(target), target) == nil {
			report.Runtime.State = "present"
			report.Runtime.Dir = whisperpack.Dir(target)
			if !*asJSON {
				fmt.Fprintf(deps.stdout, "runtime: present %s\n", report.Runtime.Dir)
			}
		} else {
			report.Runtime.State = "skipped"
			report.Warnings = append(report.Warnings, "speech models use the whisper.cpp runtime; install it with `task whisper:fetch`")
			if !*asJSON {
				fmt.Fprintln(deps.stdout, "runtime: not installed (speech model; use task whisper:fetch)")
			}
		}
	} else if *noLib {
		report.Runtime.State = "skipped"
		report.Warnings = append(report.Warnings, "no native runtime installed; CPU text models fall back to GoInfer, while vision/audio need llama.cpp and image needs stable-diffusion.cpp")
		if !*asJSON {
			fmt.Fprintln(deps.stdout, "runtime: skipped (--no-lib)")
		}
	} else if _, ok := llamapack.AssetsFor(target); !ok {
		report.Runtime.State = "skipped"
		report.Warnings = append(report.Warnings, fmt.Sprintf("no pinned llama.cpp runtime for %s; continuing without it", target))
		if !*asJSON {
			fmt.Fprintf(deps.stdout, "runtime: skipped (no pinned build for %s)\n", target)
		}
	} else {
		logf := func(format string, args ...any) {
			if !*asJSON {
				fmt.Fprintf(deps.stdout, "  %s\n", fmt.Sprintf(format, args...))
			}
		}
		present, dir, err := deps.installRuntime(context.Background(), target, root, logf)
		if err != nil {
			return fail(fmt.Errorf("install llama.cpp %s: %w", target, err))
		}
		libDir = dir
		report.Runtime.Dir = dir
		report.Runtime.State = "installed"
		if present {
			report.Runtime.State = "present"
		}
		if !*asJSON {
			fmt.Fprintf(deps.stdout, "runtime: %s %s\n", report.Runtime.State, dir)
		}
	}

	// 2. Model files. Existing files are verified, never overwritten.
	if err := setupFiles(deps, model, root, endpointValue, *offline, &report); err != nil {
		return fail(err)
	}
	if !*asJSON {
		for _, f := range report.Files {
			verb := f.State
			if verb == "present" {
				verb = "present (verified)"
			}
			fmt.Fprintf(deps.stdout, "model: %s %s (%d B) <- %s\n", verb, f.Dest, f.Bytes, f.Source)
		}
	}

	// 3. Starter service file. Transcription models are not chat models: they
	// have no InferenceService yet, so setup prints the transcribe command
	// instead of writing a configuration the server would reject.
	if model.Hardware == catalog.HardwareSpeech {
		report.Commands = setupCommands{Transcribe: speechCommand(model.Name)}
		if !*asJSON {
			fmt.Fprintf(deps.stdout, "transcribe: %s\n", report.Commands.Transcribe)
		}
	} else {
		library := libDir
		if library == "" || model.Hardware == catalog.HardwareImage {
			library = "none"
		}
		configPath := filepath.Join(root, "service.yaml")
		configText := renderService(model, library)
		state, err := writeStarterService(configPath, configText)
		if err != nil {
			return fail(err)
		}
		report.Config = configPath
		report.Commands = setupCommands{
			Serve: fmt.Sprintf("tingly-infer -config %s", shellQuote(configPath)),
			Curl:  setupCurl(model),
		}
		if model.Hardware == catalog.HardwareImage {
			report.Warnings = append(report.Warnings, "sd-turbo consumes the stable-diffusion.cpp runtime, which this setup does not install")
		}
		if !*asJSON {
			fmt.Fprintf(deps.stdout, "config: %s %s\n", state, configPath)
		}

		// 4. Capacity plan for this host.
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
	if report.Commands.Transcribe != "" {
		fmt.Fprintf(deps.stdout, "\nready. transcribe with:\n  %s\n", report.Commands.Transcribe)
	} else {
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
func speechCommand(name string) string {
	return fmt.Sprintf("task whisper:transcribe MODEL=%s AUDIO=benchmark/media/audio-quick-brown-fox.wav", name)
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

func printSetupHeader(out io.Writer, report setupReport, model *catalog.Model, target string, noLib bool) {
	fmt.Fprintln(out, "tingly-infer setup")
	fmt.Fprintf(out, "  model    %s  %s\n", model.Name, model.Title)
	fmt.Fprintf(out, "  size     %s (%d file(s))\n", hfcache.HumanBytes(model.TotalBytes()), len(model.Files))
	fmt.Fprintf(out, "  license  %s\n", model.License)
	fmt.Fprintf(out, "  hardware %s\n", model.Hardware)
	fmt.Fprintf(out, "  memory   %s\n", report.RAM.Guidance)
	fmt.Fprintf(out, "  dir      %s\n", report.Dir)
	fmt.Fprintf(out, "  endpoint %s (cache %s)\n", report.Endpoint, strings.Join(report.Cache, ", "))
	if noLib {
		fmt.Fprintf(out, "  runtime  %s (skipped)\n", target)
	} else if model.Hardware == catalog.HardwareSpeech {
		fmt.Fprintf(out, "  runtime  %s (whisper.cpp %s; install with task whisper:fetch)\n", target, whisperpack.Version)
	} else {
		fmt.Fprintf(out, "  runtime  %s (llama.cpp %s)\n", target, llamapack.Version)
	}
	fmt.Fprintln(out)
}

// finishSetupDryRun reports what setup would do without installing a runtime,
// downloading weights, creating directories or writing the service file.
func finishSetupDryRun(deps setupDeps, model *catalog.Model, root, target string, noLib, asJSON bool, report *setupReport) error {
	report.DryRun = true
	if model.Hardware == catalog.HardwareSpeech {
		report.Commands = setupCommands{Transcribe: speechCommand(model.Name)}
	} else {
		report.Config = filepath.Join(root, "service.yaml")
		report.Commands = setupCommands{
			Serve: fmt.Sprintf("tingly-infer -config %s", shellQuote(report.Config)),
			Curl:  setupCurl(model),
		}
	}
	_, hasRuntime := llamapack.AssetsFor(target)
	speechPresent := model.Hardware == catalog.HardwareSpeech &&
		whisperpack.SupportsTarget(target) && whisperpack.Verify(whisperpack.Dir(target), target) == nil
	switch {
	case speechPresent:
		report.Runtime.State = "present"
		report.Runtime.Dir = whisperpack.Dir(target)
	case model.Hardware == catalog.HardwareSpeech:
		report.Runtime.State = "skipped"
		report.Warnings = append(report.Warnings, "speech models use the whisper.cpp runtime; install it with `task whisper:fetch`")
	case noLib:
		report.Runtime.State = "skipped"
		report.Warnings = append(report.Warnings, "no native runtime installed; CPU text models fall back to GoInfer, while vision/audio need llama.cpp and image needs stable-diffusion.cpp")
	case !hasRuntime:
		report.Runtime.State = "skipped"
		report.Warnings = append(report.Warnings, fmt.Sprintf("no pinned llama.cpp runtime for %s; continuing without it", target))
	case llamapack.Check(root, target) == nil:
		report.Runtime.State = "present"
		report.Runtime.Dir = llamapack.DirIn(root, target)
	default:
		report.Runtime.State = "planned"
		report.Runtime.Dir = llamapack.DirIn(root, target)
	}
	if model.Hardware == catalog.HardwareImage {
		report.Warnings = append(report.Warnings, "sd-turbo consumes the stable-diffusion.cpp runtime, which this setup does not install")
	}
	for _, f := range model.Files {
		dest := filepath.Join(root, "models", model.Name, f.Dest)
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
	switch {
	case report.Runtime.State == "planned":
		fmt.Fprintf(deps.stdout, "runtime: would install llama.cpp %s into %s\n", target, report.Runtime.Dir)
	case report.Runtime.State == "present":
		fmt.Fprintf(deps.stdout, "runtime: present %s\n", report.Runtime.Dir)
	case model.Hardware == catalog.HardwareSpeech:
		fmt.Fprintln(deps.stdout, "runtime: not installed (speech model; use task whisper:fetch)")
	case noLib:
		fmt.Fprintln(deps.stdout, "runtime: skipped (--no-lib)")
	default:
		fmt.Fprintf(deps.stdout, "runtime: skipped (no pinned build for %s)\n", target)
	}
	for _, f := range report.Files {
		switch f.State {
		case "present":
			fmt.Fprintf(deps.stdout, "model: present %s (%d B; size matches, dry-run does not hash) <- %s\n", f.Dest, f.Bytes, f.Source)
		case "mismatch":
			fmt.Fprintf(deps.stdout, "model: existing %s has the wrong size; setup would refuse to overwrite it\n", f.Dest)
		default:
			fmt.Fprintf(deps.stdout, "model: would fetch %s (%d B) <- %s\n", f.Dest, f.Bytes, f.Source)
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

// setupFiles resolves each catalog file into the model directory, verifies the
// ones already there, and downloads the missing ones in repository groups.
func setupFiles(deps setupDeps, model *catalog.Model, root, endpoint string, offline bool, report *setupReport) error {
	modelDir := filepath.Join(root, "models", model.Name)
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		return fmt.Errorf("create %s: %w", modelDir, err)
	}
	var missing []modelfetch.Request
	for _, f := range model.Files {
		dest := filepath.Join(modelDir, f.Dest)
		entry := setupFile{
			Role: f.Role, Dest: dest, Bytes: f.Size,
			Source: fmt.Sprintf("%s@%s %s", f.Repo, shortDigest(f.Revision), f.Path),
		}
		_, statErr := os.Stat(dest)
		switch {
		case statErr == nil:
			if err := catalog.VerifyFile(dest, f.Size, f.SHA256); err != nil {
				return fmt.Errorf("%s does not match the pinned bytes (%v); move it aside and re-run setup", dest, err)
			}
			entry.State = "present"
		case os.IsNotExist(statErr):
			entry.State = "missing"
			missing = append(missing, modelfetch.Request{
				Repo: f.Repo, Revision: f.Revision, File: f.Path, Dest: dest,
				SHA256: f.SHA256, MaxBytes: f.Size, Offline: offline, Endpoint: endpoint,
			})
		default:
			return fmt.Errorf("stat %s: %w", dest, statErr)
		}
		report.Files = append(report.Files, entry)
	}
	if len(missing) == 0 {
		return nil
	}
	if deps.fetch == nil {
		return errors.New("no downloader configured")
	}
	if _, err := deps.fetch(context.Background(), missing, nil); err != nil {
		if offline {
			return fmt.Errorf("%w; drop --offline, pre-seed HF_HUB_CACHE, or set HF_ENDPOINT to a mirror and retry", err)
		}
		return fmt.Errorf("%w; set HF_ENDPOINT (for example https://hf-mirror.com) and retry, or pass --offline with a populated cache", err)
	}
	for i := range report.Files {
		if report.Files[i].State == "missing" {
			report.Files[i].State = "fetched"
		}
	}
	return nil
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
func renderService(m *catalog.Model, library string) string {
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
  resources:
    maxLoaded: 1
  models:
`, setupPort, yamlScalar(library), context)
	primary, _ := m.Primary()
	if m.Hardware == catalog.HardwareImage {
		fmt.Fprintf(&b, `    - id: %s
      image:
        diffusion: models/%s/%s
        source:
          diffusion:
            repo: %s
            revision: %s
            file: %s
            sha256: %s
            size: %d
`, m.Name, m.Name, primary.Dest, primary.Repo, primary.Revision, primary.Path, primary.SHA256, primary.Size)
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
