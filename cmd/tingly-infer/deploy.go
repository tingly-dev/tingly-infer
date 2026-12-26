package main

// Operator commands that inspect a deployment without serving it. Both parse
// the same InferenceService file as startup and hot reload, resolve the same
// model paths and placements, and reuse the existing HF and GGUF packages.
// They are safe on a production host: validate loads no model weights and
// pull writes only the declared destination files.

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch"
	"github.com/tingly-dev/tingly-infer/profile"
	"github.com/tingly-dev/tingly-infer/sdcpp"
)

// exitStatus ends the process with code after the command has already printed
// its report, so main does not add a second, redundant log line.
type exitStatus int

func (e exitStatus) Error() string { return fmt.Sprintf("exit status %d", int(e)) }

func newOperatorFlags(name string, out io.Writer, opts *infer.CPUOptions) (*flag.FlagSet, *serviceSettings) {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(out)
	svc := defineServiceFlags(fs, opts)
	return fs, svc
}

// parseOperatorFlags reports flag.ErrHelp untouched so the caller can exit
// successfully without demanding the command's required arguments.
func parseOperatorFlags(fs *flag.FlagSet, args []string) error {
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	return nil
}

// deployment holds one parsed service file and its resolved models.
type deployment struct {
	path       string
	file       *configFile
	entries    []registration
	configs    []infer.ModelConfig
	opts       infer.CPUOptions
	svc        *serviceSettings
	needsLlama map[int]bool // texts requiring the llama.cpp backend
	lib        string       // resolved llama.cpp directory, empty when absent
	libErr     error
}

// loadDeployment parses the file and resolves every model path, lifecycle and
// placement. Device checks are left to the caller: resolveModelsWith(nil) does
// not load a native library, so a missing one never hides the rest of the
// report.
func loadDeployment(path string, fs *flag.FlagSet, svc *serviceSettings, opts *infer.CPUOptions) (*deployment, error) {
	cf, entries, err := readServiceConfig(path, fs)
	if err != nil {
		return nil, err
	}
	if err := applyDigestCacheFile(opts, svc.digestCacheFile); err != nil {
		return nil, err
	}
	// Serving defaults a managed config without runtime.library to the
	// platform pack; mirror that so preflight checks the same backend.
	if svc.lib == "" {
		svc.lib = "auto"
	}
	if iso, err := isolation(svc.isolation, svc.hangTimeout); err != nil {
		return nil, err
	} else {
		opts.Isolation = iso
	}
	if _, err := svc.pressurePolicy(); err != nil {
		return nil, err
	}
	if svc.budget != 0 || svc.contextCost != 0 || svc.deviceLimits != "" {
		// A malformed budget is reported by checkBudget; here it only feeds the
		// same option resolution serving uses.
		if b, err := newDeviceBudget(svc.budget, svc.contextCost, svc.deviceLimits); err == nil {
			opts.DeviceBudget = b
		}
	}
	configs, err := resolveModelsWith(path, entries, *opts, svc.pinned, nil)
	if err != nil {
		return nil, err
	}
	return &deployment{
		path: path, file: cf, entries: entries, configs: configs,
		opts: *opts, svc: svc, needsLlama: make(map[int]bool),
	}, nil
}

// ---------------------------------------------------------------------------
// validate

// validator accumulates errors and warnings. It keeps checking after a model
// fails so one report lists every problem in the file.
type validator struct {
	out      io.Writer
	errors   int
	warnings int
}

func (v *validator) failf(model, format string, args ...any) {
	v.errors++
	v.print("ERROR", model, format, args...)
}

func (v *validator) warnf(model, format string, args ...any) {
	v.warnings++
	v.print("WARNING", model, format, args...)
}

func (v *validator) printf(format string, args ...any) {
	fmt.Fprintf(v.out, format, args...)
}

func (v *validator) print(kind, model, format string, args ...any) {
	msg := fmt.Sprintf(format, args...)
	if model == "" {
		fmt.Fprintf(v.out, "  %s: %s\n", kind, msg)
		return
	}
	fmt.Fprintf(v.out, "  %s %s: %s\n", kind, model, msg)
}

// runValidate checks one InferenceService file and prints a report. It returns
// exitStatus(1) when any error, or any warning under --strict, was found.
func runValidate(args []string, out io.Writer) error {
	var opts infer.CPUOptions
	fs, svc := newOperatorFlags("validate", out, &opts)
	configPath := fs.String("config", "", "InferenceService YAML or JSON file")
	strict := fs.Bool("strict", false, "treat warnings as errors")
	fs.Usage = func() {
		fmt.Fprintln(out, "usage: tingly-infer validate --config FILE [--strict]")
		fs.PrintDefaults()
	}
	if err := parseOperatorFlags(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *configPath == "" {
		fs.Usage()
		return errors.New("validate requires --config FILE")
	}

	v := &validator{out: out}
	dep, err := loadDeployment(*configPath, fs, svc, &opts)
	if err != nil {
		fmt.Fprintf(out, "validate: %s\n", err)
		fmt.Fprintln(out, "summary: 0 model(s), 1 error, 0 warning(s)")
		return exitStatus(1)
	}
	fmt.Fprintf(out, "InferenceService %q (%s)\n", dep.file.Metadata.Name, absPath(dep.path))
	// Resolve the llama.cpp target once, both for option validation and for
	// the host report. profile.Library only inspects files; it loads no code.
	dep.lib, dep.libErr = profile.Library(deviceProfile, svc.lib, opts.OffloadLayers != 0)
	v.printService(dep)
	v.printModels(dep)
	v.checkDuplicateModels(dep)
	v.checkServer(dep)
	v.checkBudget(dep)
	v.checkHost(dep)

	status := "ok"
	failed := v.errors > 0
	if *strict && v.warnings > 0 {
		failed = true
	}
	switch {
	case v.errors > 0:
		status = "FAILED"
	case *strict && v.warnings > 0:
		status = "FAILED (strict: warnings are errors)"
	case v.warnings > 0:
		status = "ok with warnings"
	}
	fmt.Fprintf(out, "summary: %d model(s), %d error(s), %d warning(s)\n", len(dep.configs), v.errors, v.warnings)
	fmt.Fprintf(out, "validate: %s\n", status)
	if failed {
		return exitStatus(1)
	}
	return nil
}

func (v *validator) printService(dep *deployment) {
	svc, o := dep.svc, dep.opts
	v.printf("  apiVersion infer.tingly.dev/v1alpha1\n")
	v.printf("  server port=%d timeout=%s drainTimeout=%s observe=%t requestRing=%d\n",
		svc.port, svc.timeout, svc.drain, svc.observe, svc.requestRing)
	isolationName := "in-process"
	if o.Isolation != nil {
		isolationName = "worker"
	}
	v.printf("  runtime library=%s context=%d parallel=%d queue=%d queueTimeout=%s batch=%t sessions=%d offloadLayers=%d kvType=%s isolation=%s\n",
		displayLib(svc.lib), o.Context, o.Parallel, o.Queue, o.QueueTimeout, o.Batch, o.Sessions,
		o.OffloadLayers, displayKVType(o.KVType), isolationName)
	if dep.lib != "" {
		v.printf("  llama binding=self-owned (chat, embeddings, adapters, media, device placement/GPU offload, tiered KV offload and built-in templates)\n")
	}
	v.printf("  resources maxLoaded=%d deviceBudget=%s\n", svc.maxLoaded, displayBudget(svc.budget, svc.contextCost, svc.deviceLimits))
	v.printf("  reload wait=%s inPlace=%t\n", svc.reload.Wait, svc.reload.InPlace)
	v.printf("  routing cacheWeight=%d pinWeight=%d\n", svc.routing.Cache, svc.routing.Pinned)
	v.printf("  memory pressure mode=%s low=%g%% high=%g%% critical=%g%% interval=%s cooldown=%s\n",
		svc.memoryPressure, svc.pressureLow, svc.pressureHigh, svc.pressureCritical, svc.pressureInterval, svc.pressureCooldown)
	v.printf("  pinnedOnly=%t deviceProfile=%s\n", svc.pinned, deviceProfile)
	if c := o.DigestCache(); c != nil && c.PersistentEnabled() {
		v.printf("  digest cache persistent=true file=%s\n", svc.digestCacheFile)
	} else {
		v.printf("  digest cache persistent=false\n")
	}
	v.printf("\n")
}

func (v *validator) printModels(dep *deployment) {
	for i := range dep.configs {
		cfg, entry := &dep.configs[i], &dep.file.Spec.Models[i]
		name := modelLabel(cfg.ID, i)
		if cfg.Image != nil {
			v.printf("model %s (image)\n", name)
			v.printImage(dep, name, entry, cfg)
			continue
		}
		if cfg.Speech != nil {
			v.printf("model %s (speech)\n", name)
			v.printSpeech(dep, name, entry, cfg)
			continue
		}
		v.printf("model %s (text)\n", name)
		v.printText(dep, i, name, entry, cfg)
	}
}

func (v *validator) printText(dep *deployment, index int, name string, entry *modelEntry, cfg *infer.ModelConfig) {
	info, err := os.Stat(cfg.Path)
	switch {
	case err != nil:
		v.failModelFile(name, cfg.Path, err, entry.Source)
	case !info.Mode().IsRegular():
		v.failf(name, "%s is not a regular file", cfg.Path)
	default:
		v.printf("  path %s (%d bytes, %s)\n", cfg.Path, info.Size(), hfcache.HumanBytes(info.Size()))
		// Validate the descriptor and the options serving would apply. The
		// backend is chosen like startup: llama.cpp whenever a library is
		// allowed, because resolve only checks llama-side options.
		check := *cfg
		if dep.svc.lib != "none" {
			check.Options.Backend = "llama"
			check.Options.Library = dep.lib
		} else {
			check.Options.Backend = "cpu"
			check.Options.Library = ""
		}
		model, err := infer.ValidateModel(check)
		if model.SHA256 != "" {
			dep.needsLlama[index] = model.LlamaOnly
			if model.ID != "" && cfg.ID == "" {
				// Manager derives an omitted ID from the checkpoint; keep the
				// report and duplicate detection consistent with it.
				cfg.ID = model.ID
			}
			v.printf("  gguf %s %s %s context=%d llamaOnly=%t sha256=%s\n",
				model.Architecture, model.Name, model.Quantization, model.Context, model.LlamaOnly, model.SHA256)
			v.printf("  id %s identity %s\n", model.ID, shortDigest(model.Identity))
			checkSource(v, name, "weights", entry.Source, cfg.Path, model.SHA256, info.Size())
		}
		if err != nil {
			v.failf(name, "model check: %v", err)
		}
		if model.Projector.SHA256 != "" {
			v.printf("  projector %s %s %s\n", cfg.Options.MMProj, model.ProjectorArchitecture, shortDigest(model.Projector.SHA256))
			checkSourceDigest(v, name, "projector", entry.MMProjSource, model.Projector.SHA256, model.Projector.Size)
		}
	}
	v.printLifecycle(dep, name, cfg)
	v.printRuntime(cfg)
	v.printPlacement(name, cfg)
	if len(cfg.Options.Adapters) > 0 {
		v.printf("  adapters:")
		for i := range cfg.Options.Adapters {
			a := &cfg.Options.Adapters[i]
			v.printf(" %s", a.Name)
			var src *sourceEntry
			if i < len(entry.Adapters) {
				src = entry.Adapters[i].Source
			}
			digest, err := modelfetch.VerifyFile(a.Path, a.SHA256, 0)
			if err != nil {
				v.failf(name, "adapter %q: %v", a.Name, err)
				continue
			}
			checkSource(v, name, "adapter "+a.Name, src, a.Path, digest, fileSize(a.Path))
		}
		v.printf("\n")
	}
	v.printf("\n")
}

func (v *validator) printSpeech(dep *deployment, name string, entry *modelEntry, cfg *infer.ModelConfig) {
	spec, err := infer.ValidateSpeechModel(*cfg)
	if err != nil {
		v.failf(name, "speech model: %v", err)
		v.printLifecycle(dep, name, cfg)
		v.printf("\n")
		return
	}
	v.printf("  path %s (%s)\n", spec.Path, hfcache.HumanBytes(spec.Size))
	v.printf("  digest %s\n", spec.Digest)
	v.printf("  library %s\n", spec.Library)
	if _, err := os.Stat(spec.Library); err != nil {
		// The library may be installed on the serving host, not this one.
		v.warnf(name, "whisper.cpp library %s: %v", spec.Library, err)
	}
	v.printf("  language %q threads %d beam %d max-tokens %d limits %s / %ds\n",
		spec.Language, spec.Threads, spec.BeamSize, spec.MaxTokens, hfcache.HumanBytes(spec.MaxBytes), spec.MaxSeconds)
	var src *sourceEntry
	if entry.Speech != nil {
		src = entry.Speech.Source
	}
	checkSource(v, name, "weights", src, spec.Path, spec.Digest, spec.Size)
	v.printLifecycle(dep, name, cfg)
	v.printf("\n")
}

func (v *validator) printImage(dep *deployment, name string, entry *modelEntry, cfg *infer.ModelConfig) {
	spec, err := infer.ValidateImageModel(*cfg)
	if err != nil {
		v.failf(name, "image model: %v", err)
		v.printLifecycle(dep, name, cfg)
		v.printPlacement(name, cfg)
		v.printf("\n")
		return
	}
	v.printf("  digest %s\n", spec.Digest)
	files := make(map[string]infer.ImageFile, len(spec.Files))
	for _, f := range spec.Files {
		files[f.Role] = f
		v.printf("  %-12s %s (%s", f.Role, f.Path, hfcache.HumanBytes(f.Size))
		if f.Format != "" {
			v.printf(", %s", f.Format)
			if f.Architecture != "" {
				v.printf(" %s", f.Architecture)
			}
		}
		v.printf(") sha256=%s\n", f.SHA256)
	}
	for _, role := range []struct {
		name string
		src  *sourceEntry
	}{
		{"diffusion", entry.Image.Source.Diffusion},
		{"text", entry.Image.Source.TextEncoder},
		{"vision", entry.Image.Source.Vision},
		{"vae", entry.Image.Source.VAE},
	} {
		f, ok := files[role.name]
		if !ok {
			if role.src != nil {
				v.failf(name, "image.source names a %q component that the model does not declare", role.name)
			}
			continue
		}
		checkSourceDigest(v, name, role.name, role.src, f.SHA256, f.Size)
	}
	if spec.Library == "" {
		v.failf(name, "image model requires an image.library directory")
	} else if file := filepath.Join(spec.Library, sdcpp.LibraryFile()); !fileExists(file) {
		v.warnf(name, "stable-diffusion.cpp library %s is not installed on this host", file)
	} else {
		v.printf("  library %s (%s)\n", spec.Library, sdcpp.LibraryFile())
		if spec.Backend != "" {
			v.printf("  backend %s (device not probed; validate does not load sd.cpp)\n", spec.Backend)
		}
	}
	v.printLifecycle(dep, name, cfg)
	v.printPlacement(name, cfg)
	v.printf("\n")
}

func (v *validator) printLifecycle(dep *deployment, name string, cfg *infer.ModelConfig) {
	v.printf("  lifecycle preload=%t keepAlive=%s persistent=%t\n", cfg.Preload, cfg.KeepAlive, cfg.Persistent)
}

// printRuntime reports the per-model options after the service default and
// any models[].runtime override were combined. Values are pre-resolve: the
// GGUF context cap and embedding defaults are applied only when the model
// instance is created, so /healthz remains the effective view.
func (v *validator) printRuntime(cfg *infer.ModelConfig) {
	o := cfg.Options
	ttl := "default"
	if o.SessionTTL > 0 {
		ttl = o.SessionTTL.String()
	}
	v.printf("  runtime (configured) context=%d parallel=%d queue=%d sessions=%d sessionTTL=%s prefixSlots=%d batch=%t batchTokens=%d kvType=%s\n",
		o.Context, o.Parallel, o.Queue, o.Sessions, ttl, o.PrefixSlots, o.Batch, o.BatchTokens, displayKVType(o.KVType))
	if o.OffloadMiB > 0 {
		v.printf("  kvOffload host=%dMiB disk=%dMiB\n", o.OffloadMiB, o.OffloadDiskMiB)
	}
}

func (v *validator) printPlacement(name string, cfg *infer.ModelConfig) {
	// Replicas is the full instance list; empty means one instance using the
	// model's own placement.
	instances := max(1, len(cfg.Replicas))
	v.printf("  placement %s replicas=%d\n", placementLabel(cfg.Options.Devices, cfg.Options.OffloadLayers, cfg.Options.Split), instances)
	for i, r := range cfg.Replicas {
		v.printf("    replica %d %s\n", i+1, replicaLabel(r, cfg.Options.OffloadLayers))
	}
}

func (v *validator) failModelFile(name, path string, err error, src *sourceEntry) {
	switch {
	case os.IsNotExist(err) && src != nil:
		v.failf(name, "%s is missing; run pull to fetch it", path)
	case os.IsNotExist(err):
		v.failf(name, "%s is missing and no source is declared", path)
	default:
		v.failf(name, "%s: %v", path, err)
	}
}

// checkServer validates the process-wide settings that serving refuses at
// startup.
func (v *validator) checkServer(dep *deployment) {
	o, svc := dep.opts, dep.svc
	if svc.maxLoaded < 0 {
		v.failf("", "resources.maxLoaded must not be negative")
	}
	if svc.timeout < time.Second || svc.timeout > time.Hour {
		v.failf("", "server.timeout must be between 1s and 1h")
	}
	if svc.drain < 0 || svc.drain > time.Hour {
		v.failf("", "server.drainTimeout must be between 0 and 1h")
	}
	if o.Parallel < 1 || o.Context < 1 || o.QueueTimeout <= 0 {
		v.failf("", "runtime.parallel, context and queueTimeout must be positive")
	}
	if o.Queue < 0 {
		v.failf("", "runtime.queue must not be negative")
	}
	if svc.reload.Wait < 0 {
		v.failf("", "reload.wait must not be negative")
	}
}

func (v *validator) checkBudget(dep *deployment) {
	svc, o := dep.svc, dep.opts
	if svc.budget == 0 && svc.contextCost == 0 && svc.deviceLimits == "" {
		return
	}
	if _, err := newDeviceBudget(svc.budget, svc.contextCost, svc.deviceLimits); err != nil {
		v.failf("", "resources: %v", err)
		return
	}
	if o.OffloadLayers == 0 {
		v.failf("", "resources.deviceMiB requires device offload (offloadLayers must not be 0)")
	}
}

// checkHost checks the library and devices this host can offer. A missing
// library is a warning because the file may target another machine; --strict
// turns it into a failure. This is the check operators run before a reload.
func (v *validator) checkHost(dep *deployment) {
	svc, o := dep.svc, dep.opts
	lib := dep.lib
	if dep.libErr != nil {
		if svc.lib == "none" {
			v.failf("", "%v", dep.libErr)
		} else {
			v.warnf("", "%v", dep.libErr)
		}
		lib = ""
	}
	if lib != "" {
		if _, err := os.Stat(lib); err != nil {
			v.warnf("", "llama.cpp library %s: %v", lib, err)
			lib = ""
		}
	}
	if lib != "" {
		v.printf("host: llama.cpp %s\n", lib)
	} else {
		v.printf("host: no llama.cpp library (device profile %s)\n", deviceProfile)
	}

	// A generic GGUF needs llama.cpp even when no GPU layers were requested.
	if lib == "" {
		for i := range dep.configs {
			if dep.configs[i].Image != nil || !dep.needsLlama[i] {
				continue
			}
			v.warnf(modelLabel(dep.configs[i].ID, i), "needs llama.cpp, but no library is available on this host (run task llama:fetch or set runtime.library)")
		}
		return
	}
	devices, err := infer.LlamaDevices(lib)
	if err != nil {
		v.warnf("", "cannot load llama.cpp from %s: %v", lib, err)
		return
	}
	available := make(map[string]bool, len(devices))
	for _, d := range devices {
		available[d.Name] = true
	}
	if len(available) == 0 {
		v.printf("host: no llama.cpp devices reported\n")
	}
	for i := range dep.configs {
		cfg := &dep.configs[i]
		if cfg.Image != nil || cfg.Speech != nil {
			continue
		}
		for _, device := range placedDevices(cfg) {
			if !available[device] {
				v.warnf(modelLabel(cfg.ID, i), "placement device %q is not reported by llama.cpp (%s)", device, deviceList(devices))
				continue
			}
			// An existing device must also match the binary's profile, as
			// applyProfile requires at startup.
			if deviceProfile != "cpu" {
				if _, err := profile.Device(deviceProfile, device, devices); err != nil {
					v.warnf(modelLabel(cfg.ID, i), "%v", err)
				}
			}
		}
	}
	if deviceProfile != "cpu" && o.OffloadLayers != 0 {
		if _, err := profile.Devices(deviceProfile, devices); err != nil {
			v.warnf("", "no %s device matches the configured placement: %v", deviceProfile, err)
		}
	}
}

// checkDuplicateModels reports IDs that collide after derivation. Startup
// reads an omitted ID from the checkpoint and then rejects duplicates, so
// declared-ID checks alone are not enough.
func (v *validator) checkDuplicateModels(dep *deployment) {
	seen := make(map[string]int, len(dep.configs))
	for i := range dep.configs {
		id := dep.configs[i].ID
		if id == "" {
			continue
		}
		if first, ok := seen[id]; ok {
			v.failf(id, "duplicate model ID (also models[%d]); serving rejects it", first)
			continue
		}
		seen[id] = i
	}
}

func placedDevices(cfg *infer.ModelConfig) []string {
	var out []string
	add := func(spec string) {
		for _, name := range strings.Split(spec, ",") {
			if name != "" {
				out = append(out, name)
			}
		}
	}
	add(cfg.Options.Devices)
	for _, r := range cfg.Replicas {
		if r.Devices != "" {
			add(r.Devices)
		}
	}
	return out
}

// checkSource compares one declared download plan with the file on disk.
func checkSource(v *validator, model, role string, src *sourceEntry, path, digest string, size int64) {
	if src == nil {
		return
	}
	warnSourcePolicy(v, model, role, src)
	if size >= 0 && src.Size > 0 && size != src.Size {
		v.failf(model, "%s %s has %d bytes, source.size is %d", role, path, size, src.Size)
	}
	if src.SHA256 != "" && digest != "" {
		if !strings.EqualFold(src.SHA256, digest) {
			v.failf(model, "%s %s has sha256 %s, source.sha256 is %s", role, path, shortDigest(digest), shortDigest(src.SHA256))
			return
		}
		if size <= 0 || src.Size == 0 || size == src.Size {
			v.printf("  %s source %s@%s %s (verified)\n", role, src.Repo, shortRevision(src.Revision), src.File)
		}
	}
}

func checkSourceDigest(v *validator, model, role string, src *sourceEntry, digest string, size int64) {
	if src == nil {
		return
	}
	warnSourcePolicy(v, model, role, src)
	if src.Size > 0 && size != src.Size {
		v.failf(model, "%s has %d bytes, source.size is %d", role, size, src.Size)
	}
	if src.SHA256 == "" {
		return
	}
	if !strings.EqualFold(src.SHA256, digest) {
		v.failf(model, "%s has sha256 %s, source.sha256 is %s", role, shortDigest(digest), shortDigest(src.SHA256))
		return
	}
	v.printf("  %s source %s@%s %s (verified)\n", role, src.Repo, shortRevision(src.Revision), src.File)
}

func warnSourcePolicy(v *validator, model, role string, src *sourceEntry) {
	if src.SHA256 == "" {
		v.warnf(model, "%s source has no sha256; pull cannot verify the bytes", role)
	}
	if !pinnedRevision(src.Revision) {
		v.warnf(model, "%s source revision %q is not a full commit; the bytes may change", role, displayRevision(src.Revision))
	}
}

// ---------------------------------------------------------------------------
// pull

// pullItem is one declared file and where pull publishes it.
type pullItem struct {
	model string
	role  string
	dest  string
	src   *sourceEntry
}

func runPull(args []string, out io.Writer) error {
	var opts infer.CPUOptions
	fs, svc := newOperatorFlags("pull", out, &opts)
	configPath := fs.String("config", "", "InferenceService YAML or JSON file")
	only := fs.String("model", "", "fetch only this model ID")
	dryRun := fs.Bool("dry-run", false, "print the plan without downloading or writing files")
	offline := fs.Bool("offline", false, "only use the HF cache; never download")
	fs.Usage = func() {
		fmt.Fprintln(out, "usage: tingly-infer pull --config FILE [--model ID] [--dry-run] [--offline]")
		fs.PrintDefaults()
	}
	if err := parseOperatorFlags(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *configPath == "" {
		fs.Usage()
		return errors.New("pull requires --config FILE")
	}
	dep, err := loadDeployment(*configPath, fs, svc, &opts)
	if err != nil {
		fmt.Fprintf(out, "pull: %s\n", err)
		return exitStatus(1)
	}
	if *only != "" && !hasID(dep, *only) {
		fmt.Fprintf(out, "pull: unknown model %q (declared: %s)\n", *only, strings.Join(declaredIDs(dep), ", "))
		return exitStatus(1)
	}

	items := buildPlan(dep, *only)
	// HF_HUB_OFFLINE makes hfcache offline even without --offline; batch routing
	// must follow the same rule, or a group would fail as a whole instead of
	// publishing the files the cache already holds.
	offlineMode := *offline || envOffline()
	fmt.Fprintf(out, "InferenceService %q (%s)\n", dep.file.Metadata.Name, absPath(dep.path))
	mode := "endpoint " + modelfetch.Endpoint() + " (cache " + strings.Join(hfcache.DefaultCacheDirs(), ", ") + ")"
	if *dryRun {
		fmt.Fprintf(out, "%s, dry run: no network, no writes\n", mode)
	} else {
		fmt.Fprintf(out, "%s%s\n", mode, offlineNote(*offline))
	}

	failures, fetched, present := 0, 0, 0
	var planned, downloaded int64
	shown := make(map[string]bool, len(dep.configs))
	dests := make(map[string]bool, len(items))
	counted := make(map[string]bool, len(items))
	var pending []pullItem
	for _, item := range items {
		dests[item.dest] = true
		if !shown[item.model] {
			fmt.Fprintf(out, "model %s\n", item.model)
			shown[item.model] = true
		}
		fmt.Fprintf(out, "  %s\n", item.role)
		fmt.Fprintf(out, "    dest   %s\n", item.dest)
		if item.src == nil {
			fmt.Fprintf(out, "    source none (local file only)\n")
		} else {
			fmt.Fprintf(out, "    source %s@%s %s", item.src.Repo, displayRevision(item.src.Revision), item.src.File)
			if item.src.SHA256 != "" {
				fmt.Fprintf(out, " sha256 %s", shortDigest(item.src.SHA256))
			}
			if item.src.Size > 0 {
				fmt.Fprintf(out, " size %s", hfcache.HumanBytes(item.src.Size))
			}
			fmt.Fprintf(out, "\n")
		}
		if *dryRun {
			if err := dryRunItem(out, item, &planned, counted); err != nil {
				failures++
			}
			continue
		}
		// Everything that is already present, or cannot be fetched at all, is
		// settled now. Missing files with a source are downloaded together so
		// hfcache can overlap the files of one repository.
		if _, statErr := os.Stat(item.dest); statErr == nil || !os.IsNotExist(statErr) || item.src == nil {
			wasPresent, err := fetchOrVerify(context.Background(), out, item, offlineMode, &downloaded)
			switch {
			case err != nil:
				failures++
				fmt.Fprintf(out, "    ERROR: %v\n", err)
			case wasPresent:
				present++
			default:
				fetched++
			}
			continue
		}
		pending = append(pending, item)
	}
	if !*dryRun && len(pending) > 0 {
		f, p, nfail := fetchPending(context.Background(), out, pending, offlineMode, &downloaded)
		fetched += f
		present += p
		failures += nfail
	}
	if *dryRun {
		fmt.Fprintf(out, "plan: %d file(s), %s to download\n", len(dests), hfcache.HumanBytes(planned))
	} else {
		fmt.Fprintf(out, "pull: %d present, %d fetched (%s), %d failed\n",
			present, fetched, hfcache.HumanBytes(downloaded), failures)
	}
	if failures > 0 {
		fmt.Fprintf(out, "pull: FAILED (%d error(s))\n", failures)
		return exitStatus(1)
	}
	fmt.Fprintf(out, "pull: ok\n")
	return nil
}

// pullSourceKey groups files that FetchMany can download together. An empty
// revision and "main" are the same revision.
func pullSourceKey(repo, revision string) string {
	if revision == "" {
		revision = "main"
	}
	return repo + "\x00" + revision
}

// fetchPending downloads the missing items. Files that share repository and
// revision go through one modelfetch.FetchMany call, so hfcache can fetch a
// multi-file model concurrently; groups run in declaration order.
//
// A group is staged atomically: if one file fails, none of that group is
// placed. Duplicate destinations are handled after the batch, because the
// first entry fetches the bytes and the later one then verifies in place.
func fetchPending(ctx context.Context, out io.Writer, items []pullItem, offline bool, downloaded *int64) (fetched, present, failures int) {
	// Offline has no downloads to overlap, and batching a group would fail all
	// of its files when only one is missing from the cache. Keep the per-file
	// behavior: publish what the cache holds and report the missing files.
	if offline {
		for _, item := range items {
			wasPresent, err := fetchOrVerify(ctx, out, item, offline, downloaded)
			switch {
			case err != nil:
				failures++
				fmt.Fprintf(out, "    ERROR: %v\n", err)
			case wasPresent:
				present++
			default:
				fetched++
			}
		}
		return fetched, present, failures
	}

	var unique, deferred []pullItem
	seen := make(map[string]bool, len(items))
	for _, item := range items {
		if seen[item.dest] {
			deferred = append(deferred, item)
			continue
		}
		seen[item.dest] = true
		unique = append(unique, item)
	}

	type group struct {
		repo, revision string
		items          []pullItem
	}
	index := make(map[string]int, len(unique))
	var groups []group
	for _, item := range unique {
		key := pullSourceKey(item.src.Repo, item.src.Revision)
		i, ok := index[key]
		if !ok {
			i = len(groups)
			index[key] = i
			groups = append(groups, group{repo: item.src.Repo, revision: item.src.Revision})
		}
		groups[i].items = append(groups[i].items, item)
	}

	for _, g := range groups {
		reqs := make([]modelfetch.Request, len(g.items))
		for i, item := range g.items {
			reqs[i] = modelfetch.Request{
				Repo: g.repo, Revision: g.revision, File: item.src.File, Dest: item.dest,
				SHA256: item.src.SHA256, MaxBytes: item.src.Size, Offline: offline,
			}
			fmt.Fprintf(out, "    resolving %s from %s@%s ...\n",
				item.src.File, item.src.Repo, displayRevision(item.src.Revision))
		}
		results, err := modelfetch.FetchMany(ctx, reqs, nil)
		if err != nil {
			failures += len(g.items)
			fmt.Fprintf(out, "    ERROR: %v\n", err)
			continue
		}
		for _, res := range results {
			fetched++
			*downloaded += res.Bytes
			fmt.Fprintf(out, "    result %s\n", res.Describe())
		}
	}

	for _, item := range deferred {
		wasPresent, err := fetchOrVerify(ctx, out, item, offline, downloaded)
		switch {
		case err != nil:
			failures++
			fmt.Fprintf(out, "    ERROR: %v\n", err)
		case wasPresent:
			present++
		default:
			fetched++
		}
	}
	return fetched, present, failures
}

// fetchOrVerify verifies an existing destination or downloads a missing one.
// The bool reports that the file was already present and verified.
func fetchOrVerify(ctx context.Context, out io.Writer, item pullItem, offline bool, downloaded *int64) (bool, error) {
	if data, err := os.Stat(item.dest); err == nil {
		if !data.Mode().IsRegular() {
			return false, fmt.Errorf("%s is not a regular file", item.dest)
		}
		if item.src == nil {
			fmt.Fprintf(out, "    result present (%s, no source declared)\n", hfcache.HumanBytes(data.Size()))
			return true, nil
		}
		if data.Size() >= 256<<20 {
			fmt.Fprintf(out, "    result verifying %s ...\n", hfcache.HumanBytes(data.Size()))
		}
		sum, err := modelfetch.VerifyFile(item.dest, item.src.SHA256, item.src.Size)
		if err != nil {
			return false, err
		}
		switch {
		case item.src.SHA256 != "":
			fmt.Fprintf(out, "    result present (verified sha256 %s)\n", shortDigest(sum))
		case item.src.Size > 0:
			fmt.Fprintf(out, "    result present (size matches, no sha256 pinned)\n")
		default:
			fmt.Fprintf(out, "    result present (unverified, no pins)\n")
		}
		return true, nil
	} else if !os.IsNotExist(err) {
		return false, err
	}
	if item.src == nil {
		return false, errors.New("missing and no source declared")
	}
	res, err := modelfetch.Fetch(ctx, modelfetch.Request{
		Repo: item.src.Repo, Revision: item.src.Revision, File: item.src.File,
		Dest: item.dest, SHA256: item.src.SHA256, MaxBytes: item.src.Size, Offline: offline,
	})
	if err != nil {
		return false, err
	}
	*downloaded += res.Bytes
	fmt.Fprintf(out, "    result %s\n", res.Describe())
	return false, nil
}

// dryRunItem reports what pull would do without hashing or opening the
// destination. counted deduplicates destinations shared by several models, so
// the planned bytes match what a real run downloads.
func dryRunItem(out io.Writer, item pullItem, planned *int64, counted map[string]bool) error {
	data, err := os.Stat(item.dest)
	switch {
	case err == nil && !data.Mode().IsRegular():
		fmt.Fprintf(out, "    status invalid: not a regular file\n")
		return errors.New("not a regular file")
	case err == nil && item.src != nil && item.src.Size > 0 && data.Size() != item.src.Size:
		fmt.Fprintf(out, "    status MISMATCH: %d bytes on disk, source.size is %d; pull will refuse to overwrite\n",
			data.Size(), item.src.Size)
		return errors.New("size mismatch")
	case err == nil && item.src != nil:
		fmt.Fprintf(out, "    status present; pull would verify %s\n", hfcache.HumanBytes(data.Size()))
		return nil
	case err == nil:
		fmt.Fprintf(out, "    status present (%s)\n", hfcache.HumanBytes(data.Size()))
		return nil
	case !os.IsNotExist(err):
		fmt.Fprintf(out, "    status error: %v\n", err)
		return err
	}
	if item.src == nil {
		fmt.Fprintf(out, "    status MISSING and no source declared\n")
		return errors.New("missing")
	}
	if !counted[item.dest] {
		counted[item.dest] = true
		*planned += item.src.Size
	}
	if item.src.Size == 0 {
		fmt.Fprintf(out, "    status missing; would download (size unknown)\n")
	} else {
		fmt.Fprintf(out, "    status missing; would download\n")
	}
	return nil
}

// buildPlan lists every declared file for the selected models. Order follows
// the file so the report is stable and matches the configuration.
func buildPlan(dep *deployment, only string) []pullItem {
	var items []pullItem
	for i := range dep.configs {
		cfg := &dep.configs[i]
		entry := &dep.file.Spec.Models[i]
		name := modelLabel(cfg.ID, i)
		if only != "" && cfg.ID != only {
			continue
		}
		if cfg.Image != nil {
			for _, part := range []struct {
				role string
				dest string
				src  *sourceEntry
			}{
				{"diffusion", cfg.Image.Diffusion, entry.Image.Source.Diffusion},
				{"textEncoder", cfg.Image.TextEncoder, entry.Image.Source.TextEncoder},
				{"vision", cfg.Image.Vision, entry.Image.Source.Vision},
				{"vae", cfg.Image.VAE, entry.Image.Source.VAE},
			} {
				if part.dest == "" && part.src == nil {
					continue
				}
				items = append(items, pullItem{model: name, role: part.role, dest: part.dest, src: part.src})
			}
			continue
		}
		if cfg.Speech != nil {
			var src *sourceEntry
			if entry.Speech != nil {
				src = entry.Speech.Source
			}
			items = append(items, pullItem{model: name, role: "weights", dest: cfg.Speech.Path, src: src})
			continue
		}
		items = append(items, pullItem{model: name, role: "weights", dest: cfg.Path, src: entry.Source})
		if cfg.Options.MMProj != "" {
			items = append(items, pullItem{model: name, role: "projector", dest: cfg.Options.MMProj, src: entry.MMProjSource})
		}
		for j := range cfg.Options.Adapters {
			var src *sourceEntry
			if j < len(entry.Adapters) {
				src = entry.Adapters[j].Source
			}
			items = append(items, pullItem{model: name, role: "adapter " + cfg.Options.Adapters[j].Name, dest: cfg.Options.Adapters[j].Path, src: src})
		}
	}
	return items
}

func hasID(dep *deployment, id string) bool {
	for i := range dep.configs {
		if dep.configs[i].ID == id {
			return true
		}
	}
	return false
}

func declaredIDs(dep *deployment) []string {
	ids := make([]string, 0, len(dep.configs))
	for i := range dep.configs {
		ids = append(ids, modelLabel(dep.configs[i].ID, i))
	}
	return ids
}

// ---------------------------------------------------------------------------
// formatting helpers

func absPath(path string) string {
	if abs, err := filepath.Abs(path); err == nil {
		return abs
	}
	return path
}

func modelLabel(id string, index int) string {
	if id != "" {
		return id
	}
	return fmt.Sprintf("models[%d]", index)
}

func shortDigest(s string) string {
	if len(s) > 12 {
		return s[:12] + "…"
	}
	return s
}

func shortRevision(rev string) string {
	if rev == "" {
		return "main"
	}
	if len(rev) > 12 {
		return rev[:12] + "…"
	}
	return rev
}

func displayRevision(rev string) string {
	if rev == "" {
		return "main"
	}
	return rev
}

func pinnedRevision(rev string) bool {
	if len(rev) != 40 {
		return false
	}
	for _, c := range rev {
		if !('0' <= c && c <= '9' || 'a' <= c && c <= 'f' || 'A' <= c && c <= 'F') {
			return false
		}
	}
	return true
}

func displayLib(lib string) string {
	switch lib {
	case "":
		return "none"
	case "auto":
		if dir := managedLibPath(); dir != "" {
			return "auto (" + dir + ")"
		}
		return "auto (missing for " + runtime.GOOS + "-" + runtime.GOARCH + "-" + deviceProfile + ")"
	}
	return lib
}

// managedLibPath reports the managed pack only when it is present.
func managedLibPath() string {
	dir, err := profile.Library(deviceProfile, "auto", false)
	if err != nil {
		return ""
	}
	return dir
}

func displayKVType(t infer.KVType) string {
	if t == "" {
		return "f16"
	}
	return t.String()
}

func displayBudget(limit, context uint64, limits string) string {
	if limit == 0 && context == 0 {
		return "none"
	}
	s := fmt.Sprintf("%d MiB/device, %d MiB/context", limit, context)
	if limits != "" {
		s += ", overrides " + limits
	}
	return s
}

// newDeviceBudget builds the shared device ledger from -device-mib,
// -device-context-mib and -device-limits (device=MiB pairs, comma separated;
// a device is a stable ID or an engine name).
func newDeviceBudget(limit, context uint64, limits string) (*infer.DeviceBudget, error) {
	if limits != "" && (limit == 0 || context == 0) {
		return nil, errors.New("device limits (-device-limits, resources.deviceLimits) require a default -device-mib and -device-context-mib (resources.deviceMiB, deviceContextMiB)")
	}
	overrides, err := parseDeviceLimits(limits)
	if err != nil {
		return nil, err
	}
	b, err := infer.NewDeviceBudget(limit, context)
	if err != nil {
		return nil, err
	}
	for _, device := range slices.Sorted(maps.Keys(overrides)) {
		if err := b.SetDeviceLimit(device, overrides[device]); err != nil {
			return nil, err
		}
	}
	return b, nil
}

// parseDeviceLimits reads device=MiB pairs, comma separated.
func parseDeviceLimits(limits string) (map[string]uint64, error) {
	out := map[string]uint64{}
	for _, pair := range strings.Split(limits, ",") {
		pair = strings.TrimSpace(pair)
		if pair == "" {
			continue
		}
		at := strings.LastIndex(pair, "=")
		device := strings.TrimSpace(pair[:max(at, 0)])
		if at <= 0 || device == "" {
			return nil, fmt.Errorf("device limit %q: want device=MiB", pair)
		}
		mib, err := strconv.ParseUint(strings.TrimSpace(pair[at+1:]), 10, 64)
		if err != nil {
			return nil, fmt.Errorf("device limit %q: %w", pair, err)
		}
		if _, dup := out[device]; dup {
			return nil, fmt.Errorf("device limit for %s given twice", device)
		}
		out[device] = mib
	}
	return out, nil
}

// normalizeDeviceLimits renders limits in the sorted form YAML produces, so
// a reload compares meaning rather than spelling. Malformed input is
// returned unchanged and rejected when the budget is built.
func normalizeDeviceLimits(limits string) string {
	m, err := parseDeviceLimits(limits)
	if err != nil {
		return limits
	}
	return formatDeviceLimits(m)
}

// formatDeviceLimits renders resources.deviceLimits as the -device-limits
// flag value, sorted by device for stable reload comparison.
func formatDeviceLimits(m map[string]uint64) string {
	parts := make([]string, 0, len(m))
	for _, k := range slices.Sorted(maps.Keys(m)) {
		parts = append(parts, fmt.Sprintf("%s=%d", k, m[k]))
	}
	return strings.Join(parts, ",")
}

func placementLabel(device string, layers int, split string) string {
	if device != "" {
		if split != "" {
			return device + " split=" + split
		}
		return device
	}
	if layers == 0 {
		return "cpu"
	}
	return "auto"
}

func replicaLabel(r infer.Replica, layers int) string {
	if r.OffloadLayers != nil {
		layers = *r.OffloadLayers
	}
	return placementLabel(r.Devices, layers, r.Split)
}

func deviceList(devices []infer.Device) string {
	if len(devices) == 0 {
		return "none"
	}
	names := make([]string, len(devices))
	for i, d := range devices {
		names[i] = d.Name
	}
	return strings.Join(names, ", ")
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func fileSize(path string) int64 {
	if info, err := os.Stat(path); err == nil {
		return info.Size()
	}
	return -1
}

func offlineNote(offline bool) string {
	if offline {
		return " [offline]"
	}
	if envOffline() {
		return " [offline: HF_HUB_OFFLINE]"
	}
	return ""
}

func envOffline() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("HF_HUB_OFFLINE"))) {
	case "1", "true", "yes":
		return true
	}
	return false
}
