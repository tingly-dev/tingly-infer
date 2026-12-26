package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
)

// serviceSettings holds the flags an InferenceService file may set, besides
// the per-model runtime fields bound directly to CPUOptions.
type serviceSettings struct {
	port, maxLoaded     int
	requestRing         int
	timeout             time.Duration
	observe, pinned     bool
	lib                 string
	budget, contextCost uint64
	deviceLimits        string
	digestCacheFile     string
	reload              infer.ReloadPolicy
	routing             infer.RouteWeights
	isolation           string
	hangTimeout         time.Duration
	drain               time.Duration
	memoryPressure      string
	pressureLow         float64
	pressureHigh        float64
	pressureCritical    float64
	pressureInterval    time.Duration
	pressureCooldown    time.Duration
}

// pressurePolicy converts the memory pressure flags into a validated policy.
// "off" disables monitoring without validating the thresholds.
func (s *serviceSettings) pressurePolicy() (infer.MemoryPressurePolicy, error) {
	p := infer.MemoryPressurePolicy{
		LowPercent: s.pressureLow, HighPercent: s.pressureHigh, CriticalPercent: s.pressureCritical,
		Interval: s.pressureInterval, Cooldown: s.pressureCooldown,
	}
	switch strings.ToLower(strings.TrimSpace(s.memoryPressure)) {
	case "", "on", "auto", "true", "enabled":
		p.Enabled = true
	case "off", "false", "disabled":
		p.Enabled = false
	default:
		return p, fmt.Errorf("memory pressure mode must be on or off, got %q", s.memoryPressure)
	}
	if err := p.Validate(); err != nil {
		return p, fmt.Errorf("memory pressure: %w", err)
	}
	return p, nil
}

// defineServiceFlags registers every flag readConfig can set. Startup and
// reload share it so that a reload derives options exactly like a restart.
func defineServiceFlags(fs *flag.FlagSet, opts *infer.CPUOptions) *serviceSettings {
	var defaultLib string
	var defaultLayers int
	if deviceProfile != "cpu" {
		defaultLib = os.Getenv("YZMA_LIB")
		defaultLayers = -1
		if deviceProfile == "metal" {
			defaultLayers = infer.AutoMetal
		}
	}
	s := &serviceSettings{}
	fs.IntVar(&s.maxLoaded, "max-loaded", 0, "maximum loaded models for -models, 0 unlimited")
	fs.DurationVar(&s.reload.Wait, "reload-wait", infer.DefaultReloadPolicy.Wait, "how long a config reload waits for a free slot or memory (0 rejects at once)")
	fs.BoolVar(&s.reload.InPlace, "reload-in-place", infer.DefaultReloadPolicy.InPlace, "let a config reload drain and swap a busy model in place when no other instance frees room")
	fs.IntVar(&s.routing.Cache, "route-cache-weight", infer.DefaultRouteWeights().Cache, "extra leases a replica holding the request's prefix may carry and still be preferred (0 disables)")
	fs.IntVar(&s.routing.Pinned, "route-pin-weight", infer.DefaultRouteWeights().Pinned, "extra weight when that prefix has a live cache_control pin")
	fs.StringVar(&s.lib, "lib", defaultLib, "trusted llama.cpp directory or auto for managed lib/")
	fs.StringVar(&s.digestCacheFile, "digest-cache-file", "", "opt-in cross-process digest cache file inside an operator-writable directory (default disabled)")
	fs.Var(removedBindingValue{}, "llama-binding", "removed: the self-owned llama binding is the only implementation")
	fs.DurationVar(&s.timeout, "timeout", 3*time.Minute, "request deadline including queue and inference")
	fs.DurationVar(&s.drain, "drain-timeout", 30*time.Second, "how long SIGTERM/SIGINT waits for in-flight requests and workers before a forced exit")
	fs.IntVar(&s.port, "port", 18191, "HTTP port (see -host for the bind address)")
	fs.BoolVar(&s.pinned, "pinned-only", false, "accept only built-in GGUF and mmproj digests, including on directory reload")
	fs.DurationVar(&opts.SessionTTL, "session-ttl", 0, "idle KV session lifetime (0 defaults to 5m)")
	fs.Uint64Var(&s.budget, "device-mib", 0, "per-device memory reservation limit for llama offload (MiB)")
	fs.Uint64Var(&s.contextCost, "device-context-mib", 0, "estimated KV and workspace MiB per sequence, required with -device-mib")
	fs.StringVar(&s.deviceLimits, "device-limits", "", "per-device overrides of -device-mib, e.g. CUDA0=8192,local/ggml/0000:01:00.0=4096 (stable ID or engine name)")
	fs.IntVar(&opts.OffloadLayers, "offload-layers", defaultLayers, "llama layers to offload: -2 auto Metal, 0 CPU, -1 all, or a positive count")
	fs.IntVar(&opts.Sessions, "sessions", 0, "max idle and active KV sessions per model (0 disables)")
	fs.IntVar(&opts.Parallel, "parallel", 1, "concurrent requests per model (llama GPU concurrency requires -batch)")
	fs.IntVar(&opts.Queue, "queue", 0, "maximum waiting requests per model")
	fs.DurationVar(&opts.QueueTimeout, "queue-timeout", 10*time.Second, "maximum queue wait")
	fs.IntVar(&opts.Context, "context", 2048, "prompt and generation budget per request")
	fs.IntVar(&opts.Policy.DefaultMaxTokens, "default-max-tokens", 0, "output cap when a request omits max_tokens, bounded by the context left after the prompt (0 uses 4096)")
	fs.StringVar(&opts.Policy.ContextOverflow, "context-overflow", infer.OverflowError, "over-long prompt policy: error or truncate")
	fs.BoolVar(&opts.Batch, "batch", false, "coalesce concurrent decode steps on supported models")
	fs.IntVar(&opts.BatchTokens, "batch-tokens", 0, "llama -batch: max tokens per shared step, parallel..2048 (default 256)")
	fs.StringVar(&opts.VDevice, "vdevice", "", "experimental: run on simulated hardware, a vdevice profile (e.g. 2x-rtx4090-pcie4) or scenario file; no llama.cpp library is loaded")
	fs.Var(kvTypeValue{&opts.KVType}, "kv-type", "llama.cpp KV cache element type: f16, q8_0 or q4_0 (quantized types need flash attention)")
	fs.BoolVar(&s.observe, "observe", false, "log request timings and token counts to stderr")
	fs.IntVar(&s.requestRing, "request-ring", 0, "keep this many recent request traces for GET /debug/requests (0 disables; counters stay on)")
	fs.StringVar(&s.isolation, "isolation", "", "backend placement: in-process (default) or worker, one supervised process per instance")
	fs.DurationVar(&s.hangTimeout, "worker-hang-timeout", 0, "kill an isolated worker without progress for this long (0 uses 2m, or 10m for image workers)")
	pressure := infer.DefaultMemoryPressurePolicy()
	fs.StringVar(&s.memoryPressure, "memory-pressure", "on", "react to OS memory pressure: on or off")
	fs.Float64Var(&s.pressureLow, "memory-pressure-low", pressure.LowPercent, "enter memory pressure when available host RAM drops below this percent of total")
	fs.Float64Var(&s.pressureHigh, "memory-pressure-high", pressure.HighPercent, "resume normal operation when available host RAM recovers above this percent")
	fs.Float64Var(&s.pressureCritical, "memory-pressure-critical", pressure.CriticalPercent, "harder threshold percent where idle persistent/preload models may unload (0 disables)")
	fs.DurationVar(&s.pressureInterval, "memory-pressure-interval", pressure.Interval, "how often to sample OS memory")
	fs.DurationVar(&s.pressureCooldown, "memory-pressure-cooldown", pressure.Cooldown, "minimum time between pressure relief rounds while still low")
	return s
}

// kvTypeValue binds -kv-type to a typed option so both the command line and
// InferenceService files validate the element type as they set it.
type kvTypeValue struct{ v *infer.KVType }

// removedBindingValue rejects -llama-binding. It stays registered so an old
// command line fails with a message that names the removed setting instead of
// flag's generic "not defined".
type removedBindingValue struct{}

func (removedBindingValue) String() string { return "" }

func (removedBindingValue) Set(string) error { return infer.ErrBindingRemoved }

func (k kvTypeValue) String() string {
	if k.v == nil {
		return ""
	}
	return k.v.String()
}

func (k kvTypeValue) Set(s string) error {
	t, err := infer.ParseKVType(s)
	if err != nil {
		return err
	}
	*k.v = t
	return nil
}

// isolation returns the Isolation for a mode, nil for in-process.
func isolation(mode string, hang time.Duration) (*infer.Isolation, error) {
	switch mode {
	case "", "in-process", "inProcess":
		if hang != 0 {
			return nil, errors.New("worker hang timeout requires isolation worker")
		}
		return nil, nil
	case "worker":
		if hang < 0 {
			return nil, errors.New("worker hang timeout must not be negative")
		}
		return &infer.Isolation{HangTimeout: hang}, nil
	}
	return nil, fmt.Errorf("isolation must be in-process or worker, got %q", mode)
}

// applyDigestCacheFile installs the opt-in cross-process digest cache on
// opts. Operator commands and serving both call it after the service file has
// been applied, so spec.runtime.digestCacheFile is honoured everywhere. An
// empty value leaves the default in-process cache untouched.
func applyDigestCacheFile(opts *infer.CPUOptions, file string) error {
	file = strings.TrimSpace(file)
	if file == "" {
		return nil
	}
	cache := opts.DigestCache()
	if cache == nil {
		cache = infer.NewModelDigestCache()
		opts.SetDigestCache(cache)
	}
	if cache.PersistentEnabled() {
		return nil
	}
	if err := cache.EnablePersistent(file); err != nil {
		return fmt.Errorf("digest cache file: %w", err)
	}
	return nil
}

// serviceReloader re-reads the YAML file and applies it to the running
// Manager. Process-level fields are fixed for the life of the process.
type serviceReloader struct {
	path    string
	cli     map[string]string // flags given on the command line
	start   serviceSettings   // startup values, lib before profile resolution
	base    infer.CPUOptions  // startup options shared by every model
	manager *infer.Manager
}

// prepare validates the file and returns the new catalog without changing
// anything. Explicit command-line flags still override the file.
func (s *serviceReloader) prepare() ([]infer.ModelConfig, int, infer.ReloadPolicy, error) {
	fs := flag.NewFlagSet("reload", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var o infer.CPUOptions
	next := defineServiceFlags(fs, &o)
	for name, value := range s.cli {
		if fs.Lookup(name) != nil {
			if err := fs.Set(name, value); err != nil {
				return nil, 0, next.reload, err
			}
		}
	}
	entries, err := readConfig(s.path, fs)
	if err != nil {
		return nil, 0, next.reload, err
	}
	explicit := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { explicit[f.Name] = true })
	if !explicit["lib"] && next.lib == "" {
		next.lib = "auto"
	}
	for _, c := range []struct {
		field     string
		old, next any
	}{
		{"spec.server.port", s.start.port, next.port},
		{"spec.server.timeout", s.start.timeout, next.timeout},
		{"spec.server.drainTimeout", s.start.drain, next.drain},
		{"spec.server.observe", s.start.observe, next.observe},
		{"spec.server.requestRing", s.start.requestRing, next.requestRing},
		{"spec.runtime.library", s.start.lib, next.lib},
		{"spec.runtime.digestCacheFile", s.start.digestCacheFile, next.digestCacheFile},
		{"spec.resources.deviceMiB", s.start.budget, next.budget},
		{"spec.resources.deviceContextMiB", s.start.contextCost, next.contextCost},
		{"spec.resources.deviceLimits", normalizeDeviceLimits(s.start.deviceLimits), normalizeDeviceLimits(next.deviceLimits)},
		{"spec.routing.cacheWeight", s.start.routing.Cache, next.routing.Cache},
		{"spec.routing.pinWeight", s.start.routing.Pinned, next.routing.Pinned},
		{"spec.runtime.memoryPressure", s.start.memoryPressure, next.memoryPressure},
		{"spec.runtime.memoryPressure.lowPercent", s.start.pressureLow, next.pressureLow},
		{"spec.runtime.memoryPressure.highPercent", s.start.pressureHigh, next.pressureHigh},
		{"spec.runtime.memoryPressure.criticalPercent", s.start.pressureCritical, next.pressureCritical},
		{"spec.runtime.memoryPressure.interval", s.start.pressureInterval, next.pressureInterval},
		{"spec.runtime.memoryPressure.cooldown", s.start.pressureCooldown, next.pressureCooldown},
	} {
		if c.old != c.next {
			return nil, 0, next.reload, fmt.Errorf("%s cannot change without a restart (running %v, file %v)", c.field, c.old, c.next)
		}
	}
	if _, err := next.pressurePolicy(); err != nil {
		return nil, 0, next.reload, err
	}
	if o.Parallel < 1 || o.Context < 1 || o.QueueTimeout <= 0 || next.maxLoaded < 0 || next.reload.Wait < 0 ||
		next.routing.Cache < 0 || next.routing.Pinned < 0 || next.drain < 0 || next.drain > time.Hour {
		return nil, 0, next.reload, errors.New("parallel, context and queueTimeout must be positive, maxLoaded, reload wait and route weights nonnegative, drain timeout 0..1h")
	}
	opts := s.base
	opts.Context, opts.Parallel, opts.Queue, opts.QueueTimeout = o.Context, o.Parallel, o.Queue, o.QueueTimeout
	opts.Batch, opts.BatchTokens, opts.Sessions, opts.SessionTTL = o.Batch, o.BatchTokens, o.Sessions, o.SessionTTL
	opts.OffloadLayers, opts.KVType = o.OffloadLayers, o.KVType
	if opts.Isolation, err = isolation(next.isolation, next.hangTimeout); err != nil {
		return nil, 0, next.reload, err
	}
	if opts.Backend != "llama" && opts.OffloadLayers != 0 {
		return nil, 0, next.reload, errors.New("device offload controls require a llama.cpp library")
	}
	if opts.DeviceBudget != nil {
		if opts.OffloadLayers == infer.AutoMetal && !explicit["offload-layers"] {
			opts.OffloadLayers = -1
		}
		if opts.OffloadLayers == 0 {
			return nil, 0, next.reload, errors.New("device budget requires offloadLayers")
		}
	}
	configs, err := resolveModels(s.path, entries, opts, next.pinned)
	return configs, next.maxLoaded, next.reload, err
}

// reload applies the file's reload policy to its own warm-up. The Manager
// keeps it only if the reload is applied.
func (s *serviceReloader) reload(ctx context.Context) (infer.ReloadResult, error) {
	configs, maxLoaded, policy, err := s.prepare()
	if err != nil {
		return infer.ReloadResult{}, fmt.Errorf("config %s: %w", s.path, err)
	}
	return s.manager.ReloadWithPolicy(ctx, configs, maxLoaded, policy)
}

// logReload runs one reload and logs the outcome.
func (s *serviceReloader) logReload(ctx context.Context) (infer.ReloadResult, error) {
	res, err := s.reload(ctx)
	if err != nil {
		applog.Warn(ctx, "reload_rejected", "generation", s.manager.Generation(), "error", err)
		return res, err
	}
	applog.Info(ctx, "reloaded", "generation", res.Generation, "added", res.Added, "removed", res.Removed,
		"replaced", res.Replaced, "unchanged", res.Unchanged)
	return res, nil
}

// ServeHTTP handles POST /admin/reload. It is mounted only behind bearer
// authentication, so only the TINGLY_INFER_API_KEY holder can reload.
func (s *serviceReloader) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	// Bound warm-up by the request deadline. Cancellation rejects the reload.
	ctx, cancel := context.WithTimeout(r.Context(), s.start.timeout)
	defer cancel()
	res, err := s.logReload(ctx)
	if err != nil {
		// 409: the file or its warm-up was rejected. 503: shutdown or timeout.
		status := http.StatusConflict
		if errors.Is(err, infer.ErrClosed) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
			status = http.StatusServiceUnavailable
		}
		w.WriteHeader(status)
		json.NewEncoder(w).Encode(map[string]any{
			"error":      map[string]string{"type": "invalid_request_error", "message": err.Error()},
			"generation": s.manager.Generation(),
		})
		return
	}
	json.NewEncoder(w).Encode(res)
}

// withReload mounts the admin endpoint in front of the model handler.
func withReload(next http.Handler, s *serviceReloader) http.Handler {
	mux := http.NewServeMux()
	mux.Handle("POST /admin/reload", s)
	mux.Handle("/", next)
	return mux
}
