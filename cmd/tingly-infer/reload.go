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
	digestCacheFile     string
	reload              infer.ReloadPolicy
	routing             infer.RouteWeights
	isolation           string
	hangTimeout         time.Duration
	drain               time.Duration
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
	fs.Var(bindingValue{&opts.LlamaBinding}, "llama-binding", "llama.cpp binding: yzma (default) or own (self-owned llama package)")
	fs.DurationVar(&s.timeout, "timeout", 3*time.Minute, "request deadline including queue and inference")
	fs.DurationVar(&s.drain, "drain-timeout", 30*time.Second, "how long SIGTERM/SIGINT waits for in-flight requests and workers before a forced exit")
	fs.IntVar(&s.port, "port", 18191, "loopback HTTP port")
	fs.BoolVar(&s.pinned, "pinned-only", false, "accept only built-in GGUF and mmproj digests, including on directory reload")
	fs.DurationVar(&opts.SessionTTL, "session-ttl", 0, "idle KV session lifetime (0 defaults to 5m)")
	fs.Uint64Var(&s.budget, "vram-mib", 0, "per-device reservation limit for llama offload (MiB)")
	fs.Uint64Var(&s.contextCost, "vram-context-mib", 0, "estimated KV and workspace MiB per sequence, required with -vram-mib")
	fs.IntVar(&opts.GPULayers, "gpu-layers", defaultLayers, "llama layers to offload: -2 auto Metal, 0 CPU, -1 all, or a positive count")
	fs.IntVar(&opts.Sessions, "sessions", 0, "max idle and active KV sessions per model (0 disables)")
	fs.IntVar(&opts.Parallel, "parallel", 1, "concurrent requests per model (llama GPU concurrency requires -batch)")
	fs.IntVar(&opts.Queue, "queue", 0, "maximum waiting requests per model")
	fs.DurationVar(&opts.QueueTimeout, "queue-timeout", 10*time.Second, "maximum queue wait")
	fs.IntVar(&opts.Context, "context", 2048, "prompt and generation budget per request")
	fs.IntVar(&opts.Policy.DefaultMaxTokens, "default-max-tokens", 0, "output cap when a request omits max_tokens, bounded by the context left after the prompt (0 uses 4096)")
	fs.StringVar(&opts.Policy.ContextOverflow, "context-overflow", infer.OverflowError, "over-long prompt policy: error or truncate")
	fs.BoolVar(&opts.Batch, "batch", false, "coalesce concurrent decode steps on supported models")
	fs.IntVar(&opts.BatchTokens, "batch-tokens", 0, "llama -batch: max tokens per shared step, parallel..2048 (default 256)")
	fs.Var(kvTypeValue{&opts.KVType}, "kv-type", "llama.cpp KV cache element type: f16, q8_0 or q4_0 (quantized types need flash attention)")
	fs.BoolVar(&s.observe, "observe", false, "log request timings and token counts to stderr")
	fs.IntVar(&s.requestRing, "request-ring", 0, "keep this many recent request traces for GET /debug/requests (0 disables; counters stay on)")
	fs.StringVar(&s.isolation, "isolation", "", "backend placement: in-process (default) or worker, one supervised process per instance")
	fs.DurationVar(&s.hangTimeout, "worker-hang-timeout", 0, "kill an isolated worker without progress for this long (0 uses 2m, or 10m for image workers)")
	return s
}

// kvTypeValue binds -kv-type to a typed option so both the command line and
// InferenceService files validate the element type as they set it.
type kvTypeValue struct{ v *infer.KVType }

// bindingValue validates the llama binding while flags and YAML are applied,
// so a typo fails before any model is loaded.
type bindingValue struct{ v *string }

func (b bindingValue) String() string {
	if b.v == nil {
		return ""
	}
	return *b.v
}

func (b bindingValue) Set(s string) error {
	switch s {
	case "", "yzma", "own":
		*b.v = s
		return nil
	}
	return fmt.Errorf("unknown llama binding %q (want yzma or own)", s)
}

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
		{"spec.resources.vramMiB", s.start.budget, next.budget},
		{"spec.resources.vramContextMiB", s.start.contextCost, next.contextCost},
		{"spec.routing.cacheWeight", s.start.routing.Cache, next.routing.Cache},
		{"spec.routing.pinWeight", s.start.routing.Pinned, next.routing.Pinned},
	} {
		if c.old != c.next {
			return nil, 0, next.reload, fmt.Errorf("%s cannot change without a restart (running %v, file %v)", c.field, c.old, c.next)
		}
	}
	if o.Parallel < 1 || o.Context < 1 || o.QueueTimeout <= 0 || next.maxLoaded < 0 || next.reload.Wait < 0 ||
		next.routing.Cache < 0 || next.routing.Pinned < 0 || next.drain < 0 || next.drain > time.Hour {
		return nil, 0, next.reload, errors.New("parallel, context and queueTimeout must be positive, maxLoaded, reload wait and route weights nonnegative, drain timeout 0..1h")
	}
	opts := s.base
	opts.Context, opts.Parallel, opts.Queue, opts.QueueTimeout = o.Context, o.Parallel, o.Queue, o.QueueTimeout
	opts.Batch, opts.BatchTokens, opts.Sessions, opts.SessionTTL = o.Batch, o.BatchTokens, o.Sessions, o.SessionTTL
	opts.GPULayers, opts.KVType = o.GPULayers, o.KVType
	opts.LlamaBinding = o.LlamaBinding
	if opts.Isolation, err = isolation(next.isolation, next.hangTimeout); err != nil {
		return nil, 0, next.reload, err
	}
	if opts.Backend != "llama" && opts.GPULayers != 0 {
		return nil, 0, next.reload, errors.New("GPU layer controls require a llama.cpp library")
	}
	if opts.VRAM != nil {
		if opts.GPULayers == infer.AutoMetal && !explicit["gpu-layers"] {
			opts.GPULayers = -1
		}
		if opts.GPULayers == 0 {
			return nil, 0, next.reload, errors.New("VRAM budget requires gpuLayers")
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
