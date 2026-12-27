package runtime

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// Backend is the native, transport-independent chat contract. Chat returns
// the complete result even when text and validated tool callbacks are used.
type Backend interface {
	ID() string
	Capabilities() Capabilities
	Chat(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error)
	Close() error
}

// Runtime shares admission between native and worker requests. Close drains
// callbacks before releasing model state. Call it outside a Chat callback.
type Runtime struct {
	id     string
	ep     *endpoint
	iso    *Isolation // nil unless the instance runs out of process
	mu     sync.RWMutex
	closed bool
}

var _ Backend = (*Runtime)(nil)
var ErrClosed = errors.New("inference runtime closed")
var ErrBusy = scheduler.ErrBusy

func (r *Runtime) ID() string { return r.id }

func (r *Runtime) Chat(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return contracts.Result{}, ErrClosed
	}
	return r.ep.run(ctx, msgs, opt, emit, contracts.SessionRequest{})
}

func (r *Runtime) Handler() http.Handler {
	var h http.Handler
	switch {
	case r.ep.image != nil:
		// A single image runtime exposes the thin dev route, not chat.
		images := map[string]server.ImageRun{r.id: func(ctx context.Context, req ImageRequest) (ImageResult, error) {
			return r.ep.runImage(ctx, req)
		}}
		status := func() map[string]Status { return map[string]Status{r.id: r.ep.status()} }
		h = server.HandlerWithImages(nil, images, status, r.WriteMetrics, nil)
	case r.ep.speech != nil:
		speech := map[string]server.SpeechRun{r.id: r.ep.runSpeech}
		status := func() map[string]Status { return map[string]Status{r.id: r.ep.status()} }
		h = server.HandlerWithSpeechModels(nil, nil, nil, speech, nil, status, r.WriteMetrics, nil, nil)
	default:
		h = modelHandler(map[string]*endpoint{r.id: r.ep})
	}
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		r.mu.RLock()
		defer r.mu.RUnlock()
		if r.closed {
			http.Error(w, ErrClosed.Error(), 503)
			return
		}
		h.ServeHTTP(w, req)
	})
}

func (r *Runtime) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil
	}
	r.closed = true
	return r.ep.close()
}

// TerminateWorkers kills this instance's isolated backend process, including
// a child that is still loading, if any. It is the last resort when a
// shutdown grace expires; in-process backends are unaffected because process
// exit reclaims them.
func (r *Runtime) TerminateWorkers() int {
	if r.iso != nil {
		if n := r.iso.terminateWorkers(); n > 0 {
			return n
		}
	}
	if r.ep == nil || r.ep.remote == nil {
		return 0
	}
	r.ep.remote.worker.Kill()
	return 1
}

func Open(path string, opts CPUOptions) (*Runtime, error) {
	return open(path, opts, false)
}
func OpenPinned(path string, opts CPUOptions) (*Runtime, error) { return open(path, opts, true) }

func open(path string, opts CPUOptions, pinned bool) (*Runtime, error) {
	spec, err := resolveCheckpoint(path, opts, pinned)
	if err != nil {
		return nil, err
	}
	ep, err := loadSingle(path, spec, opts)
	if err != nil {
		return nil, err
	}
	return &Runtime{id: spec.ID, ep: ep, iso: opts.Isolation}, nil
}

// loadSingle loads one model opened without a Manager. On a simulated
// machine it first resolves automatic placement, as the Manager would.
func loadSingle(path string, spec model.Spec, opts CPUOptions) (*endpoint, error) {
	var err error
	var chosen *placement.Placement
	if opts.VDevice != "" && autoPlacement(opts) {
		// A simulated machine exists to exercise automatic placement: place
		// a single model as the Manager would (expert tier, several cards,
		// partial offload) instead of loading every layer on the first card.
		if opts, chosen, err = simPlace(path, spec, opts); err != nil {
			return nil, err
		}
	}
	ep, err := loadEndpoint(path, spec, opts)
	if err != nil {
		return nil, err
	}
	if chosen != nil {
		if ep.placement == nil && chosen.Level == placement.LevelCPU {
			ep.placement = &PlacementStatus{Devices: []DevicePlacement{}}
		}
		if ep.placement != nil {
			ep.placement.Auto, ep.placement.Level, ep.placement.Reason = true, string(chosen.Level), chosen.Reason
		}
	}
	return ep, nil
}

func loadEndpoint(path string, spec model.Spec, opts CPUOptions) (*endpoint, error) {
	// Only llama.cpp can evaluate an mmproj; selecting it also keeps the
	// caller from having to pass -backend llama for a multimodal model.
	if opts.backendName() == BackendMLX {
		return loadMLX(path, spec, opts)
	}
	if opts.VDevice != "" && opts.Isolation == nil {
		if err := model.AttachTokens(path, &spec); err != nil {
			return nil, err
		}
		return loadSim(path, spec, opts)
	}
	if opts.MMProj != "" {
		opts.Backend = "llama"
	}
	if opts.Isolation != nil {
		return loadIsolated(path, spec, opts)
	}
	// A native llama.cpp renderer is selected without building the Go
	// vocabulary at resolve time; every decoder still needs it to decode
	// output, so attach it before the backend copies the spec.
	if err := model.AttachTokens(path, &spec); err != nil {
		return nil, err
	}
	if opts.backendName() == "llama" {
		return loadLlama(path, spec, opts)
	}

	m, err := loadCPU(path, spec, opts)
	if err != nil {
		return nil, err
	}
	return m.endpoint, nil
}

// Offload reports the selected llama device and requested layer budget.
// It does not measure per-tensor placement or physical memory residency.
func (r *Runtime) Offload() (device string, layers int) {
	return r.ep.deviceNames, r.ep.offloadLayers
}

func (r *Runtime) Capabilities() Capabilities { return r.ep.caps }

// Metrics includes native and HTTP calls to this endpoint.
func (r *Runtime) Metrics() observe.Metrics { return r.ep.observations.Snapshot() }

// ModelInfo returns the descriptor already read during loading.
func (r *Runtime) ModelInfo() model.Info { return r.ep.spec.Info }

func (r *Runtime) Status() Status { return r.ep.status() }

// ChatSession opts into KV reuse. The caller must authenticate owner and
// supply the full history. Empty key creates a session. Only use a returned
// key after success. HTTP credentials occupy a separate namespace. A non-zero
// opt.Identity binds the handle to that end user as well as owner.
func (r *Runtime) ChatSession(ctx context.Context, owner, key string, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, string, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return contracts.Result{}, "", ErrClosed
	}
	if strings.TrimSpace(owner) == "" {
		return contracts.Result{}, "", errors.New("session owner required")
	}
	if key == "new" {
		return contracts.Result{}, "", cache.ErrStale
	}
	if key == "" {
		key = "new"
	}
	var next string
	res, err := r.ep.run(ctx, msgs, opt, emit, contracts.SessionRequest{Key: key, Owner: "native:" + owner, Publish: func(k string) { next = k }})
	if err != nil {
		return contracts.Result{}, "", err
	}
	return res, next, nil
}

// ForgetSession evicts an idle native session created without an Identity.
// Use ForgetSessionAs for a session bound to an end user.
func (r *Runtime) ForgetSession(owner, key string) error {
	return r.ForgetSessionAs(owner, key, cache.Identity{})
}

// ForgetSessionAs evicts an idle native session created by owner under id.
// Another identity gets ErrStale, as if the handle did not exist.
func (r *Runtime) ForgetSessionAs(owner, key string, id cache.Identity) error {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return ErrClosed
	}
	return r.ep.forgetSession("native:"+owner, key, id)
}

// ForgetIdentity revokes every explicit session and prefix entry bound to the
// selected tenant, tenant+user or tenant+user+session, for all owners and
// scopes. Leased entries are disposed when their generation finishes.
func (r *Runtime) ForgetIdentity(id cache.Identity) error {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return ErrClosed
	}
	return r.ep.forgetIdentity(id)
}

// ForgetPrefixes invalidates automatic entries for one caller-defined scope.
// Leased entries are disposed when their current generation finishes.
func (r *Runtime) ForgetPrefixes(scope string) error {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return ErrClosed
	}
	return r.ep.forgetPrefixes(scope)
}

func loadLlama(path string, spec model.Spec, opts CPUOptions) (*endpoint, error) {
	opts.Backend = "llama"
	opts, err := opts.resolve(spec)
	if err != nil {
		return nil, err
	}
	var plan metal.Plan
	var release func()
	started := time.Now()
	if opts.OffloadLayers == metal.Auto {
		plan, release, err = planMetal(path, spec, &opts)
		if err != nil {
			return nil, err
		}
	}
	opts.stage("plan", time.Since(started), false)
	config := opts.config()
	tensors, err := planTensors(path, opts)
	if err != nil {
		if release != nil {
			release()
		}
		return nil, err
	}
	config.TensorOverrides = tensors.Rules
	config.DeviceWeightMiB = plan.GPUWeights
	if config.DeviceWeightMiB == 0 {
		config.DeviceWeightMiB = mib(partialWeightBytes(path, spec, opts))
	}
	config.Projector = opts.MMProj
	started = time.Now()
	engine, err := llamacpp.Load(path, spec, config)
	if err != nil {
		if release != nil {
			release()
		}
		return nil, err
	}
	opts.stage("native_load", time.Since(started), false)
	if release != nil {
		closeEngine := engine.Close
		engine.Close = func() error { defer release(); return closeEngine() }
	}
	started = time.Now()
	ep, err := newEndpoint(engine, opts)
	if err != nil {
		engine.Close()
		return nil, err
	}
	opts.stage("endpoint", time.Since(started), false)
	ep.metalPlan = plan
	ep.placement = placementStatus(path, spec, opts, engine.Memory)
	appliedSplit(ep.placement, engine.SplitMode)
	return ep, nil
}

// LoadQwen keeps the original single-prompt entry point for existing callers.
type Qwen struct{ *Runtime }

func LoadQwen(lib, path string) (*Qwen, error) {
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib})
	if err != nil {
		return nil, err
	}
	return &Qwen{r}, nil
}

func (q *Qwen) Generate(ctx context.Context, prompt string, limit int) (contracts.Result, error) {
	return q.Chat(ctx, []contracts.Message{{Role: "user", Content: prompt}}, contracts.ChatOptions{MaxTokens: limit}, nil)
}
