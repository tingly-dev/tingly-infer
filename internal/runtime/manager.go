package runtime

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/device/metal"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// ModelConfig registers one trusted local checkpoint. A zero KeepAlive disables
// expiry. Persistent entries are also protected from automatic LRU eviction.
// Replicas lists independent instances; empty means one instance using
// Options. Llama GPU instances without GPUDevice are placed automatically,
// restricted to AutoDevices when it is not empty.
type ModelConfig struct {
	ID, Path                        string
	Options                         CPUOptions
	Replicas                        []Replica
	AutoDevices                     []string
	PinnedOnly, Preload, Persistent bool
	KeepAlive                       time.Duration
}

// Replica overrides the placement of one instance. Zero values inherit
// Options. GPULayers=0 makes a CPU replica.
type Replica struct {
	GPUDevice, GPUSplit, GPUSplitMode string
	GPULayers                         *int
}

// MaxReplicas bounds instances per model ID.
const MaxReplicas = 16

func (r Replica) apply(o CPUOptions) CPUOptions {
	if r.GPULayers != nil {
		o.GPULayers = *r.GPULayers
		if o.GPULayers == 0 {
			o.GPUDevice, o.GPUSplit, o.GPUSplitMode, o.VRAM = "", "", "", nil
		}
	}
	if r.GPUDevice != "" {
		o.GPUDevice, o.GPUSplit = r.GPUDevice, ""
	}
	if r.GPUSplit != "" {
		o.GPUSplit = r.GPUSplit
	}
	if r.GPUSplitMode != "" {
		o.GPUSplitMode = r.GPUSplitMode
	}
	return o
}

// ManagedStatus distinguishes weight lifetime from backend residency flags.
// For several replicas the top level aggregates them and Replicas lists each.
// Placement is kept from the last successful GPU load for calibration.
type ManagedStatus struct {
	State       string           `json:"state"`
	Leases      int              `json:"leases"`
	Loads       uint64           `json:"loads"`
	Failures    uint64           `json:"load_failures"`
	Unloads     uint64           `json:"unloads"`
	LoadMillis  int64            `json:"last_load_ms"`
	LastRelease time.Time        `json:"last_release"`
	Placement   *PlacementStatus `json:"placement,omitempty"`
	Runtime     *Status          `json:"runtime,omitempty"`
	Replicas    []ManagedStatus  `json:"replicas,omitempty"`
}

type flight struct {
	done chan struct{}
	err  error
}

// loader receives devices held by sibling replicas, which placement avoids.
type loader func(avoid []string) (*endpoint, error)

// managed is one replica. All lifecycle fields are guarded by Manager.mu.
type managed struct {
	svc       *service
	index     int
	options   CPUOptions
	prepare   func() (loader, error)
	unloading bool
	ep        *endpoint
	pending   *flight
	timer     *time.Timer
	status    ManagedStatus
	// obs outlives loads so request histograms survive idle unloading.
	obs *observe.Recorder
}

// service is one model ID and its replicas. A removed service was replaced
// or dropped by Reload: it takes no new leases and unloads once drained.
type service struct {
	config   ModelConfig
	info     model.Info
	replicas []*managed
	affinity map[string]int // prefix scope to replica index
	removed  bool
}

// Manager owns a catalog that changes only through Reload. The gate
// serializes load/unload operations, change serializes reloads. Active
// generation never holds any manager lock.
type Manager struct {
	mu, gate, change sync.Mutex
	active           sync.WaitGroup
	models           map[string]*service
	all              []*managed // current and draining replicas
	max              int
	generation       uint64
	closed           bool
	stop             sync.Once
	closeErr         error
	handler          http.Handler
	gpus             func(lib string) ([]llamacpp.LlamaGPU, error)
	open             func(path string, spec model.Spec, o CPUOptions) (*endpoint, error)
	resolve          func(cfg ModelConfig) (model.Spec, error)
}

// ReloadResult lists model IDs by how Reload treated them. Generation starts
// at 1 and increases with every applied reload.
type ReloadResult struct {
	Generation uint64   `json:"generation"`
	Added      []string `json:"added"`
	Removed    []string `json:"removed"`
	Replaced   []string `json:"replaced"`
	Unchanged  []string `json:"unchanged"`
}

func resolveSpec(cfg ModelConfig) (model.Spec, error) {
	return model.ResolveWith(cfg.Path, cfg.PinnedOnly, nil, cfg.Options.Template)
}

// NewManager verifies metadata up front. maxLoaded=0 disables the count limit.
// maxLoaded and preloading count replicas, not model IDs.
func NewManager(configs []ModelConfig, maxLoaded int) (*Manager, error) {
	return newManager(configs, maxLoaded, &Manager{gpus: llamacpp.LlamaGPUs, open: loadEndpoint, resolve: resolveSpec})
}

func newManager(configs []ModelConfig, maxLoaded int, m *Manager) (*Manager, error) {
	if maxLoaded < 0 {
		return nil, errors.New("expected models and nonnegative max-loaded")
	}
	next, err := m.services(configs)
	if err != nil {
		return nil, err
	}
	m.models, m.max, m.generation = make(map[string]*service), maxLoaded, 1
	var warm []*managed
	for _, svc := range next {
		m.models[svc.config.ID] = svc
		m.all = append(m.all, svc.replicas...)
		if svc.config.Preload {
			warm = append(warm, svc.replicas...)
		}
	}
	if maxLoaded > 0 && len(warm) > maxLoaded {
		return nil, errors.New("preload count exceeds max-loaded")
	}
	m.handler = m.newHandler()
	// Hold preload leases together so the startup plan must actually fit.
	for i, e := range warm {
		_, err := m.acquire(context.Background(), e)
		if err != nil {
			for _, prev := range warm[:i] {
				m.release(prev)
			}
			return nil, errors.Join(err, m.Close())
		}
	}
	for _, e := range warm {
		m.release(e)
	}
	return m, nil
}

// services validates a catalog without touching the Manager's state.
func (m *Manager) services(configs []ModelConfig) ([]*service, error) {
	if len(configs) == 0 {
		return nil, errors.New("expected models and nonnegative max-loaded")
	}
	var out []*service
	seen := map[string]bool{}
	for _, cfg := range configs {
		spec, err := m.resolve(cfg)
		if err != nil {
			return nil, err
		}
		base := cfg.Options
		cfg.Options, err = base.resolve(spec)
		if err != nil {
			return nil, err
		}
		if cfg.ID == "" {
			cfg.ID = spec.ID
		}
		if strings.TrimSpace(cfg.ID) != cfg.ID || cfg.ID == "" || seen[cfg.ID] || cfg.KeepAlive < 0 || cfg.Persistent && cfg.KeepAlive != 0 || len(cfg.Replicas) > MaxReplicas {
			return nil, fmt.Errorf("invalid or duplicate model configuration %q", cfg.ID)
		}
		seen[cfg.ID] = true
		replicas := cfg.Replicas
		if len(replicas) == 0 {
			replicas = []Replica{{}}
		}
		svc := &service{config: cfg, info: spec.Info, affinity: map[string]int{}}
		for i, r := range replicas {
			opts, err := r.apply(base).resolve(spec)
			if err != nil {
				return nil, fmt.Errorf("model %q replica %d: %w", cfg.ID, i, err)
			}
			e := &managed{svc: svc, index: i, options: opts, obs: new(observe.Recorder)}
			e.prepare = func() (loader, error) {
				// The file may have been replaced between registration and a cold start.
				s, err := m.resolve(cfg)
				if err != nil {
					return nil, err
				}
				if s.SHA256 != svc.info.SHA256 || s.TemplateSHA != svc.info.TemplateSHA {
					return nil, errors.New("registered model or template changed, reload the configuration")
				}
				return m.loader(e, cfg.Path, s), nil
			}
			svc.replicas = append(svc.replicas, e)
		}
		out = append(out, svc)
	}
	return out, nil
}

// newHandler requires mu or exclusive access. Routes resolve the service on
// each request, so only the advertised list belongs to this generation.
func (m *Manager) newHandler() http.Handler {
	routes := make(map[string]server.Run, len(m.models))
	for id := range m.models {
		routes[id] = m.route(id)
	}
	return server.HandlerWith(routes, m.Status, m.WriteMetrics, func(h map[string]any) {
		m.mu.Lock()
		defer m.mu.Unlock()
		h["generation"] = m.generation
		h["draining"] = m.draining()
	})
}

// draining requires mu. It counts replicas of removed services that are
// still loaded, loading or leased.
func (m *Manager) draining() int {
	n := 0
	for _, e := range m.all {
		if e.svc.removed && (e.ep != nil || e.pending != nil || e.status.Leases > 0 || e.unloading) {
			n++
		}
	}
	return n
}

// Generation identifies the applied configuration, 1 for the initial catalog.
func (m *Manager) Generation() uint64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.generation
}

// loader places automatic replicas at load time, when free memory is known.
// Explicit devices, CPU replicas and the Metal planner skip placement.
func (m *Manager) loader(e *managed, path string, s model.Spec) loader {
	return func(avoid []string) (*endpoint, error) {
		o := e.options
		auto := autoPlacement(o)
		if auto {
			st, err := os.Stat(path)
			if err != nil {
				return nil, err
			}
			gpus, err := m.gpus(o.Library)
			if err != nil {
				return nil, err
			}
			if o, err = place(gpus, e.svc.config.AutoDevices, avoid, uint64(st.Size()), s, o); err != nil {
				return nil, err
			}
		}
		ep, err := m.open(path, s, o)
		if err == nil && auto && ep.placement != nil {
			ep.placement.Auto = true
		}
		return ep, err
	}
}

func (m *Manager) IDs() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Sorted(maps.Keys(m.models))
}

// Status reports each model ID. Several replicas are aggregated at the top
// level: the most active state, summed counters and the latest timestamps.
func (m *Manager) Status() map[string]ManagedStatus {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make(map[string]ManagedStatus, len(m.models))
	for id, svc := range m.models {
		if len(svc.replicas) == 1 {
			out[id] = m.replicaStatus(svc.replicas[0])
			continue
		}
		var agg ManagedStatus
		rank := -1
		for _, e := range svc.replicas {
			s := m.replicaStatus(e)
			if r := slices.Index(stateRank, s.State); r > rank {
				rank, agg.State = r, s.State
			}
			agg.Leases += s.Leases
			agg.Loads += s.Loads
			agg.Failures += s.Failures
			agg.Unloads += s.Unloads
			agg.LoadMillis = max(agg.LoadMillis, s.LoadMillis)
			if s.LastRelease.After(agg.LastRelease) {
				agg.LastRelease = s.LastRelease
			}
			agg.Replicas = append(agg.Replicas, s)
		}
		out[id] = agg
	}
	return out
}

// stateRank orders replica states from least to most available.
var stateRank = []string{"closed", "registered", "unloading", "loading", "idle", "running"}

func (m *Manager) replicaStatus(e *managed) ManagedStatus {
	s := e.status
	switch {
	case m.closed:
		s.State = "closed"
	case e.unloading:
		s.State = "unloading"
	case e.pending != nil:
		s.State = "loading"
	case e.ep == nil:
		s.State = "registered"
	case s.Leases > 0:
		s.State = "running"
	default:
		s.State = "idle"
	}
	if e.ep != nil {
		v := e.ep.status()
		s.Runtime = &v
	}
	return s
}

func (m *Manager) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	closed, h := m.closed, m.handler
	m.mu.Unlock()
	if closed {
		http.Error(w, ErrClosed.Error(), 503)
		return
	}
	h.ServeHTTP(w, r)
}

// Chat routes to the least-loaded ready replica. A non-empty opt.Prefix scope
// prefers the replica that last served it, where its prefix KV lives.
func (m *Manager) Chat(ctx context.Context, id string, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	return m.route(id)(ctx, msgs, opt, emit, contracts.SessionRequest{})
}

// Session handles of multi-replica models carry the replica index, "r1.KEY",
// so that a session always returns to the instance holding its KV.
func sessionReplica(key string, n int) (int, string, bool) {
	prefix, rest, ok := strings.Cut(key, ".")
	if !ok || len(prefix) < 2 || prefix[0] != 'r' || rest == "" {
		return 0, "", false
	}
	i, err := strconv.Atoi(prefix[1:])
	if err != nil || i < 0 || i >= n || strconv.Itoa(i) != prefix[1:] {
		return 0, "", false
	}
	return i, rest, true
}

// errRetired marks a service removed by Reload after a request found it.
// The request looks the ID up again, so a replaced model serves it.
var errRetired = fmt.Errorf("%w: model configuration replaced", ErrBusy)

func (m *Manager) route(id string) server.Run {
	return func(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error, s contracts.SessionRequest) (contracts.Result, error) {
		for attempt := 0; ; attempt++ {
			m.mu.Lock()
			svc := m.models[id]
			m.mu.Unlock()
			if svc == nil {
				return contracts.Result{}, fmt.Errorf("unknown model %q", id)
			}
			res, err := m.serve(ctx, svc, msgs, opt, emit, s)
			if !errors.Is(err, errRetired) || attempt == 3 {
				return res, err
			}
		}
	}
}

func (m *Manager) serve(ctx context.Context, svc *service, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error, s contracts.SessionRequest) (contracts.Result, error) {
	// Reject unsupported features before evicting another model.
	opts := svc.config.Options
	probe := endpoint{policy: opts.Policy, caps: Capabilities{Streaming: true, Tools: svc.info.Tools, Thinking: svc.info.Thinking}}
	if err := probe.check(msgs, opt, emit != nil, s.Key != "" && opts.Sessions == 0); err != nil {
		return contracts.Result{}, err
	}
	multi, pin := len(svc.replicas) > 1, -1
	if multi && s.Key != "" && s.Key != "new" {
		i, key, ok := sessionReplica(s.Key, len(svc.replicas))
		if !ok {
			return contracts.Result{}, cache.ErrStale
		}
		pin, s.Key = i, key
	}
	e, ep, err := m.acquireRoute(ctx, svc, pin, opt.Prefix.Scope)
	if err != nil {
		if !errors.Is(err, ErrBusy) && !errors.Is(err, ErrClosed) && !errors.Is(err, cache.ErrStale) && ctx.Err() == nil {
			err = fmt.Errorf("%w: %w", contracts.ErrBackend, err)
		}
		return contracts.Result{}, err
	}
	defer m.release(e)
	if multi && s.Publish != nil {
		publish := s.Publish
		s.Publish = func(k string) { publish("r" + strconv.Itoa(e.index) + "." + k) }
	}
	return ep.run(ctx, msgs, opt, emit, s)
}

// colder prefers replicas that are not mid-unload, then fewer load failures.
func colder(a, b *managed) bool {
	if a.unloading != b.unloading {
		return !a.unloading
	}
	return a.status.Failures < b.status.Failures
}

func capacity(e *managed) int { return max(1, e.options.Parallel) }

// choose requires mu. It prefers, in order: the prefix-affine replica if it
// has a free slot, the least-leased ready replica with a free slot, a loading
// replica with room, a cold replica (fewest failures first), and finally the
// least-leased ready replica even if saturated so the request queues there.
func (m *Manager) choose(svc *service, scope string, tried []*managed) *managed {
	var ready, loading, cold *managed
	for _, r := range svc.replicas {
		switch {
		case slices.Contains(tried, r):
		case r.ep != nil:
			if ready == nil || r.status.Leases < ready.status.Leases {
				ready = r
			}
		case r.pending != nil:
			if loading == nil || r.status.Leases < loading.status.Leases {
				loading = r
			}
		case cold == nil || colder(r, cold):
			cold = r
		}
	}
	if i, ok := svc.affinity[scope]; ok && scope != "" {
		r := svc.replicas[i]
		if r.ep != nil && !slices.Contains(tried, r) && r.status.Leases < capacity(r) {
			return r
		}
	}
	switch {
	case ready != nil && ready.status.Leases < capacity(ready):
		return ready
	case loading != nil && loading.status.Leases < capacity(loading):
		return loading
	case cold != nil:
		return cold
	case ready != nil:
		return ready
	}
	return loading
}

// acquireRoute leases a replica. A pinned session replica must still be
// loaded. Otherwise a failed cold start falls through to the next candidate,
// so one broken replica or device does not take the model ID down.
func (m *Manager) acquireRoute(ctx context.Context, svc *service, pin int, scope string) (*managed, *endpoint, error) {
	var tried []*managed
	last := fmt.Errorf("%w: no replica available", ErrBusy)
	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		m.mu.Lock()
		var e *managed
		if svc.removed {
			m.mu.Unlock()
			return nil, nil, errRetired
		}
		if pin >= 0 {
			e = svc.replicas[pin]
			if e.ep == nil && !m.closed {
				m.mu.Unlock()
				return nil, nil, cache.ErrStale // unloading discarded its sessions
			}
		} else if e = m.choose(svc, scope, tried); e == nil {
			m.mu.Unlock()
			return nil, nil, last
		}
		ep, err := m.lease(ctx, e)
		if err == nil {
			if scope != "" && len(svc.replicas) > 1 {
				m.mu.Lock()
				if len(svc.affinity) >= 4096 {
					clear(svc.affinity)
				}
				svc.affinity[scope] = e.index
				m.mu.Unlock()
			}
			return e, ep, nil
		}
		if pin >= 0 || ctx.Err() != nil || errors.Is(err, ErrClosed) {
			return nil, nil, err
		}
		tried, last = append(tried, e), err
	}
}

func (m *Manager) acquire(ctx context.Context, e *managed) (*endpoint, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.Lock()
	return m.lease(ctx, e)
}

// lease requires mu and releases it.
func (m *Manager) lease(ctx context.Context, e *managed) (*endpoint, error) {
	if m.closed {
		m.mu.Unlock()
		return nil, ErrClosed
	}
	m.active.Add(1)
	e.status.Leases++
	if e.timer != nil {
		e.timer.Stop()
		e.timer = nil
	}
	if e.ep != nil {
		ep := e.ep
		m.mu.Unlock()
		return ep, nil
	}
	f := e.pending
	if f == nil {
		f = &flight{done: make(chan struct{})}
		e.pending = f
		m.active.Add(1)
		go m.start(e, f)
	}
	m.mu.Unlock()
	select {
	case <-ctx.Done():
		m.release(e)
		return nil, ctx.Err()
	case <-f.done:
		if f.err != nil {
			m.release(e)
			return nil, f.err
		}
		// Our lease prevents expiry and eviction through the final callback.
		return e.ep, nil
	}
}

func (m *Manager) release(e *managed) {
	m.mu.Lock()
	e.status.Leases--
	if e.status.Leases == 0 {
		m.idle(e)
	}
	m.mu.Unlock()
	m.active.Done()
}

// idle requires mu. Removed replicas unload as soon as they drain.
func (m *Manager) idle(e *managed) {
	if e.ep == nil || m.closed {
		return
	}
	if e.svc.removed {
		m.active.Add(1)
		go func() {
			defer m.active.Done()
			m.drop(e)
		}()
		return
	}
	e.status.LastRelease = time.Now()
	if ttl := e.svc.config.KeepAlive; ttl > 0 {
		var timer *time.Timer
		timer = time.AfterFunc(ttl, func() {
			m.gate.Lock()
			defer m.gate.Unlock()
			m.mu.Lock()
			if m.closed || e.timer != timer || e.status.Leases != 0 {
				m.mu.Unlock()
				return
			}
			m.closeErr = errors.Join(m.closeErr, m.retire(e))
		})
		e.timer = timer
	}
}

// retire requires gate and mu. Drop mu before calling the backend so that
// unrelated requests can continue and health checks can see the transition.
func (m *Manager) retire(e *managed) error {
	if e.timer != nil {
		e.timer.Stop()
		e.timer = nil
	}
	ep := e.ep
	e.ep = nil
	e.unloading = true
	m.mu.Unlock()
	err := ep.close()
	m.mu.Lock()
	e.unloading = false
	e.status.Unloads++
	m.mu.Unlock()
	return err
}

func (m *Manager) start(e *managed, f *flight) {
	defer m.active.Done()
	m.gate.Lock()
	defer m.gate.Unlock()
	started := time.Now()
	ep, err := m.load(e)
	m.mu.Lock()
	defer m.mu.Unlock()
	e.pending = nil
	f.err = err
	e.status.LoadMillis = time.Since(started).Milliseconds()
	if err != nil {
		e.status.Failures++
	} else {
		ep.observations = e.obs
		e.ep = ep
		e.status.Loads++
		if ep.placement != nil {
			e.status.Placement = ep.placement
		}
		if e.status.Leases == 0 {
			m.idle(e)
		}
	}
	close(f.done)
}

// Retry only admission failures. Never replay a partially generated request.
func (m *Manager) load(e *managed) (*endpoint, error) {
	var pressure error
	var load loader
	for {
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			return nil, ErrClosed
		}
		if e.status.Leases == 0 {
			m.mu.Unlock()
			return nil, context.Canceled
		}
		if load == nil {
			// Revalidate before evicting a healthy model, once per cold start.
			m.mu.Unlock()
			var err error
			load, err = e.prepare()
			if err != nil {
				return nil, err
			}
			continue
		}
		var victim *managed
		count := 0
		for _, v := range m.all {
			if v.ep == nil {
				continue
			}
			count++
			if v.status.Leases > 0 || v.svc.config.Persistent {
				continue
			}
			if pressure != nil {
				var p *memory.Pressure
				var none *ErrNoPlacement
				switch {
				case errors.As(pressure, &p):
					if !slices.Contains(strings.Split(v.ep.gpuDevice, ","), p.Device) {
						continue
					}
				case errors.As(pressure, &none):
					// Only instances on candidate devices free room for placement.
					if !slices.ContainsFunc(strings.Split(v.ep.gpuDevice, ","), func(d string) bool { return slices.Contains(none.Devices, d) }) {
						continue
					}
				case e.options.GPULayers != metal.Auto || v.ep.metalPlan.Layers == 0:
					continue
				}
			}
			if victim == nil || v.status.LastRelease.Before(victim.status.LastRelease) {
				victim = v
			}
		}
		if pressure != nil || m.max > 0 && count >= m.max {
			if victim == nil {
				m.mu.Unlock()
				if pressure != nil {
					return nil, pressure
				}
				return nil, fmt.Errorf("%w: no idle model to unload", ErrBusy)
			}
			if err := m.retire(victim); err != nil {
				return nil, err
			}
			pressure = nil
			continue
		}
		// Placement spreads replicas of one model across devices.
		var avoid []string
		for _, r := range e.svc.replicas {
			if r != e && r.ep != nil && r.ep.gpuDevice != "" {
				avoid = append(avoid, strings.Split(r.ep.gpuDevice, ",")...)
			}
		}
		m.mu.Unlock()
		ep, err := load(avoid)
		if !errors.Is(err, ErrBusy) {
			return ep, err
		}
		pressure = err
	}
}

// Reload applies a new catalog as a diff against the current one. On error
// the result is empty and nothing changed. Unchanged
// models keep their instances, sessions and KV. Added models register and
// warm if Preload. Changed models (any configuration field or file digest)
// are replaced load-then-swap: the new instance warms while the old one keeps
// serving, if the old one was loaded or the entry preloads. Removed and
// replaced models take no new requests, drain in-flight ones, then unload.
//
// Validation or warm-up failure rejects the whole reload and keeps the
// current generation fully active. Warm-up may still evict idle instances
// under the count limit or device pressure, including the old instance of a
// replaced model, which then reloads on demand if the reload is rejected.
// maxLoaded applies to new loads only, already loaded instances are not
// evicted to meet a lower limit.
func (m *Manager) Reload(ctx context.Context, configs []ModelConfig, maxLoaded int) (ReloadResult, error) {
	m.change.Lock()
	defer m.change.Unlock()
	if maxLoaded < 0 {
		return ReloadResult{}, errors.New("expected nonnegative max-loaded")
	}
	next, err := m.services(configs)
	if err != nil {
		return ReloadResult{}, err
	}
	res := ReloadResult{Added: []string{}, Removed: []string{}, Replaced: []string{}, Unchanged: []string{}}
	var staged []*service
	var warm []*managed
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return ReloadResult{}, ErrClosed
	}
	m.all = slices.DeleteFunc(m.all, func(e *managed) bool {
		return e.svc.removed && e.ep == nil && e.pending == nil && e.status.Leases == 0 && !e.unloading
	})
	keep, preload := map[string]bool{}, 0
	for _, svc := range next {
		id := svc.config.ID
		if svc.config.Preload {
			preload += len(svc.replicas)
		}
		old := m.models[id]
		switch {
		case old == nil:
			res.Added = append(res.Added, id)
		case sameService(old, svc):
			res.Unchanged = append(res.Unchanged, id)
			keep[id] = true
			continue
		default:
			res.Replaced = append(res.Replaced, id)
		}
		loaded := 0
		if old != nil {
			for _, r := range old.replicas {
				if r.ep != nil || r.pending != nil {
					loaded++
				}
			}
		}
		for i, e := range svc.replicas {
			if svc.config.Preload || i < loaded {
				warm = append(warm, e)
			}
		}
		staged = append(staged, svc)
	}
	for id := range m.models {
		if !slices.ContainsFunc(next, func(svc *service) bool { return svc.config.ID == id }) {
			res.Removed = append(res.Removed, id)
		}
	}
	if maxLoaded > 0 && max(preload, len(warm)) > maxLoaded {
		m.mu.Unlock()
		return ReloadResult{}, errors.New("preload count exceeds max-loaded")
	}
	prevMax := m.max
	m.max = maxLoaded
	for _, svc := range staged {
		m.all = append(m.all, svc.replicas...)
	}
	m.mu.Unlock()

	// Load-then-swap: staged services are not routable until published.
	var leased []*managed
	for _, e := range warm {
		if _, err = m.acquire(ctx, e); err != nil {
			break
		}
		leased = append(leased, e)
	}
	m.mu.Lock()
	if err == nil && m.closed {
		err = ErrClosed
	}
	if err != nil {
		m.max = prevMax
		for _, svc := range staged {
			svc.removed = true
		}
		gen := m.generation
		m.mu.Unlock()
		for _, e := range leased {
			m.release(e)
		}
		for _, svc := range staged {
			for _, e := range svc.replicas {
				m.drop(e)
			}
		}
		return ReloadResult{}, fmt.Errorf("reload rejected, keeping generation %d: %w", gen, err)
	}
	models := make(map[string]*service, len(next))
	for _, svc := range next {
		if keep[svc.config.ID] {
			models[svc.config.ID] = m.models[svc.config.ID]
		} else {
			models[svc.config.ID] = svc
		}
	}
	var retired []*managed
	for id, old := range m.models {
		if models[id] != old {
			old.removed = true
			retired = append(retired, old.replicas...)
		}
	}
	m.models = models
	m.generation++
	res.Generation = m.generation
	m.handler = m.newHandler()
	m.mu.Unlock()
	for _, e := range leased {
		m.release(e)
	}
	// Busy replicas unload from release once their last request finishes.
	for _, e := range retired {
		m.drop(e)
	}
	for _, ids := range [][]string{res.Added, res.Removed, res.Replaced, res.Unchanged} {
		slices.Sort(ids)
	}
	return res, nil
}

// sameService reports whether a reload can keep the running service.
// The shared VRAM budget is compared by identity, the rest by value.
func sameService(old, next *service) bool {
	if old.info.SHA256 != next.info.SHA256 || old.info.TemplateSHA != next.info.TemplateSHA {
		return false
	}
	a, b := old.config, next.config
	if a.Options.VRAM != b.Options.VRAM {
		return false
	}
	a.Options.VRAM, b.Options.VRAM = nil, nil
	return reflect.DeepEqual(a, b)
}

// drop unloads a replica of a removed service once it is idle and forgets
// it. It does nothing while the replica is leased or loading: the final
// release calls it again through idle.
func (m *Manager) drop(e *managed) {
	m.gate.Lock()
	defer m.gate.Unlock()
	m.mu.Lock()
	if m.closed || !e.svc.removed || e.status.Leases != 0 || e.pending != nil {
		m.mu.Unlock()
		return
	}
	if e.ep != nil {
		m.closeErr = errors.Join(m.closeErr, m.retire(e))
		m.mu.Lock()
	}
	m.all = slices.DeleteFunc(m.all, func(v *managed) bool { return v == e })
	m.mu.Unlock()
}

// Unload explicitly releases every idle replica, including their KV state.
// It changes nothing and returns ErrBusy if any replica is in use or loading.
func (m *Manager) Unload(id string) error {
	m.gate.Lock()
	defer m.gate.Unlock()
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return ErrClosed
	}
	svc := m.models[id]
	if svc == nil {
		m.mu.Unlock()
		return fmt.Errorf("unknown model %q", id)
	}
	for _, e := range svc.replicas {
		if e.status.Leases != 0 || e.pending != nil {
			m.mu.Unlock()
			return ErrBusy
		}
	}
	var err error
	for _, e := range svc.replicas {
		// Recheck: a request may lease a ready replica while mu was dropped.
		if e.ep != nil && e.status.Leases == 0 {
			err = errors.Join(err, m.retire(e))
			m.mu.Lock()
		}
	}
	m.mu.Unlock()
	return err
}

// ForgetIdentity revokes cached KV of one end user in every loaded replica.
// Unloaded models hold no KV. Leased entries are disposed when they finish.
func (m *Manager) ForgetIdentity(id cache.Identity) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return ErrClosed
	}
	if id.IsZero() {
		return cache.ErrIdentity
	}
	for _, e := range m.all {
		if e.ep != nil {
			if err := e.ep.forgetIdentity(id); err != nil && !errors.Is(err, ErrUnsupported) {
				return err
			}
		}
	}
	return nil
}

// Close drains requests and shared loads. Call outside generation callbacks.
func (m *Manager) Close() error {
	m.stop.Do(func() {
		m.mu.Lock()
		m.closed = true
		m.mu.Unlock()
		m.active.Wait()
		m.gate.Lock()
		defer m.gate.Unlock()
		m.mu.Lock()
		all := slices.Clone(m.all)
		m.mu.Unlock()
		for _, e := range all {
			m.mu.Lock()
			if e.ep == nil {
				m.mu.Unlock()
				continue
			}
			m.closeErr = errors.Join(m.closeErr, m.retire(e))
		}
	})
	return m.closeErr
}
