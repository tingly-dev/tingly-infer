package runtime

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/device/metal"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// ModelConfig registers one trusted local checkpoint. A zero KeepAlive disables
// expiry. Persistent entries are also protected from automatic LRU eviction.
type ModelConfig struct {
	ID, Path                        string
	Options                         CPUOptions
	PinnedOnly, Preload, Persistent bool
	KeepAlive                       time.Duration
}

// ManagedStatus distinguishes weight lifetime from backend residency flags.
type ManagedStatus struct {
	State       string    `json:"state"`
	Leases      int       `json:"leases"`
	Loads       uint64    `json:"loads"`
	Failures    uint64    `json:"load_failures"`
	Unloads     uint64    `json:"unloads"`
	LoadMillis  int64     `json:"last_load_ms"`
	LastRelease time.Time `json:"last_release"`
	Runtime     *Status   `json:"runtime,omitempty"`
}

type flight struct {
	done chan struct{}
	err  error
}
type loader func() (*endpoint, error)

type managed struct {
	config    ModelConfig
	info      model.Info
	prepare   func() (loader, error)
	unloading bool
	ep        *endpoint
	pending   *flight
	timer     *time.Timer
	status    ManagedStatus
}

// Manager owns a fixed catalog. The gate serializes only load/unload operations.
// Active generation never holds either manager lock.
type Manager struct {
	mu, gate sync.Mutex
	active   sync.WaitGroup
	models   map[string]*managed
	max      int
	closed   bool
	stop     sync.Once
	closeErr error
	handler  http.Handler
}

// NewManager verifies metadata up front. maxLoaded=0 disables the count limit.
func NewManager(configs []ModelConfig, maxLoaded int) (*Manager, error) {
	if len(configs) == 0 || maxLoaded < 0 {
		return nil, errors.New("expected models and nonnegative max-loaded")
	}
	m := &Manager{models: make(map[string]*managed), max: maxLoaded}
	var warm []string
	routes := map[string]server.Run{}
	for _, cfg := range configs {
		spec, err := model.ResolveWith(cfg.Path, cfg.PinnedOnly, nil, cfg.Options.Template)
		if err != nil {
			return nil, err
		}
		cfg.Options, err = cfg.Options.resolve(spec)
		if err != nil {
			return nil, err
		}
		if cfg.ID == "" {
			cfg.ID = spec.ID
		}
		if strings.TrimSpace(cfg.ID) != cfg.ID || cfg.ID == "" || m.models[cfg.ID] != nil || cfg.KeepAlive < 0 || cfg.Persistent && cfg.KeepAlive != 0 {
			return nil, fmt.Errorf("invalid or duplicate model configuration %q", cfg.ID)
		}
		e := &managed{config: cfg, info: spec.Info}
		e.prepare = func() (loader, error) {
			// The file may have been replaced between registration and a cold start.
			s, err := model.ResolveWith(cfg.Path, cfg.PinnedOnly, nil, cfg.Options.Template)
			if err != nil {
				return nil, err
			}
			if s.SHA256 != e.info.SHA256 || s.TemplateSHA != e.info.TemplateSHA {
				return nil, errors.New("registered model or template changed")
			}
			return func() (*endpoint, error) { return loadEndpoint(cfg.Path, s, cfg.Options) }, nil
		}
		m.models[cfg.ID] = e
		routes[cfg.ID] = m.route(cfg.ID)
		if cfg.Preload {
			warm = append(warm, cfg.ID)
		}
	}
	if maxLoaded > 0 && len(warm) > maxLoaded {
		return nil, errors.New("preload count exceeds max-loaded")
	}
	m.handler = server.Handler(routes, m.Status)
	// Hold preload leases together so the startup plan must actually fit.
	for i, id := range warm {
		_, err := m.acquire(context.Background(), m.models[id])
		if err != nil {
			for _, prev := range warm[:i] {
				m.release(m.models[prev])
			}
			return nil, errors.Join(err, m.Close())
		}
	}
	for _, id := range warm {
		m.release(m.models[id])
	}
	return m, nil
}

func (m *Manager) IDs() []string { return slices.Sorted(maps.Keys(m.models)) }
func (m *Manager) Status() map[string]ManagedStatus {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make(map[string]ManagedStatus, len(m.models))
	for id, e := range m.models {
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
		out[id] = s
	}
	return out
}

func (m *Manager) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.Lock()
	closed := m.closed
	m.mu.Unlock()
	if closed {
		http.Error(w, ErrClosed.Error(), 503)
		return
	}
	m.handler.ServeHTTP(w, r)
}

func (m *Manager) Chat(ctx context.Context, id string, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
	return m.route(id)(ctx, msgs, opt, emit, contracts.SessionRequest{})
}

func (m *Manager) route(id string) server.Run {
	return func(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error, s contracts.SessionRequest) (contracts.Result, error) {
		e := m.models[id]
		if e == nil {
			return contracts.Result{}, fmt.Errorf("unknown model %q", id)
		}
		// Reject unsupported features before evicting another model.
		opts := e.config.Options
		probe := endpoint{policy: opts.Policy, caps: Capabilities{Streaming: true, Tools: e.info.Tools, Thinking: e.info.Thinking}}
		if err := probe.check(msgs, opt, emit != nil, s.Key != "" && opts.Sessions == 0); err != nil {
			return contracts.Result{}, err
		}
		ep, err := m.acquire(ctx, e)
		if err != nil {
			if !errors.Is(err, ErrBusy) && !errors.Is(err, ErrClosed) && ctx.Err() == nil {
				err = fmt.Errorf("%w: %w", contracts.ErrBackend, err)
			}
			return contracts.Result{}, err
		}
		defer m.release(e)
		return ep.run(ctx, msgs, opt, emit, s)
	}
}

func (m *Manager) acquire(ctx context.Context, e *managed) (*endpoint, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.Lock()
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

func (m *Manager) idle(e *managed) {
	if e.ep == nil || m.closed {
		return
	}
	e.status.LastRelease = time.Now()
	if ttl := e.config.KeepAlive; ttl > 0 {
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
		e.ep = ep
		e.status.Loads++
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
		for _, v := range m.models {
			if v.ep == nil {
				continue
			}
			count++
			if v.status.Leases > 0 || v.config.Persistent {
				continue
			}
			if pressure != nil {
				var p *memory.Pressure
				if errors.As(pressure, &p) {
					if !slices.Contains(strings.Split(v.ep.gpuDevice, ","), p.Device) {
						continue
					}
				} else if e.config.Options.GPULayers != metal.Auto || v.ep.metalPlan.Layers == 0 {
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
		m.mu.Unlock()
		ep, err := load()
		if !errors.Is(err, ErrBusy) {
			return ep, err
		}
		pressure = err
	}
}

// Unload explicitly releases an idle instance, including its KV state.
func (m *Manager) Unload(id string) error {
	m.gate.Lock()
	defer m.gate.Unlock()
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return ErrClosed
	}
	e := m.models[id]
	if e == nil {
		m.mu.Unlock()
		return fmt.Errorf("unknown model %q", id)
	}
	if e.status.Leases != 0 || e.pending != nil {
		m.mu.Unlock()
		return ErrBusy
	}
	if e.ep == nil {
		m.mu.Unlock()
		return nil
	}
	return m.retire(e)
}

// ForgetIdentity revokes cached KV of one end user in every loaded model.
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
	for _, e := range m.models {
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
		for _, e := range m.models {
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
