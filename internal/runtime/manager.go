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

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/server"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
)

// ModelConfig registers one trusted local checkpoint. A zero KeepAlive disables
// expiry. Persistent entries are also protected from automatic LRU eviction.
// Replicas lists independent instances; empty means one instance using
// Options. Llama GPU instances without Devices are placed automatically,
// restricted to AutoDevices when it is not empty. Image selects a multi-file
// diffusion model; Speech selects a whisper.cpp transcription model; both are
// mutually exclusive with Path and each other.
type ModelConfig struct {
	ID, Path                        string
	Image                           *ImageModel
	Speech                          *SpeechModel
	Options                         CPUOptions
	Replicas                        []Replica
	AutoDevices                     []string
	PinnedOnly, Preload, Persistent bool
	KeepAlive                       time.Duration
}

// Replica overrides the placement of one instance. Zero values inherit
// Options. OffloadLayers=0 makes a CPU replica.
type Replica struct {
	Devices, Split, SplitMode string
	OffloadLayers             *int
	// CPUExperts and TensorOverrides, when set, replace the model's rules.
	CPUExperts      *int
	TensorOverrides []TensorOverride
}

// MaxReplicas bounds instances per model ID.
const MaxReplicas = 16

func (r Replica) apply(o CPUOptions) CPUOptions {
	if r.OffloadLayers != nil {
		o.OffloadLayers = *r.OffloadLayers
		if o.OffloadLayers == 0 {
			o.Devices, o.Split, o.SplitMode, o.DeviceBudget = "", "", "", nil
			o.CPUExperts, o.TensorOverrides, o.KVPlacement = 0, nil, ""
		}
	}
	if r.CPUExperts != nil {
		o.CPUExperts = *r.CPUExperts
	}
	if r.TensorOverrides != nil {
		o.TensorOverrides = r.TensorOverrides
	}
	if r.Devices != "" {
		o.Devices, o.Split = r.Devices, ""
	}
	if r.Split != "" {
		o.Split = r.Split
	}
	if r.SplitMode != "" {
		o.SplitMode = r.SplitMode
	}
	return o
}

// ManagedStatus distinguishes weight lifetime from backend residency flags.
// For several replicas the top level aggregates them and Replicas lists each.
// Placement is kept from the last successful GPU load for calibration. Route
// counts the routing decisions that selected the replica.
type ManagedStatus struct {
	State    string `json:"state"`
	Leases   int    `json:"leases"`
	Loads    uint64 `json:"loads"`
	Failures uint64 `json:"load_failures"`
	Unloads  uint64 `json:"unloads"`
	// StaleUnloads counts unloads because a device of the placement left
	// the topology (multi-gpu §3.5).
	StaleUnloads uint64           `json:"stale_unloads,omitempty"`
	LoadMillis   int64            `json:"last_load_ms"`
	LastRelease  time.Time        `json:"last_release"`
	Placement    *PlacementStatus `json:"placement,omitempty"`
	Runtime      *Status          `json:"runtime,omitempty"`
	// Options is the effective text-model runtime configuration, resolved
	// from the service defaults and any per-model override. It is reported
	// before the first load; Runtime repeats the loaded instance's values.
	Options *RuntimeOptionsStatus `json:"options,omitempty"`
	// Probe is the eager-load probe of an image model: the last load's result
	// survives the load itself, so /healthz reports why a cold start failed.
	Probe *ImageProbe `json:"probe,omitempty"`
	// LoadError is the last cold-start failure, cleared by a successful load.
	LoadError string `json:"load_error,omitempty"`
	// Route counts the routing decisions that selected the replica.
	Route    *RouteStatus    `json:"route,omitempty"`
	Replicas []ManagedStatus `json:"replicas,omitempty"`
	// Vision and Audio are true when the replica's projector declares that
	// encoder, also before its first load. Runtime.Capabilities confirms a
	// load. Transcriptions marks a speech model before its first load.
	Vision         bool `json:"vision,omitempty"`
	Audio          bool `json:"audio,omitempty"`
	Transcriptions bool `json:"transcriptions,omitempty"`
}

// ModelCapabilities advertises a managed model before and after it is loaded.
func (s ManagedStatus) ModelCapabilities() server.ModelCap {
	if s.Runtime != nil {
		return s.Runtime.ModelCapabilities()
	}
	if len(s.Replicas) > 0 {
		return s.Replicas[0].ModelCapabilities()
	}
	return server.ModelCap{Vision: s.Vision, Audio: s.Audio, Transcriptions: s.Transcriptions}
}

// RouteStatus counts routing decisions that selected one replica by reason.
// EstimatedSavedTokens sums the retained prompt positions a cache-hit route
// expected to reuse; only the request's own token check confirms a reuse.
type RouteStatus struct {
	CacheHits            uint64 `json:"cache_hit_routes"`
	LeastLoaded          uint64 `json:"least_loaded_routes"`
	Affinity             uint64 `json:"affinity_routes"`
	EstimatedSavedTokens uint64 `json:"estimated_saved_tokens"`
}

// routeStats is RouteStatus under the Manager lock.
type routeStats struct {
	CacheHit, LeastLoaded, Affinity, SavedTokens uint64
}

// RouteWeights tunes cache-locality preference between ready replicas. Cache
// is how many extra leases a replica holding the request's prefix boundary
// may carry and still be preferred; Pinned adds to it when that boundary has
// a live cache_control pin. Zero Cache disables locality routing, leaving
// blind least-loaded. A cache hit can therefore choose a busier replica than
// not having the prefix, which is the documented trade-off.
type RouteWeights struct {
	Cache  int `json:"cache"`
	Pinned int `json:"pinned"`
}

// DefaultRouteWeights keeps a prefix hit up to two leases busier than the
// least-loaded replica, or four while a cache_control pin is live.
func DefaultRouteWeights() RouteWeights { return RouteWeights{Cache: 2, Pinned: 2} }

// routeReason is the rule that selected a replica. It is a bounded value for
// /metrics labels; scopes and identities never reach it.
type routeReason string

const (
	routeLeastLoaded routeReason = "least_loaded"
	routeCacheHit    routeReason = "cache_hit"
	routeAffinity    routeReason = "affinity"
)

// routeDecision is one replica choice and why it was made. saved estimates
// the prompt positions a cache hit will skip.
type routeDecision struct {
	e      *managed
	reason routeReason
	saved  int
}

type flight struct {
	done chan struct{}
	err  error
}

// loader receives devices held by sibling replicas, which placement avoids.
// degrade asks automatic placement to take the best tier that fits now
// (partial offload or CPU) instead of reporting ErrNoPlacement, once no idle
// instance is left to evict.
type loader func(avoid []string, degrade bool) (*endpoint, error)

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
	// hold is non-nil while a reload sets new requests aside; they wait
	// for it to close instead of leasing the replica.
	hold chan struct{}
	// prepared caches the verified loader across warm-up retries.
	prepared loader
	// obs outlives loads so request histograms survive idle unloading.
	obs *observe.Recorder
	// imageStats likewise outlives loads for image replicas.
	imageStats *imageStatsState
	// speechStats outlives loads for speech replicas.
	speechStats *speechStatsState
	// routes counts successful route decisions that selected this replica.
	routes routeStats
}

// service is one model ID and its replicas. A removed service was replaced
// or dropped by Reload: it takes no new leases and unloads once drained.
type service struct {
	config ModelConfig
	info   model.Info
	image  *ImageSpec  // set for diffusion services, nil for text
	speech *SpeechSpec // set for whisper services, nil otherwise
	// embedding reports that the selected backend can produce vectors. It is
	// false for a pooled checkpoint on GoInfer, which only chat can serve.
	embedding bool
	replicas  []*managed
	removed   bool
	// hint maps a hashed prefix boundary to the replica whose isolated worker
	// last served it. Local replicas use their own prefix pool instead.
	hint map[[32]byte]int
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
	policy           ReloadPolicy
	// weights tunes cache-locality routing between ready replicas.
	weights RouteWeights
	// pressureMu guards pressure, the OS memory pressure monitor runner.
	pressureMu sync.Mutex
	pressure   *memoryPressureRunner
	// Warm-up state, set only by Reload. warming may evict held replicas,
	// claim holds matching replicas as they go idle, olds marks services
	// being replaced whose evicted instances wait for the swap.
	warming *managed
	claim   func(*managed) bool
	held    []*managed
	olds    map[*service]bool
	wake    chan struct{} // closed on capacity changes while a reload waits
	devices func(lib string) ([]llamacpp.Device, error)
	probe   func(lib string, iso *Isolation) ([]llamacpp.Device, error) // isolated placement
	// nvlinks reads the NVIDIA link matrix once; auto split mode weighs it.
	nvlinks func() []placement.Link
	// provider reports topology epochs for instances not on a vdevice
	// (whose Sim is its own provider); nil until a native provider exists
	// (multi-gpu P0b). Tests set it to a simulated one.
	provider placement.Provider
	open     func(path string, spec model.Spec, o CPUOptions) (*endpoint, error)
	resolve  func(cfg ModelConfig) (model.Spec, error)
	// openImage and resolveImage are the diffusion counterparts. They are
	// fields so tests can substitute a fake engine.
	openImage    func(spec ImageSpec, o CPUOptions) (*endpoint, error)
	resolveImage func(cfg ModelConfig) (ImageSpec, error)
	// resolveSpeech is the whisper counterpart.
	resolveSpeech func(cfg ModelConfig) (SpeechSpec, error)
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

// ReloadPolicy controls how Reload finds room for a replacement when the
// count limit or device memory is exhausted and no instance is idle.
type ReloadPolicy struct {
	// Wait bounds the wait for an instance to go idle or unload, within the
	// reload context deadline. Zero rejects such a reload at once.
	Wait time.Duration `json:"wait"`
	// InPlace allows swap-in-place: when nothing else can free the room, or
	// half of Wait has passed, new requests for the replaced model queue,
	// its old instance drains and unloads, and the new one loads in its
	// place. The model is unavailable for the drain and the load. A
	// rejected reload loads the old instance again. Without it the old
	// instance keeps serving and only other idle instances are evicted.
	InPlace bool `json:"in_place"`
}

// DefaultReloadPolicy waits up to 30s and allows swap-in-place.
var DefaultReloadPolicy = ReloadPolicy{Wait: 30 * time.Second, InPlace: true}

// SetReloadPolicy applies to later reloads.
func (m *Manager) SetReloadPolicy(p ReloadPolicy) error {
	if p.Wait < 0 {
		return errors.New("reload wait must not be negative")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.policy = p
	return nil
}

// ReloadPolicy returns the policy applied to the next reload.
func (m *Manager) ReloadPolicy() ReloadPolicy {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.policy
}

// SetRouteWeights applies to later routing decisions. Negative weights are
// rejected; zero Cache restores blind least-loaded routing.
func (m *Manager) SetRouteWeights(w RouteWeights) error {
	if w.Cache < 0 || w.Pinned < 0 {
		return errors.New("route weights must not be negative")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.weights = w
	return nil
}

// RouteWeights returns the weights used for the next routing decision.
func (m *Manager) RouteWeights() RouteWeights {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.weights
}

func resolveSpec(cfg ModelConfig) (model.Spec, error) {
	return resolveCheckpoint(cfg.Path, cfg.Options, cfg.PinnedOnly)
}

// resolveCheckpoint resolves weights and, when configured, the projector. The
// two files are independent, so the projector digest is computed alongside the
// weights instead of after them. Projector errors keep the historic wrapping.
func resolveCheckpoint(path string, opts CPUOptions, pinned bool) (model.Spec, error) {
	if opts.backendName() == BackendMLX {
		return resolveMLX(path, opts, pinned)
	}
	var (
		projector model.ProjectorInfo
		projErr   error
		projDone  chan struct{}
	)
	if opts.MMProj != "" {
		// Pinned admission also re-hashes every component, so do not hand the
		// projector resolver a cache whose entries only describe metadata.
		cache := opts.digestCache
		if pinned {
			cache = nil
		}
		projDone = make(chan struct{})
		go func() {
			defer close(projDone)
			projector, projErr = model.ResolveProjectorCached(opts.MMProj, cache)
		}()
	}
	spec, err := model.ResolveConfigured(path, pinned, nil, opts.resolveOptions())
	if opts.MMProj == "" {
		return spec, err
	}
	<-projDone
	if err != nil {
		return spec, err
	}
	if projErr != nil {
		return model.Spec{}, projectorError(fmt.Errorf("projector %s: %w", opts.MMProj, projErr))
	}
	declared, err := model.DeclareProjector(spec, projector, opts.MMProj, pinned)
	if err != nil {
		return model.Spec{}, projectorError(err)
	}
	return declared, nil
}

// NewManager verifies metadata up front. maxLoaded=0 disables the count limit.
// maxLoaded and preloading count replicas, not model IDs.
func NewManager(configs []ModelConfig, maxLoaded int) (*Manager, error) {
	return newManager(configs, maxLoaded, &Manager{
		devices: llamacpp.Devices, probe: probeDevices, open: loadEndpoint, resolve: resolveSpec,
		nvlinks:   sync.OnceValue(placement.ProbeNVLinks),
		openImage: loadImageModel, resolveImage: ResolveImageModel, resolveSpeech: ResolveSpeechModel,
	})
}

func newManager(configs []ModelConfig, maxLoaded int, m *Manager) (*Manager, error) {
	if maxLoaded < 0 {
		return nil, errors.New("expected models and nonnegative max-loaded")
	}
	next, err := m.services(configs)
	if err != nil {
		return nil, err
	}
	m.models, m.max, m.generation, m.policy = make(map[string]*service), maxLoaded, 1, DefaultReloadPolicy
	m.weights = DefaultRouteWeights()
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
		if cfg.Image != nil {
			svc, err := m.imageService(cfg, seen)
			if err != nil {
				return nil, err
			}
			seen[svc.config.ID] = true
			out = append(out, svc)
			continue
		}
		if cfg.Speech != nil {
			svc, err := m.speechService(cfg, seen)
			if err != nil {
				return nil, err
			}
			seen[svc.config.ID] = true
			out = append(out, svc)
			continue
		}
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
		svc := &service{config: cfg, info: spec.Info}
		// Only the llama backend loads the GGUF pooling path. Do not advertise
		// embeddings for a pooled chat checkpoint served by GoInfer. Isolated
		// instances carry embeddings over the worker wire.
		svc.embedding = spec.Embedding && cfg.Options.Backend == "llama"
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
				if s.SHA256 != svc.info.SHA256 || s.TemplateSHA != svc.info.TemplateSHA || s.Identity != svc.info.Identity {
					return nil, errors.New("registered model, template or projector changed, reload the configuration")
				}
				return m.loader(e, cfg.Path, s), nil
			}
			svc.replicas = append(svc.replicas, e)
		}
		out = append(out, svc)
	}
	return out, nil
}

// imageService validates one diffusion descriptor. Replicas run independent
// sd.cpp contexts; the text-only CPUOptions limits do not apply. An instance
// with Isolation runs its context in a supervised worker, so a native crash
// only fails that instance.
func (m *Manager) imageService(cfg ModelConfig, seen map[string]bool) (*service, error) {
	base, err := imageOptions(cfg.Options)
	if err != nil {
		return nil, fmt.Errorf("model %q: %w", cfg.ID, err)
	}
	spec, err := m.resolveImage(cfg)
	if err != nil {
		return nil, err
	}
	cfg.Options = base
	if cfg.ID == "" {
		cfg.ID = spec.ID
	}
	if cfg.Options.Isolation != nil {
		if err := cfg.Options.Isolation.validate(); err != nil {
			return nil, fmt.Errorf("model %q: %w", cfg.ID, err)
		}
	}
	if strings.TrimSpace(cfg.ID) != cfg.ID || cfg.ID == "" || seen[cfg.ID] || cfg.KeepAlive < 0 || cfg.Persistent && cfg.KeepAlive != 0 || len(cfg.Replicas) > MaxReplicas {
		return nil, fmt.Errorf("invalid or duplicate model configuration %q", cfg.ID)
	}
	replicas := cfg.Replicas
	if len(replicas) == 0 {
		replicas = []Replica{{}}
	}
	svc := &service{config: cfg, info: model.Info{ID: spec.ID, SHA256: spec.Digest, Architecture: "image"}, image: &spec}
	for i, r := range replicas {
		opts, err := imageOptions(imageReplica(base, r))
		if err != nil {
			return nil, fmt.Errorf("model %q replica %d: %w", cfg.ID, i, err)
		}
		e := &managed{svc: svc, index: i, options: opts, obs: new(observe.Recorder), imageStats: newImageStatsState()}
		e.prepare = func() (loader, error) {
			// Recheck every component digest before a cold start.
			s, err := m.resolveImage(cfg)
			if err != nil {
				return nil, err
			}
			if s.Digest != svc.image.Digest {
				return nil, errors.New("registered image model changed, reload the configuration")
			}
			// A preloaded model warms up: one step pages the weights in at
			// startup instead of on the first request.
			s.Warmup = cfg.Preload
			return func([]string, bool) (*endpoint, error) { return m.openImage(s, opts) }, nil
		}
		svc.replicas = append(svc.replicas, e)
	}
	return svc, nil
}

// speechService validates one whisper descriptor. Every replica runs an
// independent supervised worker, because whisper.cpp's ggml build never
// shares the host address space with llama.cpp.
func (m *Manager) speechService(cfg ModelConfig, seen map[string]bool) (*service, error) {
	base, err := speechOptions(cfg.Options)
	if err != nil {
		return nil, fmt.Errorf("model %q: %w", cfg.ID, err)
	}
	spec, err := m.resolveSpeech(cfg)
	if err != nil {
		return nil, err
	}
	cfg.Options = base
	if cfg.ID == "" {
		cfg.ID = spec.ID
	}
	if strings.TrimSpace(cfg.ID) != cfg.ID || cfg.ID == "" || seen[cfg.ID] || cfg.KeepAlive < 0 || cfg.Persistent && cfg.KeepAlive != 0 || len(cfg.Replicas) > MaxReplicas {
		return nil, fmt.Errorf("invalid or duplicate model configuration %q", cfg.ID)
	}
	replicas := cfg.Replicas
	if len(replicas) == 0 {
		replicas = []Replica{{}}
	}
	svc := &service{config: cfg, info: model.Info{ID: spec.ID, SHA256: spec.Digest, Architecture: "whisper"}, speech: &spec}
	for i := range replicas {
		opts, err := speechOptions(base)
		if err != nil {
			return nil, fmt.Errorf("model %q replica %d: %w", cfg.ID, i, err)
		}
		e := &managed{svc: svc, index: i, options: opts, obs: new(observe.Recorder), speechStats: newSpeechStatsState()}
		e.prepare = func() (loader, error) {
			// Recheck the model digest before a cold start.
			s, err := m.resolveSpeech(cfg)
			if err != nil {
				return nil, err
			}
			if s.Digest != svc.speech.Digest {
				return nil, errors.New("registered speech model changed, reload the configuration")
			}
			return func([]string, bool) (*endpoint, error) { return loadSpeechModel(s, opts) }, nil
		}
		svc.replicas = append(svc.replicas, e)
	}
	return svc, nil
}

// newHandler requires mu or exclusive access. Routes resolve the service on
// each request, so only the advertised list belongs to this generation.
func (m *Manager) newHandler() http.Handler {
	routes := make(map[string]server.Run, len(m.models))
	images := map[string]server.ImageRun{}
	embeddings := map[string]server.EmbedRun{}
	speech := map[string]server.SpeechRun{}
	caps := make(map[string]server.ModelCap, len(m.models))
	for id, svc := range m.models {
		c := server.ModelCap{Embeddings: svc.embedding}
		switch {
		case svc.image != nil:
			images[id] = m.imageRoute(id)
			c.Images = true
		case svc.speech != nil:
			speech[id] = m.speechRoute(id)
			c.Transcriptions = true
		case svc.info.EmbeddingOnly:
			// Encoder-only checkpoints have no chat template.
			embeddings[id] = m.embedRoute(id)
		default:
			routes[id] = m.route(id)
			c.Chat = true
			if svc.embedding {
				embeddings[id] = m.embedRoute(id)
			}
		}
		caps[id] = c
	}
	return server.HandlerWithSpeechModels(routes, images, embeddings, speech, caps, m.Status, m.WriteMetrics, func(h map[string]any) {
		m.mu.Lock()
		generation, draining := m.generation, m.draining()
		m.mu.Unlock()
		h["generation"] = generation
		h["draining"] = draining
		h["memory_pressure"] = m.MemoryPressureStatus()
	}, func(ctx context.Context, id string, reqs []contracts.BatchRequest) ([]contracts.BatchResult, error) {
		return m.BatchChat(ctx, id, reqs)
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
	return func(avoid []string, degrade bool) (*endpoint, error) {
		o := e.options
		auto := autoPlacement(o)
		var chosen placement.Placement
		gpuCount := 0
		if auto {
			st, err := os.Stat(path)
			if err != nil {
				return nil, err
			}
			list := m.devices
			if o.VDevice != "" {
				sim, err := vdev.Shared(o.VDevice)
				if err != nil {
					return nil, err
				}
				list = vdev.LlamaDevices(sim, "")
			} else if iso := o.Isolation; iso != nil && m.probe != nil {
				// Keep llama.cpp out of the host when instances are isolated.
				list = func(lib string) ([]llamacpp.Device, error) { return m.probe(lib, iso) }
			}
			gpus, err := list(o.Library)
			if err != nil {
				return nil, err
			}
			gpuCount = len(gpus)
			var links []placement.Link
			if o.SplitMode == placement.SplitAuto && len(gpus) > 1 {
				links = m.deviceLinks(o, gpus)
			}
			td := tensorDemandFor(path, s, o)
			if o, chosen, err = place(gpus, links, e.svc.config.AutoDevices, avoid, uint64(st.Size()), s, o, td, degrade); err != nil {
				return nil, err
			}
		}
		prov := m.providerFor(o)
		var epoch uint64
		if prov != nil {
			epoch = prov.Epoch()
		}
		ep, err := m.open(path, s, o)
		if err == nil && prov != nil && ep.deviceNames != "" {
			ep.bound = &binding{provider: prov, epoch: epoch, devices: strings.Split(ep.deviceNames, ",")}
		}
		if err == nil && auto {
			if ep.placement == nil && chosen.Level == placement.LevelCPU {
				ep.placement = &PlacementStatus{Devices: []DevicePlacement{}}
				if gpuCount == 0 {
					applog.Warn(context.Background(), "automatic placement found no GPU; loading on the CPU", "model", e.svc.config.ID, "library", o.Library)
				}
			}
			if ep.placement != nil {
				ep.placement.Auto = true
				ep.placement.Level = string(chosen.Level)
				ep.placement.Reason = chosen.Reason
			}
		}
		return ep, err
	}
}

// deviceLinks are the interconnects between the devices of an automatic
// placement: the simulated topology for a vdevice instance, the NVIDIA link
// matrix for CUDA devices, none otherwise (auto then keeps layer split).
func (m *Manager) deviceLinks(o CPUOptions, gpus []llamacpp.Device) []placement.Link {
	if o.VDevice != "" {
		sim, err := vdev.Shared(o.VDevice)
		if err != nil {
			return nil
		}
		return vdev.Links(sim, "")
	}
	if m.nvlinks != nil && slices.ContainsFunc(gpus, func(g llamacpp.Device) bool { return strings.EqualFold(g.Backend, "CUDA") }) {
		return m.nvlinks()
	}
	return nil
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
			agg.StaleUnloads += s.StaleUnloads
			agg.Vision = agg.Vision || s.Vision
			agg.Audio = agg.Audio || s.Audio
			agg.Transcriptions = agg.Transcriptions || s.Transcriptions
			agg.LoadMillis = max(agg.LoadMillis, s.LoadMillis)
			if s.LastRelease.After(agg.LastRelease) {
				agg.LastRelease = s.LastRelease
			}
			if agg.Probe == nil && s.Probe != nil {
				agg.Probe = s.Probe
			}
			if agg.Options == nil && s.Options != nil {
				agg.Options = s.Options
			}
			if s.LoadError != "" {
				agg.LoadError = s.LoadError
			}
			if s.Route != nil {
				if agg.Route == nil {
					agg.Route = &RouteStatus{}
				}
				agg.Route.CacheHits += s.Route.CacheHits
				agg.Route.LeastLoaded += s.Route.LeastLoaded
				agg.Route.Affinity += s.Route.Affinity
				agg.Route.EstimatedSavedTokens += s.Route.EstimatedSavedTokens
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
	if e.svc != nil && e.svc.image == nil && e.svc.speech == nil {
		o := effectiveOptions(e.options)
		s.Options = &o
	}
	s.Vision = e.svc != nil && e.svc.info.Vision
	s.Audio = e.svc != nil && e.svc.info.Audio
	s.Transcriptions = e.svc != nil && e.svc.speech != nil
	s.Route = &RouteStatus{CacheHits: e.routes.CacheHit, LeastLoaded: e.routes.LeastLoaded,
		Affinity: e.routes.Affinity, EstimatedSavedTokens: e.routes.SavedTokens}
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

// Chat routes to the least-loaded ready replica that already holds the
// request's prefix boundary when RouteWeights allow it. A session handle
// always returns to its replica.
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

func (m *Manager) serve(ctx context.Context, svc *service, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error, s contracts.SessionRequest) (result contracts.Result, err error) {
	// Start the per-request trace before routing so the replica choice and
	// cold-load wait are part of the same record.
	ctx, _ = observe.Begin(ctx, "")
	ctx = withRequestLog(ctx, "")
	// Rejections before an endpoint runs still finish the trace and write one
	// request line; the endpoint logs its own line once reached.
	reached := false
	defer func() {
		if err != nil && !reached && !errors.Is(err, errRetired) {
			logUnreached(ctx, "chat", svc.config.ID, err)
		}
	}()
	if svc.image != nil {
		return contracts.Result{}, fmt.Errorf("%w: model %q generates images", ErrUnsupported, svc.config.ID)
	}
	if svc.speech != nil {
		return contracts.Result{}, fmt.Errorf("%w: model %q transcribes audio", ErrUnsupported, svc.config.ID)
	}
	if svc.info.EmbeddingOnly {
		return contracts.Result{}, fmt.Errorf("%w: model %q serves embeddings only", ErrUnsupported, svc.config.ID)
	}
	// Reject unsupported features before evicting another model. Adapter
	// names come from configuration; a resident replica reports the real load
	// outcome, while a cold start can only discover a broken adapter after
	// loading the instance.
	opts := svc.config.Options
	m.mu.Lock()
	var live map[string]*adapterState
	for _, r := range svc.replicas {
		if r.ep != nil && len(r.ep.adapters) > 0 {
			live = r.ep.adapters
			break
		}
	}
	m.mu.Unlock()
	probeAdapters := make(map[string]*adapterState, len(opts.Adapters))
	for _, a := range opts.Adapters {
		state, failure := "loaded", ""
		if l := live[a.Name]; l != nil {
			state, failure = l.info.State, l.info.Error
		}
		probeAdapters[a.Name] = &adapterState{info: backend.AdapterInfo{Name: a.Name, State: state, Error: failure}}
	}
	probe := endpoint{policy: opts.Policy, adapters: probeAdapters, caps: Capabilities{Streaming: true, Tools: svc.info.Tools, Thinking: svc.info.Thinking, Vision: svc.info.Vision, Audio: svc.info.Audio, LoRA: len(probeAdapters) > 0}}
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
	ns := adapterNamespace(opt.Adapter, opt.AdapterScale)
	e, ep, err := m.acquireRoute(ctx, svc, pin, opt.Prefix, opt.Identity, ns)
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
	reached = true
	var res contracts.Result
	res, err = ep.run(ctx, msgs, opt, emit, s)
	if s.Key == "" && ep.remote != nil && len(svc.replicas) > 1 && cache.PrefixEnabled(opt.Prefix, opt.Identity) {
		// A miss (or a failed request) proves the isolated replicas' hint
		// stale; drop it so later requests do not keep chasing it.
		m.mu.Lock()
		key := boundaryKey(opt.Prefix, opt.Identity, ns)
		if (err != nil || res.CachedTokens == 0) && svc.hint[key] == e.index {
			delete(svc.hint, key)
		}
		m.mu.Unlock()
	}
	return res, err
}

// colder prefers replicas that are not mid-unload, then fewer load failures.
func colder(a, b *managed) bool {
	if a.unloading != b.unloading {
		return !a.unloading
	}
	return a.status.Failures < b.status.Failures
}

func capacity(e *managed) int { return max(1, e.options.Parallel) }

// choose requires mu. Among ready replicas with a free slot it minimizes
// leases minus the cache-locality weight of the request's prefix boundary.
// A local replica reports its own live, idle prefix entry; an isolated one
// cannot be inspected and falls back to the Manager's hashed last-served
// hint. Only an idle, unexpired entry counts, and unloading drops the hint,
// so an unloaded or evicted replica is not preferred. Ties go to the replica
// that holds the prefix, then fewer leases, then the lower index. Without a
// free slot it falls back to a loading replica with room, a cold replica
// (fewest failures first), the least-leased ready replica so the request
// queues there, then a loading one. Replicas held by a reload come last.
func (m *Manager) choose(svc *service, prefix cache.PrefixKey, id cache.Identity, variant string, tried []*managed) routeDecision {
	var best routeDecision
	bestScore := 0
	bestCached := false
	var ready, loading, cold, held *managed
	enabled := m.weights.Cache > 0
	boundary := boundaryKey(prefix, id, variant)
	for _, r := range svc.replicas {
		switch {
		case slices.Contains(tried, r):
		case r.hold != nil:
			if held == nil {
				held = r
			}
		case r.ep != nil:
			if ready == nil || r.status.Leases < ready.status.Leases {
				ready = r
			}
			if r.status.Leases >= capacity(r) {
				continue
			}
			var hold cache.PrefixHold
			cached := false
			if enabled {
				var known bool
				hold, cached, known = r.ep.holdPrefix(prefix, id, variant)
				if !known {
					// The worker's KV is invisible; use the last replica that
					// served this boundary, cleared on unload and on a miss.
					i, ok := svc.hint[boundary]
					cached = r.ep.caps.PrefixCache && ok && i == r.index
				}
			}
			score := r.status.Leases
			if cached {
				score -= m.weights.Cache
				if hold.Pinned {
					score -= m.weights.Pinned
				}
			}
			better := best.e == nil || score < bestScore ||
				score == bestScore && cached && !bestCached ||
				score == bestScore && cached == bestCached && r.status.Leases < best.e.status.Leases
			if better {
				best = routeDecision{e: r, reason: routeLeastLoaded}
				bestScore, bestCached = score, cached
				if cached {
					best.reason, best.saved = routeCacheHit, max(0, hold.Tokens-1)
				}
			}
		case r.pending != nil:
			if loading == nil || r.status.Leases < loading.status.Leases {
				loading = r
			}
		case cold == nil || colder(r, cold):
			cold = r
		}
	}
	switch {
	case best.e != nil:
		return best
	case loading != nil && loading.status.Leases < capacity(loading):
		return routeDecision{e: loading, reason: routeLeastLoaded}
	case cold != nil:
		return routeDecision{e: cold, reason: routeLeastLoaded}
	case ready != nil:
		return routeDecision{e: ready, reason: routeLeastLoaded}
	case loading != nil:
		return routeDecision{e: loading, reason: routeLeastLoaded}
	}
	return routeDecision{e: held, reason: routeLeastLoaded}
}

// acquireRoute leases a replica. A pinned session replica must still be
// loaded. Otherwise a failed cold start falls through to the next candidate,
// so one broken replica or device does not take the model ID down. The
// decision that selected the replica is counted on success only.
func (m *Manager) acquireRoute(ctx context.Context, svc *service, pin int, prefix cache.PrefixKey, id cache.Identity, variant string) (*managed, *endpoint, error) {
	var tried []*managed
	boundary := boundaryKey(prefix, id, variant)
	last := fmt.Errorf("%w: no replica available", ErrBusy)
	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		m.mu.Lock()
		var e *managed
		decision := routeDecision{reason: routeAffinity}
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
		} else if decision = m.choose(svc, prefix, id, variant, tried); decision.e == nil {
			m.mu.Unlock()
			return nil, nil, last
		} else {
			e = decision.e
		}
		if h := e.hold; h != nil && !m.closed {
			// Queue rather than fail while a reload swaps this replica.
			m.mu.Unlock()
			select {
			case <-ctx.Done():
				return nil, nil, ctx.Err()
			case <-h:
			}
			continue
		}
		ep, err := m.lease(ctx, e)
		if err == nil {
			m.mu.Lock()
			switch decision.reason {
			case routeCacheHit:
				e.routes.CacheHit++
			case routeAffinity:
				e.routes.Affinity++
			default:
				e.routes.LeastLoaded++
			}
			e.routes.SavedTokens += uint64(decision.saved)
			if pin < 0 && ep.remote != nil && len(svc.replicas) > 1 && cache.PrefixEnabled(prefix, id) {
				// The isolated worker's KV cannot be inspected, so remember
				// which replica last served this hashed boundary.
				if svc.hint == nil {
					svc.hint = map[[32]byte]int{}
				}
				if len(svc.hint) >= 4096 {
					clear(svc.hint)
				}
				svc.hint[boundary] = e.index
			}
			m.mu.Unlock()
			if t := observe.Pending(ctx); t != nil {
				t.Route(e.index, string(decision.reason))
			}
			if r := applog.RequestFrom(ctx); r != nil {
				r.SetModel(svc.config.ID)
				r.SetReplica(e.index)
				r.SetRoute(string(decision.reason))
			}
			applog.Debug(ctx, "route", "reason", string(decision.reason))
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
	if e.ep != nil && e.status.Leases == 1 && e.ep.bound.stale() {
		// The placement lost a device since it was made: unload it and
		// place the model again on what is left (multi-gpu §3.5).
		m.mu.Unlock()
		m.retireStale(e, 1)
		m.mu.Lock()
		if m.closed {
			e.status.Leases--
			m.mu.Unlock()
			m.active.Done()
			return nil, ErrClosed
		}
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
	wait := time.Now()
	select {
	case <-ctx.Done():
		observe.Active(ctx).LoadWait(time.Since(wait))
		m.release(e)
		return nil, ctx.Err()
	case <-f.done:
		observe.Active(ctx).LoadWait(time.Since(wait))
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
	stale := false
	if e.status.Leases == 0 {
		stale = e.ep != nil && e.ep.bound.stale()
		m.idle(e)
		m.notify()
	}
	m.mu.Unlock()
	if stale {
		// Free what the placement still holds (ledger, surviving devices)
		// now instead of at the next request.
		m.retireStale(e, 0)
	}
	m.active.Done()
}

// providerFor is the topology provider of an instance's devices.
func (m *Manager) providerFor(o CPUOptions) placement.Provider {
	if o.VDevice != "" {
		s, err := vdev.Shared(o.VDevice)
		if err != nil {
			// The load itself fails on the same reference; say why the
			// placement would not follow the topology if it did not.
			applog.Warn(context.Background(), "vdevice_provider_unavailable", "vdevice", o.VDevice, "error", err)
			return nil
		}
		return vdev.Provider(s)
	}
	return m.provider
}

// retireStale unloads e if its placement is still stale and no lease other
// than the caller's own (held: 1 from lease, 0 from release) uses it. The
// check runs again under gate and mu, so a request that leased the endpoint
// meanwhile keeps it; it fails on the lost device and the last release
// retires it. It takes gate and mu itself.
func (m *Manager) retireStale(e *managed, held int) {
	m.gate.Lock()
	defer m.gate.Unlock()
	m.mu.Lock()
	ep := e.ep
	if m.closed || ep == nil || e.status.Leases > held || !ep.bound.stale() {
		m.mu.Unlock()
		return
	}
	model := e.svc.config.ID
	e.status.StaleUnloads++
	applog.Warn(context.Background(), "model_placement_stale", "model", model, "replica", e.index, "devices", ep.deviceNames, "epoch", ep.bound.epoch)
	if err := m.retire(e); err != nil { // retire unlocks mu
		m.mu.Lock()
		m.closeErr = errors.Join(m.closeErr, err)
		m.mu.Unlock()
	}
}

// binding ties a placement to the topology epoch it was made at.
type binding struct {
	provider placement.Provider
	epoch    uint64
	devices  []string // engine names
}

// stale reports that the topology changed since the placement and one of
// its devices is gone. A nil binding is never stale.
func (b *binding) stale() bool {
	if b == nil || b.provider.Epoch() == b.epoch {
		return false
	}
	t, err := b.provider.Topology(context.Background())
	return err == nil && !t.Has("", b.devices)
}

// notify requires mu. It wakes a reload waiting for capacity.
func (m *Manager) notify() {
	if m.wake != nil {
		close(m.wake)
		m.wake = nil
	}
}

// signal requires mu. The channel closes on the next capacity change.
func (m *Manager) signal() <-chan struct{} {
	if m.wake == nil {
		m.wake = make(chan struct{})
	}
	return m.wake
}

// holdAdmissions requires mu. New requests for e queue until unhold.
func (m *Manager) holdAdmissions(e *managed) {
	if e.hold == nil {
		e.hold = make(chan struct{})
		m.held = append(m.held, e)
	}
}

// unhold requires mu. It releases the held replicas that keep returns false for.
func (m *Manager) unhold(keep func(*managed) bool) {
	m.held = slices.DeleteFunc(m.held, func(e *managed) bool {
		if keep != nil && keep(e) {
			return false
		}
		close(e.hold)
		e.hold = nil
		return true
	})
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
	// A waiting reload sets the first matching idle replica aside, so that
	// new requests cannot take it again before the reload evicts it.
	if m.claim != nil && e.hold == nil && m.claim(e) {
		m.holdAdmissions(e)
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
	// A reloaded worker starts with empty KV, so drop its route hints.
	for k, i := range e.svc.hint {
		if i == e.index {
			delete(e.svc.hint, k)
		}
	}
	m.mu.Unlock()
	err := ep.close()
	m.mu.Lock()
	e.unloading = false
	e.status.Unloads++
	m.notify()
	model, index := "", e.index
	if e.svc != nil {
		model = e.svc.config.ID
	}
	m.mu.Unlock()
	if err != nil {
		applog.Warn(context.Background(), "model_unload_failed", "model", model, "replica", index, "error_class", "backend", "error", err)
	} else {
		applog.Info(context.Background(), "model_unloaded", "model", model, "replica", index)
	}
	return err
}

func (m *Manager) start(e *managed, f *flight) {
	defer m.active.Done()
	m.gate.Lock()
	defer m.gate.Unlock()
	started := time.Now()
	ep, err := m.load(e)
	m.mu.Lock()
	waiting := err != nil && e == m.warming && errors.Is(err, ErrBusy)
	e.pending = nil
	f.err = err
	e.status.LoadMillis = time.Since(started).Milliseconds()
	m.notify()
	if err != nil {
		// A warm-up that waits for room is not a failing replica.
		if e != m.warming || !errors.Is(err, ErrBusy) {
			e.status.Failures++
			msg := redactPaths(err.Error(), e.svc.localPaths())
			e.status.LoadError = msg
			// An image model records every failed cold start, with the
			// structured probe result when the load carried one.
			if e.svc.image != nil {
				probe := ImageProbe{State: "failed", At: time.Now(), Error: msg}
				var pe *imageProbeError
				if errors.As(err, &pe) {
					probe = pe.probe
					probe.Error = redactPaths(probe.Error, e.svc.localPaths())
				}
				e.status.Probe = &probe
			}
		}
	} else {
		ep.observations = e.obs
		if ep.image != nil && e.imageStats != nil {
			// Keep image counters across idle unloads and reloads.
			ep.image.stats = e.imageStats
			e.status.Probe = ep.image.probe
		}
		if ep.speech != nil && e.speechStats != nil {
			// Keep speech counters across idle unloads and reloads.
			ep.speech.stats = e.speechStats
		}
		e.status.LoadError = ""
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
	model, index, loadMS := "", e.index, e.status.LoadMillis
	paths := []string(nil)
	if e.svc != nil {
		model, paths = e.svc.config.ID, e.svc.localPaths()
	}
	m.mu.Unlock()
	if err != nil {
		if waiting {
			applog.Debug(context.Background(), "model_load_waiting", "model", model, "replica", index, "duration_ms", loadMS, "error_class", "resource", "error_code", "busy")
		} else {
			applog.Error(context.Background(), "model_load_failed", "model", model, "replica", index, "duration_ms", loadMS, "error", redactPaths(err.Error(), paths))
		}
	} else {
		applog.Info(context.Background(), "model_loaded", "model", model, "replica", index, "duration_ms", loadMS)
	}
}

// errNoIdle reports the count limit with every loaded instance in use.
var errNoIdle = fmt.Errorf("%w: no idle model to unload", ErrBusy)

// relieves reports whether unloading v can relieve the admission failure of
// e: any instance for the count limit (nil or errNoIdle), otherwise only
// instances on the short devices, or automatic Metal plans for a Metal load.
func relieves(e, v *managed, pressure error) bool {
	if pressure == nil || errors.Is(pressure, errNoIdle) {
		return true
	}
	devices := strings.Split(v.ep.deviceNames, ",")
	var p *memory.Pressure
	var none *ErrNoPlacement
	switch {
	case errors.As(pressure, &p):
		return slices.Contains(devices, p.Device)
	case errors.As(pressure, &none):
		// Only instances on candidate devices free room for placement.
		return slices.ContainsFunc(devices, func(d string) bool { return slices.Contains(none.Devices, d) })
	}
	return e.options.OffloadLayers == metal.Auto && v.ep.metalPlan.Layers > 0
}

// Retry only admission failures. Never replay a partially generated request.
// Replicas held by a reload are set aside for it: only the warming replica
// may evict them, and it prefers them, including persistent old instances
// it is swapping in place.
func (m *Manager) load(e *managed) (*endpoint, error) {
	var pressure error
	var load loader
	degrade := false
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
		warming := e == m.warming
		if load == nil && warming {
			load = e.prepared
		}
		if load == nil {
			// Revalidate before evicting a healthy model, once per cold start.
			m.mu.Unlock()
			var err error
			load, err = e.prepare()
			if err != nil {
				return nil, err
			}
			m.mu.Lock()
			if e == m.warming {
				e.prepared = load
			}
			m.mu.Unlock()
			continue
		}
		var victim *managed
		count := 0
		for _, v := range m.all {
			if v.ep == nil {
				continue
			}
			count++
			if v.status.Leases > 0 || v.hold != nil && !warming {
				continue
			}
			swap := warming && v.hold != nil && m.olds[v.svc]
			if v.svc.config.Persistent && !swap || !relieves(e, v, pressure) {
				continue
			}
			held, best := v.hold != nil, victim != nil && victim.hold != nil
			if victim == nil || held && !best || held == best && v.status.LastRelease.Before(victim.status.LastRelease) {
				victim = v
			}
		}
		if pressure != nil || m.max > 0 && count >= m.max {
			var none *ErrNoPlacement
			if victim == nil && !degrade && errors.As(pressure, &none) && none.Fallback && !(m.max > 0 && count >= m.max) {
				// Nothing left to evict: settle for partial offload or CPU.
				degrade, pressure = true, nil
				m.mu.Unlock()
				continue
			}
			if victim == nil {
				m.mu.Unlock()
				if pressure != nil {
					return nil, pressure
				}
				return nil, errNoIdle
			}
			if warming && m.olds[victim.svc] {
				// Requests for the evicted old instance wait for the swap
				// instead of loading the old configuration again.
				m.holdAdmissions(victim)
			}
			if err := m.retire(victim); err != nil {
				return nil, err
			}
			pressure, degrade = nil, false // freed memory may allow a better tier
			continue
		}
		// Placement spreads replicas of one model across devices.
		var avoid []string
		for _, r := range e.svc.replicas {
			if r != e && r.ep != nil && r.ep.deviceNames != "" {
				avoid = append(avoid, strings.Split(r.ep.deviceNames, ",")...)
			}
		}
		m.mu.Unlock()
		ep, err := load(avoid, degrade)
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
// Without room for a replacement, warm-up evicts idle instances. If none is
// idle it waits as ReloadPolicy allows: the first instance that goes idle is
// set aside for the reload, and with InPlace the old instance of the model
// being replaced may be drained and swapped in place while its new requests
// queue.
//
// Validation or warm-up failure rejects the whole reload and keeps the
// current generation fully active. Old instances that warm-up unloaded are
// loaded again (with InPlace), other evicted idle instances reload on
// demand. maxLoaded applies to new loads only, already loaded instances are
// not evicted to meet a lower limit.
func (m *Manager) Reload(ctx context.Context, configs []ModelConfig, maxLoaded int) (ReloadResult, error) {
	return m.reload(ctx, configs, maxLoaded, nil)
}

// ReloadWithPolicy is Reload under policy, which becomes the Manager's
// policy only if the reload is applied.
func (m *Manager) ReloadWithPolicy(ctx context.Context, configs []ModelConfig, maxLoaded int, policy ReloadPolicy) (ReloadResult, error) {
	if policy.Wait < 0 {
		return ReloadResult{}, errors.New("reload wait must not be negative")
	}
	return m.reload(ctx, configs, maxLoaded, &policy)
}

func (m *Manager) reload(ctx context.Context, configs []ModelConfig, maxLoaded int, with *ReloadPolicy) (ReloadResult, error) {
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
	policy, olds := m.policy, map[*service]bool{}
	if with != nil {
		policy = *with
	}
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
			olds[old] = policy.InPlace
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
	m.olds = olds
	m.mu.Unlock()

	// Load-then-swap: staged services are not routable until published.
	var leased []*managed
	until := time.Now().Add(policy.Wait)
	for _, e := range warm {
		if err = m.warm(ctx, e, staged, until, policy); err != nil {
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
		// Old instances swapped out in place come back before their queued
		// requests are released.
		var restore []*managed
		for _, e := range m.held {
			if m.olds[e.svc] && e.ep == nil && e.pending == nil {
				restore = append(restore, e)
			}
		}
		m.mu.Unlock()
		for _, e := range leased {
			m.release(e)
		}
		for _, svc := range staged {
			for _, e := range svc.replicas {
				m.drop(e)
			}
		}
		// The restore waits for room like a warm-up, but never swaps
		// another model out. All restores share one deadline, the earlier of
		// Wait and the reload context, and try at least once after it.
		back := ReloadPolicy{Wait: policy.Wait}
		restoreBy := time.Now().Add(back.Wait)
		if d, ok := ctx.Deadline(); ok && d.Before(restoreBy) {
			restoreBy = d
		}
		if ctx.Err() != nil {
			restoreBy = time.Now()
		}
		for _, e := range restore {
			if rerr := m.warm(context.Background(), e, nil, restoreBy, back); rerr != nil {
				err = errors.Join(err, fmt.Errorf("restoring %q: %w", e.svc.config.ID, rerr))
			} else {
				m.release(e)
			}
		}
		m.mu.Lock()
		m.unhold(nil)
		m.olds = nil
		m.mu.Unlock()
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
	if with != nil {
		m.policy = *with
	}
	// Queued requests of swapped models now find the new instances.
	m.unhold(nil)
	m.olds = nil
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

// warm leases one staged replica for Reload. Admission failures (count
// limit or device memory) wait for capacity until the deadline: the first
// relieving instance to go idle is held for the reload, and with InPlace the
// old instance of the replaced model is drained once nothing else could free
// the room or half of the wait has passed.
func (m *Manager) warm(ctx context.Context, e *managed, staged []*service, until time.Time, policy ReloadPolicy) error {
	m.mu.Lock()
	m.warming = e
	m.mu.Unlock()
	defer func() {
		m.mu.Lock()
		m.warming, m.claim, e.prepared = nil, nil, nil
		// Instances that still serve take requests again. Old instances
		// swapped out stay queued until the reload publishes or rolls back.
		m.unhold(func(h *managed) bool { return m.olds[h.svc] && h.ep == nil })
		m.mu.Unlock()
	}()
	for {
		_, err := m.acquire(ctx, e)
		if err == nil || !errors.Is(err, ErrBusy) || errors.Is(err, ErrClosed) {
			return err
		}
		m.mu.Lock()
		now := time.Now()
		if m.closed {
			m.mu.Unlock()
			return ErrClosed
		}
		if !now.Before(until) {
			m.mu.Unlock()
			return fmt.Errorf("%w (no capacity within %v)", err, policy.Wait)
		}
		// others: instances that can free the room by themselves, including
		// draining ones. old: the best swap-in-place candidate.
		others, waiting, idle := false, false, false
		var old *managed
		for _, v := range m.all {
			if v.pending != nil || v.unloading {
				waiting = true // finishing loads and unloads change capacity
			}
			if v == e || v.ep == nil || slices.Contains(staged, v.svc) || !relieves(e, v, err) {
				continue
			}
			// It went idle after acquire failed, before the wake was armed.
			if v.status.Leases == 0 && (v.hold != nil || !v.svc.config.Persistent) {
				idle = true
			}
			switch {
			case v.hold != nil:
				waiting = true // held for this reload, still draining
			case policy.InPlace && m.olds[v.svc]:
				if old == nil || v.status.Leases < old.status.Leases {
					old = v
				}
			case !v.svc.config.Persistent:
				others = true
			}
		}
		if idle {
			m.mu.Unlock()
			continue
		}
		if old != nil {
			// No instance is idle: drain the old one, whichever of it and
			// the others goes idle first makes room.
			m.holdAdmissions(old)
			waiting = true
		}
		if !others && !waiting {
			m.mu.Unlock()
			return err // nothing can change without a request finishing elsewhere
		}
		m.claim = func(v *managed) bool {
			if v == e || v.svc.config.Persistent || slices.Contains(staged, v.svc) || !relieves(e, v, err) {
				return false
			}
			// Set aside at most one idle instance at a time.
			return !slices.ContainsFunc(m.held, func(h *managed) bool { return h.ep != nil && h.status.Leases == 0 })
		}
		wake := m.signal()
		m.mu.Unlock()
		timer := time.NewTimer(until.Sub(now))
		select {
		case <-ctx.Done():
			timer.Stop()
			return fmt.Errorf("%w (waiting for capacity: %v)", ctx.Err(), err)
		case <-wake:
		case <-timer.C:
		}
		timer.Stop()
	}
}

// sameService reports whether a reload can keep the running service.
// The shared device budget is compared by identity, the rest by value.
func sameService(old, next *service) bool {
	if old.info.SHA256 != next.info.SHA256 || old.info.TemplateSHA != next.info.TemplateSHA || old.info.Identity != next.info.Identity {
		return false
	}
	a, b := old.config, next.config
	if a.Options.DeviceBudget != b.Options.DeviceBudget {
		return false
	}
	a.Options.DeviceBudget, b.Options.DeviceBudget = nil, nil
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
		m.unhold(nil)
		m.notify()
		m.mu.Unlock()
		m.stopPressure()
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

// TerminateWorkers kills every isolated worker process immediately, including
// a child that is still loading its model and therefore has no published
// endpoint yet. It is used when a shutdown grace expires: the in-flight calls
// fail with ErrWorker and a stuck native load cannot hold the process open.
// In-process backends are not interrupted; exiting the process reclaims them.
// It returns the number of worker processes killed.
func (m *Manager) TerminateWorkers() int {
	m.mu.Lock()
	seen := map[*Isolation]bool{}
	var isos []*Isolation
	var fallback []func()
	for _, e := range m.all {
		if iso := e.options.Isolation; iso != nil && !seen[iso] {
			seen[iso] = true
			isos = append(isos, iso)
		}
		if e.ep != nil && e.ep.remote != nil {
			fallback = append(fallback, e.ep.remote.worker.Kill)
		}
	}
	m.mu.Unlock()
	n := 0
	for _, iso := range isos {
		n += iso.terminateWorkers()
	}
	if n == 0 {
		for _, kill := range fallback {
			kill()
		}
		n = len(fallback)
	}
	return n
}
