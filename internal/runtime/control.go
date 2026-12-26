package runtime

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// Policy is fixed for the lifetime of one loaded model. Zero values preserve
// the backend's limits. A policy can only narrow available features.
type Policy struct {
	MaxOutputTokens int `json:"max_output_tokens"`
	// DefaultMaxTokens caps requests that omit their token limit. Zero uses
	// contracts.DefaultOutputTokens; the result never exceeds MaxOutputTokens
	// or the context left after the prompt.
	DefaultMaxTokens int  `json:"default_max_tokens"`
	DisableTools     bool `json:"disable_tools"`
	DisableThinking  bool `json:"disable_thinking"`
	// ContextOverflow decides what happens when prompt plus max_tokens exceeds
	// the model window: "error" rejects the request, "truncate" drops the
	// oldest complete turns and then trims the system prompt. The zero value
	// is normalised to "error".
	ContextOverflow string `json:"context_overflow"`
}

// Capabilities describes what a loaded model can provide before operator
// restrictions. Batch and cache support refer to the configured instance.
type Capabilities struct {
	PrefixCache  bool `json:"prefix_cache"`
	Streaming    bool `json:"streaming"`
	Tools        bool `json:"tools"`
	Thinking     bool `json:"thinking"`
	SessionCache bool `json:"session_cache"`
	DynamicBatch bool `json:"dynamic_batch"`
	CPUBatch     bool `json:"cpu_batch"`
	LayerOffload bool `json:"layer_offload"`
	// Vision means the loaded instance has an mmproj with a vision encoder and
	// accepts image blocks on user messages.
	Vision bool `json:"vision,omitempty"`
	// Audio means the loaded instance has an mmproj with an audio encoder and
	// accepts audio blocks on user messages.
	Audio bool `json:"audio,omitempty"`
	// Image marks a diffusion model. Chat rejects it and GenerateImage
	// rejects text models.
	Image bool `json:"image,omitempty"`
	// Speech marks a whisper.cpp transcription model. Chat and embeddings
	// reject it; Transcribe serves it in a supervised worker.
	Speech bool `json:"speech,omitempty"`
	// Embedding reports that Embed is available. EmbeddingOnly additionally
	// means the checkpoint has no chat template, so Chat rejects it.
	Embedding     bool `json:"embedding,omitempty"`
	EmbeddingOnly bool `json:"embedding_only,omitempty"`
	// LoRA reports at least one configured LoRA adapter. Adapters load with
	// the instance and share its lifetime.
	LoRA bool `json:"lora,omitempty"`
}

// AdapterStatus reports one configured LoRA adapter. A failed adapter never
// fails the model; its requests are rejected with the recorded error.
type AdapterStatus struct {
	backend.AdapterInfo
	Requests   uint64 `json:"requests"`
	Failures   uint64 `json:"failures"`
	LoadFailed bool   `json:"load_failed"`
}

// KVStats is the configured KV cache estimate for one llama instance. It is
// admission arithmetic, not a measurement of resident memory. The window is
// padded to 256 tokens, matching the Metal planner and the context size
// llama.cpp allocates.
type KVStats struct {
	Type          string `json:"type"`
	BytesPerToken uint64 `json:"bytes_per_token"`
	BytesPerSlot  uint64 `json:"bytes_per_slot"`
	Slots         int    `json:"slots"`
	Bytes         uint64 `json:"bytes"`
}

// Status contains no model paths, credentials, prompts or session IDs.
type Status struct {
	PrefixCache  *cache.PrefixStats         `json:"prefix_cache,omitempty"`
	KVOffload    *cache.OffloadStats        `json:"kv_offload,omitempty"`
	KV           *KVStats                   `json:"kv,omitempty"`
	BatchStats   *scheduler.BatchStats      `json:"batch_stats,omitempty"`
	Admission    *scheduler.AdmissionStats  `json:"admission,omitempty"`
	DeviceBudget *memory.DeviceBudgetStatus `json:"device_budget,omitempty"`
	Backend      string                     `json:"backend"`
	Quant        string                     `json:"quant"`
	// ToolStats counts constrained-call outcomes for this replica. It is set
	// for chat endpoints and refreshes with each status snapshot.
	ToolStats     *generation.ToolStats `json:"tool_stats,omitempty"`
	Resident      bool                  `json:"resident"`
	Split         string                `json:"split,omitempty"`
	SplitMode     string                `json:"split_mode,omitempty"`
	Placement     *PlacementStatus      `json:"placement,omitempty"`
	Devices       string                `json:"devices"`
	OffloadLayers int                   `json:"offload_layers_requested"`
	Context       int                   `json:"context"`
	Parallel      int                   `json:"parallel"`
	BatchTokens   int                   `json:"batch_tokens"`
	Active        int                   `json:"active"`
	Queue         int                   `json:"queue"`
	Waiting       int                   `json:"waiting"`
	Batch         bool                  `json:"cpu_batch"`
	SessionLimit  int                   `json:"session_limit"`
	Sessions      int                   `json:"sessions"`
	IdleTTL       string                `json:"session_idle_ttl,omitempty"`
	Capabilities  Capabilities          `json:"capabilities"`
	Policy        Policy                `json:"policy"`
	// Adapters reports every configured LoRA adapter of a chat endpoint.
	Adapters []AdapterStatus `json:"lora_adapters,omitempty"`
	// Image is set for diffusion endpoints instead of the chat-context fields.
	Image *ImageStatus `json:"image,omitempty"`
	// Speech is set for whisper transcription endpoints.
	Speech *SpeechStatus `json:"speech,omitempty"`
	// Worker is set for isolated instances. Cache, session and batch fields
	// then come from the worker and reset when it restarts.
	Worker *WorkerStatus `json:"worker,omitempty"`
	// CacheAdmin counts operator cache actions for this replica.
	CacheAdmin *CacheAdminStats `json:"cache_admin,omitempty"`
	// DigestCache reports the process-wide digest cache taken at snapshot
	// time. PersistentHits/Misses count cross-process file lookups.
	DigestCache *model.DigestStats `json:"digest_cache,omitempty"`
}

// RuntimeOptionsStatus is the effective runtime configuration of one text
// model instance, including per-model overrides. /healthz reports it for
// registered and idle models too, so operators can confirm a mixed catalog
// before the first request. Paths and credentials never cross it.
type RuntimeOptionsStatus struct {
	Context        int    `json:"context"`
	Parallel       int    `json:"parallel"`
	Queue          int    `json:"queue"`
	Sessions       int    `json:"sessions"`
	SessionTTL     string `json:"session_ttl,omitempty"`
	PrefixSlots    int    `json:"prefix_slots"`
	KVType         string `json:"kv_type"`
	Batch          bool   `json:"batch"`
	BatchTokens    int    `json:"batch_tokens"`
	OffloadMiB     int    `json:"kv_offload_mib,omitempty"`
	OffloadDiskMiB int    `json:"kv_offload_disk_mib,omitempty"`
	// PersistentDigestCache reports whether -digest-cache-file is active for
	// newly resolved models in this process.
	PersistentDigestCache bool `json:"persistent_digest_cache,omitempty"`
}

func effectiveOptions(o CPUOptions) RuntimeOptionsStatus {
	s := RuntimeOptionsStatus{
		Context: o.Context, Parallel: o.Parallel, Queue: o.Queue,
		Sessions: o.Sessions, PrefixSlots: o.PrefixSlots, KVType: o.KVType.String(),
		Batch: o.Batch, BatchTokens: o.BatchTokens,
		OffloadMiB: o.OffloadMiB, OffloadDiskMiB: o.OffloadDiskMiB,
	}
	s.PersistentDigestCache = o.DigestCache().PersistentEnabled()
	if o.SessionTTL > 0 {
		s.SessionTTL = o.SessionTTL.String()
	}
	return s
}

// ModelCapabilities advertises the features of this endpoint on /v1/models.
func (s Status) ModelCapabilities() server.ModelCap {
	return server.ModelCap{
		Chat:           !s.Capabilities.Image && !s.Capabilities.Speech && !s.Capabilities.EmbeddingOnly,
		Embeddings:     s.Capabilities.Embedding,
		Images:         s.Capabilities.Image,
		Transcriptions: s.Capabilities.Speech,
		Vision:         s.Capabilities.Vision,
		Audio:          s.Capabilities.Audio,
	}
}

// defaultOutput is the output cap of a request that omits its token limit.
func (p Policy) defaultOutput() int {
	n := cmp.Or(p.DefaultMaxTokens, contracts.DefaultOutputTokens)
	if p.MaxOutputTokens > 0 {
		n = min(n, p.MaxOutputTokens)
	}
	return n
}

var ErrPolicy = errors.New("inference policy rejected request")
var ErrUnsupported = errors.New("unsupported inference capability")

// projectorError tags a projector declaration failure with ErrUnsupported, as
// the llama loaders did before the projector became a descriptor component.
func projectorError(err error) error { return fmt.Errorf("%w: %v", ErrUnsupported, err) }

func (o CPUOptions) resolve(spec model.Spec) (CPUOptions, error) {
	id := spec.ID
	o.embedding = spec.Embedding && o.backendName() == "llama"
	if err := spec.CheckBackend(o.backendName()); err != nil {
		return o, fmt.Errorf("%w: %v", ErrUnsupported, err)
	}
	if spec.MaxContext > 0 {
		if o.Context == 0 {
			o.Context = model.DefaultContext
		}
		o.Context = min(o.Context, spec.MaxContext)
	}
	o, err := o.normalized()
	if err != nil {
		return o, err
	}
	if err := o.validateKV(spec); err != nil {
		return o, err
	}
	if o.CPUExperts != 0 && spec.Experts == 0 {
		return o, fmt.Errorf("%w: cpu experts need a mixture-of-experts model; %s declares no %s.expert_count", ErrUnsupported, id, spec.Architecture)
	}
	if o.SplitMode == placement.SplitTensor && o.Devices != "" {
		// Automatic placement falls back to layer itself; an explicit tensor
		// split on a model llama.cpp cannot split would fail inside the load.
		if why := placement.TensorSupport(spec.Architecture, spec.Hadamard); why != "" {
			return o, fmt.Errorf("%w: %s; use split mode layer", ErrUnsupported, why)
		}
	}
	if spec.EmbeddingOnly && (o.Sessions > 0 || o.PrefixSlots > 0 || o.Batch) {
		return o, fmt.Errorf("%w: embedding model %s has no chat KV state for sessions, prefixes or batching", ErrUnsupported, id)
	}
	if o.PrefixSlots > 0 && (!spec.Sequences || (o.Backend != "cpu" && o.Backend != "llama")) {
		return o, fmt.Errorf("%w: prefix cache for %s on %s", ErrUnsupported, id, o.Backend)
	}
	if spec.SingleSequence && (o.Parallel != 1 || o.Sessions > 0) {
		return o, fmt.Errorf("%s requires parallel=1 and sessions=0", spec.ID)
	}
	if o.Policy.MaxOutputTokens < 0 || o.Policy.MaxOutputTokens >= o.Context {
		return o, fmt.Errorf("max output tokens must be 0..%d", o.Context-1)
	}
	if o.Policy.DefaultMaxTokens < 0 {
		return o, errors.New("default max tokens must not be negative")
	}
	switch o.Policy.ContextOverflow {
	case "", contracts.OverflowError:
		o.Policy.ContextOverflow = contracts.OverflowError
	case contracts.OverflowTruncate:
	default:
		return o, fmt.Errorf("context overflow policy must be %q or %q", contracts.OverflowError, contracts.OverflowTruncate)
	}
	if o.SessionTTL < 0 || o.SessionTTL > 0 && o.Sessions == 0 && o.PrefixSlots == 0 {
		return o, errors.New("session TTL must be positive with caching enabled, or zero for default")
	}
	if err := o.validateIsolation(); err != nil {
		return o, err
	}
	if o.Backend == "mlx" {
		if err := o.validateMLX(spec); err != nil {
			return o, err
		}
		return o, nil
	}
	if o.MLXDevice != "" {
		return o, errors.New("MLX device requires the mlx backend")
	}
	if o.Backend == "llama" {
		if (o.Sessions > 0 || o.Batch) && !spec.Sequences {
			return o, fmt.Errorf("%w: llama sequence management for %s", ErrUnsupported, id)
		}
		if o.Quant != "" && o.Quant != "auto" {
			return o, fmt.Errorf("%w: llama uses GGUF quantization", ErrUnsupported)
		}
	} else {
		if o.Library != "" {
			return o, errors.New("library requires llama backend")
		}
		if o.MMProj != "" {
			return o, errors.New("mmproj requires the llama backend")
		}
		if err := o.validateDevice(spec); err != nil {
			return o, err
		}
	}
	if len(o.Adapters) > 0 && o.Backend != "llama" {
		return o, fmt.Errorf("%w: LoRA adapters require the llama backend", ErrUnsupported)
	}
	return o, nil
}

// validateKV rejects configurations llama.cpp cannot honour. Quantized V cache
// requires flash attention; whether a backend provides it is only known when
// the context is created, so the backend wraps that failure. K and V rows must
// also be a whole number of ggml blocks.
func (o CPUOptions) validateKV(spec model.Spec) error {
	if o.KVType == model.KVTypeF16 {
		return nil
	}
	if o.Backend != "llama" {
		return fmt.Errorf("%w: KV cache quantization requires the llama backend", ErrUnsupported)
	}
	if spec.EmbeddingOnly {
		return fmt.Errorf("%w: embedding model %s has no KV cache to quantize", ErrUnsupported, spec.ID)
	}
	if !spec.KV.Valid() {
		return fmt.Errorf("%w: KV cache %s needs attention geometry from the GGUF header", ErrUnsupported, o.KVType)
	}
	if !spec.KV.Aligned(o.KVType) {
		return fmt.Errorf("%w: KV cache %s needs K and V row widths divisible by 32, got %d and %d", ErrUnsupported, o.KVType, spec.KV.KeyRow(), spec.KV.ValueRow())
	}
	return nil
}

// fingerprint binds offloaded KV to the weights and the parameters that
// shape a context's KV layout.
func fingerprint(engine *backend.Engine, o CPUOptions) string {
	h := sha256.New()
	fmt.Fprintf(h, "%q %q %q %q %q %d %q %q %d %s", engine.Chat.Spec.SHA256, engine.Chat.Projector.SHA256, engine.Backend, engine.Quant, engine.Device,
		o.OffloadLayers, o.Devices, o.Split, o.Context, o.KVType)
	return hex.EncodeToString(h.Sum(nil))
}

// promptFingerprint returns the text size of the prompt and a short digest
// prefix, so a trace can be correlated without retaining the content. Only
// text and thinking are hashed; image data, identity values, session handles
// and credentials never reach it.
func promptFingerprint(msgs []contracts.Message, opt contracts.ChatOptions) (int, string) {
	h := sha256.New()
	n := 0
	add := func(s string) {
		n += len(s)
		h.Write([]byte(s))
		h.Write([]byte{0})
	}
	add(opt.System)
	for _, b := range opt.SystemBlocks {
		add(b.Text)
		add(b.Thinking)
	}
	for _, m := range msgs {
		add(m.Content)
		for _, b := range m.Blocks {
			add(b.Text)
			add(b.Thinking)
			for _, c := range b.Content {
				add(c.Text)
			}
		}
	}
	if n == 0 {
		return 0, ""
	}
	return n, hex.EncodeToString(h.Sum(nil))[:8]
}

// processHost counts offloaded KV RAM of models opened without their own
// OffloadHost ledger.
var processHost = memory.NewHostBudget(0)

func newEndpoint(engine *backend.Engine, o CPUOptions) (*endpoint, error) {
	tier, err := cache.NewTier(cache.OffloadConfig{HostBytes: int64(o.OffloadMiB) << 20, DiskBytes: int64(o.OffloadDiskMiB) << 20,
		Dir: o.OffloadDir, Fingerprint: fingerprint(engine, o), Host: cmp.Or(o.OffloadHost, processHost)})
	if err != nil {
		return nil, err
	}
	m := engine.Chat
	m.DisableToolGrammar = o.DisableToolGrammar
	adapters := adapterStates(engine.Adapters)
	caps := Capabilities{
		Streaming: true, Tools: m.SupportsTools(),
		Thinking:     m.SupportsThinking(),
		Vision:       m.SupportsVision(),
		Audio:        m.SupportsAudio(),
		SessionCache: o.Sessions > 0,
		PrefixCache:  o.PrefixSlots > 0,
		DynamicBatch: o.Batch && o.Backend == "llama",
		CPUBatch:     o.Batch && o.OffloadLayers == 0,
		LayerOffload: o.OffloadLayers != 0,
		LoRA:         len(adapters) > 0,
	}
	ep := &endpoint{spec: m.Spec, caps: caps, policy: o.Policy, backend: engine.Backend, batch: o.Batch, window: o.Context, batchTokens: o.BatchTokens, adapters: adapters,
		digests:   o.digestCache,
		kv:        kvStats(m.Spec, o),
		admission: scheduler.NewAdmission(o.Parallel, o.Queue, o.QueueTimeout),
		generate:  m.Chat, toolStats: m.ToolStats, quant: engine.Quant, resident: engine.Resident, deviceNames: engine.Device, splitWeights: o.Split, splitMode: o.SplitMode, offloadLayers: o.OffloadLayers,
		account: engine.Account, batchStats: engine.BatchStats, observations: new(observe.Recorder),
		sessions: cache.New(o.Sessions, 0, o.SessionTTL, engine.NewState),
		prefixes: cache.New(o.PrefixSlots, o.MinPrefixTokens, o.SessionTTL, engine.NewState)}
	if engine.Embedder != nil {
		ep.caps.Embedding = true
		ep.caps.EmbeddingOnly = m.EmbeddingOnly
		ep.embed = engine.Embedder.Embed
	}
	ep.tier = tier
	ep.sessions.SetTier(tier)
	ep.prefixes.SetTier(tier)
	if ep.account != nil && ep.prefixes != nil {
		ep.account.SetReclaimer(ep.prefixes.ReclaimIdlePrefix)
	}
	ep.close = func() error {
		if ep.sessions != nil {
			ep.sessions.Close()
		}
		if ep.prefixes != nil {
			ep.prefixes.Close()
		}
		ep.tier.Close()
		return engine.Close()
	}
	return ep, nil
}

// kvStats reports the configured KV cache estimate for llama chat instances.
// GoInfer owns a different KV layout, encoder-only models have no cache and a
// header without full attention geometry cannot be estimated; all three omit
// the field rather than reporting zero bytes.
func kvStats(spec model.Spec, o CPUOptions) *KVStats {
	if o.Backend != "llama" || spec.EmbeddingOnly {
		return nil
	}
	per := spec.KV.BytesPerToken(o.KVType)
	slots := o.Parallel + o.Sessions + o.PrefixSlots
	if per == 0 || slots < 1 {
		return nil
	}
	slotBytes := uint64((o.Context+255)&^255) * per
	return &KVStats{Type: o.KVType.String(), BytesPerToken: per, BytesPerSlot: slotBytes, Slots: slots, Bytes: slotBytes * uint64(slots)}
}

func (e *endpoint) status() Status {
	s := e.snapshotStatus()
	if e.digests != nil {
		d := e.digests.Stats()
		s.DigestCache = &d
	}
	return s
}

func (e *endpoint) snapshotStatus() Status {
	if e.image != nil {
		return e.image.status(e)
	}
	if e.speech != nil {
		return e.speech.status(e)
	}
	s := Status{DeviceBudget: e.account.Status(), Backend: e.backend, Quant: e.quant, Resident: e.resident, Devices: e.deviceNames, Split: e.splitWeights, SplitMode: e.splitMode, OffloadLayers: e.offloadLayers, Placement: e.placement,
		Context: e.window, BatchTokens: e.batchTokens, Batch: e.batch && e.offloadLayers == 0, Capabilities: e.caps, Policy: e.policy}
	// Copy the shared estimate: status readers get a snapshot they may modify
	// without changing later /healthz or /metrics output.
	if e.kv != nil {
		kv := *e.kv
		s.KV = &kv
	}
	if e.admission != nil {
		s.Parallel, s.Active, s.Queue, s.Waiting = e.admission.Parallel(), e.admission.Active(), e.admission.Queue(), e.admission.Waiting()
		s.Admission = e.admission.Stats()
	}
	if e.remote != nil {
		e.remote.fill(&s)
		return s
	}
	if e.toolStats != nil {
		ts := e.toolStats()
		s.ToolStats = &ts
	}
	if e.batchStats != nil {
		s.BatchStats = e.batchStats()
	}
	if e.prefixes != nil {
		s.PrefixCache = e.prefixes.PrefixStats()
	}
	if e.tier != nil {
		s.KVOffload = e.tier.Stats()
	}
	if e.sessions != nil {
		limit, entries, ttl := e.sessions.Stats()
		s.SessionLimit, s.Sessions, s.IdleTTL = limit, entries, ttl.String()
	}
	s.CacheAdmin = e.cacheAdminStats()
	e.adapterMu.Lock()
	for _, a := range e.adapters {
		s.Adapters = append(s.Adapters, AdapterStatus{AdapterInfo: a.info, Requests: a.requests, Failures: a.failures, LoadFailed: a.info.State == "failed"})
	}
	e.adapterMu.Unlock()
	slices.SortFunc(s.Adapters, func(a, b AdapterStatus) int { return strings.Compare(a.Name, b.Name) })
	return s
}

func (e *endpoint) check(msgs []contracts.Message, opt contracts.ChatOptions, stream, session bool) error {
	if e.policy.MaxOutputTokens > 0 && opt.MaxTokens > e.policy.MaxOutputTokens {
		return fmt.Errorf("%w: max_tokens exceeds %d", ErrPolicy, e.policy.MaxOutputTokens)
	}
	if opt.Adapter != "" {
		if !e.caps.LoRA {
			return fmt.Errorf("%w: LoRA adapters", ErrUnsupported)
		}
		a := e.adapters[opt.Adapter]
		if a == nil {
			return fmt.Errorf("%w: unknown LoRA adapter %q", ErrUnsupported, opt.Adapter)
		}
		if a.info.State != "loaded" {
			return fmt.Errorf("%w: LoRA adapter %q unavailable: %s", ErrUnsupported, opt.Adapter, a.info.Error)
		}
		scale := float64(opt.AdapterScale)
		if math.IsNaN(scale) || math.IsInf(scale, 0) || scale < 0 || scale > maxAdapterScale {
			return fmt.Errorf("adapter scale must be finite and between 0 and %d", maxAdapterScale)
		}
	} else if opt.AdapterScale != 0 {
		return errors.New("adapter scale requires an adapter name")
	}
	if session && !e.caps.SessionCache {
		return fmt.Errorf("%w: session caching disabled", ErrUnsupported)
	}
	if stream && !e.caps.Streaming {
		return fmt.Errorf("%w: streaming", ErrUnsupported)
	}
	if opt.EnableThinking {
		if e.policy.DisableThinking {
			return fmt.Errorf("%w: thinking disabled", ErrPolicy)
		}
		if !e.caps.Thinking {
			return fmt.Errorf("%w: thinking", ErrUnsupported)
		}
	}
	tools := len(opt.Tools) > 0
	for _, msg := range msgs {
		if msg.Role == "tool" || len(msg.ToolCalls) > 0 {
			tools = true
		}
		for _, b := range msg.Blocks {
			if b.Type == contracts.BlockToolUse || b.Type == contracts.BlockToolResult {
				tools = true
			}
		}
	}
	if tools {
		if e.policy.DisableTools {
			return fmt.Errorf("%w: tools disabled", ErrPolicy)
		}
		if !e.caps.Tools {
			return fmt.Errorf("%w: tools", ErrUnsupported)
		}
	}
	if media.HasImages(msgs) {
		if !e.caps.Vision {
			return fmt.Errorf("%w: image input requires a vision projector (mmproj)", ErrUnsupported)
		}
		// Bound placement, sources and sizes before admission. Remote URLs
		// are still fetched later by the trusted native path.
		if _, err := media.Check(msgs, media.DefaultPolicy()); err != nil {
			return err
		}
	}
	if media.HasAudio(msgs) {
		if !e.caps.Audio {
			return fmt.Errorf("%w: audio input requires an audio projector (mmproj)", ErrUnsupported)
		}
		if media.HasImages(msgs) {
			return fmt.Errorf("%w: images and audio cannot be combined", ErrUnsupported)
		}
		if _, err := media.Check(msgs, media.DefaultPolicy()); err != nil {
			return err
		}
	}
	return nil
}

// run is the sole admission point. Validate before reserving a slot or
// evicting another session. A failed or canceled generation invalidates KV.
func (e *endpoint) run(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error, s contracts.SessionRequest) (result contracts.Result, err error) {
	if e.image != nil {
		return contracts.Result{}, fmt.Errorf("%w: image model cannot serve chat", ErrUnsupported)
	}
	if e.speech != nil {
		return contracts.Result{}, fmt.Errorf("%w: speech model cannot serve chat", ErrUnsupported)
	}
	if e.caps.EmbeddingOnly {
		return contracts.Result{}, fmt.Errorf("%w: model %q serves embeddings only", ErrUnsupported, e.spec.ID)
	}
	ctx, trace := observe.Start(ctx)
	ctx = withRequestLog(ctx, trace.ID())
	trace.Priority(opt.Priority)
	if !opt.Identity.IsZero() {
		trace.IdentitySeen()
	}
	trace.Prompt(promptFingerprint(msgs, opt))
	defer func() {
		outcome := "ok"
		switch {
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			outcome = "canceled"
		case errors.Is(err, ErrWorker):
			outcome = "error" // the request failed, it was not turned away
		case errors.Is(err, scheduler.ErrBusy):
			outcome = "busy"
		case err != nil:
			outcome = "error"
		}
		sample := trace.Finish(outcome, result.CachedTokens, result.CacheWriteTokens)
		sample.Model, sample.Backend = e.spec.ID, e.backend
		sample.Truncated = result.TruncatedTokens
		e.observations.Record(ctx, sample)
		logRequest(ctx, "chat", sample, err)
	}()
	if err := ctx.Err(); err != nil {
		return contracts.Result{}, err
	}
	if a := e.adapter(opt.Adapter); a != nil {
		e.adapterMu.Lock()
		a.requests++
		e.adapterMu.Unlock()
		defer func() {
			if err != nil {
				e.adapterMu.Lock()
				a.failures++
				e.adapterMu.Unlock()
			}
		}()
	}
	if opt.FitContext && opt.MaxTokens == 0 {
		opt.MaxTokens = e.policy.defaultOutput()
	}
	if err := e.check(msgs, opt, emit != nil || opt.OnBlock != nil, s.Key != ""); err != nil {
		return contracts.Result{}, err
	}
	trace.Queue()
	ctx = scheduler.WithPriority(ctx, opt.Priority)
	release, err := e.admission.AcquirePriority(ctx, opt.Priority)
	if err != nil {
		return contracts.Result{}, err
	}
	defer release()
	trace.Admit()
	if e.remote != nil {
		// Sessions, prefixes and KV live in the worker. The worker returns
		// the result and its timings; record the finish reason here so the
		// host trace matches the in-process path.
		result, err = e.remote.chat(ctx, trace, msgs, opt, emit, s)
		trace.FinishReason(result.FinishReason)
		return result, err
	}
	keep := false

	// KV state depends on the adapter and its scale, so cache entries carry
	// that identity as a variant. This is what stops a base entry from
	// serving an adapter request (and the reverse) with the wrong KV.
	ns := adapterNamespace(opt.Adapter, opt.AdapterScale)
	var pool *cache.Pool
	var key string
	if s.Key != "" {
		pool = e.sessions
		var state cache.State
		key, state, err = pool.TakeVariant(s.Key, s.Owner, opt.Identity, ns)
		if err != nil {
			return contracts.Result{}, err
		}
		contracts.BindSession(&opt, state)
	} else if e.prefixes != nil && cache.PrefixEnabled(opt.Prefix, opt.Identity) {
		pool = e.prefixes
		prefix, id := opt.Prefix, opt.Identity
		contracts.BindPrefix(&opt, func(ids []int, marks []cache.Breakpoint) cache.State {
			var state cache.State
			var restored bool
			key, state, restored = pool.TakePrefixRestoreVariant(prefix, id, ids, marks, ns)
			trace.Restored(restored)
			return state
		})
	}
	if pool != nil {
		defer func() {
			if key != "" {
				w := pool.Finish(key, keep, result.PromptTokens, result.CachedTokens)
				result.CacheWriteTokens, result.CacheWrite1hTokens = w.Tokens, w.OneHour
			}
		}()
	}
	if s.Key != "" {
		s.Publish(key)
	}
	contracts.BindOverflow(&opt, e.policy.ContextOverflow)
	result, err = e.generate(ctx, msgs, opt, emit)
	trace.FinishReason(result.FinishReason)
	if err == nil {
		err = ctx.Err()
	}
	keep = err == nil
	return result, err
}

// forgetIdentity revokes explicit sessions and prefix entries of one end user.
func (e *endpoint) forgetIdentity(id cache.Identity) error {
	_, err := e.forgetIdentityCount(id)
	return err
}

// forgetSession evicts an idle explicit session of owner under id.
func (e *endpoint) forgetSession(owner, key string, id cache.Identity) error {
	_, err := e.forgetSessionCount(owner, key, id)
	return err
}

// holdPrefix reports whether this instance's prefix cache keeps idle KV for
// the request's boundary, for cache-aware replica routing. known is false
// for an isolated instance: its KV lives in the worker, which this side
// cannot inspect, so the Manager falls back to its own last-replica hint.
func (e *endpoint) holdPrefix(key cache.PrefixKey, id cache.Identity, variant string) (hold cache.PrefixHold, held, known bool) {
	if e.remote != nil {
		return cache.PrefixHold{}, false, false
	}
	if e.prefixes == nil {
		return cache.PrefixHold{}, false, true
	}
	hold, held = e.prefixes.HoldVariant(key, id, variant)
	return hold, held, true
}

// forgetPrefixes invalidates automatic entries for one caller-defined scope.
func (e *endpoint) forgetPrefixes(scope string) error {
	if e.remote != nil {
		return e.remote.forget(forgetRequest{Kind: "prefixes", Scope: scope})
	}
	if e.prefixes == nil {
		return ErrUnsupported
	}
	e.prefixes.ForgetPrefixes(scope)
	return nil
}

type chatFunc func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error)

// maxAdapterScale bounds a request multiplier. Typical adapters use 0.5..2.
const maxAdapterScale = 16

type adapterState struct {
	info     backend.AdapterInfo
	requests uint64
	failures uint64
}

// adapterStates indexes the backend's load outcomes. Configured adapters that
// failed still get counters so their requests and failures stay visible.
func adapterStates(infos []backend.AdapterInfo) map[string]*adapterState {
	if len(infos) == 0 {
		return nil
	}
	out := make(map[string]*adapterState, len(infos))
	for _, info := range infos {
		out[info.Name] = &adapterState{info: info}
	}
	return out
}

// statusAdapterInfos strips request counters from a worker snapshot.
func statusAdapterInfos(list []AdapterStatus) []backend.AdapterInfo {
	if len(list) == 0 {
		return nil
	}
	out := make([]backend.AdapterInfo, len(list))
	for i, a := range list {
		out[i] = a.AdapterInfo
	}
	return out
}

// configuredAdapterStates reports adapters before a worker has loaded them.
func configuredAdapterStates(list []backend.LoRA) map[string]*adapterState {
	if len(list) == 0 {
		return nil
	}
	infos := make([]backend.AdapterInfo, len(list))
	for i, a := range list {
		infos[i] = backend.AdapterInfo{Name: a.Name, State: "loaded"}
	}
	return adapterStates(infos)
}

// adapter returns the counter entry for a configured adapter, or nil for an
// unknown or empty name. Unknown names are rejected by check and are not
// counted, so request input cannot grow the map.
func (e *endpoint) adapter(name string) *adapterState {
	if name == "" {
		return nil
	}
	return e.adapters[name]
}

// boundaryKey hashes the request boundary for replica hints. Adapter variants
// keep separate hints so one variant's miss cannot invalidate another's.
func boundaryKey(prefix cache.PrefixKey, id cache.Identity, variant string) [32]byte {
	b := cache.Boundary(prefix, id)
	if variant == "" {
		return b
	}
	return sha256.Sum256(append(b[:], variant...))
}

// adapterNamespace identifies the generation variant stored with a KV entry.
// Zero scale produces the base weights, so it shares the base partition.
func adapterNamespace(name string, scale float32) string {
	if name == "" || scale == 0 {
		return ""
	}
	return name + "@" + strconv.FormatFloat(float64(scale), 'g', -1, 32)
}

// embedFunc returns one vector per text and the encoded input token count.
type embedFunc func(context.Context, []string) (backend.Embeddings, error)

type endpoint struct {
	// bound is the topology the placement was made on; nil when the
	// provider reports no epochs (see Manager.provider).
	bound         *binding
	splitWeights  string
	splitMode     string
	placement     *PlacementStatus
	observations  *observe.Recorder
	metalPlan     metal.Plan
	kv            *KVStats
	spec          model.Spec
	prefixes      *cache.Pool
	tier          *cache.Tier
	batchStats    func() *scheduler.BatchStats
	account       *memory.Account
	adapters      map[string]*adapterState
	caps          Capabilities
	policy        Policy
	deviceNames   string
	offloadLayers int
	backend       string
	resident      bool
	quant         string
	sessions      *cache.Pool
	adapterMu     sync.Mutex
	generate      chatFunc
	toolStats     func() generation.ToolStats
	embed         embedFunc
	admission     *scheduler.Admission
	batch         bool
	batchTokens   int
	window        int
	close         func() error
	remote        *remote            // isolated instance, nil in-process
	image         *imageBackend      // diffusion instance, nil for chat
	speech        *speechBackend     // whisper transcription instance, always remote
	digests       *model.DigestCache // process-local digest cache, nil in strict mode
	admin         adminCounters      // operator cache action counters
}
