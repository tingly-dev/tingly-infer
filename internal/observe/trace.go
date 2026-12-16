// Package observe measures request wall time without recording request content.
package observe

import (
	"context"
	"sync"
	"time"
)

// Sample uses milliseconds. Optional times and rates are absent when no
// corresponding token was produced or no interval can be measured.
//
// Sample is also the per-request record of the debug ring and the value the
// context observer receives. It never carries prompt text, generated output,
// identity values, session handles or credentials: only sizes, a short digest
// prefix of the prompt and the routing, cache and admission decisions.
type Sample struct {
	// RequestID is the correlation id, either a trusted caller's
	// X-Request-Id or an opaque generated value.
	RequestID string `json:"request_id,omitempty"`
	// At is when the request entered the traced stage.
	At          time.Time `json:"at"`
	Model       string    `json:"model"`
	Backend     string    `json:"backend"`
	Outcome     string    `json:"outcome"`
	Total       float64   `json:"total_ms"`
	Queue       float64   `json:"queue_ms"`
	Prepare     float64   `json:"prepare_ms"`
	Setup       float64   `json:"backend_setup_ms,omitempty"`
	Prefill     float64   `json:"prefill_ms,omitempty"`
	PrefillRate float64   `json:"prefill_tokens_per_second,omitempty"`
	ToFirst     float64   `json:"backend_to_first_ms,omitempty"`
	TTFT        float64   `json:"ttft_ms,omitempty"`
	Visible     float64   `json:"first_text_ms,omitempty"`
	Decode      float64   `json:"decode_ms,omitempty"`
	DecodeRate  float64   `json:"decode_tokens_per_second,omitempty"`
	Prompt      int       `json:"prompt_tokens"`
	// Truncated is how many prompt tokens the context-overflow policy dropped
	// before generation. The prompt accounting above covers the sent prompt.
	Truncated int `json:"truncated_tokens,omitempty"`
	Cached    int `json:"cached_tokens"`
	Written   int `json:"cache_write_tokens"`
	Output    int `json:"output_tokens"`
	// Embedding marks an embedding request. Prompt then counts encoded input
	// tokens and Output stays zero.
	Embedding bool `json:"embedding,omitempty"`
	// Decision fields. They are bounded enumerations, counters and booleans,
	// never request content or identity values.
	//
	// HTTP is the time spent decoding, validating and authenticating the HTTP
	// request before inference; zero for native calls.
	HTTP float64 `json:"http_ms,omitempty"`
	// Load is the wall time the request waited for a cold model load.
	Load float64 `json:"load_ms,omitempty"`
	// Replica is the index of the replica that served the request; Route is
	// why it was chosen (cache_hit, least_loaded or affinity).
	Replica int    `json:"replica"`
	Route   string `json:"route,omitempty"`
	// Priority is the admitted admission priority.
	Priority int `json:"priority,omitempty"`
	// Restored marks a prefix served by restoring offloaded KV instead of
	// decoding it again.
	Restored bool `json:"prefix_restored,omitempty"`
	// Finish is the OpenAI finish reason of a successful request.
	Finish string `json:"finish_reason,omitempty"`
	// PromptBytes and PromptHash describe the prompt size and a short digest
	// prefix, so records can be correlated without recording the prompt.
	PromptBytes int    `json:"prompt_bytes,omitempty"`
	PromptHash  string `json:"prompt_hash,omitempty"`
	// Renderer names the one prompt renderer the request used: goinfer,
	// jinja, llama or raw. A request never mixes renderers, so this records
	// which family produced the prompt.
	Renderer string `json:"renderer,omitempty"`
	// Identity reports that the request carried a trusted end-user identity.
	// The identity values themselves are never recorded.
	Identity bool `json:"identity,omitempty"`
	// Image marks a diffusion request. The fields below are numbers only:
	// requested size, sampling steps, guidance scale and image count, the
	// images actually produced, and the per-stage wall times. Prompt and
	// negative-prompt text are never recorded.
	Image bool `json:"image,omitempty"`
	// Width, Height, Steps, CFG and Count describe the normalised request.
	Width  int     `json:"width,omitempty"`
	Height int     `json:"height,omitempty"`
	Steps  int     `json:"steps,omitempty"`
	CFG    float64 `json:"cfg,omitempty"`
	Count  int     `json:"count,omitempty"`
	// Images is how many images a successful request produced.
	Images int `json:"images,omitempty"`
	// Context is the time from starting the backend call to the first
	// sampling step: text conditioning and context preparation.
	Context float64 `json:"context_ms,omitempty"`
	// Sampling aggregates every sampling step, so a multi-step or multi-image
	// request stays one record.
	Sampling float64 `json:"sampling_ms,omitempty"`
	// VAE is the decode of the sampled latents into images.
	VAE float64 `json:"vae_ms,omitempty"`
	// InitImage marks an img2img request. Inpaint marks one that also supplies
	// a mask. Strength is the denoising strength of an img2img request.
	InitImage bool    `json:"init_image,omitempty"`
	Inpaint   bool    `json:"inpaint,omitempty"`
	Strength  float64 `json:"strength,omitempty"`
}

type key struct{}

func WithObserver(ctx context.Context, f func(Sample)) context.Context {
	return context.WithValue(ctx, key{}, f)
}

type Trace struct {
	prefill                                                 time.Time
	id                                                      string
	entry, decoded                                          time.Time
	start, queued, admitted, decode, first, last, visible   time.Time
	loadWait                                                time.Duration
	route                                                   string
	fresh                                                   int
	sample                                                  Sample
	tick                                                    func()
	remote                                                  *Sample
	sent                                                    time.Time
	replica, priority                                       int
	restored, identity                                      bool
	finish, promptHash                                      string
	promptBytes                                             int
	image                                                   bool
	imageWidth, imageHeight, imageSteps, imageCount, images int
	imageCFG                                                float64
	imageContext, imageSampling, imageVAE                   time.Duration
	imageInit, imageMask                                    bool
	imageStrength                                           float64
	renderer                                                string
}

type traceKey struct{}
type tickKey struct{}

// WithTick calls f on every progress step of requests started under ctx:
// each prefill chunk and each generated token. A supervised worker uses it
// to prove liveness. f must be cheap and safe for concurrent use.
func WithTick(ctx context.Context, f func()) context.Context {
	return context.WithValue(ctx, tickKey{}, f)
}

// Start anchors the generation phases of a request. It adopts the trace
// Begin created at the request entry, or creates one when the caller did not
// trace the request earlier. Calling Start again in the same context shadows
// the pending trace, so a fresh Start still begins a new request.
func Start(ctx context.Context) (context.Context, *Trace) {
	t := Pending(ctx)
	if t == nil {
		id := RequestID(ctx)
		if id == "" {
			id = NewRequestID()
		}
		t = &Trace{id: id}
	}
	t.start = time.Now()
	if t.entry.IsZero() {
		t.entry = t.start
	}
	// A batch or another group that chose one replica up front seeds each
	// item's record with that decision and its load wait.
	if seed, ok := seedFrom(ctx); ok {
		t.replica, t.route = seed.replica, seed.route
		if seed.load > t.loadWait {
			t.loadWait = seed.load
		}
	}
	ctx = context.WithValue(ctx, traceKey{}, t)
	// Shadow the pending value so a later Start and Begin in this subtree do
	// not adopt the same record.
	ctx = context.WithValue(ctx, pendingKey{}, (*Trace)(nil))
	t.tick, _ = ctx.Value(tickKey{}).(func())
	return ctx, t
}

// ID returns the request correlation id, or "" for a nil trace.
func (t *Trace) ID() string {
	if t == nil {
		return ""
	}
	return t.id
}

// EntryTime returns when the request entered the traced stage.
func (t *Trace) EntryTime() time.Time {
	if t == nil {
		return time.Time{}
	}
	return t.entry
}

// Decoded marks the end of HTTP decoding, validation and authentication.
func (t *Trace) Decoded() {
	if t != nil {
		t.decoded = time.Now()
	}
}

// LoadWait adds time the request spent waiting for a cold model load.
func (t *Trace) LoadWait(d time.Duration) {
	if t != nil && d > 0 {
		t.loadWait += d
	}
}

// Route records the replica that served the request and why it was chosen.
func (t *Trace) Route(replica int, reason string) {
	if t != nil {
		t.replica, t.route = replica, reason
	}
}

// Priority records the admitted priority.
func (t *Trace) Priority(p int) {
	if t != nil {
		t.priority = p
	}
}

// Restored marks a prefix served by restoring offloaded KV.
func (t *Trace) Restored(restored bool) {
	if t != nil && restored {
		t.restored = true
	}
}

// FinishReason records the OpenAI finish reason once generation returned.
func (t *Trace) FinishReason(reason string) {
	if t != nil {
		t.finish = reason
	}
}

// Prompt records the prompt size and a short digest prefix. The prompt text
// itself never reaches the trace.
func (t *Trace) Prompt(bytes int, hash string) {
	if t != nil {
		t.promptBytes, t.promptHash = bytes, hash
	}
}

// Renderer records which prompt renderer produced the request: goinfer,
// jinja, llama or raw. It is one value per request because the prompt is
// rendered once, by one renderer.
func (t *Trace) Renderer(name string) {
	if t != nil {
		t.renderer = name
	}
}

// IdentitySeen records that the request carried a trusted end-user identity
// without storing any identity value.
func (t *Trace) IdentitySeen() {
	if t != nil {
		t.identity = true
	}
}

// Image marks the trace as a diffusion request and records the normalised
// width, height, sampling steps, image count and guidance scale. It takes
// numbers only; prompt text never reaches the trace. A zero argument keeps
// the value already recorded, so the model defaults filled at the Manager
// entry survive a request rejected before normalisation.
func (t *Trace) Image(width, height, steps, count int, cfg float64) {
	if t == nil {
		return
	}
	t.image = true
	if width > 0 {
		t.imageWidth = width
	}
	if height > 0 {
		t.imageHeight = height
	}
	if steps > 0 {
		t.imageSteps = steps
	}
	if count > 0 {
		t.imageCount = count
	}
	if cfg > 0 {
		t.imageCFG = cfg
	}
}

// ImageInput records whether an image request starts from an init image and
// a mask, plus its denoising strength. It takes flags and one number; image
// bytes never reach the trace.
func (t *Trace) ImageInput(init, mask bool, strength float64) {
	if t == nil {
		return
	}
	if init {
		t.imageInit = true
	}
	if mask {
		t.imageMask = true
	}
	if strength > 0 {
		t.imageStrength = strength
	}
}

// ImageStages records the per-stage wall times of an image request. Sampling
// is the aggregate of every step, so one request stays one record.
func (t *Trace) ImageStages(context, sampling, vae time.Duration) {
	if t == nil {
		return
	}
	if context > 0 {
		t.imageContext = context
	}
	if sampling > 0 {
		t.imageSampling = sampling
	}
	if vae > 0 {
		t.imageVAE = vae
	}
}

// ImageOutput records how many images the request produced.
func (t *Trace) ImageOutput(n int) {
	if t != nil {
		t.images = n
	}
}

// Step marks backend progress that produces no token, such as a prefill chunk.
func (t *Trace) Step() {
	if t != nil && t.tick != nil {
		t.tick()
	}
}

// Remote adopts the backend timings measured by a worker process that
// received the request at sent. Finish keeps the local total and queue wait
// and shifts the worker's times onto the local timeline.
func (t *Trace) Remote(s Sample, sent time.Time) {
	if t != nil {
		t.remote, t.sent = &s, sent
	}
}
func From(ctx context.Context) *Trace { t, _ := ctx.Value(traceKey{}).(*Trace); return t }
func (t *Trace) StartPrefill(fresh int) {
	if t == nil {
		return
	}
	t.prefill = time.Now()
	t.fresh = fresh
	t.sample.Setup = ms(t.prefill.Sub(t.decode))
	t.Step()
}
func (t *Trace) FirstLogits() {
	if t == nil {
		return
	}
	d := time.Since(t.prefill)
	if d > 0 {
		t.sample.Prefill = ms(d)
		t.sample.PrefillRate = float64(t.fresh) / d.Seconds()
	}
}
func (t *Trace) Queue() { t.queued = time.Now() }
func (t *Trace) Admit() { t.admitted = time.Now() }
func (t *Trace) Begin(prompt int) {
	if t != nil {
		t.decode = time.Now()
		t.sample.Prompt = prompt
	}
}

// Inputs records the encoded input token count once a request has tokenized
// its texts. Embeddings have no first-token or decode phase.
func (t *Trace) Inputs(n int) {
	if t != nil {
		t.sample.Prompt = n
	}
}
func (t *Trace) Token() {
	if t == nil {
		return
	}
	t.last = time.Now()
	if t.first.IsZero() {
		t.first = t.last
	}
	t.sample.Output++
	t.Step()
}
func (t *Trace) Text() {
	if t != nil && t.visible.IsZero() {
		t.visible = time.Now()
	}
}
func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

func (t *Trace) Finish(outcome string, cached, written int) Sample {
	now := time.Now()
	s := t.sample
	s.Outcome = outcome
	s.Cached, s.Written = cached, written
	// A pending trace that never reached generation is finished from its
	// entry time, so a rejected or cancelled request still gets a total.
	start := t.start
	if start.IsZero() {
		start = t.entry
	}
	if !start.IsZero() {
		s.Total = ms(now.Sub(start))
	}
	if !t.queued.IsZero() {
		end := t.admitted
		if end.IsZero() {
			end = now
		}
		s.Queue = ms(end.Sub(t.queued))
	}
	if !t.decode.IsZero() {
		s.Prepare = ms(t.decode.Sub(t.start)) - s.Queue
	}
	if !t.visible.IsZero() {
		s.Visible = ms(t.visible.Sub(t.start))
	}
	if !t.first.IsZero() {
		s.TTFT = ms(t.first.Sub(t.start))
		s.ToFirst = ms(t.first.Sub(t.decode))
		d := t.last.Sub(t.first)
		if d > 0 && s.Output > 1 {
			s.Decode = ms(d)
			s.DecodeRate = float64(s.Output-1) / d.Seconds()
		}
	}
	if r := t.remote; r != nil {
		off := ms(t.sent.Sub(t.start))
		s.Prepare = max(0, off-s.Queue) + r.Prepare
		s.Setup, s.Prefill, s.PrefillRate, s.ToFirst = r.Setup, r.Prefill, r.PrefillRate, r.ToFirst
		s.Decode, s.DecodeRate, s.Prompt, s.Output = r.Decode, r.DecodeRate, r.Prompt, r.Output
		s.TTFT, s.Visible = 0, 0
		if r.TTFT > 0 {
			s.TTFT = off + r.TTFT
		}
		if r.Visible > 0 {
			s.Visible = off + r.Visible
		}
	}
	// Entry- and routing-level fields are measured on this side, so they are
	// applied after the worker timings and never overwritten by them.
	s.RequestID = t.id
	s.At = t.entry
	if s.At.IsZero() {
		s.At = t.start
	}
	if !t.decoded.IsZero() && !t.entry.IsZero() {
		s.HTTP = ms(t.decoded.Sub(t.entry))
	}
	s.Load = ms(t.loadWait)
	s.Replica = t.replica
	s.Route = t.route
	s.Priority = t.priority
	s.Restored = t.restored
	s.Finish = t.finish
	s.Renderer = t.renderer
	if r := t.remote; r != nil {
		// The worker may know a restore the host cannot see, and its finish
		// reason is authoritative when the host has none.
		s.Restored = s.Restored || r.Restored
		if s.Finish == "" {
			s.Finish = r.Finish
		}
		// Prompt rendering happens where the model is loaded.
		if r.Renderer != "" {
			s.Renderer = r.Renderer
		}
	}
	s.PromptBytes = t.promptBytes
	s.PromptHash = t.promptHash
	s.Identity = t.identity
	if t.image {
		s.Image = true
		s.Width, s.Height = t.imageWidth, t.imageHeight
		s.Steps, s.CFG, s.Count = t.imageSteps, t.imageCFG, t.imageCount
		s.Images = t.images
		s.Context = ms(t.imageContext)
		s.Sampling = ms(t.imageSampling)
		s.VAE = ms(t.imageVAE)
		s.InitImage, s.Inpaint, s.Strength = t.imageInit, t.imageMask, t.imageStrength
	}
	return s
}

// Emit publishes a finished sample to the process-wide debug ring and the
// context observer. A nil or disabled ring is a nil load. Recorder.Record
// uses it for text, embedding and batch requests; the image path calls it
// directly because its counters live on the replica instead.
func Emit(ctx context.Context, s Sample) {
	if ring := CurrentRing(); ring != nil {
		ring.Add(s)
	}
	if f, _ := ctx.Value(key{}).(func(Sample)); f != nil {
		f(s)
	}
}

// Metrics is cumulative for one loaded endpoint. Token totals cover successful
// requests only. Individual samples also include partial failed generations.
type Metrics struct {
	FirstTokens  uint64  `json:"requests_with_first_token"`
	TTFT         float64 `json:"ttft_ms_sum"`
	DecodeTokens uint64  `json:"decode_tokens"`
	Decode       float64 `json:"decode_ms_sum"`
	Requests     uint64  `json:"requests"`
	Failed       uint64  `json:"failed"`
	Busy         uint64  `json:"busy"`
	Canceled     uint64  `json:"canceled"`
	Prompt       uint64  `json:"prompt_tokens"`
	Cached       uint64  `json:"cached_tokens"`
	Written      uint64  `json:"cache_write_tokens"`
	Output       uint64  `json:"output_tokens"`
	Total        float64 `json:"total_ms"`
	Queue        float64 `json:"queue_ms"`
	// TruncatedRequests and TruncatedTokens cover successful requests whose
	// prompt the truncate overflow policy shortened.
	TruncatedRequests uint64 `json:"truncated_requests"`
	TruncatedTokens   uint64 `json:"truncated_tokens"`
	// Embedding requests are also counted in Requests above. These totals make
	// the embedding share visible without parsing request kinds.
	EmbeddingRequests uint64 `json:"embedding_requests"`
	EmbeddingTokens   uint64 `json:"embedding_tokens"`
	EmbeddingFailed   uint64 `json:"embedding_failed"`
	EmbeddingBusy     uint64 `json:"embedding_busy"`
	EmbeddingCanceled uint64 `json:"embedding_canceled"`
}

// Distributions are per-endpoint request histograms in Prometheus base units.
// Queue wait and duration cover every request, like the Metrics totals. Time
// to first token, decode rate and token counts cover successful requests.
type Distributions struct {
	QueueWait        Histogram // seconds
	Duration         Histogram // seconds
	HTTP             Histogram // seconds before inference
	LoadWait         Histogram // seconds waiting for a cold load
	TTFT             Histogram // seconds
	DecodeRate       Histogram // tokens per second
	PromptTokens     Histogram
	CompletionTokens Histogram
}

var (
	latencyBuckets = []float64{.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60}
	durationBucket = []float64{.01, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600}
	rateBuckets    = []float64{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}
	tokenBuckets   = []float64{16, 64, 256, 1024, 4096, 16384, 65536, 262144}
)

func newDistributions() Distributions {
	return Distributions{
		QueueWait: newHistogram(latencyBuckets...), Duration: newHistogram(durationBucket...),
		HTTP: newHistogram(latencyBuckets...), LoadWait: newHistogram(durationBucket...),
		TTFT: newHistogram(latencyBuckets...), DecodeRate: newHistogram(rateBuckets...),
		PromptTokens: newHistogram(tokenBuckets...), CompletionTokens: newHistogram(tokenBuckets...),
	}
}

func (d Distributions) clone() Distributions {
	return Distributions{
		QueueWait: d.QueueWait.clone(), Duration: d.Duration.clone(),
		HTTP: d.HTTP.clone(), LoadWait: d.LoadWait.clone(),
		TTFT: d.TTFT.clone(), DecodeRate: d.DecodeRate.clone(),
		PromptTokens: d.PromptTokens.clone(), CompletionTokens: d.CompletionTokens.clone(),
	}
}

// Recorder accumulates samples. A nil Recorder only forwards samples to the
// context observer and reports zero totals.
type Recorder struct {
	mu     sync.Mutex
	totals Metrics
	dist   *Distributions
}

func (r *Recorder) Record(ctx context.Context, s Sample) {
	if r != nil {
		r.record(s)
	}
	// The debug ring is process-wide and optional; the counters above are
	// always kept. A disabled ring is a nil load.
	Emit(ctx, s)
}

func (r *Recorder) record(s Sample) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.dist == nil {
		d := newDistributions()
		r.dist = &d
	}
	d := r.dist
	d.QueueWait.observe(s.Queue / 1000)
	d.Duration.observe(s.Total / 1000)
	d.HTTP.observe(s.HTTP / 1000)
	d.LoadWait.observe(s.Load / 1000)
	if s.Outcome == "ok" {
		d.PromptTokens.observe(float64(s.Prompt))
		// Embedding requests produce no tokens; a zero here would dilute the
		// completion-token distribution of a model serving both kinds.
		if !s.Embedding {
			d.CompletionTokens.observe(float64(s.Output))
		}
		if s.Output > 0 {
			d.TTFT.observe(s.TTFT / 1000)
		}
		if s.DecodeRate > 0 {
			d.DecodeRate.observe(s.DecodeRate)
		}
	}
	m := &r.totals
	m.Requests++
	m.Total += s.Total
	m.Queue += s.Queue
	if s.Embedding {
		m.EmbeddingRequests++
		switch {
		case s.Outcome == "ok":
			m.EmbeddingTokens += uint64(s.Prompt)
		case s.Outcome == "busy":
			m.EmbeddingBusy++
		case s.Outcome == "canceled":
			m.EmbeddingCanceled++
		default:
			m.EmbeddingFailed++
		}
	}
	if s.Outcome == "ok" {
		m.Prompt += uint64(s.Prompt)
		m.Cached += uint64(s.Cached)
		m.Written += uint64(s.Written)
		m.Output += uint64(s.Output)
		if s.Truncated > 0 {
			m.TruncatedRequests++
			m.TruncatedTokens += uint64(s.Truncated)
		}
		if s.Output > 0 {
			m.FirstTokens++
			m.TTFT += s.TTFT
		}
		if s.Output > 1 && s.Decode > 0 {
			m.DecodeTokens += uint64(s.Output - 1)
			m.Decode += s.Decode
		}
	} else {
		m.Failed++
		switch s.Outcome {
		case "busy":
			m.Busy++
		case "canceled":
			m.Canceled++
		}
	}
}

func (r *Recorder) Snapshot() Metrics {
	if r == nil {
		return Metrics{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.totals
}

// Distributions returns a copy of the request histograms.
func (r *Recorder) Distributions() Distributions {
	if r == nil {
		return newDistributions()
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.dist == nil {
		return newDistributions()
	}
	return r.dist.clone()
}
