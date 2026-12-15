// Package observe measures request wall time without recording request content.
package observe

import (
	"context"
	"sync"
	"time"
)

// Sample uses milliseconds. Optional times and rates are absent when no
// corresponding token was produced or no interval can be measured.
type Sample struct {
	Model       string  `json:"model"`
	Backend     string  `json:"backend"`
	Outcome     string  `json:"outcome"`
	Total       float64 `json:"total_ms"`
	Queue       float64 `json:"queue_ms"`
	Prepare     float64 `json:"prepare_ms"`
	Setup       float64 `json:"backend_setup_ms,omitempty"`
	Prefill     float64 `json:"prefill_ms,omitempty"`
	PrefillRate float64 `json:"prefill_tokens_per_second,omitempty"`
	ToFirst     float64 `json:"backend_to_first_ms,omitempty"`
	TTFT        float64 `json:"ttft_ms,omitempty"`
	Visible     float64 `json:"first_text_ms,omitempty"`
	Decode      float64 `json:"decode_ms,omitempty"`
	DecodeRate  float64 `json:"decode_tokens_per_second,omitempty"`
	Prompt      int     `json:"prompt_tokens"`
	Cached      int     `json:"cached_tokens"`
	Written     int     `json:"cache_write_tokens"`
	Output      int     `json:"output_tokens"`
	// Embedding marks an embedding request. Prompt then counts encoded input
	// tokens and Output stays zero.
	Embedding bool `json:"embedding,omitempty"`
}

type key struct{}

func WithObserver(ctx context.Context, f func(Sample)) context.Context {
	return context.WithValue(ctx, key{}, f)
}

type Trace struct {
	prefill                                               time.Time
	fresh                                                 int
	start, queued, admitted, decode, first, last, visible time.Time
	sample                                                Sample
	tick                                                  func()
	remote                                                *Sample
	sent                                                  time.Time
}

type traceKey struct{}
type tickKey struct{}

// WithTick calls f on every progress step of requests started under ctx:
// each prefill chunk and each generated token. A supervised worker uses it
// to prove liveness. f must be cheap and safe for concurrent use.
func WithTick(ctx context.Context, f func()) context.Context {
	return context.WithValue(ctx, tickKey{}, f)
}

func Start(ctx context.Context) (context.Context, *Trace) {
	t := &Trace{start: time.Now()}
	t.tick, _ = ctx.Value(tickKey{}).(func())
	return context.WithValue(ctx, traceKey{}, t), t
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
	s.Total = ms(now.Sub(t.start))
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
	return s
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
		TTFT: newHistogram(latencyBuckets...), DecodeRate: newHistogram(rateBuckets...),
		PromptTokens: newHistogram(tokenBuckets...), CompletionTokens: newHistogram(tokenBuckets...),
	}
}

func (d Distributions) clone() Distributions {
	return Distributions{d.QueueWait.clone(), d.Duration.clone(), d.TTFT.clone(), d.DecodeRate.clone(), d.PromptTokens.clone(), d.CompletionTokens.clone()}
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
	if f, _ := ctx.Value(key{}).(func(Sample)); f != nil {
		f(s)
	}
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
