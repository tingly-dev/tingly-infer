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
}

type traceKey struct{}

func Start(ctx context.Context) (context.Context, *Trace) {
	t := &Trace{start: time.Now()}
	return context.WithValue(ctx, traceKey{}, t), t
}
func From(ctx context.Context) *Trace { t, _ := ctx.Value(traceKey{}).(*Trace); return t }
func (t *Trace) StartPrefill(fresh int) {
	if t == nil {
		return
	}
	t.prefill = time.Now()
	t.fresh = fresh
	t.sample.Setup = ms(t.prefill.Sub(t.decode))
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
func (t *Trace) Token() {
	if t == nil {
		return
	}
	t.last = time.Now()
	if t.first.IsZero() {
		t.first = t.last
	}
	t.sample.Output++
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
}

type Recorder struct {
	mu     sync.Mutex
	totals Metrics
}

func (r *Recorder) Record(ctx context.Context, s Sample) {
	r.mu.Lock()
	m := &r.totals
	m.Requests++
	m.Total += s.Total
	m.Queue += s.Queue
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
	r.mu.Unlock()
	if f, _ := ctx.Value(key{}).(func(Sample)); f != nil {
		f(s)
	}
}
func (r *Recorder) Snapshot() Metrics { r.mu.Lock(); defer r.mu.Unlock(); return r.totals }
