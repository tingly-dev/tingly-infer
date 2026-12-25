package mlxgo

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/tingly-dev/tingly-infer/mlx"
	"github.com/tingly-dev/tingly-infer/mlx/plan"
)

// ErrClosed matches use of a Model after Close.
var ErrClosed = errors.New("mlxgo: model closed")

// Options configures Open.
type Options struct {
	// Library is the process-wide mlx-c binding. It is required: opening the
	// native library is the caller's policy, and MLX allows only one.
	Library *mlx.Library
	// Plan overrides the plan derived from the model directory. It must
	// describe the same directory's weights.
	Plan *plan.Plan
	// Device selects the MLX execution device. The zero value is CPU, which is
	// where the committed parity references were captured; on Apple Silicon set
	// GPU to use Metal.
	Device mlx.Device
}

// Model is one loaded transformer with its own MLX thread, stream and KV cache.
// Prefill and Step are serialized by a mutex and executed on that thread; the
// model is stateful (the cache is the sequence), so one Model serves one
// sequence at a time.
type Model struct {
	dir    string
	p      *plan.Plan
	lib    *mlx.Library
	device mlx.Device

	// The fields below belong to the worker goroutine.
	st     *store
	g      *graph
	stream *mlx.Stream

	req  chan request
	quit chan struct{}
	done chan struct{}

	mu     sync.Mutex
	closed atomic.Bool
}

type request struct {
	prefill bool
	tokens  []int32
	out     chan result
}

type result struct {
	logits []float32
	err    error
}

// Open derives (or accepts) a plan, starts the model's locked goroutine and
// loads the weights there. It returns only after the weights are loaded, so a
// checkpoint that disagrees with the plan fails here.
func Open(dir string, opt Options) (*Model, error) {
	if opt.Library == nil {
		return nil, fmt.Errorf("mlxgo: Options.Library is required")
	}
	p := opt.Plan
	if p == nil {
		var err error
		if p, err = plan.Load(dir); err != nil {
			return nil, err
		}
	}
	if err := checkPlan(p); err != nil {
		return nil, err
	}
	m := &Model{
		dir:    dir,
		p:      p,
		lib:    opt.Library,
		device: opt.Device,
		req:    make(chan request),
		quit:   make(chan struct{}),
		done:   make(chan struct{}),
	}
	ready := make(chan error, 1)
	go m.loop(ready)
	if err := <-ready; err != nil {
		<-m.done
		return nil, err
	}
	return m, nil
}

// Plan returns the model plan Open used.
func (m *Model) Plan() *plan.Plan { return m.p }

func (m *Model) loop(ready chan<- error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	defer close(m.done)
	// teardown is safe on a partially set-up model: it skips nil fields.
	defer m.teardown()
	if err := m.setup(); err != nil {
		ready <- err
		return
	}
	ready <- nil
	for {
		select {
		case r := <-m.req:
			r.out <- m.handle(r)
		case <-m.quit:
			return
		}
	}
}

func (m *Model) setup() error {
	s, err := m.lib.NewStream(m.device)
	if err != nil {
		return fmt.Errorf("mlxgo: stream: %w", err)
	}
	m.stream = s
	st, err := openStore(m.dir)
	if err != nil {
		return err
	}
	m.st = st
	l := newLoader(m.lib, m.p, st)
	w, err := l.load()
	if err != nil {
		l.releaseAll()
		return err
	}
	g, err := newGraph(m.lib, s, m.p, w)
	if err != nil {
		w.release()
		return err
	}
	m.g = g
	return nil
}

func (m *Model) teardown() {
	if m.g != nil {
		m.g.reset()
		m.g.w.release()
	}
	if m.st != nil {
		m.st.Close()
	}
	if m.stream != nil {
		m.stream.Release()
	}
}

func (m *Model) handle(r request) result {
	if r.prefill {
		m.g.reset()
	}
	logits, err := m.g.forward(r.tokens)
	if err != nil {
		// A failed pass may have advanced some layer caches; drop the
		// sequence rather than continue from a half-updated state.
		m.g.reset()
	}
	return result{logits: logits, err: err}
}

// Prefill resets the KV cache and runs the whole prompt, returning the logits
// of its last token.
func (m *Model) Prefill(tokens []int32) ([]float32, error) {
	return m.call(request{prefill: true, tokens: append([]int32(nil), tokens...)})
}

// Step appends one token and returns the logits at that position.
func (m *Model) Step(token int32) ([]float32, error) {
	return m.call(request{tokens: []int32{token}})
}

func (m *Model) call(r request) ([]float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed.Load() {
		return nil, ErrClosed
	}
	r.out = make(chan result, 1)
	select {
	case m.req <- r:
	case <-m.quit:
		return nil, ErrClosed
	}
	select {
	case res := <-r.out:
		return res.logits, res.err
	case <-m.done:
		return nil, ErrClosed
	}
}

// Close stops the worker, releases every MLX array and stream it owns and
// waits for teardown. It is safe to call twice.
func (m *Model) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed.Swap(true) {
		return nil
	}
	close(m.quit)
	<-m.done
	return nil
}

// CheckPlan reports whether the Go graph implements p. Callers use it to
// reject an unsupported checkpoint at registration, before any native library
// is loaded; Open runs the same check.
func CheckPlan(p *plan.Plan) error { return checkPlan(p) }

// checkPlan rejects plans this graph does not implement. The plan already
// normalized the family and its features; this second gate keeps a future
// plan field from silently taking a path the graph does not model.
func checkPlan(p *plan.Plan) error {
	if p.Format != plan.Format {
		return fmt.Errorf("mlxgo: plan format %d, want %d", p.Format, plan.Format)
	}
	switch p.Architecture.Family {
	case plan.Qwen2, plan.Llama, plan.Qwen3:
	default:
		return fmt.Errorf("mlxgo: family %q has no Go graph (supported: qwen2, llama, qwen3)", p.Architecture.Family)
	}
	if p.Norm.Type != "rmsnorm" {
		return fmt.Errorf("mlxgo: norm type %q is unsupported", p.Norm.Type)
	}
	if p.Norm.PreFeedforward || p.Norm.PostFeedforward {
		return fmt.Errorf("mlxgo: extra pre/post-feedforward norms are unsupported")
	}
	if p.Attention.AttnLogitSoftcap != 0 || p.Attention.FinalLogitSoftcap != 0 {
		return fmt.Errorf("mlxgo: attention/final logit softcaps are unsupported")
	}
	if p.Attention.Scale <= 0 {
		return fmt.Errorf("mlxgo: attention scale %v must be positive", p.Attention.Scale)
	}
	if _, err := ropeFor(p); err != nil {
		return err
	}
	if p.MLP.MoE != nil || p.MLP.Act != "silu" || !p.MLP.Gated {
		return fmt.Errorf("mlxgo: mlp %+v is unsupported (dense gated silu only)", p.MLP)
	}
	if p.Dims.Layers <= 0 || len(p.Layers) != p.Dims.Layers {
		return fmt.Errorf("mlxgo: plan has %d layers for %d blocks", len(p.Layers), p.Dims.Layers)
	}
	for i, l := range p.Layers {
		if l.Index != i {
			return fmt.Errorf("mlxgo: layer %d is %+v", i, l)
		}
		if l.MLP != "dense" {
			return fmt.Errorf("mlxgo: layer %d uses a %s mlp, which this graph does not implement", i, l.MLP)
		}
		if l.Attention != "full" {
			// mlx-lm pairs sliding layers with a rotating cache; no committed
			// reference covers that path, so such a plan is refused rather than
			// run unverified.
			return fmt.Errorf("mlxgo: layer %d uses %s attention, which has no parity reference yet", i, l.Attention)
		}
	}
	if p.Attention.SlidingWindow > 0 {
		return fmt.Errorf("mlxgo: sliding window %d has no parity reference yet", p.Attention.SlidingWindow)
	}
	return nil
}
