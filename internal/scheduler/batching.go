package scheduler

import (
	"cmp"
	"context"
	"slices"
	"sync/atomic"
	"time"
)

// stepExecutor runs serially. Each returned row must remain valid while the
// caller samples independently of subsequent steps. Empty inputs retire a lane.
// Executors only need logits for steps whose Final method reports true.
type stepExecutor[T any] interface {
	Execute([]*Step[T]) error
	Close()
}

// Step is one lane's work in the next batch. Tokens holds only the chunk the
// scheduler selected for this execution; Pos is the absolute position of its
// first token.
type Step[T any] struct {
	Lane, Pos int
	Tokens    []T
	Logits    []float32
	rest      []T
	ctx       context.Context
	priority  int
	seq       uint64
	done      chan error
}

// Final reports whether this chunk completes the caller's submission.
func (s *Step[T]) Final() bool { return len(s.rest) == 0 }

type BatchStats struct {
	Calls      uint64 `json:"calls"`
	Combined   uint64 `json:"combined"`
	Tokens     uint64 `json:"tokens"`
	Deferred   uint64 `json:"deferred"`
	Aborted    uint64 `json:"aborted"`
	StepTokens int    `json:"step_tokens"`
}

// Batcher owns lane assignment and composes every native step. Each step
// carries at most budget tokens: retirements and single-token decodes first,
// then prefill chunks by strict priority, sharing what remains max-min fairly
// among submissions of the same priority.
type Batcher[T any] struct {
	executor stepExecutor[T]
	lanes    chan int
	pending  chan *Step[T]
	stopped  chan struct{}
	budget   int
	seq      uint64

	calls, combined, tokens, deferred, aborted atomic.Uint64
}

// NewBatcher clamps budget to at least one token per lane.
func NewBatcher[T any](n, budget int, executor stepExecutor[T]) *Batcher[T] {
	b := &Batcher[T]{executor: executor, lanes: make(chan int, n), pending: make(chan *Step[T], n), stopped: make(chan struct{}), budget: max(budget, n)}
	for i := range n {
		b.lanes <- i
	}
	go b.run()
	return b
}

func (b *Batcher[T]) Stats() *BatchStats {
	return &BatchStats{Calls: b.calls.Load(), Combined: b.combined.Load(), Tokens: b.tokens.Load(),
		Deferred: b.deferred.Load(), Aborted: b.aborted.Load(), StepTokens: b.budget}
}

// Admission bounds active requests to the number of lanes. Never return a
// lane while native code could still be reading the request's input.
func (b *Batcher[T]) Acquire() *Step[T] {
	return &Step[T]{Lane: <-b.lanes, done: make(chan error, 1)}
}

// Submit returns the logits after the last of ids. The scheduler may split
// ids across steps. A canceled submission stops at the next step boundary;
// tokens already decoded stay in the lane until Release clears it.
func (b *Batcher[T]) Submit(ctx context.Context, s *Step[T], ids []T) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(ids) == 0 {
		return nil, nil
	}
	s.rest, s.ctx, s.priority = ids, ctx, PriorityFrom(ctx)
	b.pending <- s
	err := <-s.done
	return s.Logits, err
}

// Release clears the lane's sequence before another request can reuse it.
func (b *Batcher[T]) Release(s *Step[T]) {
	s.rest, s.ctx = nil, context.Background()
	b.pending <- s
	<-s.done
	b.lanes <- s.Lane
}

func (b *Batcher[T]) run() {
	defer close(b.stopped)
	defer b.executor.Close()
	var ready []*Step[T]
	open := true
	receive := func(s *Step[T], ok bool) {
		if !ok {
			open = false
			return
		}
		b.seq++
		s.seq = b.seq
		ready = append(ready, s)
	}
	for open || len(ready) > 0 {
		if len(ready) == 0 {
			s, ok := <-b.pending
			receive(s, ok)
			continue
		}
	drain:
		for open {
			select {
			case s, ok := <-b.pending:
				receive(s, ok)
			default:
				break drain
			}
		}
		// Wait briefly for lanes that are sampling so they share this step.
		active := cap(b.lanes) - len(b.lanes)
		if open && len(ready) < active && slices.ContainsFunc(ready, func(s *Step[T]) bool { return len(s.rest) > 0 }) {
			timer := time.NewTimer(250 * time.Microsecond)
		collect:
			for open && len(ready) < active {
				select {
				case s, ok := <-b.pending:
					receive(s, ok)
				case <-timer.C:
					break collect
				}
			}
			timer.Stop()
		}
		ready = slices.DeleteFunc(ready, func(s *Step[T]) bool {
			if len(s.rest) == 0 || s.ctx.Err() == nil {
				return false
			}
			b.aborted.Add(1)
			s.done <- s.ctx.Err()
			return true
		})
		if len(ready) == 0 {
			continue
		}
		steps := b.compose(ready)
		width, n := 0, 0
		for _, s := range steps {
			if len(s.Tokens) > 0 {
				width++
				n += len(s.Tokens)
			}
		}
		err := b.executor.Execute(steps)
		if width > 0 && err == nil {
			b.calls.Add(1)
			b.tokens.Add(uint64(n))
			if width > 1 {
				b.combined.Add(1)
			}
		}
		for _, s := range steps {
			s.Pos += len(s.Tokens)
			s.Tokens = nil
			if err != nil || s.Final() {
				ready = slices.DeleteFunc(ready, func(r *Step[T]) bool { return r == s })
				s.done <- err
			}
		}
	}
}

// compose assigns each ready step its chunk for the next execution.
func (b *Batcher[T]) compose(ready []*Step[T]) []*Step[T] {
	var steps, decode, prefill []*Step[T]
	left := b.budget
	for _, s := range ready {
		switch {
		case len(s.rest) == 0:
			steps = append(steps, s)
		case len(s.rest) == 1 && s.Pos > 0:
			s.Tokens, s.rest = s.rest, nil
			left--
			decode = append(decode, s)
		default:
			prefill = append(prefill, s)
		}
	}
	steps = append(steps, decode...)
	slices.SortFunc(prefill, func(x, y *Step[T]) int {
		if c := cmp.Compare(y.priority, x.priority); c != 0 {
			return c
		}
		if c := cmp.Compare(len(x.rest), len(y.rest)); c != 0 {
			return c
		}
		return cmp.Compare(x.seq, y.seq)
	})
	cut := false
	for len(prefill) > 0 {
		level := 1
		for level < len(prefill) && prefill[level].priority == prefill[0].priority {
			level++
		}
		// Max-min fair share: shorter demands finish, the rest split evenly.
		for i, s := range prefill[:level] {
			take := min(len(s.rest), left/(level-i))
			left -= take
			if take < len(s.rest) {
				cut = true
			}
			if take > 0 {
				s.Tokens, s.rest = s.rest[:take], s.rest[take:]
				steps = append(steps, s)
			}
		}
		prefill = prefill[level:]
	}
	if cut {
		b.deferred.Add(1)
	}
	return steps
}

// The endpoint drains all request callbacks before shutdown.
func (b *Batcher[T]) Close() { close(b.pending); <-b.stopped }
