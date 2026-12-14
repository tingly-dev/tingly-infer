package scheduler

import (
	"context"
	"sync/atomic"
	"time"
)

// stepExecutor runs serially. Each returned row must remain valid while the
// caller samples independently of subsequent steps. Empty inputs retire a lane.
type stepExecutor[T any] interface {
	Execute([]*Step[T]) error
	Close()
}

type Step[T any] struct {
	Lane, Pos int
	Tokens    []T
	Logits    []float32
	done      chan error
}

type BatchStats struct {
	Calls    uint64 `json:"calls"`
	Combined uint64 `json:"combined"`
}

type Batcher[T any] struct {
	executor        stepExecutor[T]
	lanes           chan int
	pending         chan *Step[T]
	stopped         chan struct{}
	calls, combined atomic.Uint64
}

func NewBatcher[T any](n int, executor stepExecutor[T]) *Batcher[T] {
	b := &Batcher[T]{executor: executor, lanes: make(chan int, n), pending: make(chan *Step[T], n), stopped: make(chan struct{})}
	for i := range n {
		b.lanes <- i
	}
	go b.run()
	return b
}

func (b *Batcher[T]) Stats() *BatchStats {
	combined := b.combined.Load()
	return &BatchStats{Calls: b.calls.Load(), Combined: combined}
}

// Admission bounds active requests to the number of lanes. Never return a
// lane while native code could still be reading the request's input.
func (b *Batcher[T]) Acquire() *Step[T] {
	return &Step[T]{Lane: <-b.lanes, done: make(chan error, 1)}
}

func (b *Batcher[T]) Submit(ctx context.Context, s *Step[T], ids []T) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.Tokens = ids
	b.pending <- s
	err := <-s.done
	s.Pos += len(ids)
	return s.Logits, err
}

func (b *Batcher[T]) Release(s *Step[T]) {
	b.Submit(context.Background(), s, nil)
	b.lanes <- s.Lane
}

func (b *Batcher[T]) run() {
	defer close(b.stopped)
	defer b.executor.Close()
	for first := range b.pending {
		steps := []*Step[T]{first}
		active := cap(b.lanes) - len(b.lanes)
		if active > 1 && len(first.Tokens) > 0 {
			timer := time.NewTimer(250 * time.Microsecond)
		collect:
			for len(steps) < active {
				select {
				case next := <-b.pending:
					steps = append(steps, next)
				case <-timer.C:
					break collect
				}
			}
			timer.Stop()
		}
		width := 0
		for _, s := range steps {
			if len(s.Tokens) > 0 {
				width++
			}
		}
		err := b.executor.Execute(steps)
		if width > 0 && err == nil {
			b.calls.Add(1)
			if width > 1 {
				b.combined.Add(1)
			}
		}
		for _, s := range steps {
			s.done <- err
		}
	}
}

// The endpoint drains all request callbacks before shutdown.
func (b *Batcher[T]) Close() { close(b.pending); <-b.stopped }
