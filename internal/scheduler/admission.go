package scheduler

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"sync"
	"time"
)

var ErrBusy = errors.New("inference busy")

type priorityKey struct{}

// WithPriority tags a request for admission and batch-step ordering. Higher
// values run first; equal priorities keep arrival order. The zero value is
// normal priority. Callers must decide who may raise it.
func WithPriority(ctx context.Context, p int) context.Context {
	if p == 0 {
		return ctx
	}
	return context.WithValue(ctx, priorityKey{}, p)
}

func PriorityFrom(ctx context.Context) int {
	p, _ := ctx.Value(priorityKey{}).(int)
	return p
}

// AdmissionStats counts requests that never reached a worker slot.
type AdmissionStats struct {
	Rejected  uint64 `json:"rejected"`  // queue full, no lower-priority waiter to displace
	Displaced uint64 `json:"displaced"` // queued request pushed out by a higher priority arrival
	TimedOut  uint64 `json:"timed_out"` // queue wait exceeded the configured timeout
}

type waiter struct {
	priority int
	seq      uint64
	// result receives nil once a releaser transfers its slot, or ErrBusy
	// after a higher-priority arrival displaced it from the queue.
	result chan error
}

// Admission bounds both active requests and waiting callers for one model.
// Waiters are served by priority, then arrival. When the queue is full a
// higher-priority arrival displaces the newest lowest-priority waiter.
// Negative priorities are the background class: they also share a smaller
// permit pool so interactive traffic keeps at least one slot.
type Admission struct {
	mu         sync.Mutex
	parallel   int
	queue      int
	active     int
	seq        uint64
	waiters    []*waiter // sorted: priority desc, seq asc
	wait       time.Duration
	stats      AdmissionStats
	background chan struct{}
}

func NewAdmission(parallel, queue int, wait time.Duration) *Admission {
	return &Admission{parallel: parallel, queue: queue, wait: wait, background: make(chan struct{}, max(1, parallel-1))}
}

func (a *Admission) Parallel() int   { return a.parallel }
func (a *Admission) Queue() int      { return a.queue }
func (a *Admission) Background() int { return cap(a.background) }

func (a *Admission) Active() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.active
}

func (a *Admission) Waiting() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.waiters)
}

func (a *Admission) Stats() *AdmissionStats {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.stats
	return &s
}

// Acquire blocks only after reserving a bounded queue position. A canceled
// waiter never occupies a worker, even when the slot and cancellation race.
func (a *Admission) Acquire(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	w := &waiter{priority: PriorityFrom(ctx), result: make(chan error, 1)}
	a.mu.Lock()
	if a.active < a.parallel && len(a.waiters) == 0 {
		a.active++
		a.mu.Unlock()
		return nil
	}
	if len(a.waiters) >= a.queue {
		last := len(a.waiters) - 1
		if a.queue == 0 || a.waiters[last].priority >= w.priority {
			a.stats.Rejected++
			a.mu.Unlock()
			return ErrBusy
		}
		a.stats.Displaced++
		a.waiters[last].result <- ErrBusy
		a.waiters = a.waiters[:last]
	}
	a.seq++
	w.seq = a.seq
	i, _ := slices.BinarySearchFunc(a.waiters, w, func(x, t *waiter) int {
		if x.priority != t.priority {
			return cmp.Compare(t.priority, x.priority)
		}
		return cmp.Compare(x.seq, t.seq)
	})
	a.waiters = slices.Insert(a.waiters, i, w)
	a.mu.Unlock()

	timer := time.NewTimer(a.wait)
	defer timer.Stop()
	var err error
	select {
	case err = <-w.result:
		if err == nil {
			if err = ctx.Err(); err != nil {
				a.Release()
			}
		}
		return err
	case <-ctx.Done():
		err = ctx.Err()
	case <-timer.C:
		err = ErrBusy
	}
	a.mu.Lock()
	if i := slices.Index(a.waiters, w); i >= 0 {
		a.waiters = slices.Delete(a.waiters, i, i+1)
		if err == ErrBusy {
			a.stats.TimedOut++
		}
		a.mu.Unlock()
		return err
	}
	a.mu.Unlock()
	// Granted or displaced concurrently with cancellation or timeout.
	if <-w.result == nil {
		a.Release()
	}
	return err
}

// Release must be called exactly once after a successful Acquire. The slot
// passes directly to the first waiter so a new arrival cannot overtake it.
func (a *Admission) Release() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.waiters) > 0 {
		w := a.waiters[0]
		a.waiters = a.waiters[1:]
		w.result <- nil
		return
	}
	a.active--
}

// AcquirePriority reserves a slot for a priority class. Negative priorities
// also take a shared background permit, so at most max(1, parallel-1)
// background requests hold or wait for slots concurrently. The returned
// release must be called exactly once after a nil error.
func (a *Admission) AcquirePriority(ctx context.Context, priority int) (func(), error) {
	if priority >= 0 {
		if err := a.Acquire(ctx); err != nil {
			return nil, err
		}
		return a.Release, nil
	}
	select {
	case a.background <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	if err := a.Acquire(ctx); err != nil {
		<-a.background
		return nil, err
	}
	return func() {
		a.Release()
		<-a.background
	}, nil
}
