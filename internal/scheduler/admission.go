package scheduler

import (
	"context"
	"errors"
	"time"
)

var ErrBusy = errors.New("inference busy")

// Admission bounds both active requests and waiting callers for one model.
type Admission struct {
	slots, pending chan struct{}
	wait           time.Duration
}

func NewAdmission(parallel, queue int, wait time.Duration) *Admission {
	return &Admission{slots: make(chan struct{}, parallel), pending: make(chan struct{}, queue), wait: wait}
}

func (a *Admission) Parallel() int { return cap(a.slots) }
func (a *Admission) Active() int   { return len(a.slots) }
func (a *Admission) Queue() int    { return cap(a.pending) }
func (a *Admission) Waiting() int  { return len(a.pending) }

// Acquire blocks only after reserving a bounded queue position. A canceled
// waiter never occupies a worker, even when the slot and cancellation race.
func (a *Admission) Acquire(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case a.slots <- struct{}{}:
	default:
		select {
		case a.pending <- struct{}{}:
			defer func() { <-a.pending }()
		default:
			return ErrBusy
		}
		timer := time.NewTimer(a.wait)
		defer timer.Stop()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-timer.C:
			return ErrBusy
		case a.slots <- struct{}{}:
		}
	}
	if err := ctx.Err(); err != nil {
		<-a.slots
		return err
	}
	return nil
}

// Release must be called exactly once after a successful Acquire.
func (a *Admission) Release() { <-a.slots }
