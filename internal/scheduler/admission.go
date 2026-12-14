package scheduler

import (
	"context"
	"errors"
	"time"
)

var ErrBusy = errors.New("inference busy")

// acquire blocks only after reserving a bounded queue position. A canceled
// waiter never occupies a worker, even when the slot and cancellation race.
func Acquire(ctx context.Context, slots, pending chan struct{}, wait time.Duration) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case slots <- struct{}{}:
	default:
		select {
		case pending <- struct{}{}:
			defer func() { <-pending }()
		default:
			return ErrBusy
		}
		timer := time.NewTimer(wait)
		defer timer.Stop()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-timer.C:
			return ErrBusy
		case slots <- struct{}{}:
		}
	}
	if err := ctx.Err(); err != nil {
		<-slots
		return err
	}
	return nil
}
