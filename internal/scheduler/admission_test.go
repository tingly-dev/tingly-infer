package scheduler

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"
)

func TestBoundedQueue(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		e := NewAdmission(1, 1, time.Second)
		ctx := t.Context()
		if err := e.Acquire(ctx); err != nil {
			t.Fatal(err)
		}
		result := make(chan error, 1)
		waiter, cancel := context.WithCancel(ctx)
		go func() { result <- e.Acquire(waiter) }()
		synctest.Wait()
		if err := e.Acquire(ctx); !errors.Is(err, ErrBusy) {
			t.Fatalf("full queue %v", err)
		}
		cancel()
		if err := <-result; !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		if err := e.Acquire(ctx); !errors.Is(err, ErrBusy) {
			t.Fatalf("queue timeout %v", err)
		}
		go func() { result <- e.Acquire(ctx) }()
		synctest.Wait()
		e.Release()
		if err := <-result; err != nil {
			t.Fatal(err)
		}
		e.Release()
		if e.Waiting() != 0 || e.Active() != 0 {
			t.Fatal("leaked reservation")
		}
	})
}
