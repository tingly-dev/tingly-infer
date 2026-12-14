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

func TestPriorityQueue(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := NewAdmission(1, 2, time.Second)
		ctx := t.Context()
		if err := a.Acquire(ctx); err != nil {
			t.Fatal(err)
		}
		order := make(chan int, 3)
		results := make(chan error, 3)
		enqueue := func(p int) {
			go func() {
				err := a.Acquire(WithPriority(ctx, p))
				if err == nil {
					order <- p
				}
				results <- err
			}()
			synctest.Wait()
		}
		enqueue(-1)
		enqueue(0)
		// Queue full: a higher arrival displaces the lowest waiter, an equal
		// or lower one is rejected.
		enqueue(2)
		if err := <-results; !errors.Is(err, ErrBusy) {
			t.Fatalf("displaced %v", err)
		}
		if err := a.Acquire(WithPriority(ctx, 0)); !errors.Is(err, ErrBusy) {
			t.Fatalf("rejected %v", err)
		}
		a.Release()
		if p := <-order; p != 2 {
			t.Fatalf("served %d first", p)
		}
		<-results
		a.Release()
		if p := <-order; p != 0 {
			t.Fatalf("served %d second", p)
		}
		<-results
		a.Release()
		s := a.Stats()
		if s.Displaced != 1 || s.Rejected != 1 || a.Active() != 0 || a.Waiting() != 0 {
			t.Fatalf("%+v active=%d waiting=%d", s, a.Active(), a.Waiting())
		}
		// Timeouts are counted separately.
		a.Acquire(ctx)
		if err := a.Acquire(ctx); !errors.Is(err, ErrBusy) || a.Stats().TimedOut != 1 {
			t.Fatal(err, a.Stats())
		}
		a.Release()
	})
}
