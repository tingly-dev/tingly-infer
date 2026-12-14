package scheduler

import (
	"context"
	"errors"
	"sync"
	"testing"
	"testing/synctest"
)

type recordingSteps struct {
	retired int
	closed  bool
}

func (f *recordingSteps) Execute(steps []*Step[int]) error {
	for _, s := range steps {
		if len(s.Tokens) == 0 {
			f.retired++
			continue
		}
		s.Logits = []float32{float32(s.Tokens[0]), float32(s.Pos)}
	}
	return nil
}

func (f *recordingSteps) Close() { f.closed = true }

func TestBatcherIsolation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := &recordingSteps{}
		b := NewBatcher[int](2, f)
		first, second := b.Acquire(), b.Acquire()
		var wg sync.WaitGroup
		for i, lane := range []*Step[int]{first, second} {
			wg.Go(func() {
				row, err := b.Submit(t.Context(), lane, []int{i, 7})
				if err != nil || row[0] != float32(i) || row[1] != 0 {
					t.Errorf("lane %d %v %v", i, row, err)
				}
			})
		}
		wg.Wait()
		if b.Stats().Combined != 1 {
			t.Fatal(b.Stats())
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := b.Submit(ctx, first, []int{3}); !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		b.Release(first)
		row, err := b.Submit(t.Context(), second, []int{4})
		if err != nil || row[1] != 2 {
			t.Fatal(row, err)
		}
		b.Release(second)
		b.Close()
		if f.retired != 2 || !f.closed || b.Stats().Calls != 2 {
			t.Fatal(f, b.Stats())
		}
	})
}
