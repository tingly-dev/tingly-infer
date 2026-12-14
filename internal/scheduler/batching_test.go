package scheduler

import (
	"context"
	"errors"
	"hash/fnv"
	"slices"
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
		b := NewBatcher[int](2, 256, f)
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

// fakeModel derives each lane's logits from its full KV history, like a real
// decoder: any leaked or missing token changes every later output.
type fakeModel struct {
	mu      sync.Mutex
	history map[int][]int
	steps   [][2]int // lane, tokens per executed chunk
	onStep  func(n int)
}

const fakeVocab = 17

func (f *fakeModel) Execute(steps []*Step[int]) error {
	f.mu.Lock()
	for _, s := range steps {
		if len(s.Tokens) == 0 {
			delete(f.history, s.Lane)
			continue
		}
		if len(f.history[s.Lane]) != s.Pos {
			f.mu.Unlock()
			return errors.New("position does not match lane history")
		}
		f.history[s.Lane] = append(f.history[s.Lane], s.Tokens...)
		f.steps = append(f.steps, [2]int{s.Lane, len(s.Tokens)})
		if s.Final() {
			h := fnv.New32a()
			for _, id := range f.history[s.Lane] {
				h.Write([]byte{byte(id), byte(id >> 8)})
			}
			s.Logits = make([]float32, fakeVocab)
			s.Logits[h.Sum32()%fakeVocab] = 1
		}
	}
	n := len(f.steps)
	f.mu.Unlock()
	if f.onStep != nil {
		f.onStep(n)
	}
	return nil
}

func (f *fakeModel) Close() {}

func greedy(ctx context.Context, b *Batcher[int], prompt []int, limit int) ([]int, error) {
	lane := b.Acquire()
	defer b.Release(lane)
	var out []int
	ids := prompt
	for len(out) < limit {
		logits, err := b.Submit(ctx, lane, ids)
		if err != nil {
			return out, err
		}
		next := slices.Index(logits, 1)
		out = append(out, next)
		ids = []int{next}
	}
	return out, nil
}

func prompt(n, seed int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = (i*7 + seed) % 1000
	}
	return p
}

// Cancelling one sequence mid-prefill or mid-decode stops its chunks at the
// next step boundary, clears its lane and leaves the other outputs unchanged.
func TestBatchCancelIsolation(t *testing.T) {
	long, short, reuse := prompt(600, 1), prompt(9, 2), prompt(40, 3)
	solo := func(p []int) []int {
		var out []int
		synctest.Test(t, func(t *testing.T) {
			b := NewBatcher[int](2, 64, &fakeModel{history: map[int][]int{}})
			defer b.Close()
			var err error
			if out, err = greedy(t.Context(), b, p, 30); err != nil {
				t.Fatal(err)
			}
		})
		return out
	}
	wantShort, wantReuse := solo(short), solo(reuse)
	for _, cancelAt := range []int{3, 30} { // during the long prefill, during its decode
		synctest.Test(t, func(t *testing.T) {
			f := &fakeModel{history: map[int][]int{}}
			ctx, cancel := context.WithCancel(t.Context())
			var canceledAt int
			f.onStep = func(n int) {
				if n >= cancelAt && canceledAt == 0 {
					canceledAt = n
					cancel()
				}
			}
			b := NewBatcher[int](2, 64, f)
			defer b.Close()
			var wg sync.WaitGroup
			wg.Go(func() {
				if _, err := greedy(ctx, b, long, 40); !errors.Is(err, context.Canceled) {
					t.Errorf("long: %v", err)
				}
			})
			got, err := greedy(t.Context(), b, short, 30)
			wg.Wait()
			if err != nil || !slices.Equal(got, wantShort) {
				t.Fatalf("short changed: %v %v want %v", got, err, wantShort)
			}
			f.mu.Lock()
			if len(f.history) != 0 {
				t.Errorf("released lanes kept KV: %d", len(f.history))
			}
			late := 0
			for _, s := range f.steps[canceledAt:] {
				if s[1] > 1 { // only the long request prefilled more than one token
					late++
				}
			}
			f.mu.Unlock()
			if late > 0 {
				t.Errorf("%d long chunks ran after cancellation", late)
			}
			if b.Stats().Aborted == 0 && cancelAt == 3 {
				t.Error("pending prefill was not aborted by the scheduler")
			}
			// The freed lane must start from an empty sequence.
			got, err = greedy(t.Context(), b, reuse, 30)
			if err != nil || !slices.Equal(got, wantReuse) {
				t.Fatalf("reused lane: %v %v want %v", got, err, wantReuse)
			}
		})
	}
}

func ready(rest []int, pos, priority int, seq uint64) *Step[int] {
	return &Step[int]{rest: rest, Pos: pos, priority: priority, seq: seq, ctx: context.Background()}
}

func TestComposePriority(t *testing.T) {
	b := &Batcher[int]{budget: 64}
	retire := &Step[int]{Lane: 9, ctx: context.Background()}
	decode := ready([]int{1}, 30, -5, 1)
	low := ready(make([]int, 500), 0, -1, 2)
	longHigh := ready(make([]int, 500), 0, 1, 3)
	shortHigh := ready(make([]int, 10), 0, 1, 4)
	steps := b.compose([]*Step[int]{low, longHigh, decode, retire, shortHigh})
	if len(steps) != 4 || steps[0] != retire || steps[1] != decode {
		t.Fatalf("order %v", steps)
	}
	// Strict priority: low gets nothing while high demand exceeds the
	// budget. Within a level the short prompt finishes, the long one takes
	// the remainder.
	if len(decode.Tokens) != 1 || len(shortHigh.Tokens) != 10 || len(longHigh.Tokens) != 53 || len(low.Tokens) != 0 {
		t.Fatal(len(decode.Tokens), len(shortHigh.Tokens), len(longHigh.Tokens), len(low.Tokens))
	}
	if !shortHigh.Final() || longHigh.Final() || b.deferred.Load() != 1 {
		t.Fatal("final flags or deferred counter")
	}
	// Equal priorities split evenly.
	x, y := ready(make([]int, 100), 0, 0, 5), ready(make([]int, 100), 0, 0, 6)
	b.compose([]*Step[int]{x, y})
	if len(x.Tokens) != 32 || len(y.Tokens) != 32 {
		t.Fatal(len(x.Tokens), len(y.Tokens))
	}
}

// A high-priority short request entering during a low-priority long prefill
// receives its first logits within one step.
func TestPriorityFirstToken(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := &fakeModel{history: map[int][]int{}}
		b := NewBatcher[int](2, 32, f)
		defer b.Close()
		started := make(chan struct{})
		f.onStep = func(n int) {
			if n == 2 {
				close(started)
			}
		}
		var wg sync.WaitGroup
		wg.Go(func() {
			if _, err := greedy(WithPriority(t.Context(), -1), b, prompt(320, 1), 1); err != nil {
				t.Error(err)
			}
		})
		<-started
		f.mu.Lock()
		before := len(f.steps)
		f.mu.Unlock()
		if _, err := greedy(WithPriority(t.Context(), 1), b, prompt(30, 2), 1); err != nil {
			t.Fatal(err)
		}
		f.mu.Lock()
		after := len(f.steps)
		f.mu.Unlock()
		wg.Wait()
		// One step for the 30-token prompt with 2 tokens left to the long one,
		// plus at most one in-flight step.
		if after-before > 3 {
			t.Fatalf("high-priority prefill waited %d chunks", after-before)
		}
	})
}
