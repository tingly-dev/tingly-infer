package runtime

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// Cancel the long request while its prompt is still being prefilled in
// chunks. The short request's greedy output must match its solo run and
// the scheduler must drop the remaining chunks.
func TestLlamaBatchCancelPrefill(t *testing.T) {
	r := llamaFixture(t, CPUOptions{Parallel: 2, Batch: true, BatchTokens: 64, Context: 2048})
	long := []contracts.Message{{Role: "user", Content: strings.Repeat("alpha beta gamma delta ", 300) + "Summarize."}}
	short := []contracts.Message{{Role: "user", Content: "What is the capital of France?"}}
	opt := contracts.ChatOptions{MaxTokens: 16}
	want, err := r.Chat(t.Context(), short, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	var wg sync.WaitGroup
	wg.Go(func() {
		if _, err := r.Chat(ctx, long, opt, nil); !errors.Is(err, context.Canceled) {
			t.Errorf("long: %v", err)
		}
	})
	// Start the short request during the long prefill and cancel the long
	// one when the short one emits its first text, so both share steps.
	for r.Status().BatchStats.Tokens < 200 {
		time.Sleep(time.Millisecond)
	}
	got, err := r.Chat(t.Context(), short, opt, func(string) error { cancel(); return nil })
	wg.Wait()
	if err != nil || got.Text != want.Text {
		t.Fatalf("short changed: %q want %q (%v)", got.Text, want.Text, err)
	}
	stats := r.Status().BatchStats
	t.Logf("steps %+v", stats)
	if stats.Aborted == 0 || stats.Tokens > 1500 {
		t.Fatal("long prefill was not cut short", stats)
	}
	// The canceled lane is reusable and starts from an empty sequence.
	if got, err = r.Chat(t.Context(), short, opt, nil); err != nil || got.Text != want.Text {
		t.Fatalf("reused lane: %q (%v)", got.Text, err)
	}
}

// TestLlamaMixedLoad measures one long request plus a stream of short ones
// arriving during its prefill. Set TINGLY_BATCH_LOAD=1 with the llama
// fixture variables; results are logged, not asserted.
func TestLlamaMixedLoad(t *testing.T) {
	if os.Getenv("TINGLY_BATCH_LOAD") == "" {
		t.Skip("set TINGLY_BATCH_LOAD=1")
	}
	long := []contracts.Message{{Role: "user", Content: strings.Repeat("The quick brown fox jumps over the lazy dog. ", 150) + "Summarize in one sentence."}}
	short := func(i int) []contracts.Message {
		return []contracts.Message{{Role: "user", Content: fmt.Sprintf("%s Question %d: name a color.", strings.Repeat("Please answer briefly. ", 25), i)}}
	}
	type run struct {
		name     string
		opts     CPUOptions
		priority int
	}
	runs := []run{
		{"serial", CPUOptions{Parallel: 1, Queue: 8, Context: 2048}, 0},
		{"contexts", CPUOptions{Parallel: 2, Queue: 8, Context: 2048}, 0},
		{"batch-512", CPUOptions{Parallel: 2, Queue: 8, Batch: true, BatchTokens: 512, Context: 2048}, 0},
		{"batch-256", CPUOptions{Parallel: 2, Queue: 8, Batch: true, Context: 2048}, 0},
		{"batch-64", CPUOptions{Parallel: 2, Queue: 8, Batch: true, BatchTokens: 64, Context: 2048}, 0},
		{"batch-64-high", CPUOptions{Parallel: 2, Queue: 8, Batch: true, BatchTokens: 64, Context: 2048}, 1},
	}
	const shorts, out = 4, 32
	for _, c := range runs {
		r := llamaFixture(t, c.opts)
		// Warm up weights and caches.
		if _, err := r.Chat(t.Context(), short(0), contracts.ChatOptions{MaxTokens: 4}, nil); err != nil {
			t.Fatal(err)
		}
		first := func(start time.Time, d *time.Duration) func(string) error {
			return func(string) error {
				if *d == 0 {
					*d = time.Since(start)
				}
				return nil
			}
		}
		start := time.Now()
		var longTTFT time.Duration
		var tokens, longPrompt, shortPrompt int
		var mu sync.Mutex
		var wg sync.WaitGroup
		wg.Go(func() {
			res, err := r.Chat(t.Context(), long, contracts.ChatOptions{MaxTokens: out}, first(time.Now(), &longTTFT))
			if err != nil {
				t.Error(err)
			}
			mu.Lock()
			tokens += res.PromptTokens + res.CompletionTokens
			longPrompt = res.PromptTokens
			mu.Unlock()
		})
		time.Sleep(50 * time.Millisecond)
		var shortTTFT []time.Duration
		var shortTotal time.Duration
		for i := range shorts {
			var d time.Duration
			begin := time.Now()
			res, err := r.Chat(t.Context(), short(i+1), contracts.ChatOptions{MaxTokens: out, Priority: c.priority}, first(begin, &d))
			if err != nil {
				t.Fatal(err)
			}
			shortTotal += time.Since(begin)
			shortTTFT = append(shortTTFT, d)
			shortPrompt = res.PromptTokens
			mu.Lock()
			tokens += res.PromptTokens + res.CompletionTokens
			mu.Unlock()
		}
		wg.Wait()
		elapsed := time.Since(start)
		var sum time.Duration
		for _, d := range shortTTFT {
			sum += d
		}
		t.Logf("%-14s prompts=%d/%d long_ttft=%6.0fms short_ttft_mean=%5.0fms short_latency_mean=%5.0fms elapsed=%6.0fms tokens/s=%5.0f stats=%+v",
			c.name, longPrompt, shortPrompt, ms(longTTFT), ms(sum/shorts), ms(shortTotal/shorts), ms(elapsed), float64(tokens)/elapsed.Seconds(), r.Status().BatchStats)
		r.Close()
	}
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
