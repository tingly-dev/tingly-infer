package runtime

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

func TestLlamaBatch(t *testing.T) {
	r := llamaFixture(t, CPUOptions{Parallel: 2, Batch: true, Sessions: 1, Context: 1024})
	prompts := [][]contracts.Message{
		{{Role: "user", Content: "What is the capital of France?"}},
		{{Role: "user", Content: strings.Repeat("one two three ", 100) + "Count to ten in English."}},
	}
	opt := contracts.ChatOptions{MaxTokens: 10}
	var want [2]string
	for i, msgs := range prompts {
		cold, key, err := r.ChatSession(t.Context(), "ref", "", msgs, opt, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := r.ForgetSession("ref", key); err != nil {
			t.Fatal(err)
		}
		want[i] = cold.Text
	}
	for _, abort := range []bool{true, false} {
		var wg sync.WaitGroup
		for i, msgs := range prompts {
			wg.Go(func() {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				var emit func(string) error
				if abort && i == 0 {
					emit = func(string) error { cancel(); return context.Canceled }
				}
				got, err := r.Chat(ctx, msgs, opt, emit)
				if emit != nil {
					if !errors.Is(err, context.Canceled) {
						t.Errorf("expected cancellation: %v", err)
					}
				} else if err != nil || got.Text != want[i] {
					t.Errorf("lane %d got %q want %q: %v", i, got.Text, want[i], err)
				}
			})
		}
		wg.Wait()
	}
	stats := r.Status().BatchStats
	t.Logf("steps %+v", stats)
	if stats.Combined == 0 || stats.Combined > stats.Calls {
		t.Fatal(stats)
	}
}

func TestLlamaSequencePolicy(t *testing.T) {
	opts := CPUOptions{Backend: "llama", Parallel: 2, Batch: true, OffloadLayers: -1, Sessions: 1}
	for _, id := range []string{model.QwenID, model.Qwen4BitID, model.SmolID, model.Qwen3ID} {
		if _, err := opts.resolve(testSpec(id)); err != nil {
			t.Fatal(id, err)
		}
	}
	for _, id := range []string{model.Qwen35ID, model.InklingID, "unknown"} {
		if _, err := opts.resolve(testSpec(id)); err == nil {
			t.Fatal(id)
		}
	}
}
