package runtime

import (
	"context"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func TestValidateCapacity(t *testing.T) {
	for _, o := range []CPUOptions{{Context: 100}, {Parallel: -1}, {Batch: true}, {Queue: 129}, {Context: 4096, Parallel: 3}, {QueueTimeout: -time.Second}} {
		if _, err := o.normalized(); err == nil {
			t.Errorf("accepted %+v", o)
		}
	}
}

func TestParallelCheckpoint(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("set TINGLY_QWEN")
	}
	prompts := []string{"Write a story about a little rabbit.", "Write a story about a little kitten."}
	var baseline [2]string
	for _, batch := range []bool{false, true} {
		m, err := OpenCPUWithOptions(path, CPUOptions{Parallel: 2, Batch: batch})
		if err != nil {
			t.Fatal(err)
		}
		var group sync.WaitGroup
		start := time.Now()
		for i, prompt := range prompts {
			group.Go(func() {
				r, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}}, contracts.ChatOptions{MaxTokens: 32}, nil)
				if err != nil || r.CompletionTokens != 32 || r.Text == "" {
					t.Errorf("generation %d: %+v %v", i, r, err)
					return
				}
				if batch && r.Text != baseline[i] {
					t.Errorf("batch changed greedy output for sequence %d", i)
				}
				baseline[i] = r.Text
			})
		}
		group.Wait()
		stats := m.engine.Model.CPUBatchStats()
		t.Logf("batch=%v elapsed=%s steps=%d batched tokens=%d", batch, time.Since(start), stats.Steps, stats.StepTokens)
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestHTTPDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := chatHandler("x", 1, func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			<-ctx.Done()
			return contracts.Result{}, ctx.Err()
		})
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		w := httptest.NewRecorder()
		req := httptest.NewRequestWithContext(ctx, "POST", "/v1/chat/completions", strings.NewReader(`{"model":"x","stream":true}`))
		h.ServeHTTP(w, req)
		if w.Code != 504 || w.Flushed {
			t.Fatalf("expected HTTP deadline before stream, got %d", w.Code)
		}
	})
}
