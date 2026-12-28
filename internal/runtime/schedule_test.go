package runtime

import (
	"context"
	"errors"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func TestValidateCapacity(t *testing.T) {
	for _, o := range []CPUOptions{{Context: 100}, {Parallel: -1}, {Batch: true}, {Queue: 129}, {Context: 4096, Parallel: 3}, {QueueTimeout: -time.Second}, {BatchTokens: 64}, {Parallel: 2, Batch: true, BatchTokens: 1}, {Parallel: 2, Batch: true, BatchTokens: 4096}} {
		if _, err := o.normalized(); err == nil {
			t.Errorf("accepted %+v", o)
		}
	}
}

func TestBatchTokensDefault(t *testing.T) {
	o, err := CPUOptions{Parallel: 2, Batch: true}.normalized()
	if err != nil || o.BatchTokens != DefaultBatchTokens || o.config().BatchTokens != DefaultBatchTokens {
		t.Fatal(o.BatchTokens, err)
	}
}

// ChatOptions.Priority reaches admission: a high-priority request displaces
// a queued normal one when the queue is full.
func TestRequestPriority(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		ep := &endpoint{caps: Capabilities{Streaming: true}, admission: scheduler.NewAdmission(1, 1, time.Minute),
			generate: func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
				<-release
				return contracts.Result{Text: "ok"}, nil
			}}
		r := &Runtime{id: "m", ep: ep}
		errs := make(chan error, 3)
		for _, p := range []int{0, 0, 1} {
			go func() {
				_, err := r.Chat(t.Context(), nil, contracts.ChatOptions{Priority: p}, nil)
				errs <- err
			}()
			synctest.Wait()
		}
		if err := <-errs; !errors.Is(err, ErrBusy) {
			t.Fatalf("expected displaced normal request, got %v", err)
		}
		close(release)
		for range 2 {
			if err := <-errs; err != nil {
				t.Fatal(err)
			}
		}
		if s := r.Status().Admission; s.Displaced != 1 || s.Rejected != 0 {
			t.Fatalf("%+v", s)
		}
	})
}

func TestParallelCheckpoint(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN")
	}
	prompts := []string{"Write a story about a little rabbit.", "Write a story about a little kitten."}
	var baseline [2]string
	for _, batch := range []bool{false, true} {
		m := openLlama(t, path, CPUOptions{Parallel: 2, Batch: batch})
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
		var calls, tokens uint64
		if stats := m.Status().BatchStats; stats != nil {
			calls, tokens = stats.Calls, stats.Tokens
		}
		t.Logf("batch=%v elapsed=%s calls=%d batched tokens=%d", batch, time.Since(start), calls, tokens)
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
