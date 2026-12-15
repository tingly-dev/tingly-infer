package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

func batchEndpoint(parallel, tokens int, generate chatFunc) *endpoint {
	return &endpoint{
		caps:         Capabilities{Streaming: true},
		admission:    scheduler.NewAdmission(parallel, 0, time.Second),
		batchTokens:  tokens,
		generate:     generate,
		observations: new(observe.Recorder),
	}
}

func batchReq(id, text string, priority int) contracts.BatchRequest {
	return contracts.BatchRequest{
		ID:       id,
		Messages: []contracts.Message{{Role: "user", Content: text}},
		Options:  contracts.ChatOptions{MaxTokens: 8, Priority: priority},
	}
}

func echoBatch(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
	return contracts.Result{Text: msgs[0].Content, PromptTokens: 1, CompletionTokens: 1, FinishReason: "stop"}, nil
}

func TestBatchOrderAndUsage(t *testing.T) {
	r := &Runtime{id: "m", ep: batchEndpoint(2, 4096, echoBatch)}
	reqs := []contracts.BatchRequest{batchReq("c", "three", 0), batchReq("a", "one", 0), batchReq("b", "two", 0)}
	got, err := r.BatchChat(t.Context(), reqs)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(reqs) {
		t.Fatalf("got %d results", len(got))
	}
	for i, want := range []string{"c", "a", "b"} {
		if got[i].ID != want || got[i].Index != i || got[i].Err != nil || got[i].Result.Text != reqs[i].Messages[0].Content {
			t.Fatalf("position %d: %+v", i, got[i])
		}
	}
}

func TestBatchPartialFailure(t *testing.T) {
	sentinel := errors.New("bad item")
	r := &Runtime{id: "m", ep: batchEndpoint(2, 4096, func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		if msgs[0].Content == "bad" {
			return contracts.Result{}, sentinel
		}
		return contracts.Result{Text: msgs[0].Content, FinishReason: "stop"}, nil
	})}
	reqs := []contracts.BatchRequest{batchReq("a", "good", 0), batchReq("b", "bad", 0), batchReq("c", "good", 0)}
	got, err := r.BatchChat(t.Context(), reqs)
	if err != nil {
		t.Fatalf("one bad item failed the batch: %v", err)
	}
	if !errors.Is(got[1].Err, sentinel) || got[0].Err != nil || got[2].Err != nil || got[1].Result.Text != "" {
		t.Fatalf("%+v", got)
	}
}

func TestBatchDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &Runtime{id: "m", ep: batchEndpoint(2, 4096, func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			select {
			case <-ctx.Done():
				return contracts.Result{}, ctx.Err()
			case <-time.After(time.Hour):
				return contracts.Result{Text: "late"}, nil
			}
		})}
		reqs := []contracts.BatchRequest{batchReq("a", "1", 0), batchReq("b", "2", 0), batchReq("c", "3", 0)}
		got, err := r.BatchChat(t.Context(), reqs, contracts.BatchOptions{Deadline: 5 * time.Millisecond})
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("expected deadline, got %v", err)
		}
		for i, res := range got {
			if !errors.Is(res.Err, context.DeadlineExceeded) {
				t.Fatalf("item %d: %v", i, res.Err)
			}
		}
	})
}

func TestBatchCancellationStopsItems(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		started := make(chan string, 2)
		r := &Runtime{id: "m", ep: batchEndpoint(2, 4096, func(ctx context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			started <- msgs[0].Content
			<-ctx.Done()
			return contracts.Result{}, ctx.Err()
		})}
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		var got []contracts.BatchResult
		go func() {
			var err error
			got, err = r.BatchChat(ctx, []contracts.BatchRequest{batchReq("a", "1", 0), batchReq("b", "2", 0), batchReq("c", "3", 0)})
			done <- err
		}()
		<-started
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatalf("expected cancellation, got %v", err)
		}
		for i, res := range got {
			if !errors.Is(res.Err, context.Canceled) {
				t.Fatalf("item %d kept running: %v", i, res.Err)
			}
		}
	})
}

func TestBatchPerItemTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &Runtime{id: "m", ep: batchEndpoint(2, 4096, func(ctx context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			if msgs[0].Content == "slow" {
				<-ctx.Done()
				return contracts.Result{}, ctx.Err()
			}
			return contracts.Result{Text: "fast", FinishReason: "stop"}, nil
		})}
		slow := batchReq("a", "slow", 0)
		slow.Timeout = 5 * time.Millisecond
		got, err := r.BatchChat(t.Context(), []contracts.BatchRequest{slow, batchReq("b", "fast", 0)})
		if err != nil {
			t.Fatalf("item timeout failed the batch: %v", err)
		}
		if !errors.Is(got[0].Err, context.DeadlineExceeded) || got[1].Err != nil || got[1].Result.Text != "fast" {
			t.Fatalf("%+v", got)
		}
	})
}

func TestBatchPriorityOrder(t *testing.T) {
	var mu sync.Mutex
	var order []string
	r := &Runtime{id: "m", ep: batchEndpoint(1, 4096, func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		mu.Lock()
		order = append(order, msgs[0].Content)
		mu.Unlock()
		return contracts.Result{Text: msgs[0].Content}, nil
	})}
	reqs := []contracts.BatchRequest{batchReq("a", "low", 1), batchReq("b", "high", 3), batchReq("c", "mid", 2)}
	got, err := r.BatchChat(t.Context(), reqs)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"high", "mid", "low"}; fmt.Sprint(order) != fmt.Sprint(want) {
		t.Fatalf("schedule order %v, want %v", order, want)
	}
	for i, want := range []string{"low", "high", "mid"} {
		if got[i].ID != []string{"a", "b", "c"}[i] || got[i].Result.Text != want {
			t.Fatalf("results lost input order: %+v", got)
		}
	}
}

func TestBatchTokenChunks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var mu sync.Mutex
		active, peak := 0, 0
		text := strings.Repeat("x", 20) // estimate: (20+8+3)/4 = 7 tokens
		r := &Runtime{id: "m", ep: batchEndpoint(4, 20, func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
			mu.Lock()
			active++
			peak = max(peak, active)
			mu.Unlock()
			time.Sleep(time.Millisecond)
			mu.Lock()
			active--
			mu.Unlock()
			return contracts.Result{Text: "ok"}, nil
		})}
		reqs := []contracts.BatchRequest{batchReq("a", text, 0), batchReq("b", text, 0), batchReq("c", text, 0), batchReq("d", text, 0)}
		if _, err := r.BatchChat(t.Context(), reqs); err != nil {
			t.Fatal(err)
		}
		if peak != 2 {
			t.Fatalf("chunk size %d, want 2 (budget 20, 7 tokens per item)", peak)
		}
	})
}

func TestBatchProgressAndOrderedStream(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &Runtime{id: "m", ep: batchEndpoint(4, 4096, func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			switch msgs[0].Content {
			case "a":
				time.Sleep(3 * time.Millisecond)
			case "b":
				time.Sleep(time.Millisecond)
			case "c":
				time.Sleep(2 * time.Millisecond)
			}
			return contracts.Result{Text: msgs[0].Content}, nil
		})}
		var progress []int
		var streamed []string
		opts := contracts.BatchOptions{
			OnProgress: func(completed, total int) {
				if total != 3 {
					t.Errorf("total %d", total)
				}
				progress = append(progress, completed)
			},
			OnResult: func(res contracts.BatchResult) error {
				streamed = append(streamed, res.ID)
				return nil
			},
		}
		reqs := []contracts.BatchRequest{batchReq("a", "a", 0), batchReq("b", "b", 0), batchReq("c", "c", 0)}
		if _, err := r.BatchChat(t.Context(), reqs, opts); err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(progress) != "[1 2 3]" {
			t.Fatalf("progress %v", progress)
		}
		if fmt.Sprint(streamed) != "[a b c]" {
			t.Fatalf("stream order %v, want input order", streamed)
		}
	})
}

func TestBatchStreamErrorCancels(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sentinel := errors.New("stop streaming")
		r := &Runtime{id: "m", ep: batchEndpoint(3, 4096, func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			select {
			case <-ctx.Done():
				return contracts.Result{}, ctx.Err()
			case <-time.After(time.Hour):
				return contracts.Result{Text: "late"}, nil
			}
		})}
		opts := contracts.BatchOptions{OnResult: func(contracts.BatchResult) error { return sentinel }}
		// One item completes only if the callback cancels the others.
		r.ep.generate = func(ctx context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			if msgs[0].Content == "a" {
				return contracts.Result{Text: "a"}, nil
			}
			<-ctx.Done()
			return contracts.Result{}, ctx.Err()
		}
		got, err := r.BatchChat(t.Context(), []contracts.BatchRequest{batchReq("a", "a", 0), batchReq("b", "b", 0), batchReq("c", "c", 0)}, opts)
		if !errors.Is(err, sentinel) {
			t.Fatalf("expected stream error, got %v", err)
		}
		if got[0].Err != nil {
			t.Fatalf("streamed item lost its result: %+v", got[0])
		}
		for i := 1; i < len(got); i++ {
			if got[i].Err == nil {
				t.Fatalf("item %d kept running after the stream stopped", i)
			}
		}
	})
}

func TestBatchDoesNotStarveInteractive(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		started := make(chan string, 4)
		r := &Runtime{id: "m", ep: batchEndpoint(2, 4096, func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			if strings.HasPrefix(msgs[0].Content, "bg") {
				started <- msgs[0].Content
				<-release
			}
			return contracts.Result{Text: msgs[0].Content}, nil
		})}
		reqs := []contracts.BatchRequest{batchReq("a", "bg1", 0), batchReq("b", "bg2", 0), batchReq("c", "bg3", 0)}
		done := make(chan error, 1)
		go func() { _, err := r.BatchChat(t.Context(), reqs); done <- err }()
		synctest.Wait()
		// The background cap is parallel-1, so exactly one batch item runs and
		// one slot stays free for interactive traffic.
		if len(started) != 1 {
			t.Fatalf("%d background items started, want 1", len(started))
		}
		res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "interactive"}}, contracts.ChatOptions{MaxTokens: 4}, nil)
		if err != nil || res.Text != "interactive" {
			t.Fatalf("interactive request blocked behind batch: %+v %v", res, err)
		}
		close(release)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	})
}

func TestBatchOptionsValidation(t *testing.T) {
	r := &Runtime{id: "m", ep: batchEndpoint(1, 4096, echoBatch)}
	for _, opts := range []contracts.BatchOptions{{Deadline: -1}, {ItemTimeout: -1}, {Concurrency: -1}} {
		if _, err := r.BatchChat(t.Context(), []contracts.BatchRequest{batchReq("a", "a", 0)}, opts); err == nil {
			t.Fatalf("accepted %+v", opts)
		}
	}
	bad := batchReq("a", "a", 0)
	bad.Timeout = -1
	if _, err := r.BatchChat(t.Context(), []contracts.BatchRequest{bad}); err == nil {
		t.Fatal("accepted negative item timeout")
	}
	if got, err := r.BatchChat(t.Context(), nil); err != nil || len(got) != 0 {
		t.Fatalf("empty batch: %v %v", got, err)
	}
	if _, err := (&Runtime{id: "m", ep: batchEndpoint(1, 4096, echoBatch)}).BatchChat(t.Context(), []contracts.BatchRequest{batchReq("a", "a", 0)}, contracts.BatchOptions{}, contracts.BatchOptions{}); err == nil {
		t.Fatal("accepted two BatchOptions values")
	}
}

func TestBatchHTTP(t *testing.T) {
	sentinel := errors.New("item rejected")
	r := &Runtime{id: "m", ep: batchEndpoint(2, 4096, func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		if msgs[0].Content == "bad" {
			return contracts.Result{}, sentinel
		}
		return contracts.Result{Text: msgs[0].Content, PromptTokens: 2, CompletionTokens: 3, FinishReason: "stop"}, nil
	})}
	h := r.Handler()
	post := func(body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/batches", strings.NewReader(body)))
		return w
	}

	w := post(`{"model":"m","requests":[{"id":"a","messages":[{"role":"user","content":"one"}]},{"id":"b","messages":[{"role":"user","content":"bad"}],"priority":2},{"id":"c","messages":[{"role":"user","content":"two"}],"timeout_ms":1000}]}`)
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	var out struct {
		Object   string `json:"object"`
		Model    string `json:"model"`
		Requests []struct {
			ID           string         `json:"id"`
			Index        int            `json:"index"`
			Content      string         `json:"content"`
			FinishReason string         `json:"finish_reason"`
			Error        string         `json:"error"`
			Usage        map[string]any `json:"usage"`
		} `json:"requests"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out.Object != "batch" || out.Model != "m" || len(out.Requests) != 3 {
		t.Fatalf("%+v", out)
	}
	if out.Requests[0].ID != "a" || out.Requests[0].Content != "one" || out.Requests[0].Usage == nil || out.Requests[1].Error == "" || out.Requests[2].Content != "two" {
		t.Fatalf("%+v", out.Requests)
	}

	for name, body := range map[string]string{
		"empty":         `{"model":"m","requests":[]}`,
		"missing model": `{"requests":[{"messages":[{"role":"user","content":"x"}]}]}`,
		"stream":        `{"model":"m","requests":[{"messages":[{"role":"user","content":"x"}],"stream":true}]}`,
		"bad timeout":   `{"model":"m","requests":[{"messages":[{"role":"user","content":"x"}],"timeout_ms":-1}]}`,
		"huge timeout":  `{"model":"m","requests":[{"messages":[{"role":"user","content":"x"}],"timeout_ms":9223372036854775807}]}`,
		"trailing":      `{"model":"m","requests":[{"messages":[{"role":"user","content":"x"}]}]}{}`,
	} {
		t.Run(name, func(t *testing.T) {
			if w := post(body); w.Code != 400 {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
		})
	}
	if w := post(`{"model":"nope","requests":[{"messages":[{"role":"user","content":"x"}]}]}`); w.Code != 404 {
		t.Fatalf("unknown model: %d %s", w.Code, w.Body)
	}

	var many strings.Builder
	many.WriteString(`{"model":"m","requests":[`)
	for i := 0; i <= server.MaxBatchItems; i++ {
		if i > 0 {
			many.WriteByte(',')
		}
		fmt.Fprintf(&many, `{"id":"%d","messages":[{"role":"user","content":"x"}]}`, i)
	}
	many.WriteString(`]}`)
	if w := post(many.String()); w.Code != 400 || !strings.Contains(w.Body.String(), "at most") {
		t.Fatalf("item cap: %d %s", w.Code, w.Body)
	}
	// A syntactically valid body that crosses the reader limit must reach the
	// documented 400, not a JSON syntax error.
	huge := `{"model":"m","requests":[{"id":"` + strings.Repeat("x", server.MaxBatchBytes+1) + `","messages":[{"role":"user","content":"x"}]}]}`
	if w := post(huge); w.Code != 400 || !strings.Contains(w.Body.String(), "request body exceeds") {
		t.Fatalf("byte cap: %d %s", w.Code, w.Body)
	}
}

func TestBatchManager(t *testing.T) {
	ep := batchEndpoint(2, 4096, echoBatch)
	svc := &service{config: ModelConfig{ID: "m"}}
	svc.replicas = []*managed{{svc: svc, ep: ep, options: CPUOptions{Parallel: 2}}}
	m := &Manager{models: map[string]*service{"m": svc}}
	got, err := m.BatchChat(t.Context(), "m", []contracts.BatchRequest{batchReq("a", "one", 0), batchReq("b", "two", 0)})
	if err != nil || len(got) != 2 || got[0].Result.Text != "one" || got[1].Result.Text != "two" {
		t.Fatalf("%+v %v", got, err)
	}
	if _, err := m.BatchChat(t.Context(), "missing", []contracts.BatchRequest{batchReq("a", "one", 0)}); err == nil {
		t.Fatal("accepted unknown model")
	}
}

// TestBatchReal compares one batched round with sequential chat on the local
// Qwen2.5 Q8_0 checkpoint. Set TINGLY_QWEN and YZMA_LIB to run it.
func TestBatchReal(t *testing.T) {
	r := llamaFixture(t, CPUOptions{Parallel: 4, Batch: true, Context: 1024})
	prompts := []string{
		"Name one primary color.", "Name one day of the week.", "Name one planet.", "Name one fruit.",
		"Name one animal.", "Name one country.", "Name one season.", "Name one number.",
	}
	opt := contracts.ChatOptions{MaxTokens: 12}
	reqs := make([]contracts.BatchRequest, len(prompts))
	for i, prompt := range prompts {
		reqs[i] = contracts.BatchRequest{ID: fmt.Sprint(i), Messages: []contracts.Message{{Role: "user", Content: prompt}}, Options: opt}
	}
	start := time.Now()
	batched, err := r.BatchChat(t.Context(), reqs)
	batchElapsed := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	start = time.Now()
	for i, prompt := range prompts {
		res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}}, opt, nil)
		if err != nil {
			t.Fatal(err)
		}
		if res.Text != batched[i].Result.Text {
			t.Fatalf("item %d changed with batching: %q vs %q", i, batched[i].Result.Text, res.Text)
		}
	}
	sequential := time.Since(start)
	t.Logf("8 prompts: batched=%s sequential=%s batch_stats=%+v", batchElapsed, sequential, r.Status().BatchStats)
	for i, res := range batched {
		if res.Err != nil || res.Result.Text == "" || res.Result.CompletionTokens == 0 {
			t.Fatalf("item %d: %+v", i, res)
		}
	}
}
