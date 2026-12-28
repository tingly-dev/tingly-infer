package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// traceEndpoint builds a fake chat endpoint that records through observe.
func traceEndpoint(id string, gen chatFunc) *endpoint {
	return &endpoint{
		spec:         model.Spec{Info: model.Info{ID: id}},
		backend:      "fake",
		caps:         Capabilities{Streaming: true},
		window:       2048,
		admission:    scheduler.NewAdmission(1, 0, 0),
		generate:     gen,
		observations: new(observe.Recorder),
		close:        func() error { return nil },
	}
}

func traceGenerate(text string) chatFunc {
	return func(_ context.Context, _ []contracts.Message, _ contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
		if emit != nil {
			if err := emit(text); err != nil {
				return contracts.Result{}, err
			}
		}
		return contracts.Result{Text: text, PromptTokens: 3, CompletionTokens: 2, FinishReason: "stop"}, nil
	}
}

func captureSample(t *testing.T) (context.Context, func() observe.Sample) {
	t.Helper()
	var got observe.Sample
	return observe.WithObserver(t.Context(), func(s observe.Sample) { got = s }), func() observe.Sample { return got }
}

// A cached hit records the request id, the reused token count, the prompt
// size and digest, and the finish reason without retaining the prompt.
func TestTraceCachedHit(t *testing.T) {
	ep := traceEndpoint("cached", func(_ context.Context, msgs []contracts.Message, opt contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		ids := fakeTokens(msgs)
		reused := 0
		if kv, ok := contracts.Session(opt, ids, nil).(*fakeKV); ok {
			reused = kv.Match(ids)
			kv.tokens = slices.Clone(ids)
		}
		return contracts.Result{Text: "ok", PromptTokens: len(ids), CachedTokens: reused, CompletionTokens: 2, FinishReason: "stop"}, nil
	})
	ep.prefixes = cache.New(2, 1, time.Minute, func() cache.State { return &fakeKV{} })
	ep.caps.PrefixCache = true
	r := &Runtime{id: "cached", ep: ep}
	ctx, sample := captureSample(t)
	ctx = observe.WithRequestID(ctx, "cached-1")
	prompt := []contracts.Message{{Role: "user", Content: "hello cached prefix"}}
	opt := contracts.ChatOptions{MaxTokens: 8, Prefix: cache.PrefixKey{Scope: "trace"}}
	if _, err := r.Chat(ctx, prompt, opt, nil); err != nil {
		t.Fatal(err)
	}
	first := sample()
	if first.Cached != 0 || first.RequestID != "cached-1" {
		t.Fatalf("first: %+v", first)
	}
	if _, err := r.Chat(ctx, prompt, opt, nil); err != nil {
		t.Fatal(err)
	}
	hit := sample()
	if hit.Cached == 0 || hit.Restored {
		t.Fatalf("hit: %+v", hit)
	}
	if hit.PromptBytes != len(prompt[0].Content) || len(hit.PromptHash) != 8 || hit.Finish != "stop" {
		t.Fatalf("record: %+v", hit)
	}
	if hit.Outcome != "ok" || hit.RequestID != "cached-1" {
		t.Fatalf("record: %+v", hit)
	}
}

// A cold request records how long it waited for the replica to load and which
// replica the router picked.
func TestTraceColdLoad(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := fakeManager(t, 0)
		defer m.Close()
		svc := addService(m, "cold", 2)
		release := make(chan struct{})
		for _, e := range svc.replicas {
			e.prepare = func() (loader, error) {
				return func([]string, bool) (*endpoint, error) {
					<-release
					time.Sleep(5 * time.Millisecond)
					return traceEndpoint("cold", traceGenerate("cold")), nil
				}, nil
			}
		}
		ctx, sample := captureSample(t)
		done := make(chan error, 1)
		go func() {
			_, err := m.Chat(ctx, "cold", []contracts.Message{{Role: "user", Content: "wake up"}}, contracts.ChatOptions{MaxTokens: 4}, nil)
			done <- err
		}()
		synctest.Wait()
		close(release)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		s := sample()
		if s.Load < 5 || s.Replica != 0 || s.Route != string(routeLeastLoaded) {
			t.Fatalf("record: %+v", s)
		}
		if s.RequestID == "" || s.Model != "cold" || s.Finish != "stop" {
			t.Fatalf("record: %+v", s)
		}
	})
}

// A request that waits in the admission queue records the wait and the
// priority it was admitted at.
func TestTraceQueued(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		ep := traceEndpoint("queued", func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			<-release
			return contracts.Result{Text: "ok", PromptTokens: 1, CompletionTokens: 1, FinishReason: "stop"}, nil
		})
		ep.admission = scheduler.NewAdmission(1, 1, time.Minute)
		r := &Runtime{id: "queued", ep: ep}
		samples := make(chan observe.Sample, 2)
		errs := make(chan error, 2)
		ctx := observe.WithObserver(t.Context(), func(s observe.Sample) { samples <- s })
		go func() { _, err := r.Chat(ctx, nil, contracts.ChatOptions{MaxTokens: 4}, nil); errs <- err }()
		synctest.Wait()
		go func() { _, err := r.Chat(ctx, nil, contracts.ChatOptions{MaxTokens: 4, Priority: 5}, nil); errs <- err }()
		synctest.Wait()
		time.Sleep(time.Millisecond) // let the second request queue
		close(release)
		records := []observe.Sample{<-samples, <-samples}
		for range 2 {
			if err := <-errs; err != nil {
				t.Fatal(err)
			}
		}
		var queued observe.Sample
		for _, s := range records {
			if s.Priority == 5 {
				queued = s
			}
		}
		if queued.Queue < 1 || queued.Priority != 5 || queued.RequestID == "" {
			t.Fatalf("queued record: %+v", queued)
		}
	})
}

// A cancelled request still produces a record with the canceled outcome.
func TestTraceCancelled(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ep := traceEndpoint("cancelled", func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			<-ctx.Done()
			return contracts.Result{}, ctx.Err()
		})
		r := &Runtime{id: "cancelled", ep: ep}
		ctx, sample := captureSample(t)
		ctx, cancel := context.WithCancel(ctx)
		done := make(chan error, 1)
		go func() {
			_, err := r.Chat(ctx, nil, contracts.ChatOptions{MaxTokens: 4}, nil)
			done <- err
		}()
		synctest.Wait()
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		s := sample()
		if s.Outcome != "canceled" || s.RequestID == "" {
			t.Fatalf("record: %+v", s)
		}
	})
}

// The record and its JSON carry no prompt text and no identity values.
func TestTraceRedaction(t *testing.T) {
	const prompt = "CANARY-PROMPT-do-not-leak"
	const tenant = "tenant-secret-xyz"
	ep := traceEndpoint("redact", traceGenerate("answer"))
	r := &Runtime{id: "redact", ep: ep}
	ctx, sample := captureSample(t)
	ctx = observe.WithRequestID(ctx, "redact-1")
	msgs := []contracts.Message{{Role: "user", Content: prompt}}
	opt := contracts.ChatOptions{MaxTokens: 8, Identity: cache.Identity{Tenant: tenant, User: "user-secret"}}
	if _, err := r.Chat(ctx, msgs, opt, nil); err != nil {
		t.Fatal(err)
	}
	s := sample()
	body, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{prompt, tenant, "user-secret"} {
		if strings.Contains(string(body), secret) {
			t.Fatalf("record leaked %q: %s", secret, body)
		}
	}
	if s.PromptBytes != len(prompt) || len(s.PromptHash) != 8 || !s.Identity {
		t.Fatalf("record lost its fingerprints: %+v", s)
	}
}

// A trusted HTTP caller keeps its X-Request-Id; an untrusted caller cannot
// choose it. Errors and the debug ring carry the same id.
func TestTraceHTTPRequestID(t *testing.T) {
	observe.SetRing(observe.NewRing(8))
	defer observe.SetRing(nil)
	ep := traceEndpoint("http", traceGenerate("hi"))
	r := &Runtime{id: "http", ep: ep}
	h := server.RequireBearer(r.Handler(), "key")
	body := `{"model":"http","messages":[{"role":"user","content":"hello"}],"max_tokens":8}`

	// No credential: rejected before routing, no ring record.
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("X-Request-Id", "untrusted-id")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 401 || w.Header().Get("X-Request-Id") != "" {
		t.Fatalf("untrusted: %d %q", w.Code, w.Header().Get("X-Request-Id"))
	}

	// Bearer-authenticated caller: the id is honoured end to end.
	req = httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer key")
	req.Header.Set("X-Request-Id", "caller-123")
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 200 || w.Header().Get("X-Request-Id") != "caller-123" {
		t.Fatalf("trusted: %d %q %s", w.Code, w.Header().Get("X-Request-Id"), w.Body)
	}
	enabled, _, stored, _, records := observe.Requests()
	if !enabled || stored != 1 || len(records) != 1 || records[0].RequestID != "caller-123" {
		t.Fatalf("ring: %v %d %+v", enabled, stored, records)
	}
	if records[0].HTTP < 0 || records[0].Model != "http" {
		t.Fatalf("record: %+v", records[0])
	}

	// An error response names the same id.
	req = httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"missing","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer key")
	req.Header.Set("X-Request-Id", "error-id")
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 404 || !strings.Contains(w.Body.String(), `"request_id":"error-id"`) {
		t.Fatalf("error: %d %s", w.Code, w.Body)
	}

	// An invalid id is replaced, never echoed.
	req = httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer key")
	req.Header.Set("X-Request-Id", "bad id with spaces")
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if id := w.Header().Get("X-Request-Id"); id == "" || id == "bad id with spaces" {
		t.Fatalf("invalid id: %q", id)
	}
}

// The streaming final chunk carries the request id.
func TestTraceSSEFinalEvent(t *testing.T) {
	ep := traceEndpoint("sse", traceGenerate("hi"))
	r := &Runtime{id: "sse", ep: ep}
	h := server.RequireBearer(r.Handler(), "key")
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"sse","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"stream":true}`))
	req.Header.Set("Authorization", "Bearer key")
	req.Header.Set("X-Request-Id", "sse-1")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	body := w.Body.String()
	if !strings.Contains(body, `"request_id":"sse-1"`) || !strings.Contains(body, "[DONE]") {
		t.Fatalf("body: %s", body)
	}
}

// GET /debug/requests serves the ring and redacts content.
func TestDebugRequestsEndpoint(t *testing.T) {
	observe.SetRing(observe.NewRing(4))
	defer observe.SetRing(nil)
	const prompt = "CANARY-debug-do-not-leak"
	ep := traceEndpoint("dbg", traceGenerate("answer"))
	r := &Runtime{id: "dbg", ep: ep}
	h := server.RequireBearer(r.Handler(), "key")

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"dbg","messages":[{"role":"user","content":"`+prompt+`"}],"max_tokens":8}`))
	req.Header.Set("Authorization", "Bearer key")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}

	// The new stages have their own histograms, without request-id labels.
	var text strings.Builder
	if err := r.WriteMetrics(&text); err != nil {
		t.Fatal(err)
	}
	metrics := parseMetrics(t, text.String())
	if !hasMetric(metrics, "tingly_infer_request_http_seconds_count") || !hasMetric(metrics, "tingly_infer_request_load_wait_seconds_count") {
		t.Fatalf("missing stage histograms:\n%s", text.String())
	}

	// Protected like /metrics.
	if w := httptest.NewRecorder(); func() bool {
		h.ServeHTTP(w, httptest.NewRequest("GET", "/debug/requests", nil))
		return w.Code == 200
	}() {
		t.Fatal("debug endpoint served without a credential")
	}

	req = httptest.NewRequest("GET", "/debug/requests", nil)
	req.Header.Set("Authorization", "Bearer key")
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	var view struct {
		Enabled  bool             `json:"enabled"`
		Capacity int              `json:"capacity"`
		Stored   int              `json:"stored"`
		Requests []observe.Sample `json:"requests"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &view); err != nil {
		t.Fatal(err)
	}
	if !view.Enabled || view.Capacity != 4 || view.Stored != 1 || len(view.Requests) != 1 {
		t.Fatalf("view: %+v", view)
	}
	if strings.Contains(w.Body.String(), prompt) {
		t.Fatalf("debug endpoint leaked the prompt: %s", w.Body)
	}
	if view.Requests[0].RequestID == "" || view.Requests[0].PromptBytes != len(prompt) {
		t.Fatalf("record: %+v", view.Requests[0])
	}
}

// A batch item keeps its caller id and tracing context even when an item
// timeout rebinds the context.
func TestBatchItemRequestID(t *testing.T) {
	seen := make(chan string, 2)
	ep := batchEndpoint(1, 0, func(ctx context.Context, _ []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		seen <- observe.RequestID(ctx)
		return contracts.Result{FinishReason: "stop"}, nil
	})
	r := &Runtime{id: "batch-id", ep: ep}
	reqs := []contracts.BatchRequest{batchReq("job-7", "a", 0), batchReq("job-8", "b", 0)}
	if _, err := r.BatchChat(t.Context(), reqs, contracts.BatchOptions{ItemTimeout: time.Second}); err != nil {
		t.Fatal(err)
	}
	got := map[string]bool{<-seen: true, <-seen: true}
	if !got["job-7"] || !got["job-8"] {
		t.Fatalf("%v", got)
	}
}

// A batch leases one replica up front; every item's record carries that
// replica, the routing reason and the load wait.
func TestTraceBatchSeededRoute(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := fakeManager(t, 0)
		defer m.Close()
		svc := addService(m, "batched", 2)
		release := make(chan struct{})
		for _, e := range svc.replicas {
			e.prepare = func() (loader, error) {
				return func([]string, bool) (*endpoint, error) {
					<-release
					time.Sleep(5 * time.Millisecond)
					return traceEndpoint("batched", traceGenerate("ok")), nil
				}, nil
			}
		}
		samples := make(chan observe.Sample, 2)
		errs := make(chan error, 1)
		ctx := observe.WithObserver(t.Context(), func(s observe.Sample) { samples <- s })
		go func() {
			_, err := m.BatchChat(ctx, "batched", []contracts.BatchRequest{batchReq("b1", "one", 0), batchReq("b2", "two", 0)})
			errs <- err
		}()
		synctest.Wait()
		close(release)
		records := []observe.Sample{<-samples, <-samples}
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
		for _, s := range records {
			if s.Load < 5 || s.Route != string(routeLeastLoaded) || s.Replica != 0 {
				t.Fatalf("record: %+v", s)
			}
			if s.RequestID != "b1" && s.RequestID != "b2" {
				t.Fatalf("record: %+v", s)
			}
		}
	})
}
