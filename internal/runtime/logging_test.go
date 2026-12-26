package runtime

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

func TestErrorClass(t *testing.T) {
	cases := []struct {
		err         error
		class, code string
	}{
		{nil, "", ""},
		{context.Canceled, "canceled", "canceled"},
		{context.DeadlineExceeded, "canceled", "deadline_exceeded"},
		{scheduler.ErrBusy, "resource", "busy"},
		{ErrClosed, "resource", "closed"},
		{cache.ErrStale, "rejected", "stale"},
		{fmt.Errorf("wrapped: %w", ErrPolicy), "rejected", "policy"},
		{fmt.Errorf("wrapped: %w", ErrUnsupported), "rejected", "unsupported"},
		{ErrWorker, "backend", "worker"},
		{contracts.ErrBackend, "backend", "backend"},
		{errors.New("boom"), "invalid", "invalid"},
	}
	for _, tc := range cases {
		class, code := errorClass(tc.err)
		if class != tc.class || code != tc.code {
			t.Fatalf("errorClass(%v) = %q/%q, want %q/%q", tc.err, class, code, tc.class, tc.code)
		}
	}
}

// A request line names the same id returned to the client, carries the model,
// replica and duration, and never echoes the prompt.
func TestRequestLogMatchesClientRequestID(t *testing.T) {
	const prompt = "PROMPT-MUST-NOT-LEAK"
	ep := traceEndpoint("qwen2.5-0.5b-instruct", func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		if msgs[0].Content != prompt {
			t.Fatalf("handler saw %q", msgs[0].Content)
		}
		return contracts.Result{Text: "Paris", PromptTokens: 3, CompletionTokens: 2, FinishReason: "stop"}, nil
	})
	rt := &Runtime{id: ep.spec.ID, ep: ep}

	var buf bytes.Buffer
	lg, err := applog.New(&buf, "json", "debug")
	if err != nil {
		t.Fatal(err)
	}
	next := server.RequireBearer(rt.Handler(), "secret")
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(w, r.WithContext(applog.WithLogger(r.Context(), lg)))
	})

	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"max_tokens":8}`, ep.spec.ID, prompt)
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer secret")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("status %d: %s", w.Code, w.Body.String())
	}
	clientID := w.Header().Get(observe.RequestIDHeader)
	if clientID == "" {
		t.Fatal("response has no request id")
	}

	var record map[string]any
	dec := json.NewDecoder(&buf)
	for dec.More() {
		var m map[string]any
		if err := dec.Decode(&m); err != nil {
			t.Fatalf("decode log: %v", err)
		}
		if m["msg"] == "request" {
			record = m
		}
	}
	if record == nil {
		t.Fatalf("no request line in %s", buf.String())
	}
	for key, want := range map[string]any{
		"request_id": clientID,
		"model":      ep.spec.ID,
		"replica":    float64(0),
		"kind":       "chat",
		"outcome":    "ok",
		"level":      "info",
	} {
		if got := record[key]; got != want {
			t.Fatalf("%s = %#v, want %#v (line %v)", key, got, want, record)
		}
	}
	if d, ok := record["duration_ms"].(float64); !ok || d < 0 {
		t.Fatalf("duration_ms = %#v", record["duration_ms"])
	}
	if strings.Contains(buf.String(), prompt) {
		t.Fatal("prompt text reached the log")
	}
	if _, ok := record["error_class"]; ok {
		t.Fatalf("successful request carried an error class: %v", record)
	}
}

// A manager rejection before an endpoint runs (no replica available) still
// writes one request line, so busy requests can be counted and alerted on.
func TestManagerRejectionLogsBusyRequest(t *testing.T) {
	m := fakeManager(t, 0)
	addService(m, "busy", 1)
	e := m.one("busy")
	e.prepare = func() (loader, error) {
		return func([]string, bool) (*endpoint, error) { return nil, scheduler.ErrBusy }, nil
	}
	var buf bytes.Buffer
	lg, err := applog.New(&buf, "json", "debug")
	if err != nil {
		t.Fatal(err)
	}
	ctx := applog.WithLogger(t.Context(), lg)
	if _, err := m.Chat(ctx, "busy", []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 4}, nil); !errors.Is(err, ErrBusy) {
		t.Fatalf("err = %v", err)
	}
	var record map[string]any
	dec := json.NewDecoder(&buf)
	for dec.More() {
		var line map[string]any
		if err := dec.Decode(&line); err != nil {
			t.Fatal(err)
		}
		if line["msg"] == "request" {
			record = line
		}
	}
	if record == nil {
		t.Fatalf("no request line in %s", buf.String())
	}
	if record["model"] != "busy" || record["outcome"] != "busy" || record["level"] != "warn" {
		t.Fatalf("line = %v", record)
	}
	if record["error_class"] != "resource" || record["error_code"] != "busy" {
		t.Fatalf("line = %v", record)
	}
	if id, _ := record["request_id"].(string); id == "" {
		t.Fatalf("rejection has no request id: %v", record)
	}
}

func TestRequestLogErrorClass(t *testing.T) {
	ep := traceEndpoint("m", func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
		return contracts.Result{}, fmt.Errorf("%w: tools disabled", ErrPolicy)
	})
	rt := &Runtime{id: "m", ep: ep}
	var buf bytes.Buffer
	lg, err := applog.New(&buf, "json", "debug")
	if err != nil {
		t.Fatal(err)
	}
	ctx := applog.WithLogger(t.Context(), lg)
	if _, err := rt.Chat(ctx, []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 4}, nil); !errors.Is(err, ErrPolicy) {
		t.Fatalf("err = %v", err)
	}
	var record map[string]any
	dec := json.NewDecoder(&buf)
	for dec.More() {
		var m map[string]any
		if err := dec.Decode(&m); err != nil {
			t.Fatal(err)
		}
		if m["msg"] == "request" {
			record = m
		}
	}
	if record == nil {
		t.Fatalf("no request line in %s", buf.String())
	}
	if record["level"] != "error" || record["outcome"] != "error" {
		t.Fatalf("line = %v", record)
	}
	if record["error_class"] != "rejected" || record["error_code"] != "policy" {
		t.Fatalf("line = %v", record)
	}
	// Native entries still create their own correlation id.
	if id, _ := record["request_id"].(string); id == "" {
		t.Fatalf("native request line has no id: %v", record)
	}
}
