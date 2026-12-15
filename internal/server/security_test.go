package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func securityHandler(t *testing.T, batch BatchRun) http.Handler {
	t.Helper()
	run := func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error) {
		return contracts.Result{Text: "ok", FinishReason: "stop"}, nil
	}
	return HandlerWithModels(map[string]Run{"m": run}, nil, nil, nil, func() map[string]int { return nil }, nil, nil, batch)
}

// The worker answers JSON and carries no proxy or browser-facing defaults: it
// sets no Server identity, advertises no CORS origin and asks browsers not to
// sniff a response.
func TestResponseHeaders(t *testing.T) {
	h := securityHandler(t, nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	if got := w.Header().Get("X-Content-Type-Options"); got != "nosniff" {
		t.Fatalf("X-Content-Type-Options = %q", got)
	}
	for _, name := range []string{"Server", "Access-Control-Allow-Origin", "Access-Control-Allow-Credentials"} {
		if got := w.Header().Get(name); got != "" {
			t.Fatalf("%s = %q", name, got)
		}
	}
}

// An unknown path is caller input and is not repeated in the error body.
func TestUnknownEndpointDoesNotEchoPath(t *testing.T) {
	h := securityHandler(t, nil)
	path := "/v1/does-not-exist"
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", path, nil))
	if w.Code != 404 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	if strings.Contains(w.Body.String(), "does-not-exist") {
		t.Fatalf("response echoed the request path: %s", w.Body)
	}
}

// A handler built without a metrics source answers 404 instead of panicking.
func TestMetricsWithoutSource(t *testing.T) {
	h := securityHandler(t, nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/metrics", nil))
	if w.Code != 404 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
}

// Batch items are held to the same prompt budget as a single request.
func TestBatchItemHonoursPromptLimit(t *testing.T) {
	batch := func(_ context.Context, id string, reqs []contracts.BatchRequest) ([]contracts.BatchResult, error) {
		out := make([]contracts.BatchResult, len(reqs))
		for i := range reqs {
			out[i] = contracts.BatchResult{ID: reqs[i].ID, Index: i}
		}
		return out, nil
	}
	h := securityHandler(t, batch)
	send := func(text string) *httptest.ResponseRecorder {
		body, err := json.Marshal(map[string]any{
			"model": "m",
			"requests": []any{map[string]any{
				"id":       "x",
				"messages": []any{map[string]any{"role": "user", "content": text}},
			}},
		})
		if err != nil {
			t.Fatal(err)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/batches", bytes.NewReader(body)))
		return w
	}
	if w := send("hello"); w.Code != 200 {
		t.Fatalf("valid item: %d %s", w.Code, w.Body)
	}
	w := send(strings.Repeat("a", maxTextBytes+1))
	if w.Code != 400 || !strings.Contains(w.Body.String(), "request text exceeds") {
		t.Fatalf("oversized item: %d %s", w.Code, w.Body)
	}
}
