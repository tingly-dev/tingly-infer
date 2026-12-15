package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// FuzzChatCompletions sends untrusted bodies and identity headers to the
// OpenAI chat endpoint, with and without trusted identity middleware. The
// handler must answer with a client error, never a panic or a 5xx, and must
// not let identity or priority reach the runtime from an untrusted source.
func FuzzChatCompletions(f *testing.F) {
	for _, body := range []string{
		`{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":-1}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"max_completion_tokens":8}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"priority":9}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"stop":["\n"]}`,
		`{"model":"m","messages":[],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"required"}`,
		`{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"x","type":"function","function":{"name":"f","arguments":"{}"}}]}]}`,
		`{"model":"other"}`, `{"model":"m"} {}`, `[`, ``,
	} {
		f.Add([]byte(body), "tenant", "", "", false)
		f.Add([]byte(body), "", "user", "session", true)
	}
	f.Fuzz(func(t *testing.T, body []byte, tenant, user, session string, trusted bool) {
		var seen *contracts.ChatOptions
		run := func(_ context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error, _ contracts.SessionRequest) (contracts.Result, error) {
			seen = &opt
			if emit != nil {
				if err := emit("ok"); err != nil {
					return contracts.Result{}, err
				}
			}
			return contracts.Result{Text: "ok", FinishReason: "stop"}, nil
		}
		var h http.Handler = Handler(map[string]Run{"m": run}, func() map[string]int { return nil }, func(io.Writer) error { return nil })
		if trusted {
			h = TrustIdentity(h, "k")
		}
		r := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body))
		r.Header.Set("Authorization", "Bearer k")
		sent := false
		for name, v := range map[string]string{TenantHeader: tenant, UserHeader: user, UserSessionHeader: session} {
			if v != "" {
				r.Header.Set(name, v)
				sent = true
			}
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code >= 500 {
			t.Fatalf("server error %d for %q", w.Code, body)
		}
		if w.Code != 200 {
			if seen != nil {
				t.Fatal("runtime reached for a rejected request")
			}
			return
		}
		if seen == nil {
			t.Fatal("200 without running the model")
		}
		if sent && !trusted {
			t.Fatal("identity headers accepted without trusted middleware")
		}
		if seen.Priority != 0 {
			t.Fatal("priority set from the request body")
		}
		if err := seen.Identity.Validate(); err != nil {
			t.Fatal(err)
		}
		if !trusted && seen.Identity != (cache.Identity{}) {
			t.Fatal("identity derived from an untrusted request")
		}
		var top map[string]json.RawMessage
		if json.Unmarshal(body, &top) == nil {
			if _, ok := top["priority"]; ok {
				t.Fatal("unknown priority field accepted")
			}
		}
	})
}
