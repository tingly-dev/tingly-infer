package runtime

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// policyHandler serves the fake model behind a deployment policy.
func policyHandler(t *testing.T, script string, p Policy) (*fakeDecoder, func(string) completionOrError) {
	m, f := fakeModel(t, script)
	h := modelHandler(map[string]*endpoint{"fake": {caps: Capabilities{Streaming: true}, generate: m.Chat, policy: p,
		admission: scheduler.NewAdmission(1, 0, 0), window: m.Window, observations: new(observe.Recorder)}})
	return f, func(body string) completionOrError {
		w := post(h, body)
		var c completionOrError
		c.Status = w.Code
		json.Unmarshal(w.Body.Bytes(), &c.completion)
		return c
	}
}

type completionOrError struct {
	completion
	Status int
}

func (c completionOrError) finish() string {
	if len(c.Choices) != 1 {
		return ""
	}
	return c.Choices[0].FinishReason
}

// An omitted limit uses the context left after the prompt, capped by the
// deployment default and policy; explicit limits keep their validation.
func TestOmittedMaxTokens(t *testing.T) {
	window := 1024
	long := strings.Repeat("x", window+64)
	// The chat template adds a few tokens around the user text.
	// Each byte of the user text is one token of the fake vocabulary.
	m, _ := fakeModel(t, "")
	r, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "y"}}, contracts.ChatOptions{MaxTokens: 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	near := func(free int) string { return strings.Repeat("y", window-r.PromptTokens+1-free) }
	msg := func(content, fields string) string {
		if fields != "" {
			fields = "," + fields
		}
		b, _ := json.Marshal(content)
		return `{"model":"fake","messages":[{"role":"user","content":` + string(b) + `}]` + fields + `}`
	}

	t.Run("short prompt", func(t *testing.T) {
		f, do := policyHandler(t, "abc", Policy{})
		c := do(msg("hi", ""))
		if c.Status != 200 || c.finish() != "stop" || c.Usage.Completion != 3 || f.limit != window-len(f.prompt) {
			t.Fatalf("%+v limit=%d prompt=%d", c, f.limit, len(f.prompt))
		}
	})
	t.Run("near-full context", func(t *testing.T) {
		f, do := policyHandler(t, long, Policy{})
		c := do(msg(near(5), ""))
		if c.Status != 200 || c.finish() != "length" || c.Usage.Completion != 5 || f.limit != 5 {
			t.Fatalf("%+v limit=%d", c, f.limit)
		}
	})
	t.Run("full context", func(t *testing.T) {
		_, do := policyHandler(t, long, Policy{})
		if c := do(msg(near(0), "")); c.Status != 400 {
			t.Fatalf("%+v", c)
		}
	})
	t.Run("default cap", func(t *testing.T) {
		f, do := policyHandler(t, long, Policy{DefaultMaxTokens: 7})
		if c := do(msg("hi", "")); c.Status != 200 || c.finish() != "length" || c.Usage.Completion != 7 || f.limit != 7 {
			t.Fatalf("%+v limit=%d", c, f.limit)
		}
	})
	t.Run("policy cap", func(t *testing.T) {
		f, do := policyHandler(t, long, Policy{MaxOutputTokens: 16, DefaultMaxTokens: 100})
		if c := do(msg("hi", "")); c.Status != 200 || c.finish() != "length" || c.Usage.Completion != 16 || f.limit != 16 {
			t.Fatalf("%+v limit=%d", c, f.limit)
		}
		if c := do(msg("hi", `"max_tokens":17`)); c.Status != 400 {
			t.Fatalf("over policy cap: %+v", c)
		}
		if c := do(msg("hi", `"max_completion_tokens":16`)); c.Status != 200 || c.finish() != "length" || c.Usage.Completion != 16 {
			t.Fatalf("at policy cap: %+v", c)
		}
	})
	t.Run("explicit", func(t *testing.T) {
		f, do := policyHandler(t, long, Policy{})
		if c := do(msg("hi", `"max_tokens":2`)); c.Status != 200 || c.finish() != "length" || c.Usage.Completion != 2 || f.limit != 2 {
			t.Fatalf("%+v limit=%d", c, f.limit)
		}
		for _, fields := range []string{`"max_tokens":0`, `"max_tokens":-1`, `"max_tokens":1024`, `"max_completion_tokens":5000`} {
			if c := do(msg("hi", fields)); c.Status != 400 {
				t.Fatalf("%s: %+v", fields, c)
			}
		}
		// An explicit limit is not shrunk to fit the prompt.
		if c := do(msg(near(5), `"max_tokens":6`)); c.Status != 400 {
			t.Fatalf("explicit over context: %+v", c)
		}
	})
	t.Run("stream", func(t *testing.T) {
		m, f := fakeModel(t, long)
		h := chatHandler("fake", 1, m.Chat)
		text, reason := readStream(t, post(h, msg(near(4), `"stream":true`)))
		if reason != "length" || text != long[:4] || f.limit != 4 {
			t.Fatalf("%q %q limit=%d", text, reason, f.limit)
		}
	})
}

// Native callers keep the explicit budget: zero is still rejected.
func TestNativeMaxTokensUnchanged(t *testing.T) {
	m, _ := fakeModel(t, "abc")
	if _, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{}, nil); err == nil {
		t.Fatal("MaxTokens 0 accepted")
	}
}

// The stories demo backend sizes an omitted limit from its own tokenizer.
func TestStoriesOmittedMaxTokens(t *testing.T) {
	var got int
	h := handler(ModelID, 1, func(_ context.Context, _ string, limit int) (contracts.Result, error) {
		got = limit
		return contracts.Result{FinishReason: "length", CompletionTokens: limit}, nil
	}, func(string) int { return 10 })
	if contracts.FitOutput(window, 10, 0) != window-10 {
		t.Fatal("zero limit not defaulted")
	}
	for body, want := range map[string]int{`{"model":"` + ModelID + `","messages":[{"role":"user","content":"hi"}]}`: window - 10,
		`{"model":"` + ModelID + `","messages":[{"role":"user","content":"hi"}],"max_tokens":9}`: 9} {
		if w := post(h, body); w.Code != 200 || got != want {
			t.Fatalf("%d %s limit=%d want %d", w.Code, w.Body, got, want)
		}
	}
}

func TestRequestOptionsFit(t *testing.T) {
	for body, fit := range map[string]bool{`{}`: true, `{"max_tokens":5}`: false, `{"max_completion_tokens":5}`: false} {
		var req server.ChatRequest
		if err := json.Unmarshal([]byte(body), &req); err != nil {
			t.Fatal(err)
		}
		opt, err := req.Options()
		if err != nil || opt.FitContext != fit || fit != (opt.MaxTokens == 0) {
			t.Fatal(body, opt.MaxTokens, opt.FitContext, err)
		}
	}
}
