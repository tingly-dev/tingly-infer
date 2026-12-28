package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func TestResolvePolicy(t *testing.T) {
	for _, o := range []CPUOptions{
		{SessionTTL: time.Second}, {Sessions: 1, SessionTTL: -1},
		{Policy: Policy{MaxOutputTokens: 512}},
		{Policy: Policy{MaxOutputTokens: -1}},
		{Policy: Policy{ContextOverflow: "bogus"}},
		{Backend: "llama", Sessions: 1},
	} {
		if _, err := o.resolve(testSpec(model.InklingID)); err == nil {
			t.Fatal(o)
		}
	}
	if _, err := (CPUOptions{Backend: "llama", Sessions: 1}).resolve(testSpec(model.Qwen35ID)); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	o, err := (CPUOptions{Policy: Policy{MaxOutputTokens: 511}}).resolve(testSpec(model.InklingID))
	if err != nil || o.Context != 512 {
		t.Fatal(o, err)
	}
	// An omitted policy stays backwards compatible; truncate survives resolve.
	o, err = (CPUOptions{}).resolve(testSpec(model.QwenID))
	if err != nil || o.Policy.ContextOverflow != contracts.OverflowError {
		t.Fatalf("default policy %+v %v", o.Policy, err)
	}
	if o, err = (CPUOptions{Policy: Policy{ContextOverflow: contracts.OverflowTruncate}}).resolve(testSpec(model.QwenID)); err != nil || o.Policy.ContextOverflow != contracts.OverflowTruncate {
		t.Fatalf("truncate policy %+v %v", o.Policy, err)
	}
}

func TestPolicyBeforeAdmission(t *testing.T) {
	ep := &endpoint{backend: "llama", caps: Capabilities{Tools: true, Streaming: true}, admission: scheduler.NewAdmission(1, 0, 0), policy: Policy{MaxOutputTokens: 16, DisableTools: true}}
	if err := ep.admission.Acquire(t.Context()); err != nil {
		t.Fatal(err)
	}
	defer ep.admission.Release()
	r := &Runtime{id: "m", ep: ep}
	for _, opt := range []contracts.ChatOptions{{MaxTokens: 17}, {MaxTokens: 1, Tools: []contracts.Tool{{}}}} {
		if _, err := r.Chat(t.Context(), nil, opt, nil); !errors.Is(err, ErrPolicy) {
			t.Fatal(err)
		}
	}
	if _, err := r.Chat(t.Context(), []contracts.Message{{Role: "tool"}}, contracts.ChatOptions{MaxTokens: 1}, nil); !errors.Is(err, ErrPolicy) {
		t.Fatal(err)
	}
	if _, err := r.Chat(t.Context(), nil, contracts.ChatOptions{EnableThinking: true}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if _, _, err := r.ChatSession(t.Context(), "alice", "", nil, contracts.ChatOptions{}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if _, err := r.Chat(t.Context(), nil, contracts.ChatOptions{MaxTokens: 16}, nil); !errors.Is(err, ErrBusy) {
		t.Fatal(err)
	}
	h := r.Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m","max_tokens":17,"stream":true}`)))
	if w.Code != 400 || w.Flushed || !strings.Contains(w.Body.String(), "exceeds 16") {
		t.Fatal(w.Code, w.Body)
	}
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m","max_tokens":1,"priority":5}`)))
	if w.Code != 400 || !strings.Contains(w.Body.String(), "priority") {
		t.Fatal("HTTP clients must not set priority", w.Code, w.Body)
	}
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/healthz", nil))
	var out struct{ Models map[string]Status }
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil || !reflect.DeepEqual(out.Models["m"], r.Status()) || !r.Capabilities().Tools || r.Status().Active != 1 || r.Status().Admission.Rejected != 1 {
		t.Fatal(w.Body, err)
	}
}

func TestManagedSessions(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		pool := cache.New(1, 0, time.Second, func() cache.State { return nil })
		defer pool.Close()
		ep := &endpoint{caps: Capabilities{SessionCache: true}, admission: scheduler.NewAdmission(1, 0, 0), sessions: pool,
			generate: func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
				return contracts.Result{}, nil
			}}
		r := Runtime{ep: ep}
		call := func(owner, key string, want error) string {
			t.Helper()
			_, k, err := r.ChatSession(t.Context(), owner, key, nil, contracts.ChatOptions{}, nil)
			if !errors.Is(err, want) || (err == nil) == (k == "") {
				t.Fatal(k, err)
			}
			return k
		}
		k := call("alice", "", nil)
		if r.Status().Sessions != 1 || r.Status().IdleTTL != "1s" {
			t.Fatal(r.Status())
		}
		call("bob", k, cache.ErrStale)
		if err := r.ForgetSession("bob", k); !errors.Is(err, cache.ErrStale) {
			t.Fatal(err)
		}
		if _, _, err := pool.Take(k, "http:alice", cache.Identity{}); !errors.Is(err, cache.ErrStale) {
			t.Fatal(err)
		}
		if call("alice", k, nil) != k {
			t.Fatal("changed key")
		}
		time.Sleep(2 * time.Second)
		synctest.Wait()
		call("alice", k, cache.ErrStale)
		k = call("alice", "", nil)
		if err := r.ForgetSession("alice", k); err != nil {
			t.Fatal(err)
		}
		call("alice", k, cache.ErrStale)
		k = call("alice", "", nil)
		ep.generate = func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
			return contracts.Result{}, context.Canceled
		}
		call("alice", k, context.Canceled)
		if r.Status().Sessions != 0 {
			t.Fatal("failed session retained")
		}
	})
}

func TestNativeSessionCheckpoint(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Library: lib, Sessions: 1, Policy: Policy{MaxOutputTokens: 12}})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if !r.Capabilities().SessionCache || !r.Capabilities().Tools || r.Capabilities().Thinking {
		t.Fatal(r.Status())
	}
	msgs := []contracts.Message{{Role: "user", Content: "中国的首都是哪里？请简短回答。"}}
	opt := contracts.ChatOptions{MaxTokens: 12}
	a, k, err := r.ChatSession(t.Context(), "alice", "", msgs, opt, nil)
	if err != nil || k == "" || a.CachedTokens != 0 {
		t.Fatal(a, err)
	}
	b, j, err := r.ChatSession(t.Context(), "alice", k, msgs, opt, nil)
	if err != nil || k != j || a.Text != b.Text || b.CachedTokens < 1 {
		t.Fatal(b, err)
	}
	t.Logf("reused %d tokens", b.CachedTokens)
	if err := r.ForgetSession("alice", k); err != nil {
		t.Fatal(err)
	}
}

// Policy fixtures do not require tokenizer or model files.
func testSpec(id string) model.Spec {
	s := model.Spec{Info: model.Info{ID: id, Sequences: id == model.QwenID || id == model.Qwen4BitID || id == model.Qwen3ID || id == model.SmolID}}
	if id == model.InklingID {
		s.SingleSequence = true
		s.MaxContext = 512
	}
	return s
}
