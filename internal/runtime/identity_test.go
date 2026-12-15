package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

type byteKV struct{ tokens []int }

func (k *byteKV) Match(ids []int) int { return cache.ReusablePrefix(k.tokens, ids) }
func (k *byteKV) Retained() int       { return len(k.tokens) }
func (*byteKV) Dispose()              {}

// identityRuntime encodes message bytes as tokens and reports real reuse
// through whichever KV state the endpoint leased for the request.
func identityRuntime(t *testing.T) *Runtime {
	newKV := func() cache.State { return &byteKV{} }
	ep := &endpoint{caps: Capabilities{Streaming: true, SessionCache: true, PrefixCache: true}, admission: scheduler.NewAdmission(1, 0, 0),
		sessions: cache.New(4, 0, time.Minute, newKV), prefixes: cache.New(4, 4, time.Minute, newKV),
		generate: func(_ context.Context, msgs []contracts.Message, opt contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			var ids []int
			for _, m := range msgs {
				for _, b := range []byte(m.Content) {
					ids = append(ids, int(b))
				}
			}
			res := contracts.Result{PromptTokens: len(ids), Text: "ok"}
			if kv, ok := contracts.Session(opt, ids, nil).(*byteKV); ok {
				res.CachedTokens = kv.Match(ids)
				kv.tokens = ids
			}
			return res, nil
		}}
	ep.close = func() error { ep.sessions.Close(); ep.prefixes.Close(); return nil }
	r := &Runtime{id: "m", ep: ep}
	t.Cleanup(func() { r.Close() })
	return r
}

var identityPrompt = []contracts.Message{{Role: "user", Content: "the same long system prompt and question"}}

func TestNativeIdentityIsolation(t *testing.T) {
	r := identityRuntime(t)
	// TB derives one Scope from the shared provider credential.
	ask := func(id cache.Identity) int {
		t.Helper()
		res, err := r.Chat(t.Context(), identityPrompt, contracts.ChatOptions{MaxTokens: 4, Prefix: cache.PrefixKey{Scope: "provider"}, Identity: id}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return res.CachedTokens
	}
	alice := cache.Identity{Tenant: "acme", User: "alice", Session: "c1"}
	bob := cache.Identity{Tenant: "acme", User: "bob", Session: "c1"}
	if ask(alice) != 0 || ask(bob) != 0 {
		t.Fatal("cold request hit another user's prefix")
	}
	if ask(alice) == 0 || ask(bob) == 0 {
		t.Fatal("same user did not reuse")
	}
	if err := r.ForgetIdentity(cache.Identity{Tenant: "acme", User: "alice"}); err != nil {
		t.Fatal(err)
	}
	if ask(alice) != 0 || ask(bob) == 0 {
		t.Fatal("ForgetIdentity scope")
	}

	// Explicit handles: same owner (provider), different end users.
	opt := contracts.ChatOptions{MaxTokens: 4, Identity: alice}
	_, key, err := r.ChatSession(t.Context(), "provider", "", identityPrompt, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	opt.Identity = bob
	if _, _, err := r.ChatSession(t.Context(), "provider", key, identityPrompt, opt, nil); !errors.Is(err, cache.ErrStale) {
		t.Fatal("bob used alice's handle", err)
	}
	opt.Identity = alice
	res, next, err := r.ChatSession(t.Context(), "provider", key, identityPrompt, opt, nil)
	if err != nil || next != key || res.CachedTokens == 0 {
		t.Fatal(res, err)
	}
	if err := r.ForgetSession("provider", key); !errors.Is(err, cache.ErrStale) {
		t.Fatal("identity-less forget removed alice's handle", err)
	}
	if err := r.ForgetSessionAs("provider", key, bob); !errors.Is(err, cache.ErrStale) {
		t.Fatal("bob removed alice's handle", err)
	}
	if err := r.ForgetSessionAs("provider", key, alice); err != nil {
		t.Fatal(err)
	}
	if err := r.ForgetIdentity(cache.Identity{}); !errors.Is(err, cache.ErrIdentity) {
		t.Fatal(err)
	}
}

func TestNativeWithoutIdentityKeepsSharing(t *testing.T) {
	r := identityRuntime(t)
	opt := contracts.ChatOptions{MaxTokens: 4, Prefix: cache.PrefixKey{Scope: "provider"}}
	for i, want := range []bool{false, true} {
		res, err := r.Chat(t.Context(), identityPrompt, opt, nil)
		if err != nil || (res.CachedTokens > 0) != want {
			t.Fatal(i, res, err)
		}
	}
	// No scope and no identity: no automatic cache at all.
	res, err := r.Chat(t.Context(), identityPrompt, contracts.ChatOptions{MaxTokens: 4}, nil)
	if err != nil || res.CachedTokens != 0 || r.Status().PrefixCache.Entries != 1 {
		t.Fatal(res, err)
	}
}

func TestWorkerIdentityHeaders(t *testing.T) {
	r := identityRuntime(t)
	trusted := server.TrustIdentity(r.Handler(), "gw")
	plain := server.RequireBearer(r.Handler(), "gw")
	send := func(trust bool, body string, headers map[string]string) (int, int, string) {
		t.Helper()
		req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
		for k, v := range headers {
			req.Header.Set(k, v)
		}
		w := httptest.NewRecorder()
		if trust {
			trusted.ServeHTTP(w, req)
		} else {
			plain.ServeHTTP(w, req)
		}
		var out struct {
			Usage struct {
				Details struct {
					Cached int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			}
		}
		json.Unmarshal(w.Body.Bytes(), &out)
		return w.Code, out.Usage.Details.Cached, w.Header().Get(server.SessionHeader)
	}
	body := `{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"the same long system prompt and question"}]}`
	user := func(name string) map[string]string {
		return map[string]string{"Authorization": "Bearer gw", server.TenantHeader: "acme", server.UserHeader: name}
	}
	if code, _, _ := send(false, body, user("alice")); code != 400 {
		t.Fatal("untrusted worker accepted identity headers", code)
	}
	if code, _, _ := send(true, body, map[string]string{server.UserHeader: "alice"}); code != 401 {
		t.Fatal("identity without the gateway credential", code)
	}
	if code, _, _ := send(true, strings.Replace(body, `"model"`, `"identity":{"user":"x"},"model"`, 1), user("alice")); code != 400 {
		t.Fatal("body identity accepted", code)
	}
	for i, tc := range []struct {
		user   string
		cached bool
	}{{"alice", false}, {"bob", false}, {"alice", true}, {"bob", true}} {
		code, cached, _ := send(true, body, user(tc.user))
		if code != 200 || (cached > 0) != tc.cached {
			t.Fatal(i, code, cached)
		}
	}
	// Explicit handles are bound to the identity behind the same credential.
	h := user("alice")
	h[server.SessionHeader] = "new"
	code, _, key := send(true, body, h)
	if code != 200 || key == "" {
		t.Fatal(code)
	}
	h = user("bob")
	h[server.SessionHeader] = key
	if code, _, _ := send(true, body, h); code != 409 {
		t.Fatal("bob reused alice's handle", code)
	}
	h = user("alice")
	h[server.SessionHeader] = key
	if code, cached, _ := send(true, body, h); code != 200 || cached == 0 {
		t.Fatal(code, cached)
	}
	// No identity headers: the trusted worker behaves like before.
	if code, cached, _ := send(true, body, map[string]string{"Authorization": "Bearer gw"}); code != 200 || cached != 0 {
		t.Fatal(code, cached)
	}
}
