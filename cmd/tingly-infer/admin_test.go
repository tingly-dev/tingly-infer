package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
)

type fakeCacheAdmin struct {
	flush         []infer.CacheFlushReport
	flushErr      error
	lastFlush     infer.CacheFlushOptions
	forget        []infer.CacheForgetReport
	forgetErr     error
	lastForget    string
	lastForgetID  infer.Identity
	session       infer.CacheForgetReport
	sessionErr    error
	lastOwner     string
	lastKey       string
	sessions      []infer.CacheSession
	sessionsErr   error
	sessionsModel string
}

func (f *fakeCacheAdmin) FlushCache(opts infer.CacheFlushOptions) ([]infer.CacheFlushReport, error) {
	f.lastFlush = opts
	return f.flush, f.flushErr
}

func (f *fakeCacheAdmin) ForgetCache(model string, id infer.Identity) ([]infer.CacheForgetReport, error) {
	f.lastForget, f.lastForgetID = model, id
	return f.forget, f.forgetErr
}

func (f *fakeCacheAdmin) ForgetCacheSession(model, owner, key string, id infer.Identity) (infer.CacheForgetReport, error) {
	f.lastForget, f.lastForgetID, f.lastOwner, f.lastKey = model, id, owner, key
	return f.session, f.sessionErr
}

func (f *fakeCacheAdmin) CacheSessions(model string) ([]infer.CacheSession, error) {
	f.sessionsModel = model
	return f.sessions, f.sessionsErr
}

func adminServe(t *testing.T, backend cacheAdminBackend, method, path, key, body string) (int, map[string]any) {
	t.Helper()
	h := infer.RequireBearer(withCacheAdmin(http.NotFoundHandler(), backend), "key")
	var r *http.Request
	if body == "" {
		r = httptest.NewRequest(method, path, nil)
	} else {
		r = httptest.NewRequest(method, path, strings.NewReader(body))
	}
	if key != "" {
		r.Header.Set("Authorization", "Bearer "+key)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	var out map[string]any
	if w.Body.Len() > 0 {
		if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
			t.Fatalf("%s %s: %v: %s", method, path, err, w.Body.String())
		}
	}
	return w.Code, out
}

// The endpoints exist only behind the bearer check, and every route accepts
// exactly one HTTP method.
func TestCacheAdminAuthAndMethods(t *testing.T) {
	f := &fakeCacheAdmin{}
	for _, c := range []struct {
		method, path, key string
		want              int
	}{
		{"POST", "/admin/cache/flush", "", 401},
		{"POST", "/admin/cache/forget", "bad", 401},
		{"GET", "/admin/sessions", "", 401},
		{"GET", "/admin/cache/flush", "key", 405},
		{"POST", "/admin/sessions", "key", 405},
		{"GET", "/admin/cache/forget", "key", 405},
	} {
		if code, _ := adminServe(t, f, c.method, c.path, c.key, ""); code != c.want {
			t.Fatalf("%s %s key=%q: %d want %d", c.method, c.path, c.key, code, c.want)
		}
	}
}

func TestCacheAdminFlush(t *testing.T) {
	f := &fakeCacheAdmin{flush: []infer.CacheFlushReport{
		{Model: "m", Replica: 0, Entries: 2, Inflight: 1, Offloaded: 3},
		{Model: "m", Replica: 1, Entries: 4},
	}}
	code, body := adminServe(t, f, "POST", "/admin/cache/flush", "key",
		`{"model":"m","scope":"provider","identity":{"tenant":"acme","user":"alice"}}`)
	if code != 200 {
		t.Fatalf("%d %v", code, body)
	}
	if opts := f.lastFlush; opts.Model != "m" || opts.Scope != "provider" || opts.Identity.Tenant != "acme" || opts.Identity.User != "alice" || !opts.Prefixes || !opts.Offloaded {
		t.Fatalf("flush options %+v", opts)
	}
	if body["entries"].(float64) != 6 || body["inflight"].(float64) != 1 || body["offloaded"].(float64) != 3 {
		t.Fatalf("totals %v", body)
	}
	// A body may select only offloaded copies, but not neither source.
	if code, _ := adminServe(t, f, "POST", "/admin/cache/flush", "key", `{"prefixes":false,"offloaded":true}`); code != 200 || f.lastFlush.Prefixes || !f.lastFlush.Offloaded {
		t.Fatalf("offloaded only: %d %+v", code, f.lastFlush)
	}
	if code, _ := adminServe(t, f, "POST", "/admin/cache/flush", "key", `{"prefixes":false,"offloaded":false}`); code != 400 {
		t.Fatalf("both false: %d", code)
	}
	if code, _ := adminServe(t, f, "POST", "/admin/cache/flush", "key", `{"unexpected":1}`); code != 400 {
		t.Fatalf("unknown field: %d", code)
	}
	if code, _ := adminServe(t, f, "POST", "/admin/cache/flush", "key", `{"identity":`); code != 400 {
		t.Fatalf("malformed: %d", code)
	}
}

func TestCacheAdminForget(t *testing.T) {
	f := &fakeCacheAdmin{forget: []infer.CacheForgetReport{
		{Model: "m", Replica: 0, Sessions: 1, PrefixEntries: 2, Offloaded: 1},
	}}
	code, body := adminServe(t, f, "POST", "/admin/cache/forget", "key",
		`{"model":"m","identity":{"tenant":"acme","user":"alice","session":"c1"}}`)
	if code != 200 || f.lastForget != "m" || f.lastForgetID.User != "alice" {
		t.Fatalf("%d %v %+v", code, body, f.lastForgetID)
	}
	if body["sessions"].(float64) != 1 || body["prefix_entries"].(float64) != 2 || body["offloaded"].(float64) != 1 {
		t.Fatalf("totals %v", body)
	}
	for _, c := range []struct {
		body string
		want int
	}{
		{`{}`, 400},
		{`{"identity":{}}`, 400},
		{`{"session":{}}`, 400},
	} {
		if code, _ := adminServe(t, f, "POST", "/admin/cache/forget", "key", c.body); code != c.want {
			t.Fatalf("%s: %d want %d", c.body, code, c.want)
		}
	}

	// The HTTP namespace owns the handle unless a native owner is named.
	f.session = infer.CacheForgetReport{Model: "m", Sessions: 1}
	if code, _ := adminServe(t, f, "POST", "/admin/cache/forget", "key", `{"session":{"key":"r1.abc"}}`); code != 200 || f.lastOwner != "http:Bearer key" || f.lastKey != "r1.abc" {
		t.Fatalf("http owner: %d %q %q", code, f.lastOwner, f.lastKey)
	}
	if code, _ := adminServe(t, f, "POST", "/admin/cache/forget", "key", `{"session":{"owner":"ops","key":"abc"}}`); code != 200 || f.lastOwner != "native:ops" {
		t.Fatalf("native owner: %d %q", code, f.lastOwner)
	}
	// An identity-bound handle needs its identity to match the stored owner.
	if code, _ := adminServe(t, f, "POST", "/admin/cache/forget", "key",
		`{"session":{"key":"abc"},"identity":{"tenant":"acme","user":"alice"}}`); code != 200 || f.lastForgetID.User != "alice" || f.lastKey != "abc" {
		t.Fatalf("identity-bound handle: %d %+v %q", code, f.lastForgetID, f.lastKey)
	}
	f.sessionErr = infer.ErrStale
	if code, _ := adminServe(t, f, "POST", "/admin/cache/forget", "key", `{"session":{"key":"gone"}}`); code != 404 {
		t.Fatalf("unknown handle: %d", code)
	}
	f.sessionErr = infer.ErrBusy
	if code, _ := adminServe(t, f, "POST", "/admin/cache/forget", "key", `{"session":{"key":"busy"}}`); code != 409 {
		t.Fatalf("busy handle: %d", code)
	}
}

func TestCacheAdminSessions(t *testing.T) {
	f := &fakeCacheAdmin{sessions: []infer.CacheSession{{
		Model: "m",
		SessionInfo: infer.SessionInfo{Kind: "session", Handle: "abcd…1234", HandleHash: "1234",
			AgeSeconds: 2, IdleSeconds: 1},
	}}}
	code, body := adminServe(t, f, "GET", "/admin/sessions?model=m", "key", "")
	if code != 200 || f.sessionsModel != "m" || body["count"].(float64) != 1 {
		t.Fatalf("%d %v model=%q", code, body, f.sessionsModel)
	}
	// An idle server still returns an array, not null.
	f.sessions = nil
	if code, body = adminServe(t, f, "GET", "/admin/sessions", "key", ""); code != 200 || body["sessions"] == nil {
		t.Fatalf("empty listing: %d %v", code, body)
	}
	f.sessionsErr = errors.New("unknown model")
	if code, _ := adminServe(t, f, "GET", "/admin/sessions", "key", ""); code != 500 {
		t.Fatalf("backend error: %d", code)
	}
}

// Audit lines name the action and a bearer hash, never the scope, identity or
// session handle an operator supplied.
func TestCacheAdminAuditLog(t *testing.T) {
	var buf bytes.Buffer
	old, oldFlags := log.Writer(), log.Flags()
	log.SetOutput(&buf)
	log.SetFlags(0)
	defer func() { log.SetOutput(old); log.SetFlags(oldFlags) }()

	f := &fakeCacheAdmin{}
	adminServe(t, f, "POST", "/admin/cache/flush", "key",
		`{"model":"m","scope":"secret-scope","identity":{"tenant":"secret-tenant","user":"alice"}}`)
	adminServe(t, f, "POST", "/admin/cache/forget", "key",
		`{"model":"m","session":{"owner":"secret-owner","key":"secret-handle"}}`)
	adminServe(t, f, "GET", "/admin/sessions", "key", "")

	sum := sha256.Sum256([]byte("Bearer key"))
	actor := hex.EncodeToString(sum[:8])
	out := buf.String()
	for _, want := range []string{"action=cache-flush", "action=cache-forget-session", "action=cache-sessions", "actor=" + actor} {
		if !strings.Contains(out, want) {
			t.Fatalf("audit log missing %q:\n%s", want, out)
		}
	}
	for _, raw := range []string{"secret-scope", "secret-tenant", "alice", "secret-owner", "secret-handle", "Bearer key"} {
		if strings.Contains(out, raw) {
			t.Fatalf("audit log leaked %q:\n%s", raw, out)
		}
	}
}

func TestCacheAdminBodyLimit(t *testing.T) {
	f := &fakeCacheAdmin{}
	big := `{"model":"` + strings.Repeat("m", adminBodyLimit) + `"}`
	if code, _ := adminServe(t, f, "POST", "/admin/cache/flush", "key", big); code != 400 {
		t.Fatalf("oversized body: %d", code)
	}
}

var _ cacheAdminBackend = (*fakeCacheAdmin)(nil)
