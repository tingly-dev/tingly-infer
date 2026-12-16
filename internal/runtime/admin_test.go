package runtime

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func askAdmin(t *testing.T, r *Runtime, id cache.Identity) {
	t.Helper()
	opt := contracts.ChatOptions{MaxTokens: 4, Prefix: cache.PrefixKey{Scope: "provider"}, Identity: id}
	if _, err := r.Chat(t.Context(), identityPrompt, opt, nil); err != nil {
		t.Fatal(err)
	}
}

func adminTestEndpoint() *endpoint {
	newKV := func() cache.State { return &byteKV{} }
	ep := &endpoint{admission: scheduler.NewAdmission(1, 0, 0),
		sessions: cache.New(4, 0, time.Minute, newKV), prefixes: cache.New(4, 2, time.Minute, newKV)}
	ep.close = func() error { ep.sessions.Close(); ep.prefixes.Close(); return nil }
	return ep
}

// A flush during a lease leaves the running request's KV intact and discards
// it when the request finishes.
func TestRuntimeFlushInFlight(t *testing.T) {
	r := identityRuntime(t)
	ids := make([]int, 0, 32)
	for _, b := range []byte(identityPrompt[0].Content) {
		ids = append(ids, int(b))
	}
	k, s := r.ep.prefixes.TakePrefix(cache.PrefixKey{Scope: "provider"}, cache.Identity{}, ids, nil)
	if s == nil {
		t.Fatal("no lease")
	}
	s.(*byteKV).tokens = ids
	reports, err := r.FlushCache(CacheFlushOptions{Model: "m", Prefixes: true, Offloaded: true})
	if err != nil || len(reports) != 1 || reports[0].Inflight != 1 || reports[0].Model != "m" {
		t.Fatalf("flush %+v %v", reports, err)
	}
	if n := s.Match(ids); n != len(ids)-1 {
		t.Fatalf("in-flight KV lost: match %d", n)
	}
	// A leased entry's state belongs to the request: the listing does not
	// read its retained tokens.
	if list, err := r.CacheSessions("m"); err != nil || len(list) != 1 || !list[0].Busy || list[0].Tokens != 0 {
		t.Fatalf("busy listing %+v %v", list, err)
	}
	r.ep.prefixes.Finish(k, true, len(ids), len(ids))
	st := r.Status().PrefixCache
	if st == nil || st.Entries != 0 {
		t.Fatalf("entry retained after flush: %+v", st)
	}
	if a := r.Status().CacheAdmin; a == nil || a.Flushes != 1 || a.FlushedInflight != 1 {
		t.Fatalf("stats %+v", a)
	}
}

// Scope and identity select entries; counts and unknown-model errors match
// the operator contract.
func TestRuntimeFlushAndForgetIdentity(t *testing.T) {
	r := identityRuntime(t)
	alice := cache.Identity{Tenant: "acme", User: "alice", Session: "c1"}
	bob := cache.Identity{Tenant: "acme", User: "bob", Session: "c1"}
	askAdmin(t, r, alice)
	askAdmin(t, r, bob)
	askAdmin(t, r, alice) // hit, refreshes alice's entry
	if st := r.Status().PrefixCache; st == nil || st.Entries != 2 {
		t.Fatalf("entries %+v", st)
	}
	reports, err := r.FlushCache(CacheFlushOptions{Model: "m", Scope: "provider", Identity: alice, Prefixes: true})
	if err != nil || len(reports) != 1 || reports[0].Entries != 1 {
		t.Fatalf("identity flush %+v %v", reports, err)
	}
	if _, err := r.FlushCache(CacheFlushOptions{Model: "other", Prefixes: true}); !errors.Is(err, ErrUnknownModel) {
		t.Fatalf("unknown model: %v", err)
	}
	// Forget is idempotent for an identity with nothing cached.
	forgets, err := r.ForgetCache("m", cache.Identity{Tenant: "other"})
	if err != nil || len(forgets) != 1 || forgets[0].PrefixEntries != 0 || forgets[0].Sessions != 0 {
		t.Fatalf("idle forget %+v %v", forgets, err)
	}
	if forgets, err = r.ForgetCache("", bob); err != nil || len(forgets) != 1 || forgets[0].PrefixEntries != 1 {
		t.Fatalf("forget %+v %v", forgets, err)
	}
	if a := r.Status().CacheAdmin; a == nil || a.Forgets != 2 || a.ForgottenEntries != 1 {
		t.Fatalf("stats %+v", a)
	}
}

// Session handles are listed redacted and can be forgotten by identity and
// handle; an unknown handle is ErrStale.
func TestRuntimeSessionsAndForget(t *testing.T) {
	r := identityRuntime(t)
	alice := cache.Identity{Tenant: "acme", User: "alice", Session: "c1"}
	opt := contracts.ChatOptions{MaxTokens: 4, Identity: alice}
	_, key, err := r.ChatSession(t.Context(), "ops", "", identityPrompt, opt, nil)
	if err != nil || key == "" {
		t.Fatal(key, err)
	}
	list, err := r.CacheSessions("m")
	if err != nil || len(list) != 1 {
		t.Fatalf("sessions %+v %v", list, err)
	}
	if s := list[0]; s.Model != "m" || s.Kind != "session" || s.Handle == "" || s.Handle == key || s.HandleHash == "" || s.IdentityHash == "" {
		t.Fatalf("session %+v", s)
	}
	raw, _ := json.Marshal(list)
	if strings.Contains(string(raw), key) || strings.Contains(string(raw), "ops") {
		t.Fatalf("raw handle or owner in listing: %s", raw)
	}
	if _, err := r.CacheSessions("other"); !errors.Is(err, ErrUnknownModel) {
		t.Fatalf("unknown model: %v", err)
	}
	rep, err := r.ForgetCacheSession("m", "native:ops", key, alice)
	if err != nil || rep.Sessions != 1 {
		t.Fatalf("forget %+v %v", rep, err)
	}
	if _, err := r.ForgetCacheSession("m", "native:ops", key, alice); !errors.Is(err, cache.ErrStale) {
		t.Fatalf("repeated forget: %v", err)
	}
	if list, err = r.CacheSessions(""); err != nil || len(list) != 0 {
		t.Fatalf("sessions after forget %+v %v", list, err)
	}
}

// Manager scopes operations per model and routes a multi-replica handle to
// the replica that owns it.
func TestManagerCacheAdmin(t *testing.T) {
	m := &Manager{max: 4, models: map[string]*service{}, weights: DefaultRouteWeights()}
	add := func(id string, replicas int) *service {
		svc := &service{config: ModelConfig{ID: id}}
		for i := 0; i < replicas; i++ {
			e := &managed{svc: svc, index: i, ep: adminTestEndpoint()}
			svc.replicas = append(svc.replicas, e)
			m.all = append(m.all, e)
		}
		m.models[id] = svc
		return svc
	}
	a := add("a", 2)
	add("b", 1)
	t.Cleanup(func() {
		for _, e := range m.all {
			e.ep.close()
		}
	})
	alice := cache.Identity{Tenant: "acme", User: "alice"}
	// Distinct scopes keep the entries from reusing each other's slot.
	for _, c := range []struct {
		ep    *endpoint
		scope string
	}{{a.replicas[0].ep, "s1"}, {a.replicas[0].ep, "s2"}, {m.models["b"].replicas[0].ep, "s1"}} {
		k, s := c.ep.prefixes.TakePrefix(cache.PrefixKey{Scope: c.scope}, alice, []int{1, 2, 3, 4}, nil)
		if s == nil {
			t.Fatal("no lease")
		}
		s.(*byteKV).tokens = []int{1, 2, 3, 4}
		c.ep.prefixes.Finish(k, true, 4, 0)
	}
	reps, err := m.FlushCache(CacheFlushOptions{Model: "a", Prefixes: true})
	if err != nil || len(reps) != 2 || reps[0].Model != "a" || reps[0].Replica != 0 || reps[0].Entries != 2 {
		t.Fatalf("flush %+v %v", reps, err)
	}
	if _, err := m.FlushCache(CacheFlushOptions{Model: "missing", Prefixes: true}); !errors.Is(err, ErrUnknownModel) {
		t.Fatalf("unknown model: %v", err)
	}
	// A session created by replica 1 is forgotten through its r1 handle.
	sessions := a.replicas[1].ep.sessions
	key, _, err := sessions.Take("new", "http:Bearer k", alice)
	if err != nil {
		t.Fatal(err)
	}
	sessions.Finish(key, true, 0, 0)
	list, err := m.CacheSessions("a")
	if err != nil || len(list) != 1 || list[0].Replica != 1 {
		t.Fatalf("sessions %+v %v", list, err)
	}
	rep, err := m.ForgetCacheSession("a", "http:Bearer k", "r1."+key, alice)
	if err != nil || rep.Replica != 1 || rep.Sessions != 1 {
		t.Fatalf("forget %+v %v", rep, err)
	}
	if _, err := m.ForgetCacheSession("a", "http:Bearer k", "r1."+key, alice); !errors.Is(err, cache.ErrStale) {
		t.Fatalf("repeated forget: %v", err)
	}
	reports, err := m.ForgetCache("", alice)
	if err != nil || len(reports) != 3 {
		t.Fatalf("forget all %+v %v", reports, err)
	}
	var buf bytes.Buffer
	if err := m.WriteMetrics(&buf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "tingly_infer_cache_flushes_total") || !strings.Contains(buf.String(), "tingly_infer_cache_forgets_total") {
		t.Fatalf("cache admin metrics missing:\n%s", buf.String())
	}
}
