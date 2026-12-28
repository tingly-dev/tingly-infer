package runtime

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// sessionReplicas gives each fake replica a session pool and makes it answer
// with its device name, so routing decisions are visible in results.
func sessionReplicas(t *testing.T, m *Manager, id string, n int) *service {
	t.Helper()
	svc := addService(m, id, n)
	svc.config.Options.Sessions = 1
	for _, e := range svc.replicas {
		load, _ := e.prepare()
		e.prepare = func() (loader, error) {
			return func(avoid []string, _ bool) (*endpoint, error) {
				ep, err := load(avoid, false)
				if err != nil {
					return nil, err
				}
				ep.caps.SessionCache = true
				ep.sessions = cache.New(2, 0, time.Minute, func() cache.State { return nil })
				name := ep.deviceNames
				ep.generate = func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
					return contracts.Result{Text: name}, nil
				}
				return ep, nil
			}, nil
		}
	}
	return svc
}

// fakeKV is a prefix cache state over a deterministic token sequence.
type fakeKV struct{ tokens []int }

func (s *fakeKV) Match(ids []int) int { return cache.ReusablePrefix(s.tokens, ids) }
func (s *fakeKV) Retained() int       { return len(s.tokens) }
func (s *fakeKV) Dispose()            {}

// fakeTokens maps a history to stable token IDs, one per byte, so two
// requests sharing a system prompt share a long prefix.
func fakeTokens(msgs []contracts.Message) []int {
	var ids []int
	for _, m := range msgs {
		ids = append(ids, int(':'), int(' '))
		for _, b := range []byte(m.Role + ":" + m.Content) {
			ids = append(ids, int(b))
		}
		ids = append(ids, 0)
	}
	return ids
}

// prefixReplicas gives each fake replica a real prefix pool and a generate
// that tokenizes deterministically and reuses the pool the endpoint binds, so
// tests exercise the same index the router consults. The answer names the
// replica. A system prompt starting with "pin:" carries a cache_control
// breakpoint.
func prefixReplicas(t *testing.T, m *Manager, id string, n, slots int) *service {
	t.Helper()
	svc := addService(m, id, n)
	for _, e := range svc.replicas {
		load, err := e.prepare()
		if err != nil {
			t.Fatal(err)
		}
		e.prepare = func() (loader, error) {
			return func(avoid []string, _ bool) (*endpoint, error) {
				ep, err := load(avoid, false)
				if err != nil {
					return nil, err
				}
				ep.prefixes = cache.New(slots, 1, time.Minute, func() cache.State { return &fakeKV{} })
				ep.caps.PrefixCache = true
				ep.generate = prefixGenerate(ep.deviceNames)
				return ep, nil
			}, nil
		}
	}
	return svc
}

func prefixGenerate(name string) chatFunc {
	return func(_ context.Context, msgs []contracts.Message, opt contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		ids := fakeTokens(msgs)
		var marks []cache.Breakpoint
		if len(msgs) > 0 && strings.HasPrefix(msgs[0].Content, "pin:") {
			marks = []cache.Breakpoint{{Tokens: len(ids) - 1, TTL: time.Hour}}
		}
		reused := 0
		if kv, ok := contracts.Session(opt, ids, marks).(*fakeKV); ok {
			reused = kv.Match(ids)
			kv.tokens = slices.Clone(ids)
		}
		return contracts.Result{Text: name, PromptTokens: len(ids), CachedTokens: reused}, nil
	}
}

// scopePrompt is a stable long history for one sharing scope.
func scopePrompt(scope string) []contracts.Message {
	return []contracts.Message{
		{Role: "system", Content: strings.Repeat(scope+" shared policy line. ", 8)},
		{Role: "user", Content: "answer briefly"},
	}
}

// pinnedPrompt is scopePrompt with a cache_control breakpoint.
func pinnedPrompt(scope string) []contracts.Message {
	return []contracts.Message{
		{Role: "system", Content: "pin: " + strings.Repeat(scope+" pinned policy line. ", 8)},
		{Role: "user", Content: "answer briefly"},
	}
}

func TestReplicaLoadBalancing(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := addService(m, "chat", 3)
	ctx := t.Context()
	// Each replica has one slot: saturating one replica scales out lazily.
	a, _, err := m.acquireRoute(ctx, svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := m.acquireRoute(ctx, svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil || b == a {
		t.Fatal("second request did not use another replica", err)
	}
	if s := m.Status()["chat"]; s.Leases != 2 || s.Loads != 2 || s.State != "running" || len(s.Replicas) != 3 || s.Replicas[2].State != "registered" {
		t.Fatal(s)
	}
	// Release one: the next request reuses the idle ready replica, no new load.
	m.release(a)
	c, _, err := m.acquireRoute(ctx, svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil || c != a || m.Status()["chat"].Loads != 2 {
		t.Fatal("expected least-loaded ready replica", err)
	}
	m.release(b)
	m.release(c)
	// Per-replica idle unload keeps the other replica ready.
	if err := m.Unload("chat"); err != nil {
		t.Fatal(err)
	}
	if s := m.Status()["chat"]; s.Unloads != 2 || s.State != "registered" {
		t.Fatal(s)
	}
}

func TestReplicaFailover(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := addService(m, "chat", 2)
	broken := svc.replicas[0]
	broken.prepare = func() (loader, error) {
		return func([]string, bool) (*endpoint, error) { return nil, errors.New("device lost") }, nil
	}
	e, ep, err := m.acquireRoute(t.Context(), svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil || e != svc.replicas[1] || ep.deviceNames != "chat1" {
		t.Fatal("did not fall through to the healthy replica", err)
	}
	m.release(e)
	s := m.Status()["chat"]
	if s.Replicas[0].Failures != 1 || s.Replicas[0].State != "registered" || s.Replicas[1].State != "idle" {
		t.Fatal(s)
	}
	// The healthy ready replica is preferred, the broken one is not retried.
	e, _, err = m.acquireRoute(t.Context(), svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil || e != svc.replicas[1] || m.Status()["chat"].Replicas[0].Failures != 1 {
		t.Fatal(err)
	}
	m.release(e)
	// When every replica fails the last error is returned.
	svc.replicas[1].prepare = broken.prepare
	if err := m.Unload("chat"); err != nil {
		t.Fatal(err)
	}
	if _, _, err := m.acquireRoute(t.Context(), svc, -1, cache.PrefixKey{}, cache.Identity{}, ""); err == nil || !strings.Contains(err.Error(), "device lost") {
		t.Fatal(err)
	}
}

func TestReplicaSessionAffinity(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	sessionReplicas(t, m, "chat", 2)
	run := m.route("chat")
	call := func(key string, want error) (string, string) {
		t.Helper()
		var next string
		res, err := run(t.Context(), nil, contracts.ChatOptions{}, nil, contracts.SessionRequest{Key: key, Owner: "http:alice", Publish: func(k string) { next = k }})
		if !errors.Is(err, want) {
			t.Fatal(key, err)
		}
		return res.Text, next
	}
	served, key := call("new", nil)
	if served != "chat0" || !strings.HasPrefix(key, "r0.") {
		t.Fatal(served, key)
	}
	// Hold replica 0 busy: a new session goes to replica 1, but the existing
	// handle still returns to replica 0 where its KV lives.
	svc := m.models["chat"]
	if _, err := m.acquire(t.Context(), svc.replicas[0]); err != nil {
		t.Fatal(err)
	}
	served, other := call("new", nil)
	if served != "chat1" || !strings.HasPrefix(other, "r1.") {
		t.Fatal(served, other)
	}
	if served, next := call(key, nil); served != "chat0" || next != key {
		t.Fatal("session moved", served, next)
	}
	if r := m.Status()["chat"].Replicas[0].Route; r.CacheHits != 0 || r.Affinity != 1 {
		t.Fatal("session routes should count as affinity", r)
	}
	m.release(svc.replicas[0])
	// Forged or malformed handles are stale, as are sessions of unloaded replicas.
	for _, bad := range []string{"r9." + key[3:], "r01." + key[3:], key[3:], "r0.", "x0.abc"} {
		call(bad, cache.ErrStale)
	}
	if err := m.Unload("chat"); err != nil {
		t.Fatal(err)
	}
	call(key, cache.ErrStale)
	if s := m.Status()["chat"]; s.Loads != 2 {
		t.Fatal("stale session triggered a cold start", s)
	}
}

func TestReplicaPrefixAffinity(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := prefixReplicas(t, m, "chat", 2, 2)
	for _, e := range svc.replicas {
		e.options.Parallel = 2
	}
	ctx := t.Context()
	run := m.route("chat")
	send := func(scope string) contracts.Result {
		t.Helper()
		res, err := run(ctx, scopePrompt(scope), contracts.ChatOptions{Prefix: cache.PrefixKey{Scope: scope}}, nil, contracts.SessionRequest{})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	if res := send("tenant"); res.Text != "chat0" || res.CachedTokens != 0 {
		t.Fatalf("first request should load replica 0 cold: %+v", res)
	}
	// Make both replicas ready: with one still cold the ready one wins anyway.
	if _, err := m.acquire(ctx, svc.replicas[1]); err != nil {
		t.Fatal(err)
	}
	m.release(svc.replicas[1])
	// The scope stays on the replica that holds its KV even though both are free.
	if res := send("tenant"); res.Text != "chat0" || res.CachedTokens == 0 {
		t.Fatalf("repeat left the prefix replica: %+v", res)
	}
	if r := m.Status()["chat"].Replicas[0].Route; r.CacheHits != 1 || r.LeastLoaded != 1 || r.EstimatedSavedTokens == 0 {
		t.Fatal("route reasons", r)
	}
	// A saturated replica spills to the other one.
	svc.replicas[0].options.Parallel = 1
	if _, err := m.acquire(ctx, svc.replicas[0]); err != nil {
		t.Fatal(err)
	}
	if res := send("tenant"); res.Text != "chat1" {
		t.Fatalf("saturated affinity should spill over: %+v", res)
	}
	m.release(svc.replicas[0])
}

func TestReplicaRouteWeights(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := prefixReplicas(t, m, "chat", 2, 4)
	for _, e := range svc.replicas {
		e.options.Parallel = 4
	}
	ctx := t.Context()
	run := m.route("chat")
	send := func(scope string) contracts.Result {
		t.Helper()
		res, err := run(ctx, scopePrompt(scope), contracts.ChatOptions{Prefix: cache.PrefixKey{Scope: scope}}, nil, contracts.SessionRequest{})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	// Replica 0 holds three scopes; replica 1 is ready but holds none.
	for _, scope := range []string{"a", "b", "c"} {
		if res := send(scope); res.Text != "chat0" {
			t.Fatal(scope, res.Text)
		}
	}
	if _, err := m.acquire(ctx, svc.replicas[1]); err != nil {
		t.Fatal(err)
	}
	m.release(svc.replicas[1])
	// Two unrelated requests hold slots on replica 0.
	for range 2 {
		if _, err := m.acquire(ctx, svc.replicas[0]); err != nil {
			t.Fatal(err)
		}
	}
	// Weight 2 ties with the idle replica at two extra leases, and the
	// tie-break keeps the prefix where it lives.
	if err := m.SetRouteWeights(RouteWeights{Cache: 2}); err != nil {
		t.Fatal(err)
	}
	if res := send("a"); res.Text != "chat0" || res.CachedTokens == 0 {
		t.Fatalf("a tie should keep the holding replica: %+v", res)
	}
	// A third busy lease exceeds the weight, so the route leaves the prefix.
	if _, err := m.acquire(ctx, svc.replicas[0]); err != nil {
		t.Fatal(err)
	}
	if res := send("b"); res.Text != "chat1" || res.CachedTokens != 0 {
		t.Fatalf("weight 2 should not outweigh three busy leases: %+v", res)
	}
	// Raising the weight restores the preference.
	if err := m.SetRouteWeights(RouteWeights{Cache: 3}); err != nil {
		t.Fatal(err)
	}
	if res := send("c"); res.Text != "chat0" || res.CachedTokens == 0 {
		t.Fatalf("weight 3 should prefer the holding replica: %+v", res)
	}
	for range 3 {
		m.release(svc.replicas[0])
	}
	// Zero disables the preference entirely, whatever the pin weight says.
	if err := m.SetRouteWeights(RouteWeights{Cache: 0, Pinned: 8}); err != nil {
		t.Fatal(err)
	}
	if got := m.RouteWeights(); got != (RouteWeights{Cache: 0, Pinned: 8}) {
		t.Fatal(got)
	}
	if err := m.SetRouteWeights(RouteWeights{Cache: -1}); err == nil {
		t.Fatal("negative weight accepted")
	}
}

func TestReplicaPinnedPrefixWeight(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := prefixReplicas(t, m, "chat", 2, 2)
	for _, e := range svc.replicas {
		e.options.Parallel = 4
	}
	ctx := t.Context()
	run := m.route("chat")
	send := func(scope string) contracts.Result {
		t.Helper()
		res, err := run(ctx, pinnedPrompt(scope), contracts.ChatOptions{Prefix: cache.PrefixKey{Scope: scope}}, nil, contracts.SessionRequest{})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	for _, scope := range []string{"p1", "p2"} {
		if res := send(scope); res.Text != "chat0" || res.CachedTokens != 0 {
			t.Fatalf("%s should warm replica 0: %+v", scope, res)
		}
	}
	if _, err := m.acquire(ctx, svc.replicas[1]); err != nil {
		t.Fatal(err)
	}
	m.release(svc.replicas[1])
	// Three unrelated requests hold slots on replica 0: the base cache weight
	// cannot outweigh them.
	for range 3 {
		if _, err := m.acquire(ctx, svc.replicas[0]); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.SetRouteWeights(RouteWeights{Cache: 2}); err != nil {
		t.Fatal(err)
	}
	if res := send("p1"); res.Text != "chat1" {
		t.Fatalf("cache weight alone should not outweigh three busy leases: %+v", res)
	}
	// A live cache_control pin adds enough weight to keep the route.
	if err := m.SetRouteWeights(DefaultRouteWeights()); err != nil {
		t.Fatal(err)
	}
	if res := send("p2"); res.Text != "chat0" || res.CachedTokens == 0 {
		t.Fatalf("a live pin should raise the weight: %+v", res)
	}
	// Cache=0 disables the preference: the pin weight alone must not apply.
	if err := m.SetRouteWeights(RouteWeights{Cache: 0, Pinned: 8}); err != nil {
		t.Fatal(err)
	}
	if res := send("p2"); res.Text != "chat1" {
		t.Fatalf("zero cache weight must disable locality routing: %+v", res)
	}
	for range 3 {
		m.release(svc.replicas[0])
	}
}

// TestReplicaRemoteHint keeps isolated replicas cache-aware through the
// Manager's hashed last-served hint. The worker's KV cannot be inspected, so
// the hint is cleared on unload and after a request that misses.
func TestReplicaRemoteHint(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := addService(m, "chat", 2)
	for _, e := range svc.replicas {
		load, _ := e.prepare()
		e.prepare = func() (loader, error) {
			return func(avoid []string, _ bool) (*endpoint, error) {
				ep, err := load(avoid, false)
				if err != nil {
					return nil, err
				}
				ep.remote = &remote{} // KV lives in a worker this side cannot read
				ep.caps.PrefixCache = true
				return ep, nil
			}, nil
		}
		e.options.Parallel = 2
	}
	ctx := t.Context()
	prefix := cache.PrefixKey{Scope: "tenant"}
	for i := range 2 {
		if _, err := m.acquire(ctx, svc.replicas[i]); err != nil {
			t.Fatal(err)
		}
		m.release(svc.replicas[i])
	}
	first, _, err := m.acquireRoute(ctx, svc, -1, prefix, cache.Identity{}, "")
	if err != nil || first != svc.replicas[0] {
		t.Fatal("first scoped route", first, err)
	}
	m.release(first)
	m.mu.Lock()
	_, hinted := svc.hint[cache.Boundary(prefix, cache.Identity{})]
	m.mu.Unlock()
	if !hinted {
		t.Fatal("no hint recorded")
	}
	// Replica 0 is busier, yet the hint keeps the boundary with it.
	if _, err := m.acquire(ctx, svc.replicas[0]); err != nil {
		t.Fatal(err)
	}
	second, _, err := m.acquireRoute(ctx, svc, -1, prefix, cache.Identity{}, "")
	if err != nil || second != svc.replicas[0] {
		t.Fatal("hint did not keep the boundary", second, err)
	}
	m.mu.Lock()
	hits := svc.replicas[0].routes.CacheHit
	m.mu.Unlock()
	m.release(svc.replicas[0])
	m.release(second)
	if hits != 1 {
		t.Fatal("hint hit not counted", hits)
	}
	if err := m.Unload("chat"); err != nil {
		t.Fatal(err)
	}
	m.mu.Lock()
	_, hinted = svc.hint[cache.Boundary(prefix, cache.Identity{})]
	m.mu.Unlock()
	if hinted {
		t.Fatal("unload kept the hint")
	}
}

// TestReplicaRouteHitRate alternates unrelated traffic across two replicas
// while two scopes repeat. Blind least-loaded keeps moving the scopes, while
// cache-aware routing keeps each where its KV lives.
func TestReplicaRouteHitRate(t *testing.T) {
	measure := func(w RouteWeights) (hits, total int) {
		m := fakeManager(t, 0)
		defer m.Close()
		if err := m.SetRouteWeights(w); err != nil {
			t.Fatal(err)
		}
		svc := prefixReplicas(t, m, "chat", 2, 1)
		for _, e := range svc.replicas {
			e.options.Parallel = 2
		}
		ctx := t.Context()
		run := m.route("chat")
		const rounds = 12
		for round := range rounds {
			noise := svc.replicas[round%2]
			if _, err := m.acquire(ctx, noise); err != nil {
				t.Fatal(err)
			}
			for _, scope := range []string{"s1", "s2"} {
				res, err := run(ctx, scopePrompt(scope), contracts.ChatOptions{Prefix: cache.PrefixKey{Scope: scope}}, nil, contracts.SessionRequest{})
				if err != nil {
					t.Fatal(err)
				}
				total++
				if res.CachedTokens > 0 {
					hits++
				}
			}
			m.release(noise)
		}
		return hits, total
	}
	blind, total := measure(RouteWeights{})
	cached, _ := measure(DefaultRouteWeights())
	if cached <= blind || cached < total*2/3 {
		t.Fatalf("cache-aware routing did not raise the hit rate: blind %d/%d, cache-aware %d/%d", blind, total, cached, total)
	}
	t.Logf("prefix hit rate: blind least-loaded %d/%d, cache-aware %d/%d", blind, total, cached, total)
}

// TestReplicaUnloadedNotPreferred checks that an unloaded or evicted replica
// stops attracting its scopes: only live idle entries count as a hold.
func TestReplicaUnloadedNotPreferred(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := prefixReplicas(t, m, "chat", 2, 2)
	for _, e := range svc.replicas {
		e.options.Parallel = 2
	}
	ctx := t.Context()
	run := m.route("chat")
	send := func() contracts.Result {
		t.Helper()
		res, err := run(ctx, scopePrompt("cold"), contracts.ChatOptions{Prefix: cache.PrefixKey{Scope: "cold"}}, nil, contracts.SessionRequest{})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	if res := send(); res.Text != "chat0" || res.CachedTokens != 0 {
		t.Fatalf("first request should load replica 0 cold: %+v", res)
	}
	if _, err := m.acquire(ctx, svc.replicas[1]); err != nil {
		t.Fatal(err)
	}
	m.release(svc.replicas[1])
	if res := send(); res.Text != "chat0" || res.CachedTokens == 0 {
		t.Fatalf("expected a cache hit: %+v", res)
	}
	if err := m.Unload("chat"); err != nil {
		t.Fatal(err)
	}
	if res := send(); res.CachedTokens != 0 {
		t.Fatalf("unloaded replica was preferred as a cache hit: %+v", res)
	}
	if r := m.Status()["chat"].Replicas[0].Route; r.CacheHits != 1 {
		t.Fatalf("stale cache-hit decision after unload: %+v", r)
	}
	if res := send(); res.CachedTokens == 0 {
		t.Fatalf("reloaded replica should cache again: %+v", res)
	}
	svc.replicas[0].ep.forgetPrefixes("cold")
	if res := send(); res.CachedTokens != 0 {
		t.Fatalf("evicted prefix was preferred: %+v", res)
	}
}

// TestReplicaCacheLocalityLive compares blind and cache-aware routing on two
// real llama.cpp CPU replicas. Set TINGLY_QWEN to a Qwen2.5 GGUF and
// YZMA_LIB; it skips otherwise.
func TestReplicaCacheLocalityLive(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN to a Qwen2.5 GGUF")
	}
	lib := testassets.Getenv("YZMA_LIB")
	if lib == "" {
		testassets.Skip(t, "set YZMA_LIB")
	}
	zero := 0
	base := CPUOptions{Backend: "llama", Library: lib, Context: 512, Parallel: 2, PrefixSlots: 1, MinPrefixTokens: 16}
	measure := func(w RouteWeights) (hits, total int) {
		m, err := NewManager([]ModelConfig{{ID: "chat", Path: path, Options: base,
			Replicas: []Replica{{OffloadLayers: &zero}, {OffloadLayers: &zero}}}}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		if err := m.SetRouteWeights(w); err != nil {
			t.Fatal(err)
		}
		svc := m.models["chat"]
		ctx := t.Context()
		const rounds = 10
		for round := range rounds {
			noise := svc.replicas[round%2]
			if _, err := m.acquire(ctx, noise); err != nil {
				t.Fatal(err)
			}
			for i, scope := range []string{"s1", "s2"} {
				system := strings.Repeat(scope+" shared policy line. ", 12)
				msgs := []contracts.Message{{Role: "system", Content: system}, {Role: "user", Content: "answer briefly"}}
				res, err := m.Chat(ctx, "chat", msgs, contracts.ChatOptions{MaxTokens: 1, Prefix: cache.PrefixKey{Scope: scope}}, nil)
				if err != nil {
					t.Fatal(i, err)
				}
				total++
				if res.CachedTokens > 0 {
					hits++
				}
			}
			m.release(noise)
		}
		return hits, total
	}
	blind, total := measure(RouteWeights{})
	cached, _ := measure(DefaultRouteWeights())
	if cached <= blind {
		t.Fatalf("cache-aware routing did not raise the hit rate: blind %d/%d, cache-aware %d/%d", blind, total, cached, total)
	}
	t.Logf("live prefix hit rate: blind %d/%d, cache-aware %d/%d", blind, total, cached, total)
}

func TestReplicaWarmup(t *testing.T) {
	m := fakeManager(t, 2)
	defer m.Close()
	svc := addService(m, "chat", 2)
	for _, e := range svc.replicas {
		if _, err := m.acquire(t.Context(), e); err != nil {
			t.Fatal(err)
		}
	}
	other := addService(m, "other", 1)
	if _, err := m.acquire(t.Context(), other.replicas[0]); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatal("max-loaded must count replicas", err)
	}
	for _, e := range svc.replicas {
		m.release(e)
	}
	if s := m.Status()["chat"]; s.State != "idle" || s.Loads != 2 {
		t.Fatal(s)
	}
}

func TestReplicaOptions(t *testing.T) {
	zero := 0
	base := CPUOptions{Library: "lib", OffloadLayers: -1, Devices: "CUDA0", SplitMode: "layer"}
	if o := (Replica{OffloadLayers: &zero}).apply(base); o.OffloadLayers != 0 || o.Devices != "" || o.SplitMode != "" {
		t.Fatal("CPU replica kept GPU settings", o)
	}
	if o := (Replica{Devices: "CUDA1,CUDA2", Split: "1,1", SplitMode: "row"}).apply(base); o.Devices != "CUDA1,CUDA2" || o.Split != "1,1" || o.SplitMode != "row" {
		t.Fatal(o)
	}
	if o := (Replica{}).apply(base); !reflect.DeepEqual(o, base) {
		t.Fatal("empty replica changed options")
	}
	for _, key := range []string{"r1.K", "r0.ABC"} {
		if _, _, ok := sessionReplica(key, 2); !ok {
			t.Fatal(key)
		}
	}
	for _, key := range []string{"r2.K", "r-1.K", "r+1.K", "r1", "1.K", "r.K"} {
		if _, _, ok := sessionReplica(key, 2); ok {
			t.Fatal(key)
		}
	}
}
