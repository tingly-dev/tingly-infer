package runtime

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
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
			return func(avoid []string) (*endpoint, error) {
				ep, err := load(avoid)
				if err != nil {
					return nil, err
				}
				ep.caps.SessionCache = true
				ep.sessions = cache.New(2, 0, time.Minute, func() cache.State { return nil })
				name := ep.gpuDevice
				ep.generate = func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
					return contracts.Result{Text: name}, nil
				}
				return ep, nil
			}, nil
		}
	}
	return svc
}

func TestReplicaLoadBalancing(t *testing.T) {
	m := fakeManager(t, 0)
	defer m.Close()
	svc := addService(m, "chat", 3)
	ctx := t.Context()
	// Each replica has one slot: saturating one replica scales out lazily.
	a, _, err := m.acquireRoute(ctx, svc, -1, "")
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := m.acquireRoute(ctx, svc, -1, "")
	if err != nil || b == a {
		t.Fatal("second request did not use another replica", err)
	}
	if s := m.Status()["chat"]; s.Leases != 2 || s.Loads != 2 || s.State != "running" || len(s.Replicas) != 3 || s.Replicas[2].State != "registered" {
		t.Fatal(s)
	}
	// Release one: the next request reuses the idle ready replica, no new load.
	m.release(a)
	c, _, err := m.acquireRoute(ctx, svc, -1, "")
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
		return func([]string) (*endpoint, error) { return nil, errors.New("device lost") }, nil
	}
	e, ep, err := m.acquireRoute(t.Context(), svc, -1, "")
	if err != nil || e != svc.replicas[1] || ep.gpuDevice != "chat1" {
		t.Fatal("did not fall through to the healthy replica", err)
	}
	m.release(e)
	s := m.Status()["chat"]
	if s.Replicas[0].Failures != 1 || s.Replicas[0].State != "registered" || s.Replicas[1].State != "idle" {
		t.Fatal(s)
	}
	// The healthy ready replica is preferred, the broken one is not retried.
	e, _, err = m.acquireRoute(t.Context(), svc, -1, "")
	if err != nil || e != svc.replicas[1] || m.Status()["chat"].Replicas[0].Failures != 1 {
		t.Fatal(err)
	}
	m.release(e)
	// When every replica fails the last error is returned.
	svc.replicas[1].prepare = broken.prepare
	if err := m.Unload("chat"); err != nil {
		t.Fatal(err)
	}
	if _, _, err := m.acquireRoute(t.Context(), svc, -1, ""); err == nil || !strings.Contains(err.Error(), "device lost") {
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
	busy, _, err := m.acquireRoute(t.Context(), m.models["chat"], 0, "")
	if err != nil {
		t.Fatal(err)
	}
	served, other := call("new", nil)
	if served != "chat1" || !strings.HasPrefix(other, "r1.") {
		t.Fatal(served, other)
	}
	if served, next := call(key, nil); served != "chat0" || next != key {
		t.Fatal("session moved", served, next)
	}
	m.release(busy)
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
	svc := addService(m, "chat", 2)
	for _, e := range svc.replicas {
		e.options.Parallel = 2
	}
	a, _, _ := m.acquireRoute(t.Context(), svc, -1, "")
	b, _, _ := m.acquireRoute(t.Context(), svc, -1, "")
	if a != b {
		t.Fatal("free slots on a ready replica should be used before scaling out")
	}
	m.release(b)
	// Force the second replica ready and record scope "tenant" there.
	other := svc.replicas[1]
	if _, err := m.acquire(t.Context(), other); err != nil {
		t.Fatal(err)
	}
	m.release(other)
	m.mu.Lock()
	svc.affinity["tenant"] = 1
	m.mu.Unlock()
	// Without affinity, least-leased wins (replica 1); with it, also replica 1
	// even after replica 1 becomes busier than replica 0.
	x, _, _ := m.acquireRoute(t.Context(), svc, -1, "tenant")
	y, _, _ := m.acquireRoute(t.Context(), svc, -1, "tenant")
	if x != other || y != other {
		t.Fatal("prefix scope left its replica")
	}
	// Once saturated, the scope spills over to the least-leased replica.
	z, _, _ := m.acquireRoute(t.Context(), svc, -1, "tenant")
	if z != a {
		t.Fatal("saturated affinity should spill over")
	}
	for _, e := range []*managed{a, x, y, z} {
		m.release(e)
	}
	if _, ok := svc.affinity["tenant"]; !ok || svc.affinity["tenant"] != 0 {
		t.Fatal("affinity should follow the last replica that served the scope", svc.affinity)
	}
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
	base := CPUOptions{Library: "lib", GPULayers: -1, GPUDevice: "CUDA0", GPUSplitMode: "layer"}
	if o := (Replica{GPULayers: &zero}).apply(base); o.GPULayers != 0 || o.GPUDevice != "" || o.GPUSplitMode != "" {
		t.Fatal("CPU replica kept GPU settings", o)
	}
	if o := (Replica{GPUDevice: "CUDA1,CUDA2", GPUSplit: "1,1", GPUSplitMode: "row"}).apply(base); o.GPUDevice != "CUDA1,CUDA2" || o.GPUSplit != "1,1" || o.GPUSplitMode != "row" {
		t.Fatal(o)
	}
	if o := (Replica{}).apply(base); o != base {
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
