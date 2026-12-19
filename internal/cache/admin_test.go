package cache

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func adminPool(t *testing.T, slots int) *Pool {
	t.Helper()
	p := New(slots, 2, time.Minute, func() State { return &fakeKV{} })
	t.Cleanup(p.Close)
	return p
}

func fillPrefix(t *testing.T, p *Pool, scope string, id Identity, ids []int) string {
	t.Helper()
	k, s := p.TakePrefix(PrefixKey{Scope: scope}, id, ids, nil)
	if s == nil {
		t.Fatal("no prefix lease")
	}
	switch kv := s.(type) {
	case *fakeKV:
		kv.tokens = append([]int(nil), ids...)
	case *offKV:
		kv.tokens = append([]int(nil), ids...)
	default:
		t.Fatalf("unexpected state %T", s)
	}
	p.Finish(k, true, len(ids), 0)
	return k
}

func TestFlushIdlePreservesBusyEntry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := adminPool(t, 8)
		fillPrefix(t, p, "idle", Identity{}, []int{1, 2, 3, 4})
		k, s := p.TakePrefix(PrefixKey{Scope: "busy"}, Identity{}, []int{5, 6, 7, 8}, nil)
		if s == nil {
			t.Fatal("no lease")
		}
		s.(*fakeKV).tokens = []int{5, 6, 7, 8}
		if n := p.FlushIdle(); n != 1 {
			t.Fatalf("FlushIdle dropped %d entries, want 1 idle", n)
		}
		if _, entries, _ := p.Stats(); entries != 1 {
			t.Fatalf("busy entry dropped by FlushIdle: %d entries", entries)
		}
		// Finishing the request keeps its KV because it was not marked discard.
		p.Finish(k, true, 4, 0)
		if _, entries, _ := p.Stats(); entries != 1 {
			t.Fatalf("busy entry discarded after Finish: %d entries", entries)
		}
		if n := p.FlushIdle(); n != 1 {
			t.Fatalf("second FlushIdle dropped %d entries, want 1", n)
		}
		if _, entries, _ := p.Stats(); entries != 0 {
			t.Fatalf("entries after second FlushIdle: %d", entries)
		}
	})
}

// A scoped flush drops only matching idle prefix entries; a flush during a
// lease marks the entry and leaves the request's KV usable until Finish.
func TestFlushScopeIdentityAndInflight(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := adminPool(t, 8)
		alice := Identity{Tenant: "acme", User: "alice"}
		bob := Identity{Tenant: "acme", User: "bob"}
		fillPrefix(t, p, "a", alice, []int{1, 2, 3, 4})
		fillPrefix(t, p, "b", alice, []int{5, 6, 7, 8})
		fillPrefix(t, p, "a", bob, []int{9, 10, 11, 12})

		c := p.Flush(FlushFilter{Scope: "a"})
		if c.Entries != 2 || c.Inflight != 0 || c.Offloaded != 0 {
			t.Fatalf("scope flush %+v", c)
		}
		if _, entries, _ := p.Stats(); entries != 1 {
			t.Fatalf("entries after scope flush: %d", entries)
		}
		// The identity filter is independent of the scope filter.
		fillPrefix(t, p, "a", alice, []int{1, 2, 3, 4})
		fillPrefix(t, p, "a", bob, []int{9, 10, 11, 12})
		if c = p.Flush(FlushFilter{Scope: "a", Identity: bob}); c.Entries != 1 {
			t.Fatalf("identity flush %+v", c)
		}
		if _, entries, _ := p.Stats(); entries != 2 {
			t.Fatalf("entries after identity flush: %d", entries)
		}

		// Lease a new entry and flush it while it is in flight.
		k, s := p.TakePrefix(PrefixKey{Scope: "a"}, alice, []int{1, 2, 3, 4}, nil)
		if s == nil {
			t.Fatal("no lease")
		}
		s.(*fakeKV).tokens = []int{1, 2, 3, 4}
		if c = p.Flush(FlushFilter{}); c.Inflight != 1 || c.Entries != 1 {
			t.Fatalf("inflight flush %+v", c)
		}
		// The running request still holds and can use its KV. ReusablePrefix
		// deliberately leaves the last prompt position for logits.
		if n := s.Match([]int{1, 2, 3, 4}); n != 3 {
			t.Fatalf("inflight state lost its tokens: match %d", n)
		}
		p.Finish(k, true, 4, 4)
		if _, entries, _ := p.Stats(); entries != 0 {
			t.Fatalf("finished entry retained after flush: %d", entries)
		}
	})
}

// Offloaded prefix copies are selected by the same scope and identity filter,
// and explicit session copies in the shared tier are never touched.
func TestFlushOffloadedCopies(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(1, 2, time.Minute, func() State { return &offKV{} })
	defer p.Close()
	p.SetTier(tier)
	alice := Identity{Tenant: "acme", User: "alice"}
	bob := Identity{Tenant: "acme", User: "bob"}
	fillPrefix(t, p, "a", alice, []int{1, 2, 3, 4})
	// A second entry evicts the first into the shared tier.
	fillPrefix(t, p, "b", bob, []int{5, 6, 7, 8})
	if s := tier.Stats(); s.Entries != 1 {
		t.Fatalf("tier entries %d", s.Entries)
	}
	// An explicit session copy in the same tier survives a prefix flush.
	offer(tier, &cacheEntry{owner: bind("explicit", "ops", alice), ident: alice.path(), identDepth: 3, bound: true,
		session: &offKV{fakeKV: fakeKV{tokens: []int{1, 2}}}}, "session-handle")
	if s := tier.Stats(); s.Entries != 2 {
		t.Fatalf("tier entries with session copy %d", s.Entries)
	}
	if cs := p.Flush(FlushFilter{Scope: "a", Offloaded: true}); cs.Entries != 0 || cs.Offloaded != 1 {
		t.Fatalf("offloaded flush %+v", cs)
	}
	if s := tier.Stats(); s.Entries != 1 {
		t.Fatalf("session copy removed by a prefix flush: %d", s.Entries)
	}
}

func TestForgetCounts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		alice := Identity{Tenant: "acme", User: "alice"}
		p := adminPool(t, 4)
		fillPrefix(t, p, "a", alice, []int{1, 2, 3, 4})
		fillPrefix(t, p, "b", alice, []int{5, 6, 7, 8})
		if _, err := p.ForgetIdentityCount(Identity{}); !errors.Is(err, ErrIdentity) {
			t.Fatalf("zero identity: %v", err)
		}
		c, err := p.ForgetIdentityCount(alice)
		if err != nil || c.Entries != 2 || c.Inflight != 0 {
			t.Fatalf("identity forget %+v %v", c, err)
		}
		// A leased entry is marked and removed at Finish, not interrupted.
		k, s := p.TakePrefix(PrefixKey{Scope: "a"}, alice, []int{1, 2, 3, 4}, nil)
		if s == nil {
			t.Fatal("no lease")
		}
		s.(*fakeKV).tokens = []int{1, 2, 3, 4}
		if c, err = p.ForgetIdentityCount(alice); err != nil || c.Inflight != 1 {
			t.Fatalf("inflight forget %+v %v", c, err)
		}
		if n := s.Match([]int{1, 2, 3, 4}); n != 3 {
			t.Fatalf("inflight state damaged: %d", n)
		}
		p.Finish(k, true, 4, 4)
		if _, entries, _ := p.Stats(); entries != 0 {
			t.Fatalf("entry retained: %d", entries)
		}

		sessions := adminPool(t, 2)
		key, _, err := sessions.Take("new", "ops", alice)
		if err != nil {
			t.Fatal(err)
		}
		sessions.Finish(key, true, 0, 0)
		if c, err = sessions.ForgetCount("ops", key, alice); err != nil || c.Entries != 1 {
			t.Fatalf("session forget %+v %v", c, err)
		}
		if _, err = sessions.ForgetCount("ops", key, alice); !errors.Is(err, ErrStale) {
			t.Fatalf("unknown session: %v", err)
		}
	})
}

// Listings expose ages, idle time and digests but never raw handles, scopes
// or identity values.
func TestSessionsRedaction(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		alice := Identity{Tenant: "acme", User: "alice", Session: "conv-1"}
		sessions := adminPool(t, 2)
		key, _, err := sessions.Take("new", "ops", alice)
		if err != nil {
			t.Fatal(err)
		}
		sessions.Finish(key, true, 0, 0)
		prefixes := adminPool(t, 2)
		fillPrefix(t, prefixes, "provider-secret-scope", alice, []int{1, 2, 3, 4})

		now := time.Now()
		list := sessions.Sessions("session", now)
		if len(list) != 1 {
			t.Fatalf("sessions %+v", list)
		}
		s := list[0]
		if s.Kind != "session" || s.Handle == "" || s.Handle == key || !strings.Contains(s.Handle, "…") ||
			s.HandleHash == "" || s.IdentityHash == "" || s.IdentityDepth != 3 || s.Tokens != 0 || s.AgeSeconds < 0 {
			t.Fatalf("session info %+v", s)
		}
		raw, _ := json.Marshal(list)
		if strings.Contains(string(raw), key) || strings.Contains(string(raw), "acme") || strings.Contains(string(raw), "alice") || strings.Contains(string(raw), "conv-1") {
			t.Fatalf("raw value in listing: %s", raw)
		}

		prefix := prefixes.Sessions("prefix", now)
		if len(prefix) != 1 || prefix[0].Handle != "" || prefix[0].ScopeHash == "" || prefix[0].IdentityHash == "" || prefix[0].Tokens != 4 {
			t.Fatalf("prefix info %+v", prefix)
		}
		raw, _ = json.Marshal(prefix)
		if strings.Contains(string(raw), "provider-secret-scope") {
			t.Fatalf("raw scope in listing: %s", raw)
		}

		// Identity-only entries have no scope digest at all.
		fillPrefix(t, prefixes, "", alice, []int{1, 2, 3, 4})
		for _, info := range prefixes.Sessions("prefix", now) {
			if info.IdentityHash == prefix[0].IdentityHash && info.ScopeHash == "" {
				return
			}
		}
		t.Fatal("identity-only entry reported a scope digest")
	})
}
