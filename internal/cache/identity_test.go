package cache

import (
	"errors"
	"testing"
	"time"
)

// Two end users behind one provider credential send identical prompts.
func TestPrefixIdentityIsolation(t *testing.T) {
	p := New(8, 2, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	ids := []int{1, 2, 3, 4, 5}
	shared := PrefixKey{Scope: "provider-key", SessionID: "same-hint"}
	alice := Identity{Tenant: "acme", User: "alice", Session: "s1"}
	bob := Identity{Tenant: "acme", User: "bob", Session: "s1"}
	run := func(key PrefixKey, id Identity) (string, *fakeKV, int) {
		t.Helper()
		k, s := p.TakePrefix(key, id, ids, nil)
		if s == nil {
			t.Fatal("no lease")
		}
		kv := s.(*fakeKV)
		n := kv.Match(ids)
		kv.tokens = append([]int(nil), ids...)
		p.Finish(k, true, len(ids), n)
		return k, kv, n
	}
	ka, sa, n := run(shared, alice)
	if n != 0 {
		t.Fatal("cold hit")
	}
	kb, sb, n := run(shared, bob)
	if n != 0 || kb == ka || sb == sa {
		t.Fatal("bob reused alice's entry")
	}
	if k, s, n := run(shared, alice); n != 4 || k != ka || s != sa {
		t.Fatal("alice lost her own prefix", n)
	}
	// Identity-only boundary, the session level and field boundaries.
	for _, id := range []Identity{
		{Tenant: "acme", User: "alice", Session: "s2"},
		{Tenant: "acme", User: "alice"},
		{Tenant: "acmealice"}, {Tenant: "acm", User: "ealice", Session: "s1"},
	} {
		if _, _, n := run(shared, id); n != 0 {
			t.Fatal("crossed identity", id)
		}
	}
	if _, _, n := run(PrefixKey{}, alice); n != 0 {
		t.Fatal("different scope matched")
	}
	if _, _, n := run(PrefixKey{}, alice); n != 4 {
		t.Fatal("identity-only boundary did not reuse")
	}
	// Without identity, the scope alone is the boundary as before.
	run(PrefixKey{Scope: "legacy"}, Identity{})
	if _, _, n := run(PrefixKey{Scope: "legacy"}, Identity{Tenant: " "}); n != 4 {
		t.Fatal("blank identity changed legacy sharing")
	}
}

func TestExplicitSessionIdentity(t *testing.T) {
	p := New(4, 0, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	alice := Identity{Tenant: "t", User: "alice"}
	key, _, err := p.Take("new", "provider", alice)
	if err != nil {
		t.Fatal(err)
	}
	p.Finish(key, true, 0, 0)
	for _, id := range []Identity{{}, {Tenant: "t", User: "bob"}, {Tenant: "t", User: "alice", Session: "x"}} {
		if _, _, err := p.Take(key, "provider", id); !errors.Is(err, ErrStale) {
			t.Fatal(id, err)
		}
	}
	for _, id := range []Identity{{}, {Tenant: "t", User: "bob"}} {
		if err := p.Forget("provider", key, id); !errors.Is(err, ErrStale) {
			t.Fatal("another identity removed the handle", id)
		}
	}
	// Blank fields are the same as omitted ones.
	padded := Identity{Tenant: "t", User: "alice", Session: " "}
	if k, _, err := p.Take(key, "provider", padded); err != nil || k != key {
		t.Fatal(err)
	}
	p.Finish(key, true, 0, 0)
	if err := p.Forget("provider", key, alice); err != nil {
		t.Fatal(err)
	}
	if _, _, err := p.Take(key, "provider", alice); !errors.Is(err, ErrStale) {
		t.Fatal(err)
	}
}

func TestForgetIdentity(t *testing.T) {
	p := New(8, 0, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	ids := []int{1, 2, 3}
	add := func(scope string, id Identity) string {
		k, _ := p.TakePrefix(PrefixKey{Scope: scope}, id, ids, nil)
		p.Finish(k, true, 0, 0)
		return k
	}
	add("a", Identity{Tenant: "t", User: "u", Session: "1"})
	add("a", Identity{Tenant: "t", User: "u", Session: "2"})
	add("b", Identity{Tenant: "t", User: "v"})
	add("a", Identity{Tenant: "x", User: "u"})
	legacy := add("a", Identity{})
	if err := p.ForgetIdentity(Identity{}); !errors.Is(err, ErrIdentity) {
		t.Fatal(err)
	}
	count := func(want int) {
		t.Helper()
		if got := p.PrefixStats().Entries; got != want {
			t.Fatal(got, want)
		}
	}
	p.ForgetIdentity(Identity{Tenant: "t", User: "u", Session: "1"})
	count(4)
	busy, _ := p.TakePrefix(PrefixKey{Scope: "b"}, Identity{Tenant: "t", User: "v"}, ids, nil)
	p.ForgetIdentity(Identity{Tenant: "t"})
	count(3)
	p.Finish(busy, true, 0, 0)
	count(2)
	// ForgetPrefixes reaches identity-bound entries of the scope too.
	p.ForgetPrefixes("a")
	count(0)
	if _, ok := p.entries[legacy]; ok {
		t.Fatal("legacy entry kept")
	}
}
