package cache

import (
	"errors"
	"testing"
)

// Variants separate KV produced by different LoRA adapters without hiding the
// entries from the owner/scope used by Forget.
func TestVariantIsolation(t *testing.T) {
	p := New(2, 0, 0, func() State { return nil })
	defer p.Close()
	key, _, err := p.TakeVariant("new", "owner", Identity{}, "tone@1")
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := p.TakeVariant(key, "owner", Identity{}, "tone@2"); !errors.Is(err, ErrStale) {
		t.Fatalf("variant leak: %v", err)
	}
	if _, _, err := p.Take(key, "owner", Identity{}); !errors.Is(err, ErrStale) {
		t.Fatalf("base reused adapter session: %v", err)
	}
	p.Finish(key, true, 0, 0)
	if k, _, err := p.TakeVariant(key, "owner", Identity{}, "tone@1"); err != nil || k != key {
		t.Fatal(k, err)
	}
	p.Finish(key, true, 0, 0)
	if err := p.Forget("owner", key, Identity{}); err != nil {
		t.Fatalf("forget adapter session: %v", err)
	}
}

func TestPrefixVariantIsolation(t *testing.T) {
	pool := New(1, 0, 0, func() State { return &fakeKV{} })
	defer pool.Close()
	ids := []int{1, 2, 3}
	key, first := pool.TakePrefixVariant(PrefixKey{Scope: "s"}, Identity{}, ids, nil, "tone@1")
	first.(*fakeKV).tokens = append(first.(*fakeKV).tokens, ids...)
	pool.Finish(key, true, len(ids), 0)
	if _, same := pool.TakePrefixVariant(PrefixKey{Scope: "s"}, Identity{}, ids, nil, "tone@1"); same != first {
		t.Fatal("same variant did not reuse its KV")
	} else {
		pool.Finish(key, true, len(ids), 0)
	}
	other, second := pool.TakePrefixVariant(PrefixKey{Scope: "s"}, Identity{}, ids, nil, "tone@2")
	if second == first {
		t.Fatal("different variant reused KV")
	}
	pool.Finish(other, true, len(ids), 0)
	pool.ForgetPrefixes("s")
	if _, entries, _ := pool.Stats(); entries != 0 {
		t.Fatalf("ForgetPrefixes left %d entries", entries)
	}
}

// A tier must not treat another variant's longer prefix as redundant and
// migrate its pins, or a base entry would disappear behind an adapter one.
func TestTierKeepsVariants(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	owner := [32]byte{1}
	base := &cacheEntry{owner: owner, session: &offKV{fakeKV: fakeKV{tokens: []int{1, 2}}}}
	adapter := &cacheEntry{owner: owner, variant: "tone@1", session: &offKV{fakeKV: fakeKV{tokens: []int{1, 2, 3}}}}
	offer(tier, base, "")
	offer(tier, adapter, "")
	if stats := tier.Stats(); stats.Entries != 2 {
		t.Fatalf("tier dropped a variant: %+v", stats)
	}
}
