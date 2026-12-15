package cache

import (
	"testing"
	"testing/synctest"
	"time"
)

type fakeKV struct{ tokens []int }

func (k *fakeKV) Match(ids []int) int { return ReusablePrefix(k.tokens, ids) }

func (k *fakeKV) Retained() int { return len(k.tokens) }

func (*fakeKV) Dispose() {}

func TestPrefixSelection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		pool := New(2, 2, time.Minute, func() State { return &fakeKV{} })
		defer pool.Close()
		a, b := PrefixKey{"owner", "a"}, PrefixKey{"owner", "b"}
		ids := []int{1, 2, 3, 4}
		for _, key := range []PrefixKey{{}, {" ", "a"}} {
			if _, s := pool.TakePrefix(key, Identity{}, ids, nil); s != nil {
				t.Fatal("unscoped cache")
			}
		}
		if _, s := pool.TakePrefix(a, Identity{}, ids[:2], nil); s != nil {
			t.Fatal("too short")
		}
		ka, sa := pool.TakePrefix(a, Identity{}, ids, nil)
		kb, sb := pool.TakePrefix(b, Identity{}, ids, nil)
		if _, s := pool.TakePrefix(a, Identity{}, ids, nil); s != nil {
			t.Fatal("all busy")
		}
		sa.(*fakeKV).tokens = append(sa.(*fakeKV).tokens, 1, 2, 9)
		sb.(*fakeKV).tokens = append(sb.(*fakeKV).tokens, 1, 2, 3)
		pool.Finish(ka, true, 0, 0)
		pool.Finish(kb, true, 0, 0)
		k, s := pool.TakePrefix(a, Identity{}, ids, nil)
		if s != sb {
			t.Fatal("session affinity overrode a longer match")
		}
		pool.Finish(k, true, 0, 0)
		// Re-establish b's affinity, then tie on the first two positions.
		k, _ = pool.TakePrefix(b, Identity{}, ids, nil)
		pool.Finish(k, true, 0, 0)
		k, s = pool.TakePrefix(a, Identity{}, ids[:3], nil)
		if s != sa {
			t.Fatal("lost session tie-break")
		}
		pool.ForgetPrefixes("owner")
		pool.Finish(k, true, 0, 0)
		if pool.PrefixStats().Entries != 0 {
			t.Fatal("in-flight invalidation failed")
		}
		k, _ = pool.TakePrefix(a, Identity{}, ids, nil)
		pool.Finish(k, true, 0, 0)
		time.Sleep(time.Minute + time.Second)
		if pool.PrefixStats().Entries != 0 {
			t.Fatal("TTL")
		}
	})
}

func TestPrefixHold(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := New(2, 2, time.Minute, func() State { return &fakeKV{} })
		defer p.Close()
		ids := []int{1, 2, 3, 4, 5}
		key, id := PrefixKey{Scope: "tenant"}, Identity{Tenant: "acme", User: "u1"}
		if _, ok := p.Hold(key, id); ok {
			t.Fatal("hold before any request")
		}
		k, s := p.TakePrefix(key, id, ids, nil)
		if _, ok := p.Hold(key, id); ok {
			t.Fatal("a busy entry is not reusable now")
		}
		s.(*fakeKV).tokens = append(s.(*fakeKV).tokens[:0], ids...)
		p.Finish(k, true, len(ids), 0)
		if _, ok := p.Hold(key, Identity{}); ok {
			t.Fatal("another identity shared the hold")
		}
		if _, ok := p.Hold(PrefixKey{Scope: "other"}, id); ok {
			t.Fatal("another scope shared the hold")
		}
		if h, ok := p.Hold(key, id); !ok || h.Tokens != len(ids) || h.Pinned {
			t.Fatal(h, ok)
		}
		// A live cache_control pin is reported; an expired one is not, though
		// the idle entry itself lives on.
		k, s = p.TakePrefix(key, id, ids, []Breakpoint{{Tokens: 3, TTL: time.Second}})
		s.(*fakeKV).tokens = append(s.(*fakeKV).tokens[:0], ids...)
		p.Finish(k, true, len(ids), 0)
		if h, ok := p.Hold(key, id); !ok || !h.Pinned {
			t.Fatal("live pin not reported", h, ok)
		}
		time.Sleep(2 * time.Second)
		if h, ok := p.Hold(key, id); !ok || h.Pinned {
			t.Fatal("expired pin still reported", h, ok)
		}
		time.Sleep(time.Minute)
		if _, ok := p.Hold(key, id); ok {
			t.Fatal("expired entry counted as a hold")
		}
	})
}

func TestPrefixWrites(t *testing.T) {
	for _, tc := range []struct {
		keep, discard bool
		want          int
	}{{true, false, 2}, {false, false, 0}, {true, true, 0}} {
		p := New(1, 0, 0, func() State { return &fakeKV{} })
		k, s := p.TakePrefix(PrefixKey{Scope: "a"}, Identity{}, []int{1, 2, 3}, nil)
		kv := s.(*fakeKV)
		kv.tokens = append(kv.tokens, 1, 2, 3, 4, 5)
		p.entries[k].discard = tc.discard
		written := p.Finish(k, tc.keep, 3, 1).Tokens
		if written != tc.want || p.written != uint64(tc.want) {
			t.Fatal(tc, written, p.written)
		}
		p.Close()
	}
}

func TestPressureReclaimsIdleOnly(t *testing.T) {
	p := New(2, 2, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	k, _ := p.TakePrefix(PrefixKey{Scope: "a"}, Identity{}, []int{1, 2, 3}, nil)
	if p.ReclaimIdlePrefix() {
		t.Fatal("reclaimed active prefix")
	}
	p.Finish(k, true, 0, 0)
	if !p.ReclaimIdlePrefix() || p.ReclaimIdlePrefix() || p.PrefixStats().Reclaimed != 1 {
		t.Fatal(p.PrefixStats())
	}
	s := New(1, 0, time.Minute, func() State { return &fakeKV{} })
	defer s.Close()
	id, _, err := s.Take("new", "owner", Identity{})
	if err != nil {
		t.Fatal(err)
	}
	s.Finish(id, true, 0, 0)
	if s.ReclaimIdlePrefix() {
		t.Fatal("reclaimed explicit session")
	}
}
