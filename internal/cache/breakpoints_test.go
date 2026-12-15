package cache

import (
	"slices"
	"testing"
	"time"
)

// serve leases, retains ids like a backend and finishes the request.
func serve(t *testing.T, p *Pool, id Identity, ids []int, marks ...Breakpoint) (reused int, w Written, leased bool) {
	t.Helper()
	k, s := p.TakePrefix(PrefixKey{Scope: "provider"}, id, ids, marks)
	if s == nil {
		return 0, Written{}, false
	}
	n := s.Match(ids)
	switch kv := s.(type) {
	case *fakeKV:
		kv.tokens = slices.Clone(ids)
	case *offKV:
		kv.tokens = slices.Clone(ids)
	}
	return n, p.Finish(k, true, len(ids), n), true
}

var alice = Identity{Tenant: "t", User: "alice"}

// A breakpoint keeps its prefix past the idle TTL until its own TTL ends,
// and every request containing the prefix refreshes it.
func TestBreakpointOutlivesIdleTTL(t *testing.T) {
	p := New(2, 4, 20*time.Millisecond, func() State { return &fakeKV{} })
	defer p.Close()
	prompt := append(seq(0, 30), 100, 101)
	if _, w, _ := serve(t, p, alice, prompt, Breakpoint{Tokens: 30, TTL: 400 * time.Millisecond}); w.Tokens != 30 {
		t.Fatal("write", w)
	}
	time.Sleep(60 * time.Millisecond) // past the idle TTL
	if n, _, _ := serve(t, p, alice, append(seq(0, 30), 200)); n != 30 {
		t.Fatal("pinned prefix expired with the idle TTL", n)
	}
	time.Sleep(300 * time.Millisecond) // 360ms after the write, 300ms after the refresh
	if n, _, _ := serve(t, p, alice, append(seq(0, 30), 201)); n != 30 {
		t.Fatal("read did not refresh the breakpoint", n)
	}
	if s := p.PrefixStats(); s.BreakpointHits != 2 || s.BreakpointPins != 1 || s.PinnedEntries != 1 {
		t.Fatalf("%+v", s)
	}
	time.Sleep(500 * time.Millisecond) // past both TTLs
	if n, _, _ := serve(t, p, alice, append(seq(0, 30), 202)); n != 0 {
		t.Fatal("breakpoint outlived its TTL", n)
	}
}

// A request that diverges inside a live pin must not overwrite it: it takes
// another slot, and the pinned prefix still hits afterwards.
func TestBreakpointProtectsPrefix(t *testing.T) {
	p := New(2, 4, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	serve(t, p, alice, seq(0, 40), Breakpoint{Tokens: 40, TTL: time.Minute})
	branch := append(seq(0, 10), seq(500, 30)...)
	if n, _, _ := serve(t, p, alice, branch); n != 0 {
		t.Fatal("leased a pinned entry it would overwrite", n)
	}
	if n, _, _ := serve(t, p, alice, append(seq(0, 40), 9)); n != 40 {
		t.Fatal("pinned prefix lost", n)
	}
	if p.PrefixStats().Entries != 2 {
		t.Fatal(p.PrefixStats())
	}
}

// Under slot pressure unpinned entries go first, a request without
// breakpoints never evicts a pinned one, and one with breakpoints evicts the
// pin that expires first, counted as a breakpoint eviction.
func TestBreakpointBudgetPressure(t *testing.T) {
	p := New(2, 4, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	bob := Identity{Tenant: "t", User: "bob"}
	carol := Identity{Tenant: "t", User: "carol"}
	serve(t, p, alice, seq(0, 20), Breakpoint{Tokens: 20, TTL: time.Hour})
	serve(t, p, bob, seq(0, 20))   // unpinned, newer
	serve(t, p, carol, seq(0, 20)) // evicts bob, not alice
	if n, _, _ := serve(t, p, alice, append(seq(0, 20), 1)); n != 20 {
		t.Fatal("pinned entry evicted before an unpinned one", n)
	}
	// Pin carol too: both slots hold live breakpoints.
	serve(t, p, carol, append(seq(0, 20), 2), Breakpoint{Tokens: 20, TTL: 5 * time.Minute})
	if _, _, leased := serve(t, p, bob, seq(0, 20)); leased {
		t.Fatal("automatic request evicted a breakpoint")
	}
	dave := Identity{Tenant: "t", User: "dave"}
	_, w, leased := serve(t, p, dave, seq(0, 20), Breakpoint{Tokens: 20, TTL: 5 * time.Minute})
	if !leased || w.Tokens != 20 {
		t.Fatal("breakpoint request found no slot", w)
	}
	// Carol's 5m pin expired before alice's 1h one, so carol went.
	if n, _, _ := serve(t, p, carol, append(seq(0, 20), 3)); n != 0 {
		t.Fatal("evicted the longer pin", n)
	}
	s := p.PrefixStats()
	if s.BreakpointEvictions < 1 || s.Breakpoints != 3 {
		t.Fatalf("%+v", s)
	}
	// Memory pressure may reclaim pinned entries too: best effort.
	for p.ReclaimIdlePrefix() {
	}
	if s := p.PrefixStats(); s.Entries != 0 || s.BreakpointEvictions < 2 {
		t.Fatalf("%+v", s)
	}
}

// Writes follow Anthropic semantics once a request carries breakpoints:
// from the reused prefix to the last honoured breakpoint, split by TTL.
func TestBreakpointWrites(t *testing.T) {
	p := New(1, 8, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	prompt := seq(0, 100)
	marks := []Breakpoint{{Tokens: 30, TTL: time.Hour}, {Tokens: 60, TTL: 5 * time.Minute}, {Tokens: 4, TTL: time.Hour}, {}}
	n, w, _ := serve(t, p, alice, prompt, marks...)
	if n != 0 || w != (Written{Tokens: 60, OneHour: 30}) {
		t.Fatal(n, w)
	}
	// Below MinTokens and unlocated breakpoints are dropped, not errors.
	if s := p.PrefixStats(); s.Breakpoints != 4 || s.BreakpointPins != 2 || s.BreakpointDropped != 2 || p.written != 100 {
		t.Fatalf("%+v written %d", s, p.written)
	}
	// A longer request reads past both breakpoints and writes nothing.
	n, w, _ = serve(t, p, alice, append(seq(0, 100), 7), Breakpoint{Tokens: 60, TTL: 5 * time.Minute})
	if n != 100 || w != (Written{}) {
		t.Fatal(n, w)
	}
	// Without breakpoints the automatic counting is unchanged.
	if _, w, _ = serve(t, p, alice, append(seq(0, 100), 7, 8, 9)); w.Tokens != 2 {
		t.Fatal(w)
	}
	// A failed request pins nothing.
	k, _ := p.TakePrefix(PrefixKey{Scope: "provider"}, alice, seq(0, 50), []Breakpoint{{Tokens: 50, TTL: time.Hour}})
	if w := p.Finish(k, false, 50, 0); w != (Written{}) || p.PrefixStats().BreakpointDropped != 3 {
		t.Fatal(w, p.PrefixStats())
	}
}

// Identity isolates breakpoints like any prefix entry.
func TestBreakpointIdentity(t *testing.T) {
	p := New(4, 4, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	serve(t, p, alice, seq(0, 30), Breakpoint{Tokens: 30, TTL: time.Hour})
	if n, w, _ := serve(t, p, Identity{Tenant: "t", User: "bob"}, append(seq(0, 30), 1), Breakpoint{Tokens: 30, TTL: time.Hour}); n != 0 || w.Tokens != 30 {
		t.Fatal("hit across identities", n, w)
	}
	if n, _, _ := serve(t, p, alice, append(seq(0, 30), 1)); n != 30 {
		t.Fatal(n)
	}
	if err := p.ForgetIdentity(alice); err != nil || p.PrefixStats().PinnedEntries != 1 {
		t.Fatal(err, p.PrefixStats())
	}
}

// Pins travel with an entry through the offload tier, extend its expiry
// there, and a restore never overwrites a live pin.
func TestBreakpointOffload(t *testing.T) {
	tier := newTier(t, OffloadConfig{HostBytes: 1 << 20})
	p := New(1, 4, 20*time.Millisecond, func() State { return &offKV{} })
	p.SetTier(tier)
	defer p.Close()
	serve(t, p, alice, seq(0, 30), Breakpoint{Tokens: 30, TTL: time.Minute})
	// A second identity with a breakpoint evicts the pinned entry to the tier.
	bob := Identity{Tenant: "t", User: "bob"}
	serve(t, p, bob, seq(100, 30), Breakpoint{Tokens: 30, TTL: time.Minute})
	time.Sleep(40 * time.Millisecond) // past the idle TTL, inside the pin
	// Alice resends her breakpoint, so her request may displace bob's pin.
	if n, _, _ := serve(t, p, alice, append(seq(0, 30), 5), Breakpoint{Tokens: 30, TTL: time.Minute}); n != 30 {
		t.Fatal("offloaded breakpoint not restored", n, tier.Stats())
	}
	p.mu.Lock()
	var pins int
	for _, e := range p.entries {
		pins += len(e.pins)
	}
	p.mu.Unlock()
	if pins != 1 {
		t.Fatal("pin lost on restore", pins)
	}
}

// A pin that does not fit beside longer-lived ones is dropped, not billed.
func TestBreakpointPinLimit(t *testing.T) {
	p := New(1, 4, time.Minute, func() State { return &fakeKV{} })
	defer p.Close()
	prompt := seq(0, 100)
	for i := range maxPins {
		serve(t, p, alice, prompt, Breakpoint{Tokens: 10 + i, TTL: time.Hour})
	}
	_, w, _ := serve(t, p, alice, append(seq(0, 100), 1), Breakpoint{Tokens: 50, TTL: time.Minute})
	if w != (Written{}) || p.PrefixStats().BreakpointDropped != 1 || p.PrefixStats().BreakpointPins != maxPins {
		t.Fatal(w, p.PrefixStats())
	}
}

// Finishing a lease after the pool closed is a no-op.
func TestFinishAfterClose(t *testing.T) {
	p := New(1, 4, time.Minute, func() State { return &fakeKV{} })
	k, _ := p.TakePrefix(PrefixKey{Scope: "a"}, Identity{}, seq(0, 10), nil)
	p.Close()
	p.Finish(k, false, 10, 0)
	p.Finish(k, true, 10, 0)
}
