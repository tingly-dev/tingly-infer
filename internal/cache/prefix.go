package cache

import (
	"crypto/sha256"
	"strings"
	"time"
)

// PrefixKey is supplied by a trusted caller. Scope and the request Identity
// together define the sharing boundary. SessionID is an optional affinity
// hint, never an authorization key. Callers requiring session isolation set
// Identity.Session or include the session in their opaque Scope.
type PrefixKey struct {
	Scope     string
	SessionID string
}

type PrefixStats struct {
	Slots         int    `json:"slots"`
	Entries       int    `json:"entries"`
	MinTokens     int    `json:"min_tokens"`
	Reclaimed     uint64 `json:"pressure_evictions"`
	Hits          uint64 `json:"hits"`
	WrittenTokens uint64 `json:"written_tokens"`
	ReusedTokens  uint64 `json:"reused_tokens"`
	// Breakpoint counters follow Anthropic cache_control markers.
	// Breakpoints counts markers that reached the pool, BreakpointPins those
	// pinned (or re-pinned) after a successful request, BreakpointHits
	// requests that reused a pinned prefix, BreakpointDropped markers or
	// pins the budgets could not honour (no free slot, below MinTokens,
	// boundary not found, failed request, overwritten), and
	// BreakpointEvictions entries evicted for capacity or memory pressure
	// while a pin was still live. PinnedEntries is a gauge.
	PinnedEntries       int    `json:"pinned_entries"`
	Breakpoints         uint64 `json:"breakpoints"`
	BreakpointPins      uint64 `json:"breakpoint_pins"`
	BreakpointHits      uint64 `json:"breakpoint_hits"`
	BreakpointDropped   uint64 `json:"breakpoint_dropped"`
	BreakpointEvictions uint64 `json:"breakpoint_evictions"`
}

// Always recompute the last input position to obtain logits.
func ReusablePrefix[A, B ~int | ~int32](cached []A, prompt []B) int {
	n := 0
	for n < len(cached) && n < len(prompt)-1 && int(cached[n]) == int(prompt[n]) {
		n++
	}
	return n
}

// PrefixEnabled reports whether a request names any sharing boundary.
func PrefixEnabled(key PrefixKey, id Identity) bool {
	return strings.TrimSpace(key.Scope) != "" || !id.IsZero()
}

func normalScope(scope string) string {
	if strings.TrimSpace(scope) == "" {
		return ""
	}
	return scope
}

// PrefixHold summarizes a pool's idle KV for one sharing boundary, as a
// replica router needs it before the request has been encoded. Tokens is an
// upper bound on the prompt positions a matching request could reuse; the
// request still re-checks the decoded tokens. Pinned reports a live
// cache_control breakpoint, which keeps the entry alive longer and makes
// reusing it more valuable.
type PrefixHold struct {
	Tokens int
	Pinned bool
}

// Boundary returns an opaque digest of a sharing boundary for routing
// summaries that must not keep the Scope or Identity. It is not an
// authorization key: matching still uses bind("prefix", ...).
func Boundary(key PrefixKey, id Identity) [32]byte {
	return bind("route", normalScope(key.Scope), id)
}

// Hold reports whether the pool keeps an idle, unexpired entry for the
// boundary of key.Scope and id. Busy entries are ignored: their lease is
// exclusive, so a concurrent request cannot reuse that KV now. A hold is
// evidence only; the next request re-verifies the token prefix.
func (p *Pool) Hold(key PrefixKey, id Identity) (PrefixHold, bool) {
	return p.HoldVariant(key, id, "")
}

// HoldVariant restricts the hold to one generation variant.
func (p *Pool) HoldVariant(key PrefixKey, id Identity, variant string) (PrefixHold, bool) {
	if p == nil || !PrefixEnabled(key, id) {
		return PrefixHold{}, false
	}
	owner := bind("prefix", normalScope(key.Scope), id)
	now := time.Now()
	p.mu.Lock()
	defer p.mu.Unlock()
	var h PrefixHold
	held := false
	for _, e := range p.entries {
		if e.busy || e.owner != owner || e.variant != variant || !now.Before(e.deadline(p.idleTTL())) {
			continue
		}
		held = true
		if e.session != nil {
			h.Tokens = max(h.Tokens, e.session.Retained())
		}
		if n := longestPin(e.pins, now); n > 0 {
			h.Pinned, h.Tokens = true, max(h.Tokens, n)
		}
	}
	return h, held
}

// TakePrefix leases the idle entry with the longest verified prefix inside
// the boundary of key.Scope and id, or allocates a new one. marks are the
// request's breakpoints; Finish pins those the KV actually holds.
//
// An entry whose live breakpoints the request does not fully contain is
// never leased, since the new suffix would overwrite the pinned prefix; the
// request takes another entry or runs cold. Only a request with breakpoints
// may evict an entry that holds live ones.
func (p *Pool) TakePrefix(key PrefixKey, id Identity, ids []int, marks []Breakpoint) (string, State) {
	k, s, _ := p.takePrefix(key, id, ids, marks, "")
	return k, s
}

// TakePrefixVariant restricts matching to one generation variant such as a
// LoRA adapter and scale. Different variants never share KV.
func (p *Pool) TakePrefixVariant(key PrefixKey, id Identity, ids []int, marks []Breakpoint, variant string) (string, State) {
	k, s, _ := p.takePrefix(key, id, ids, marks, variant)
	return k, s
}

// TakePrefixRestore is TakePrefix that also reports whether the leased KV was
// restored from the offload tier instead of being decoded again. The boolean
// lets a request trace say "restore" or "recompute" without inspecting the
// payload.
func (p *Pool) TakePrefixRestore(key PrefixKey, id Identity, ids []int, marks []Breakpoint) (string, State, bool) {
	return p.takePrefix(key, id, ids, marks, "")
}

// TakePrefixRestoreVariant is TakePrefixRestore restricted to one variant.
func (p *Pool) TakePrefixRestoreVariant(key PrefixKey, id Identity, ids []int, marks []Breakpoint, variant string) (string, State, bool) {
	return p.takePrefix(key, id, ids, marks, variant)
}

func (p *Pool) takePrefix(key PrefixKey, id Identity, ids []int, marks []Breakpoint, variant string) (string, State, bool) {
	if !PrefixEnabled(key, id) || len(ids) <= p.minTokens {
		p.dropMarks(marks)
		return "", nil, false
	}
	scope := normalScope(key.Scope)
	owner := bind("prefix", scope, id)
	hint := sha256.Sum256([]byte(key.SessionID))
	now := time.Now()
	p.mu.Lock()
	p.bp.seen += uint64(len(marks))
	var best string
	var matched, keep int
	var affinity bool
	for k, e := range p.entries {
		if e.busy {
			continue
		}
		if !now.Before(e.deadline(p.idleTTL())) {
			p.drop(k)
			continue
		}
		if e.owner != owner || e.variant != variant {
			continue
		}
		n := e.session.Match(ids)
		if n < p.minTokens {
			continue
		}
		full := n
		if pinned := longestPin(e.pins, now); pinned > n {
			if full = fullMatch(e.session, ids); pinned > full {
				continue // protected: leasing would overwrite a live breakpoint
			}
		}
		same := key.SessionID != "" && hint == e.hint
		if n > matched || n == matched && same && !affinity {
			best, matched, keep, affinity = k, n, full, same
		}
	}
	evictPinned := len(marks) > 0
	if p.tier != nil {
		if r := p.tier.bestPrefix(owner, hint, variant, ids, p.minTokens, matched); r != nil {
			if k, e, v, err := p.createLocked(owner, id, evictPinned, variant); err == nil {
				e.hint = hint
				if scope != "" {
					e.scope = sha256.Sum256([]byte(scope))
				}
				return p.restorePrefix(k, e, v, r, best, keep, owner, ids, marks)
			}
		}
	}
	if best != "" {
		e := p.entries[best]
		e.timer.Stop()
		e.busy = true
		e.hint = hint
		e.lease = &lease{marks: marks, keep: keep}
		p.mu.Unlock()
		return best, e.session, false
	}
	k, e, v, err := p.createLocked(owner, id, evictPinned, variant)
	if err != nil {
		// All entries are busy or hold breakpoints. Use the ordinary decode path.
		p.bp.dropped += uint64(len(marks))
		p.mu.Unlock()
		return "", nil, false
	}
	e.hint = hint
	if scope != "" {
		// Keep an identity-only entry's scope zero so listings and filters do
		// not report a digest of the empty scope.
		e.scope = sha256.Sum256([]byte(scope))
	}
	e.lease = &lease{marks: marks}
	s := e.session
	p.mu.Unlock()
	// Copy the evicted entry out without holding the pool lock.
	p.retire(v)
	return k, s, false
}

func (p *Pool) dropMarks(marks []Breakpoint) {
	if len(marks) == 0 {
		return
	}
	p.mu.Lock()
	p.bp.seen += uint64(len(marks))
	p.bp.dropped += uint64(len(marks))
	p.mu.Unlock()
}

// restorePrefix claims r for the new lease k under p.mu, then releases the
// lock to free the evicted victim and read the payload. On failure it uses
// the live candidate best if it is still idle and matching, otherwise k
// runs cold.
func (p *Pool) restorePrefix(k string, e *cacheEntry, v *victim, r *offloaded, best string, keep int, owner [32]byte, ids []int, marks []Breakpoint) (string, State, bool) {
	c := p.tier.claim(r)
	if c != nil {
		e.pins = c.pins
		e.lease = &lease{marks: marks, keep: commonPrefix(c.tokens, ids)}
	} else {
		e.lease = &lease{marks: marks}
	}
	s := e.session
	p.mu.Unlock()
	p.retire(v)
	if p.tier.load(c, s) == nil {
		return k, s, true
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.entries[k] != e {
		p.bp.dropped += uint64(len(marks))
		return "", nil, false // the pool closed meanwhile
	}
	if b := p.entries[best]; best != "" && b != nil && !b.busy && b.owner == owner && b.variant == e.variant && b.session.Match(ids) >= p.minTokens && longestPin(b.pins, time.Now()) <= keep {
		p.drop(k)
		b.timer.Stop()
		b.busy = true
		b.hint = e.hint
		b.lease = &lease{marks: marks, keep: keep}
		return best, b.session, false
	}
	e.session.Dispose()
	e.session = p.create()
	e.pins = nil
	e.lease = &lease{marks: marks}
	return k, e.session, false
}

// breakpointCounters are cumulative, under Pool.mu.
type breakpointCounters struct {
	seen, pinned, hits, dropped, evictions uint64
}

// pinLocked applies a finished request's breakpoints to its entry and
// returns the request's writes in Anthropic terms. held is the number of
// prompt positions the entry now holds, reused those read from cache.
func (p *Pool) pinLocked(e *cacheEntry, l *lease, held, reused int) Written {
	now := time.Now()
	// Pins inside the request's prompt survive and are refreshed, as an
	// Anthropic cache read refreshes its entry. Longer ones were overwritten.
	kept := e.pins[:0]
	hit := false
	for _, pn := range livePins(e.pins, now) {
		if pn.n > l.keep || pn.n > held {
			p.bp.dropped++
			continue
		}
		hit = hit || reused+1 >= pn.n // the last position is always recomputed
		pn.until = now.Add(pn.ttl)
		kept = append(kept, pn)
	}
	e.pins = kept
	if hit {
		p.bp.hits++
	}
	if len(l.marks) == 0 {
		return Written{Tokens: max(0, held-reused)}
	}
	last, hour := 0, 0
	for _, m := range l.marks {
		if m.Tokens < max(p.minTokens, 1) || m.Tokens > held || m.TTL <= 0 {
			p.bp.dropped++
			continue
		}
		var kept bool
		if e.pins, kept = addPin(e.pins, pin{n: m.Tokens, ttl: m.TTL, until: now.Add(m.TTL)}); !kept {
			p.bp.dropped++ // longer-lived pins fill the entry
			continue
		}
		p.bp.pinned++
		last = max(last, m.Tokens)
		if m.TTL >= time.Hour {
			hour = max(hour, m.Tokens)
		}
	}
	return Written{Tokens: max(0, last-reused), OneHour: max(0, min(hour, last)-reused)}
}

func (p *Pool) PrefixStats() *PrefixStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	pinned := 0
	now := time.Now()
	for _, e := range p.entries {
		if e.pinned(now) {
			pinned++
		}
	}
	return &PrefixStats{Slots: p.limit, Reclaimed: p.reclaimed, Entries: len(p.entries), MinTokens: p.minTokens, Hits: p.hits, ReusedTokens: p.reused, WrittenTokens: p.written,
		PinnedEntries: pinned, Breakpoints: p.bp.seen, BreakpointPins: p.bp.pinned, BreakpointHits: p.bp.hits, BreakpointDropped: p.bp.dropped, BreakpointEvictions: p.bp.evictions}
}

// ForgetPrefixes drops entries of one scope for every identity. A blank scope
// is a no-op, so identity-only entries are revoked through ForgetIdentity.
func (p *Pool) ForgetPrefixes(scope string) {
	if strings.TrimSpace(scope) == "" {
		return
	}
	want := sha256.Sum256([]byte(scope))
	p.mu.Lock()
	defer p.mu.Unlock()
	p.tier.forgetIf(func(r *offloaded) bool { return r.handle == "" && r.scope == want })
	for k, e := range p.entries {
		if e.scope != want {
			continue
		}
		if e.busy {
			e.discard = true
		} else {
			p.drop(k)
		}
	}
}

// ReclaimIdlePrefix never invalidates explicit sessions or active leases.
func (p *Pool) ReclaimIdlePrefix() bool {
	p.mu.Lock()
	var v *victim
	if p.minTokens > 0 {
		v = p.evictLocked(true)
	}
	if v != nil {
		p.reclaimed++
	}
	p.mu.Unlock()
	// The victim's device memory is free once retire returns.
	p.retire(v)
	return v != nil
}
