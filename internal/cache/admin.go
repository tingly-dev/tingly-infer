package cache

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// FlushFilter selects automatic prefix entries for an operator flush. The
// zero value matches every entry. Scope and Identity may be combined; an
// entry must satisfy both filters that are set. Offloaded additionally drops
// evicted prefix copies from the shared tier, including copies still being
// written out. Explicit session handles are never matched: they are revoked
// with Forget/ForgetIdentity.
type FlushFilter struct {
	Scope     string
	Identity  Identity
	Offloaded bool
}

// FlushCounts reports what a flush or forget touched. Entries and Offloaded
// are disposed immediately; Inflight entries are leased by a running request,
// keep working, and are discarded when their generation finishes.
type FlushCounts struct {
	Entries   int `json:"entries"`
	Inflight  int `json:"inflight"`
	Offloaded int `json:"offloaded"`
}

func (c *FlushCounts) add(o FlushCounts) {
	c.Entries += o.Entries
	c.Inflight += o.Inflight
	c.Offloaded += o.Offloaded
}

// selects reports whether an entry satisfies the filter's scope and identity.
func (f FlushFilter) selects(e *cacheEntry) bool {
	if normalScope(f.Scope) != "" && e.scope != sha256.Sum256([]byte(normalScope(f.Scope))) {
		return false
	}
	if d := f.Identity.depth(); d > 0 && (!e.bound || e.ident[d-1] != f.Identity.path()[d-1]) {
		return false
	}
	return true
}

// Flush drops automatic prefix KV selected by f. Idle entries are disposed
// now; leased entries are marked discard so the in-flight request completes
// and its KV is not retained afterwards. A nil pool is a no-op.
func (p *Pool) Flush(f FlushFilter) FlushCounts {
	if p == nil {
		return FlushCounts{}
	}
	var c FlushCounts
	p.mu.Lock()
	defer p.mu.Unlock()
	for k, e := range p.entries {
		if !f.selects(e) {
			continue
		}
		if e.busy {
			e.discard = true
			c.Inflight++
			continue
		}
		p.drop(k)
		c.Entries++
	}
	if f.Offloaded {
		// Holding p.mu across the tier lock keeps a victim reserved by a
		// concurrent eviction in the filtered set; reserve takes the same
		// order (pool then tier).
		c.Offloaded = p.tier.flush(f)
	}
	return c
}

// FlushIdle drops idle automatic prefix entries without marking leased
// (in-flight) entries for discard. OS memory pressure uses it so a running
// request keeps its KV and retains it after Finish.
func (p *Pool) FlushIdle() int {
	if p == nil {
		return 0
	}
	var n int
	p.mu.Lock()
	defer p.mu.Unlock()
	for k, e := range p.entries {
		if e.busy {
			continue
		}
		p.drop(k)
		n++
	}
	return n
}

// FlushOffloaded drops only the offloaded prefix copies selected by f. It is
// used when an operator asks for offloaded KV without touching live entries.
func (p *Pool) FlushOffloaded(f FlushFilter) int {
	if p == nil {
		return 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.tier.flush(f)
}

// ForgetCounts is a FlushCounts for explicit forget operations. Sessions is
// the number of handles dropped or, for an identity forget, of explicit
// session entries and offloaded session copies revoked.
type ForgetCounts = FlushCounts

// ForgetIdentityCount revokes entries bound to id and reports the counts. A
// zero selector returns ErrIdentity. Leased entries are disposed when their
// generation finishes.
func (p *Pool) ForgetIdentityCount(id Identity) (ForgetCounts, error) {
	if p == nil {
		return ForgetCounts{}, nil
	}
	d := id.depth()
	if d == 0 {
		return ForgetCounts{}, ErrIdentity
	}
	want := id.path()[d-1]
	var c ForgetCounts
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.tier != nil {
		c.Offloaded = p.tier.forgetCountIf(func(r *offloaded) bool { return r.bound && r.ident[d-1] == want })
	}
	for k, e := range p.entries {
		if !e.bound || e.ident[d-1] != want {
			continue
		}
		if e.busy {
			e.discard = true
			c.Inflight++
		} else {
			p.drop(k)
			c.Entries++
		}
	}
	return c, nil
}

// ForgetCount evicts an idle handle owned by owner and id and reports what it
// removed. It keeps the Forget semantics: an unknown handle is ErrStale and a
// leased one is ErrBusy.
func (p *Pool) ForgetCount(owner, key string, id Identity) (ForgetCounts, error) {
	if p == nil {
		return ForgetCounts{}, ErrStale
	}
	var c ForgetCounts
	p.mu.Lock()
	defer p.mu.Unlock()
	e := p.entries[key]
	if e == nil && p.tier.forget(bind("explicit", owner, id), key) {
		return ForgetCounts{Offloaded: 1}, nil
	}
	if e == nil || e.owner != bind("explicit", owner, id) {
		return ForgetCounts{}, ErrStale
	}
	if e.busy {
		return ForgetCounts{}, scheduler.ErrBusy
	}
	p.drop(key)
	c.Entries = 1
	if time.Since(e.idleSince) >= p.idleTTL() {
		return c, ErrStale
	}
	return c, nil
}

// SessionInfo is operator metadata for one live cache entry. It never carries
// a raw handle, scope or identity value: Handle is a short prefix plus a hash,
// and the scope and identity appear only as digests.
type SessionInfo struct {
	Kind          string  `json:"kind"` // "session" or "prefix"
	Handle        string  `json:"handle,omitempty"`
	HandleHash    string  `json:"handle_hash,omitempty"`
	ScopeHash     string  `json:"scope_hash,omitempty"`
	IdentityHash  string  `json:"identity_hash,omitempty"`
	IdentityDepth int     `json:"identity_depth,omitempty"`
	Variant       string  `json:"variant,omitempty"`
	AgeSeconds    float64 `json:"age_seconds"`
	IdleSeconds   float64 `json:"idle_seconds"`
	Tokens        int     `json:"tokens"`
	Busy          bool    `json:"busy"`
	Pinned        bool    `json:"pinned"`
}

// Sessions returns operator metadata for every entry in the pool. kind labels
// the result ("session" or "prefix"); now fixes the age and idle clocks. The
// result is sorted by handle hash so repeated calls are stable.
func (p *Pool) Sessions(kind string, now time.Time) []SessionInfo {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	out := make([]SessionInfo, 0, len(p.entries))
	for k, e := range p.entries {
		info := SessionInfo{Kind: kind, AgeSeconds: now.Sub(e.created).Seconds(), Busy: e.busy, Pinned: e.pinned(now)}
		if info.AgeSeconds < 0 {
			info.AgeSeconds = 0
		}
		if !e.busy {
			info.IdleSeconds = now.Sub(e.idleSince).Seconds()
			if info.IdleSeconds < 0 {
				info.IdleSeconds = 0
			}
		}
		if !e.busy && e.session != nil {
			// A leased entry's state belongs to the running request; reading
			// Retained concurrently would race with its decode.
			info.Tokens = e.session.Retained()
		}
		info.Variant = e.variant
		if e.scope != ([32]byte{}) {
			info.ScopeHash = shortDigest(e.scope)
		}
		if e.identDepth > 0 {
			info.IdentityHash = shortDigest(e.ident[e.identDepth-1])
			info.IdentityDepth = e.identDepth
		}
		if kind == "session" {
			info.Handle, info.HandleHash = redactHandle(k)
		}
		out = append(out, info)
	}
	p.mu.Unlock()
	sortSessions(out)
	return out
}

// redactHandle keeps at most four leading characters of an opaque handle next
// to a hash of the whole value. Handles remain capabilities; the short prefix
// only helps an operator correlate a listing with a client that reported one.
func redactHandle(key string) (string, string) {
	sum := sha256.Sum256([]byte(key))
	hash := hex.EncodeToString(sum[:8])
	n := min(len(key), 4)
	return key[:n] + "…" + hash, hash
}

func shortDigest(d [32]byte) string {
	return hex.EncodeToString(d[:8])
}

// sortSessions orders entries by kind, handle or scope digest, identity,
// variant and age. Map iteration would otherwise make responses unstable.
func sortSessions(list []SessionInfo) {
	slices.SortFunc(list, func(a, b SessionInfo) int {
		if c := strings.Compare(a.Kind, b.Kind); c != 0 {
			return c
		}
		if c := strings.Compare(a.HandleHash, b.HandleHash); c != 0 {
			return c
		}
		if c := strings.Compare(a.ScopeHash, b.ScopeHash); c != 0 {
			return c
		}
		if c := strings.Compare(a.IdentityHash, b.IdentityHash); c != 0 {
			return c
		}
		if c := strings.Compare(a.Variant, b.Variant); c != 0 {
			return c
		}
		if c := cmp.Compare(a.AgeSeconds, b.AgeSeconds); c != 0 {
			return c
		}
		return cmp.Compare(a.Tokens, b.Tokens)
	})
}
