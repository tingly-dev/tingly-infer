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

// TakePrefix leases the idle entry with the longest verified prefix inside
// the boundary of key.Scope and id, or allocates a new one.
func (p *Pool) TakePrefix(key PrefixKey, id Identity, ids []int) (string, State) {
	if !PrefixEnabled(key, id) || len(ids) <= p.minTokens {
		return "", nil
	}
	scope := normalScope(key.Scope)
	owner := bind("prefix", scope, id)
	hint := sha256.Sum256([]byte(key.SessionID))
	p.mu.Lock()
	defer p.mu.Unlock()
	var best string
	var matched int
	var affinity bool
	for k, e := range p.entries {
		if e.busy {
			continue
		}
		if time.Since(e.idleSince) >= p.idleTTL() {
			p.drop(k)
			continue
		}
		if e.owner != owner {
			continue
		}
		n := e.session.Match(ids)
		same := key.SessionID != "" && hint == e.hint
		if n >= p.minTokens && (n > matched || n == matched && same && !affinity) {
			best, matched, affinity = k, n, same
		}
	}
	if p.tier != nil {
		if r := p.tier.bestPrefix(owner, hint, ids, p.minTokens, matched); r != nil {
			if k, e, err := p.createLocked(owner, id); err == nil {
				e.hint = hint
				e.scope = sha256.Sum256([]byte(scope))
				if err := p.tier.restore(r, e.session); err == nil {
					return k, e.session
				}
				if p.entries[best] == nil {
					// Making room evicted the live candidate: run cold.
					e.session.Dispose()
					e.session = p.create()
					return k, e.session
				}
				p.drop(k)
			}
		}
	}
	if best != "" {
		e := p.entries[best]
		e.timer.Stop()
		e.busy = true
		e.hint = hint
		return best, e.session
	}
	k, e, err := p.createLocked(owner, id)
	if err != nil {
		// All entries are busy. Use the ordinary decode path.
		return "", nil
	}
	e.hint = hint
	e.scope = sha256.Sum256([]byte(scope))
	return k, e.session
}

func (p *Pool) PrefixStats() *PrefixStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	return &PrefixStats{Slots: p.limit, Reclaimed: p.reclaimed, Entries: len(p.entries), MinTokens: p.minTokens, Hits: p.hits, ReusedTokens: p.reused, WrittenTokens: p.written}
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
	defer p.mu.Unlock()
	if p.minTokens <= 0 || !p.dropOldestIdleLocked() {
		return false
	}
	p.reclaimed++
	return true
}
