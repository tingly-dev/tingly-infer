package cache

import (
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

const sessionTTL = 5 * time.Minute

var ErrStale = errors.New("session unknown or expired, retry with a new session")

// Session IDs are opaque capabilities, scoped to one loaded model and bearer.
// Automatic prefix entries use a separate pool and never publish a handle.
type Pool struct {
	minTokens                        int
	hits, reused, written, reclaimed uint64
	ttl                              time.Duration
	mu                               sync.Mutex
	limit                            int
	entries                          map[string]*cacheEntry
	create                           func() State
	tier                             *Tier
}

type State interface {
	Dispose()
	Match([]int) int
	Retained() int
}

type cacheEntry struct {
	hint      [32]byte
	discard   bool
	owner     [32]byte
	session   State
	busy      bool
	idleSince time.Time
	timer     *time.Timer
}

func New(limit, minTokens int, ttl time.Duration, create func() State) *Pool {
	if limit == 0 {
		return nil
	}
	return &Pool{limit: limit, minTokens: minTokens, ttl: ttl, entries: make(map[string]*cacheEntry), create: create}
}

// SetTier attaches a shared offload tier. Entries evicted for capacity or
// memory pressure move there instead of being lost; expiry and explicit
// forgetting still destroy them.
func (p *Pool) SetTier(t *Tier) {
	if p != nil {
		p.tier = t
	}
}

func (p *Pool) Stats() (limit, entries int, ttl time.Duration) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.limit, len(p.entries), p.idleTTL()
}

func (p *Pool) Take(key, auth string) (string, State, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	owner := sha256.Sum256([]byte(auth))
	if key != "new" {
		e := p.entries[key]
		if e == nil && p.tier != nil {
			return p.restoreSessionLocked(key, owner)
		}
		if e == nil || e.owner != owner {
			return "", nil, ErrStale
		}
		if e.busy {
			return "", nil, scheduler.ErrBusy
		}
		if time.Since(e.idleSince) >= p.idleTTL() {
			p.drop(key)
			return "", nil, ErrStale
		}
		e.timer.Stop()
		e.busy = true
		return key, e.session, nil
	}
	k, e, err := p.createLocked(owner)
	if err != nil {
		return "", nil, err
	}
	return k, e.session, nil
}

func (p *Pool) createLocked(owner [32]byte) (string, *cacheEntry, error) {
	return p.createKeyLocked(rand.Text(), owner)
}

func (p *Pool) createKeyLocked(key string, owner [32]byte) (string, *cacheEntry, error) {
	if len(p.entries) >= p.limit {
		if !p.dropOldestIdleLocked() {
			return "", nil, scheduler.ErrBusy
		}
	}
	e := &cacheEntry{owner: owner, session: p.create(), busy: true}
	p.entries[key] = e
	return key, e, nil
}

// restoreSessionLocked brings an offloaded explicit session back under its
// original handle. A payload that fails validation leaves an empty state,
// so the next turn prefills the full history cold.
func (p *Pool) restoreSessionLocked(key string, owner [32]byte) (string, State, error) {
	r, _ := p.tier.session(key, owner)
	if r == nil {
		return "", nil, ErrStale
	}
	k, e, err := p.createKeyLocked(key, owner)
	if err != nil {
		return "", nil, err
	}
	if err := p.tier.restore(r, e.session); err != nil {
		e.session.Dispose()
		e.session = p.create()
	}
	return k, e.session, nil
}

// Finish returns newly retained prompt positions and releases the exclusive lease.
func (p *Pool) Finish(key string, keep bool, prompt, reused int) (written int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := p.entries[key]
	if keep {
		if reused > 0 {
			p.hits++
			p.reused += uint64(reused)
		}
		// Count only newly computed prompt positions retained by this lease.
		// Generated tokens never count as prompt writes, even if retained.
		if !e.discard && e.session != nil {
			written = max(0, min(prompt, e.session.Retained())-reused)
			p.written += uint64(written)
		}
	}
	if !keep || e.discard {
		p.drop(key)
		return
	}
	e.busy = false
	e.idleSince = time.Now()
	e.timer = time.AfterFunc(p.idleTTL(), func() {
		p.mu.Lock()
		defer p.mu.Unlock()
		if p.entries[key] == e && !e.busy && time.Since(e.idleSince) >= p.idleTTL() {
			p.drop(key)
		}
	})
	return
}

func (p *Pool) drop(key string) {
	if t := p.entries[key].timer; t != nil {
		t.Stop()
	}
	if state := p.entries[key].session; state != nil {
		state.Dispose()
	}
	delete(p.entries, key)
}

func (p *Pool) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	for key := range p.entries {
		p.drop(key)
	}
}

func (p *Pool) idleTTL() time.Duration {
	if p.ttl == 0 {
		return sessionTTL
	}
	return p.ttl
}

func (p *Pool) Forget(owner, key string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := p.entries[key]
	if e == nil && p.tier.forget(sha256.Sum256([]byte(owner)), key) {
		return nil
	}
	if e == nil || e.owner != sha256.Sum256([]byte(owner)) {
		return ErrStale
	}
	if e.busy {
		return scheduler.ErrBusy
	}
	p.drop(key)
	if time.Since(e.idleSince) >= p.idleTTL() {
		return ErrStale
	}
	return nil
}

func (p *Pool) dropOldestIdleLocked() bool {
	var oldest string
	for k, e := range p.entries {
		if !e.busy && (oldest == "" || e.idleSince.Before(p.entries[oldest].idleSince)) {
			oldest = k
		}
	}
	if oldest == "" {
		return false
	}
	if p.tier != nil {
		e := p.entries[oldest]
		handle := oldest
		if p.minTokens > 0 {
			handle = "" // automatic prefixes never publish a handle
		}
		p.tier.put(e, handle, e.idleSince.Add(p.idleTTL()))
	}
	p.drop(oldest)
	return true
}
