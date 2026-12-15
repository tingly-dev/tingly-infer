package cache

import (
	"crypto/rand"
	"errors"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

const sessionTTL = 5 * time.Minute

var ErrStale = errors.New("session unknown or expired, retry with a new session")

// Session IDs are opaque capabilities, scoped to one loaded model, bearer and
// trusted Identity. Automatic prefix entries use a separate pool and never
// publish a handle.
type Pool struct {
	minTokens                        int
	hits, reused, written, reclaimed uint64
	bp                               breakpointCounters
	ttl                              time.Duration
	mu                               sync.Mutex
	limit                            int
	entries                          map[string]*cacheEntry
	create                           func() State
	tier                             *Tier
	retiring                         sync.WaitGroup // victims copied outside mu
}

type State interface {
	Dispose()
	Match([]int) int
	Retained() int
}

type cacheEntry struct {
	hint      [32]byte
	discard   bool
	owner     [32]byte // full matching key: namespace or scope plus identity
	scope     [32]byte // prefix scope alone, for ForgetPrefixes
	variant   string   // generation variant, e.g. a LoRA adapter and scale
	ident     [3][32]byte
	bound     bool // created under a non-zero Identity
	session   State
	busy      bool
	idleSince time.Time
	timer     *time.Timer
	pins      []pin  // breakpoints kept alive beyond the idle TTL
	lease     *lease // set while a prefix request holds the entry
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

// Take leases a handle owned by auth and id. A handle created under another
// credential or identity is reported as stale, never as busy.
func (p *Pool) Take(key, auth string, id Identity) (string, State, error) {
	return p.take(key, auth, id, "")
}

// TakeVariant leases a handle restricted to one generation variant, such as a
// LoRA adapter and scale. Entries with a different variant are stale, so KV
// is never reused across variants. Empty matches entries created by Take.
func (p *Pool) TakeVariant(key, auth string, id Identity, variant string) (string, State, error) {
	return p.take(key, auth, id, variant)
}

func (p *Pool) take(key, auth string, id Identity, variant string) (string, State, error) {
	owner := bind("explicit", auth, id)
	for {
		p.mu.Lock()
		if key == "new" {
			k, e, v, err := p.createLocked(owner, id, true, variant)
			p.mu.Unlock()
			p.retire(v)
			if err != nil {
				return "", nil, err
			}
			return k, e.session, nil
		}
		e := p.entries[key]
		if e == nil && p.tier != nil {
			r, wait := p.tier.session(key, owner, variant)
			if wait != nil {
				// The session is being copied out after an eviction.
				p.mu.Unlock()
				<-wait
				continue
			}
			return p.restoreSession(r, key, owner, id, variant)
		}
		defer p.mu.Unlock()
		if e == nil || e.owner != owner || e.variant != variant {
			return "", nil, ErrStale
		}
		if e.busy {
			return "", nil, scheduler.ErrBusy
		}
		if !time.Now().Before(e.deadline(p.idleTTL())) {
			p.drop(key)
			return "", nil, ErrStale
		}
		e.timer.Stop()
		e.busy = true
		return key, e.session, nil
	}
}

func (p *Pool) createLocked(owner [32]byte, id Identity, evictPinned bool, variant string) (string, *cacheEntry, *victim, error) {
	return p.createKeyLocked(rand.Text(), owner, id, evictPinned, variant)
}

// createKeyLocked may evict the oldest idle entry to make room, an entry
// with live breakpoints only if evictPinned. The caller must pass the
// returned victim to retire after releasing the lock.
func (p *Pool) createKeyLocked(key string, owner [32]byte, id Identity, evictPinned bool, variant string) (string, *cacheEntry, *victim, error) {
	var v *victim
	if len(p.entries) >= p.limit {
		if v = p.evictLocked(evictPinned); v == nil {
			return "", nil, nil, scheduler.ErrBusy
		}
	}
	e := &cacheEntry{owner: owner, variant: variant, ident: id.path(), bound: !id.IsZero(), session: p.create(), busy: true}
	p.entries[key] = e
	return key, e, v, nil
}

// restoreSession brings an offloaded explicit session back under its
// original handle. It is called with p.mu held and releases it before the
// payload is read. A payload that fails validation leaves an empty state,
// so the next turn prefills the full history cold.
func (p *Pool) restoreSession(r *offloaded, key string, owner [32]byte, id Identity, variant string) (string, State, error) {
	if r == nil {
		p.mu.Unlock()
		return "", nil, ErrStale
	}
	k, e, v, err := p.createKeyLocked(key, owner, id, true, variant)
	if err != nil {
		p.mu.Unlock()
		return "", nil, err
	}
	c := p.tier.claim(r)
	if c == nil {
		// Evicted from the tier since the lookup: the handle is gone.
		p.drop(k)
		p.mu.Unlock()
		p.retire(v)
		return "", nil, ErrStale
	}
	s := e.session
	p.mu.Unlock()
	p.retire(v)
	if err := p.tier.load(c, s); err != nil {
		p.mu.Lock()
		defer p.mu.Unlock()
		if p.entries[k] != e {
			return "", nil, ErrStale // the pool closed meanwhile
		}
		e.session.Dispose()
		e.session = p.create()
		s = e.session
	}
	return k, s, nil
}

// Written reports the prompt tokens a request wrote to the cache. Tokens is
// Anthropic cache_creation_input_tokens and OneHour the part of it written
// under 1h breakpoints.
type Written struct{ Tokens, OneHour int }

// Finish releases the exclusive lease and reports the request's cache writes.
//
// Without breakpoints every newly retained prompt position counts, as the
// automatic prefix cache stores all of them. A request that carried
// breakpoints reports Anthropic semantics instead: only the positions from
// the reused prefix up to its last honoured breakpoint are writes; the rest
// is ordinary input even though the KV keeps it.
func (p *Pool) Finish(key string, keep bool, prompt, reused int) (w Written) {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := p.entries[key]
	if e == nil {
		return // the pool closed while the request ran
	}
	l := e.lease
	e.lease = nil
	if keep {
		if reused > 0 {
			p.hits++
			p.reused += uint64(reused)
		}
		// Count only newly computed prompt positions retained by this lease.
		// Generated tokens never count as prompt writes, even if retained.
		if !e.discard && e.session != nil {
			held := min(prompt, e.session.Retained())
			w.Tokens = max(0, held-reused)
			p.written += uint64(w.Tokens)
			if l != nil {
				w = p.pinLocked(e, l, held, reused)
			}
		}
	}
	if !keep || e.discard {
		if l != nil {
			p.bp.dropped += uint64(len(l.marks))
		}
		p.drop(key)
		return
	}
	e.busy = false
	e.idleSince = time.Now()
	p.armLocked(key, e)
	return
}

// armLocked schedules expiry of an idle entry at its deadline.
func (p *Pool) armLocked(key string, e *cacheEntry) {
	e.timer = time.AfterFunc(time.Until(e.deadline(p.idleTTL())), func() {
		p.mu.Lock()
		defer p.mu.Unlock()
		if p.entries[key] != e || e.busy {
			return
		}
		if !time.Now().Before(e.deadline(p.idleTTL())) {
			p.drop(key)
		} else {
			p.armLocked(key, e) // a pin outlived the idle TTL
		}
	})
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

// Close disposes every entry and waits for evicted states still being
// copied, so none outlives the pool.
func (p *Pool) Close() {
	p.mu.Lock()
	for key := range p.entries {
		p.drop(key)
	}
	p.mu.Unlock()
	p.retiring.Wait()
}

func (p *Pool) idleTTL() time.Duration {
	if p.ttl == 0 {
		return sessionTTL
	}
	return p.ttl
}

// Forget evicts an idle handle owned by owner and id, the same pair that
// created it.
func (p *Pool) Forget(owner, key string, id Identity) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := p.entries[key]
	if e == nil && p.tier.forget(bind("explicit", owner, id), key) {
		return nil
	}
	if e == nil || e.owner != bind("explicit", owner, id) {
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

// victim is an idle entry detached from the pool under its lock. Its state
// is copied to the tier and disposed by retire, outside the lock.
type victim struct {
	e *cacheEntry
	r *offloaded // tier placeholder, nil without a tier
}

// evictLocked detaches the oldest idle entry. Copying its KV happens later in
// retire, so other requests are not blocked on the pool lock meanwhile; a
// placeholder in the tier keeps it visible to forgetting and expiry.
//
// Entries holding live breakpoints go last: they are evicted only when
// evictPinned is set and no other idle entry exists, the one whose pins
// expire first, counted as a breakpoint eviction.
func (p *Pool) evictLocked(evictPinned bool) *victim {
	now := time.Now()
	var oldest, pinned string
	for k, e := range p.entries {
		if e.busy {
			continue
		}
		if e.pinned(now) {
			if pinned == "" || e.deadline(p.idleTTL()).Before(p.entries[pinned].deadline(p.idleTTL())) {
				pinned = k
			}
		} else if oldest == "" || e.idleSince.Before(p.entries[oldest].idleSince) {
			oldest = k
		}
	}
	if oldest == "" && evictPinned && pinned != "" {
		oldest = pinned
		p.bp.evictions++
	}
	if oldest == "" {
		return nil
	}
	e := p.entries[oldest]
	if e.timer != nil {
		e.timer.Stop()
	}
	delete(p.entries, oldest)
	p.retiring.Add(1)
	v := &victim{e: e}
	if p.tier != nil {
		handle := oldest
		if p.minTokens > 0 {
			handle = "" // automatic prefixes never publish a handle
		}
		v.r = p.tier.reserve(e, handle, e.deadline(p.idleTTL()))
	}
	return v
}

// retire copies a victim into the tier and frees its state. It must run
// without p.mu, before the caller's new lease decodes: the replacement
// state was created first, but backends allocate KV lazily at decode, so
// the victim's memory is free by then.
func (p *Pool) retire(v *victim) {
	if v == nil {
		return
	}
	defer p.retiring.Done()
	if v.r != nil {
		p.tier.put(v.r, v.e.session)
	}
	if v.e.session != nil {
		v.e.session.Dispose()
	}
}

// ForgetIdentity evicts every entry bound to the selected tenant, user or
// session. Leased entries are disposed when their generation finishes. It
// returns ErrIdentity for a zero selector, which would match nothing.
func (p *Pool) ForgetIdentity(id Identity) error {
	d := id.depth()
	if d == 0 {
		return ErrIdentity
	}
	want := id.path()[d-1]
	p.mu.Lock()
	defer p.mu.Unlock()
	p.tier.forgetIf(func(r *offloaded) bool { return r.bound && r.ident[d-1] == want })
	for k, e := range p.entries {
		if !e.bound || e.ident[d-1] != want {
			continue
		}
		if e.busy {
			e.discard = true
		} else {
			p.drop(k)
		}
	}
	return nil
}
