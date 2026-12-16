package runtime

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
)

// ErrUnknownModel is returned when an operator names a model that this
// runtime does not serve.
var ErrUnknownModel = errors.New("unknown model")

// CacheFlushOptions selects an operator flush of automatic prefix KV. Model
// is matched by the Manager, Directory and Runtime surfaces; the handlers
// fill it from the request body. An empty Scope and a zero Identity match
// every boundary, so the zero value plus both flags flushes everything.
type CacheFlushOptions struct {
	Model     string
	Scope     string
	Identity  cache.Identity
	Prefixes  bool
	Offloaded bool
}

// CacheFlushReport is what one replica's flush touched. Entries and Offloaded
// were disposed immediately; Inflight entries belong to requests that were
// running and are discarded when their generation finishes. Unsupported means
// the replica runs in an isolated worker whose KV this process cannot reach.
type CacheFlushReport struct {
	Model       string `json:"model"`
	Replica     int    `json:"replica"`
	Entries     int    `json:"entries"`
	Inflight    int    `json:"inflight"`
	Offloaded   int    `json:"offloaded"`
	Unsupported bool   `json:"unsupported,omitempty"`
}

// CacheForgetReport is what one replica's identity or session forget revoked.
// Remote means the replica's KV lives in an isolated worker: the worker was
// asked to forget, but only it can count entries.
type CacheForgetReport struct {
	Model         string `json:"model"`
	Replica       int    `json:"replica"`
	Sessions      int    `json:"sessions"`
	PrefixEntries int    `json:"prefix_entries"`
	Inflight      int    `json:"inflight"`
	Offloaded     int    `json:"offloaded"`
	Remote        bool   `json:"remote,omitempty"`
	Unsupported   bool   `json:"unsupported,omitempty"`
}

// CacheSession is one live cache entry as GET /admin/sessions reports it.
// Handle is redacted (short prefix plus hash); Scope and Identity appear only
// as digests. Prefix entries carry no handle.
type CacheSession struct {
	Model   string `json:"model"`
	Replica int    `json:"replica"`
	cache.SessionInfo
}

// CacheAdminStats counts operator cache actions for one replica. Flushes and
// Forgets count operations that reached the cache; the entry counters count
// state actually removed or marked.
type CacheAdminStats struct {
	Flushes            uint64 `json:"flushes"`
	FlushedEntries     uint64 `json:"flushed_entries"`
	FlushedInflight    uint64 `json:"flushed_inflight"`
	FlushedOffloaded   uint64 `json:"flushed_offloaded"`
	Forgets            uint64 `json:"forgets"`
	ForgottenEntries   uint64 `json:"forgotten_entries"`
	ForgottenInflight  uint64 `json:"forgotten_inflight"`
	ForgottenOffloaded uint64 `json:"forgotten_offloaded"`
}

type adminCounters struct {
	flushes, flushedEntries, flushedInflight, flushedOffloaded       atomic.Uint64
	forgets, forgottenEntries, forgottenInflight, forgottenOffloaded atomic.Uint64
}

func (c *adminCounters) snapshot() CacheAdminStats {
	return CacheAdminStats{
		Flushes: c.flushes.Load(), FlushedEntries: c.flushedEntries.Load(),
		FlushedInflight: c.flushedInflight.Load(), FlushedOffloaded: c.flushedOffloaded.Load(),
		Forgets: c.forgets.Load(), ForgottenEntries: c.forgottenEntries.Load(),
		ForgottenInflight: c.forgottenInflight.Load(), ForgottenOffloaded: c.forgottenOffloaded.Load(),
	}
}

func (e *endpoint) countFlush(c cache.FlushCounts) {
	e.admin.flushes.Add(1)
	e.admin.flushedEntries.Add(uint64(c.Entries))
	e.admin.flushedInflight.Add(uint64(c.Inflight))
	e.admin.flushedOffloaded.Add(uint64(c.Offloaded))
}

func (e *endpoint) countForget(c CacheForgetReport) {
	e.admin.forgets.Add(1)
	e.admin.forgottenEntries.Add(uint64(c.Sessions + c.PrefixEntries))
	e.admin.forgottenInflight.Add(uint64(c.Inflight))
	e.admin.forgottenOffloaded.Add(uint64(c.Offloaded))
}

// flushCache drops automatic prefix entries and, optionally, their offloaded
// copies. Leased entries keep serving their request and are discarded at
// Finish, so a flush never interrupts in-flight work.
func (e *endpoint) flushCache(opts CacheFlushOptions) CacheFlushReport {
	var rep CacheFlushReport
	if e.remote != nil {
		// The worker owns its KV; the host has no channel to inspect it.
		rep.Unsupported = true
		return rep
	}
	if e.prefixes == nil {
		return rep
	}
	filter := cache.FlushFilter{Scope: opts.Scope, Identity: opts.Identity, Offloaded: opts.Offloaded}
	var counts cache.FlushCounts
	switch {
	case opts.Prefixes:
		counts = e.prefixes.Flush(filter)
	case opts.Offloaded:
		counts.Offloaded = e.prefixes.FlushOffloaded(filter)
	default:
		return rep
	}
	rep.Entries, rep.Inflight, rep.Offloaded = counts.Entries, counts.Inflight, counts.Offloaded
	e.countFlush(counts)
	return rep
}

// forgetIdentityCount revokes explicit sessions and prefix entries of one end
// user and reports what was removed.
func (e *endpoint) forgetIdentityCount(id cache.Identity) (CacheForgetReport, error) {
	rep := CacheForgetReport{}
	if e.remote != nil {
		if err := e.remote.forget(forgetRequest{Kind: "identity", Identity: id}); err != nil {
			return rep, err
		}
		rep.Remote = true
		e.countForget(rep)
		return rep, nil
	}
	if e.sessions == nil && e.prefixes == nil {
		rep.Unsupported = true
		return rep, ErrUnsupported
	}
	if e.sessions != nil {
		c, err := e.sessions.ForgetIdentityCount(id)
		if err != nil {
			return rep, err
		}
		rep.Sessions, rep.Inflight, rep.Offloaded = c.Entries, c.Inflight, c.Offloaded
	}
	if e.prefixes != nil {
		c, err := e.prefixes.ForgetIdentityCount(id)
		if err != nil {
			return rep, err
		}
		rep.PrefixEntries += c.Entries
		rep.Inflight += c.Inflight
		rep.Offloaded += c.Offloaded
	}
	e.countForget(rep)
	return rep, nil
}

// forgetSessionCount revokes one idle explicit session handle.
func (e *endpoint) forgetSessionCount(owner, key string, id cache.Identity) (CacheForgetReport, error) {
	rep := CacheForgetReport{}
	if e.remote != nil {
		if err := e.remote.forget(forgetRequest{Kind: "session", Owner: owner, Key: key, Identity: id}); err != nil {
			return rep, err
		}
		rep.Remote = true
		e.countForget(rep)
		return rep, nil
	}
	if e.sessions == nil {
		rep.Unsupported = true
		return rep, ErrUnsupported
	}
	c, err := e.sessions.ForgetCount(owner, key, id)
	if err != nil {
		// A miss or a busy handle is still an operator forget attempt.
		e.admin.forgets.Add(1)
		return rep, err
	}
	rep.Sessions, rep.Offloaded = c.Entries, c.Offloaded
	e.countForget(rep)
	return rep, nil
}

// cacheSessions lists this replica's live explicit sessions and automatic
// prefix entries. Isolated replicas cannot be inspected and report nothing.
func (e *endpoint) cacheSessions() []cache.SessionInfo {
	if e.remote != nil {
		return nil
	}
	now := time.Now()
	out := e.sessions.Sessions("session", now)
	out = append(out, e.prefixes.Sessions("prefix", now)...)
	return out
}

func (e *endpoint) cacheAdminStats() *CacheAdminStats {
	if e.sessions == nil && e.prefixes == nil {
		return nil
	}
	s := e.admin.snapshot()
	return &s
}

// FlushCache drops cached prefix KV for one replica or, with an empty Model,
// the model this runtime serves.
func (r *Runtime) FlushCache(opts CacheFlushOptions) ([]CacheFlushReport, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return nil, ErrClosed
	}
	if opts.Model != "" && opts.Model != r.id {
		return nil, fmt.Errorf("%w %q", ErrUnknownModel, opts.Model)
	}
	rep := r.ep.flushCache(opts)
	rep.Model = r.id
	return []CacheFlushReport{rep}, nil
}

// ForgetCache revokes every cached entry of one end user in this replica.
func (r *Runtime) ForgetCache(model string, id cache.Identity) ([]CacheForgetReport, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return nil, ErrClosed
	}
	if model != "" && model != r.id {
		return nil, fmt.Errorf("%w %q", ErrUnknownModel, model)
	}
	rep, err := r.ep.forgetIdentityCount(id)
	if errors.Is(err, ErrUnsupported) {
		err = nil // nothing cached: the forget is a documented no-op
	}
	if err != nil {
		return nil, err
	}
	rep.Model = r.id
	return []CacheForgetReport{rep}, nil
}

// ForgetCacheSession revokes one idle explicit session handle in this
// replica. owner is the full owner namespace ("http:" plus the request
// credential, or "native:" plus a caller-chosen owner).
func (r *Runtime) ForgetCacheSession(model, owner, key string, id cache.Identity) (CacheForgetReport, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return CacheForgetReport{}, ErrClosed
	}
	if model != "" && model != r.id {
		return CacheForgetReport{}, fmt.Errorf("%w %q", ErrUnknownModel, model)
	}
	rep, err := r.ep.forgetSessionCount(owner, key, id)
	if errors.Is(err, ErrUnsupported) {
		return CacheForgetReport{Model: r.id}, cache.ErrStale
	}
	if err != nil {
		return CacheForgetReport{}, err
	}
	rep.Model = r.id
	return rep, nil
}

// CacheSessions lists live sessions and prefix entries of this runtime.
func (r *Runtime) CacheSessions(model string) ([]CacheSession, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return nil, ErrClosed
	}
	if model != "" && model != r.id {
		return nil, fmt.Errorf("%w %q", ErrUnknownModel, model)
	}
	var out []CacheSession
	for _, info := range r.ep.cacheSessions() {
		out = append(out, CacheSession{Model: r.id, SessionInfo: info})
	}
	return out, nil
}

// FlushCache drops cached prefix KV for every loaded replica of the selected
// model, or of every model when opts.Model is empty. Idle replicas and
// isolated workers report zeros; in-flight requests are never interrupted.
func (m *Manager) FlushCache(opts CacheFlushOptions) ([]CacheFlushReport, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, ErrClosed
	}
	out, found := m.eachReplica(opts.Model)
	if opts.Model != "" && !found {
		return nil, fmt.Errorf("%w %q", ErrUnknownModel, opts.Model)
	}
	var reps []CacheFlushReport
	for _, rr := range out {
		rep := CacheFlushReport{Model: rr.id, Replica: rr.e.index}
		if rr.e.ep != nil {
			rep = rr.e.ep.flushCache(opts)
			rep.Model, rep.Replica = rr.id, rr.e.index
		}
		reps = append(reps, rep)
	}
	sortFlushReports(reps)
	return reps, nil
}

// ForgetCache revokes cached KV of one end user in every loaded replica of
// the selected model, or of every model when model is empty.
func (m *Manager) ForgetCache(model string, id cache.Identity) ([]CacheForgetReport, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, ErrClosed
	}
	out, found := m.eachReplica(model)
	if model != "" && !found {
		return nil, fmt.Errorf("%w %q", ErrUnknownModel, model)
	}
	var reps []CacheForgetReport
	for _, rr := range out {
		rep := CacheForgetReport{Model: rr.id, Replica: rr.e.index}
		if rr.e.ep != nil {
			var err error
			rep, err = rr.e.ep.forgetIdentityCount(id)
			if errors.Is(err, ErrUnsupported) {
				err = nil
			}
			if err != nil {
				return nil, err
			}
			rep.Model, rep.Replica = rr.id, rr.e.index
		}
		reps = append(reps, rep)
	}
	sortForgetReports(reps)
	return reps, nil
}

// ForgetCacheSession revokes one idle explicit session handle. Multi-replica
// handles carry their replica ("r1.KEY"); a bare handle is tried on every
// loaded replica. An empty model searches every model.
func (m *Manager) ForgetCacheSession(model, owner, key string, id cache.Identity) (CacheForgetReport, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return CacheForgetReport{}, ErrClosed
	}
	if model != "" {
		svc := m.models[model]
		if svc == nil {
			return CacheForgetReport{}, fmt.Errorf("%w %q", ErrUnknownModel, model)
		}
		return m.forgetSessionIn(svc, model, owner, key, id)
	}
	var last error
	for _, mid := range slices.Sorted(maps.Keys(m.models)) {
		rep, err := m.forgetSessionIn(m.models[mid], mid, owner, key, id)
		if err == nil {
			return rep, nil
		}
		last = sessionErr(last, err)
	}
	if last == nil {
		last = cache.ErrStale
	}
	return CacheForgetReport{}, last
}

// forgetSessionIn requires m.mu.
func (m *Manager) forgetSessionIn(svc *service, model, owner, key string, id cache.Identity) (CacheForgetReport, error) {
	if len(svc.replicas) > 1 {
		if i, bare, ok := sessionReplica(key, len(svc.replicas)); ok {
			return m.forgetSessionAt(svc.replicas[i], model, owner, bare, id)
		}
	}
	var last error
	for _, e := range svc.replicas {
		rep, err := m.forgetSessionAt(e, model, owner, key, id)
		if err == nil {
			return rep, nil
		}
		last = sessionErr(last, err)
	}
	if last == nil {
		last = cache.ErrStale
	}
	return CacheForgetReport{}, last
}

// sessionErr keeps the most informative error from a handle search: a busy
// handle proves the session exists, so it wins over a miss elsewhere.
func sessionErr(last, err error) error {
	if err == nil {
		return nil
	}
	if last == nil || errors.Is(last, cache.ErrStale) {
		return err
	}
	if errors.Is(err, cache.ErrStale) {
		return last
	}
	return last
}

// forgetSessionAt requires m.mu. It reports the replica index in the handle.
func (m *Manager) forgetSessionAt(e *managed, model, owner, key string, id cache.Identity) (CacheForgetReport, error) {
	if e.ep == nil {
		return CacheForgetReport{}, cache.ErrStale
	}
	rep, err := e.ep.forgetSessionCount(owner, key, id)
	if errors.Is(err, ErrUnsupported) {
		return CacheForgetReport{}, cache.ErrStale
	}
	if err != nil {
		return CacheForgetReport{}, err
	}
	rep.Model, rep.Replica = model, e.index
	return rep, nil
}

// CacheSessions lists live sessions and prefix entries for one model or, with
// an empty model, every loaded replica. Isolated workers hold their KV out of
// process and are not listed.
func (m *Manager) CacheSessions(model string) ([]CacheSession, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, ErrClosed
	}
	out, found := m.eachReplica(model)
	if model != "" && !found {
		return nil, fmt.Errorf("%w %q", ErrUnknownModel, model)
	}
	var sessions []CacheSession
	for _, rr := range out {
		if rr.e.ep == nil {
			continue
		}
		for _, info := range rr.e.ep.cacheSessions() {
			sessions = append(sessions, CacheSession{Model: rr.id, Replica: rr.e.index, SessionInfo: info})
		}
	}
	slices.SortFunc(sessions, func(a, b CacheSession) int {
		if a.Model != b.Model {
			return strings.Compare(a.Model, b.Model)
		}
		if a.Replica != b.Replica {
			return a.Replica - b.Replica
		}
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
		return cmp.Compare(a.AgeSeconds, b.AgeSeconds)
	})
	return sessions, nil
}

type replicaRef struct {
	id string
	e  *managed
}

// pinSnapshot registers this operation on the current Directory snapshot so a
// concurrent reload cannot close the endpoints mid-call. The caller must call
// the returned release.
func (d *Directory) pinSnapshot() (map[string]*endpoint, func(), error) {
	d.mu.Lock()
	current := d.current
	if current == nil {
		d.mu.Unlock()
		return nil, nil, ErrClosed
	}
	current.active.Add(1)
	d.mu.Unlock()
	return current.routes, current.active.Done, nil
}

func (d *Directory) selected(routes map[string]*endpoint, model string) ([]string, error) {
	if model != "" {
		if routes[model] == nil {
			return nil, fmt.Errorf("%w %q", ErrUnknownModel, model)
		}
		return []string{model}, nil
	}
	return slices.Sorted(maps.Keys(routes)), nil
}

// FlushCache drops cached prefix KV of one model or, with an empty Model, of
// every model in the directory.
func (d *Directory) FlushCache(opts CacheFlushOptions) ([]CacheFlushReport, error) {
	routes, release, err := d.pinSnapshot()
	if err != nil {
		return nil, err
	}
	defer release()
	ids, err := d.selected(routes, opts.Model)
	if err != nil {
		return nil, err
	}
	var reps []CacheFlushReport
	for _, id := range ids {
		rep := routes[id].flushCache(opts)
		rep.Model = id
		reps = append(reps, rep)
	}
	return reps, nil
}

// ForgetCache revokes cached KV of one end user in one model or, with an
// empty model, in every model of the directory.
func (d *Directory) ForgetCache(model string, id cache.Identity) ([]CacheForgetReport, error) {
	routes, release, err := d.pinSnapshot()
	if err != nil {
		return nil, err
	}
	defer release()
	ids, err := d.selected(routes, model)
	if err != nil {
		return nil, err
	}
	var reps []CacheForgetReport
	for _, mid := range ids {
		rep, err := routes[mid].forgetIdentityCount(id)
		if errors.Is(err, ErrUnsupported) {
			err = nil
		}
		if err != nil {
			return nil, err
		}
		rep.Model = mid
		reps = append(reps, rep)
	}
	return reps, nil
}

// ForgetCacheSession revokes one idle explicit session handle of one model or,
// with an empty model, of the first model that knows the handle.
func (d *Directory) ForgetCacheSession(model, owner, key string, id cache.Identity) (CacheForgetReport, error) {
	routes, release, err := d.pinSnapshot()
	if err != nil {
		return CacheForgetReport{}, err
	}
	defer release()
	if model != "" {
		ep := routes[model]
		if ep == nil {
			return CacheForgetReport{}, fmt.Errorf("%w %q", ErrUnknownModel, model)
		}
		return d.forgetSessionOn(ep, model, owner, key, id)
	}
	var last error
	for _, mid := range slices.Sorted(maps.Keys(routes)) {
		rep, err := d.forgetSessionOn(routes[mid], mid, owner, key, id)
		if err == nil {
			return rep, nil
		}
		last = sessionErr(last, err)
	}
	if last == nil {
		last = cache.ErrStale
	}
	return CacheForgetReport{}, last
}

func (d *Directory) forgetSessionOn(ep *endpoint, model, owner, key string, id cache.Identity) (CacheForgetReport, error) {
	rep, err := ep.forgetSessionCount(owner, key, id)
	if errors.Is(err, ErrUnsupported) {
		return CacheForgetReport{Model: model}, cache.ErrStale
	}
	if err != nil {
		return CacheForgetReport{}, err
	}
	rep.Model = model
	return rep, nil
}

// CacheSessions lists live sessions and prefix entries of one model or, with
// an empty model, of every model in the directory.
func (d *Directory) CacheSessions(model string) ([]CacheSession, error) {
	routes, release, err := d.pinSnapshot()
	if err != nil {
		return nil, err
	}
	defer release()
	ids, err := d.selected(routes, model)
	if err != nil {
		return nil, err
	}
	var out []CacheSession
	for _, id := range ids {
		for _, info := range routes[id].cacheSessions() {
			out = append(out, CacheSession{Model: id, SessionInfo: info})
		}
	}
	return out, nil
}

// eachReplica requires m.mu. It returns every replica of every model when id
// is empty, or of the named model only, and whether the model exists.
func (m *Manager) eachReplica(id string) ([]replicaRef, bool) {
	if id != "" {
		svc := m.models[id]
		if svc == nil {
			return nil, false
		}
		out := make([]replicaRef, 0, len(svc.replicas))
		for _, e := range svc.replicas {
			out = append(out, replicaRef{id: id, e: e})
		}
		return out, true
	}
	var out []replicaRef
	for _, id := range slices.Sorted(maps.Keys(m.models)) {
		for _, e := range m.models[id].replicas {
			out = append(out, replicaRef{id: id, e: e})
		}
	}
	return out, true
}

func sortFlushReports(list []CacheFlushReport) {
	slices.SortFunc(list, func(a, b CacheFlushReport) int {
		if a.Model != b.Model {
			return strings.Compare(a.Model, b.Model)
		}
		return a.Replica - b.Replica
	})
}

func sortForgetReports(list []CacheForgetReport) {
	slices.SortFunc(list, func(a, b CacheForgetReport) int {
		if a.Model != b.Model {
			return strings.Compare(a.Model, b.Model)
		}
		return a.Replica - b.Replica
	})
}
