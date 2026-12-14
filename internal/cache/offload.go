package cache

import (
	"bytes"
	"container/list"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"
)

// Offloader is implemented by states whose KV can leave the device. The
// payload is opaque to the cache; the backend validates it on Restore.
type Offloader interface {
	// Offload copies the retained KV of an idle state. tokens are exactly
	// the positions it holds. id identifies the model and context
	// parameters; a backend may embed it and refuse other ids on Restore.
	Offload(id string) (tokens []int, data []byte, err error)
	// Restore loads a payload into a fresh state that has never decoded.
	// It leaves the state empty on error. A backend that applies the
	// payload lazily reports a later failure through failed and runs cold.
	Restore(id string, tokens []int, data []byte, failed func()) error
}

// OffloadConfig bounds one model's offloaded KV. HostBytes enables the tier.
// The disk tier is optional: Dir must be an absolute path to a directory
// that is private to the process owner. Files are written 0600 into a fresh
// 0700 subdirectory, never read by another process, and removed on Close.
// A crashed process leaves its kv-* subdirectory behind for the operator.
type OffloadConfig struct {
	HostBytes, DiskBytes int64
	Dir                  string
	// Fingerprint binds entries to the model digest and context parameters.
	Fingerprint string
}

// OffloadStats contains no tokens, payloads or keys.
type OffloadStats struct {
	HostBudget      int64  `json:"host_budget_bytes"`
	DiskBudget      int64  `json:"disk_budget_bytes,omitempty"`
	HostBytes       int64  `json:"host_bytes"`
	DiskBytes       int64  `json:"disk_bytes"`
	Entries         int    `json:"entries"`
	Offloads        uint64 `json:"offloads"`
	Spills          uint64 `json:"disk_spills"`
	Restores        uint64 `json:"restores"`
	RestoreFailures uint64 `json:"restore_failures"`
	Rejected        uint64 `json:"rejected"`
	Evictions       uint64 `json:"evictions"`
}

var errOffloadFile = errors.New("offloaded KV file failed validation")

const offloadMagic = "TIKV1\x00"

// Tier keeps KV evicted from a model's prefix and session pools in host
// memory, then optionally on disk, in one LRU bounded by bytes. Lock order:
// Pool.mu before Tier.mu. The tier never calls back into a pool.
type Tier struct {
	mu    sync.Mutex
	cfg   OffloadConfig
	dir   string
	lru   *list.List // front is most recently offloaded
	stats OffloadStats
}

type offloaded struct {
	owner, hint [32]byte
	scope       [32]byte    // prefix scope, for ForgetPrefixes
	ident       [3][32]byte // identity path, for ForgetIdentity
	bound       bool
	handle      string // explicit session key, empty for prefix entries
	tokens      []int
	data        []byte // nil while on disk
	path        string
	size        int64
	sum         [32]byte
	fingerprint string
	expires     time.Time
	elem        *list.Element
}

// NewTier returns nil when the host budget is zero.
func NewTier(cfg OffloadConfig) (*Tier, error) {
	if cfg.HostBytes == 0 {
		return nil, nil
	}
	if cfg.HostBytes < 0 || cfg.DiskBytes < 0 || cfg.Fingerprint == "" || (cfg.Dir == "") != (cfg.DiskBytes == 0) {
		return nil, errors.New("KV offload needs a host budget, a fingerprint, and a disk budget with a directory")
	}
	t := &Tier{cfg: cfg, lru: list.New()}
	t.stats.HostBudget, t.stats.DiskBudget = cfg.HostBytes, cfg.DiskBytes
	if cfg.Dir != "" {
		dir, err := privateDir(cfg.Dir)
		if err != nil {
			return nil, err
		}
		t.dir = dir
	}
	return t, nil
}

func privateDir(root string) (string, error) {
	if !filepath.IsAbs(root) {
		return "", errors.New("KV offload directory must be absolute")
	}
	if err := os.MkdirAll(root, 0o700); err != nil {
		return "", err
	}
	st, err := os.Lstat(root)
	if err != nil {
		return "", err
	}
	if !st.IsDir() || st.Mode().Perm()&0o077 != 0 {
		return "", fmt.Errorf("KV offload directory %s must be a real directory with mode 0700", root)
	}
	return os.MkdirTemp(root, "kv-")
}

func (t *Tier) Stats() *OffloadStats {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	s := t.stats
	s.Entries = t.lru.Len()
	return &s
}

// Close drops every entry and removes the private disk directory.
func (t *Tier) Close() {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for t.lru.Len() > 0 {
		t.removeLocked(t.lru.Back().Value.(*offloaded))
	}
	if t.dir != "" {
		os.RemoveAll(t.dir)
	}
}

// failed reports a lazily applied payload that the backend rejected.
func (t *Tier) failed() {
	t.mu.Lock()
	t.stats.Restores--
	t.stats.RestoreFailures++
	t.mu.Unlock()
}

// put stores an evicted state. It never fails the eviction: unsupported
// states and payloads above every budget are simply dropped. A payload above
// the host budget goes straight to disk.
func (t *Tier) put(e *cacheEntry, handle string, expires time.Time) {
	o, ok := e.session.(Offloader)
	var tokens []int
	var data []byte
	var err error
	if ok {
		tokens, data, err = o.Offload(t.cfg.Fingerprint)
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if !ok || err != nil || len(tokens) == 0 || int64(len(data)) > max(t.cfg.HostBytes, t.cfg.DiskBytes) || !time.Now().Before(expires) {
		t.stats.Rejected++
		return
	}
	// A prefix entry whose tokens this one extends is redundant.
	if handle == "" {
		for el := t.lru.Front(); el != nil; {
			next := el.Next()
			if r := el.Value.(*offloaded); r.handle == "" && r.owner == e.owner && len(r.tokens) <= len(tokens) && slices.Equal(r.tokens, tokens[:len(r.tokens)]) {
				t.removeLocked(r)
			}
			el = next
		}
	}
	r := &offloaded{owner: e.owner, hint: e.hint, scope: e.scope, ident: e.ident, bound: e.bound, handle: handle, tokens: tokens, data: data, size: int64(len(data)),
		sum: sha256.Sum256(data), fingerprint: t.cfg.Fingerprint, expires: expires}
	r.elem = t.lru.PushFront(r)
	t.stats.Offloads++
	t.stats.HostBytes += r.size
	t.balanceLocked()
}

// balanceLocked spills the oldest host entries to disk, then evicts the
// oldest entries until both budgets hold.
func (t *Tier) balanceLocked() {
	for el := t.lru.Back(); el != nil && t.stats.HostBytes > t.cfg.HostBytes; {
		prev := el.Prev()
		r := el.Value.(*offloaded)
		if r.data != nil {
			if t.dir == "" || r.size > t.cfg.DiskBytes || t.spillLocked(r) != nil {
				t.stats.Evictions++
				t.removeLocked(r)
			}
		}
		el = prev
	}
	for el := t.lru.Back(); el != nil && t.stats.DiskBytes > t.cfg.DiskBytes; {
		prev := el.Prev()
		if r := el.Value.(*offloaded); r.data == nil {
			t.stats.Evictions++
			t.removeLocked(r)
		}
		el = prev
	}
}

func (t *Tier) spillLocked(r *offloaded) error {
	f, err := os.CreateTemp(t.dir, "seq-*.kv")
	if err != nil {
		return err
	}
	_, err = io.WriteString(f, offloadMagic)
	if err == nil {
		_, err = f.Write(header(r))
	}
	if err == nil {
		_, err = f.Write(r.data)
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(f.Name())
		return err
	}
	r.path, r.data = f.Name(), nil
	t.stats.HostBytes -= r.size
	t.stats.DiskBytes += r.size
	t.stats.Spills++
	return nil
}

// header binds a file to the model, context parameters and the payload.
func header(r *offloaded) []byte {
	fp := sha256.Sum256([]byte(r.fingerprint))
	return append(fp[:], r.sum[:]...)
}

func (t *Tier) removeLocked(r *offloaded) {
	if r.elem == nil {
		return
	}
	t.lru.Remove(r.elem)
	r.elem = nil
	if r.data != nil {
		t.stats.HostBytes -= r.size
	} else {
		t.stats.DiskBytes -= r.size
		os.Remove(r.path)
	}
	r.data, r.tokens = nil, nil
}

// bestPrefix finds the offloaded prefix entry of owner whose reusable
// length is at least minTokens and longer than beat.
func (t *Tier) bestPrefix(owner, hint [32]byte, ids []int, minTokens, beat int) *offloaded {
	t.mu.Lock()
	defer t.mu.Unlock()
	var best *offloaded
	var affinity bool
	now := time.Now()
	for el := t.lru.Front(); el != nil; {
		next := el.Next()
		r := el.Value.(*offloaded)
		el = next
		if !now.Before(r.expires) {
			t.removeLocked(r)
			continue
		}
		if r.handle != "" || r.owner != owner {
			continue
		}
		n := ReusablePrefix(r.tokens, ids)
		same := r.hint == hint
		if n >= minTokens && (n > beat || n == beat && same && !affinity && best != nil) {
			best, beat, affinity = r, n, same
		}
	}
	return best
}

// session finds an offloaded explicit session. expired reports a handle
// that was held but outlived its idle lifetime.
func (t *Tier) session(key string, owner [32]byte) (r *offloaded, expired bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	for el := t.lru.Front(); el != nil; el = el.Next() {
		r := el.Value.(*offloaded)
		if r.handle != key || r.owner != owner {
			continue
		}
		if !time.Now().Before(r.expires) {
			t.removeLocked(r)
			return nil, true
		}
		return r, false
	}
	return nil, false
}

// restore moves an entry back into a fresh state. The entry leaves the tier
// whatever the outcome; on error the state stays empty and runs cold.
func (t *Tier) restore(r *offloaded, s State) error {
	t.mu.Lock()
	if r.elem == nil {
		// Evicted while the pool made room for it.
		t.mu.Unlock()
		return errors.New("offloaded KV evicted")
	}
	tokens, data, path, size := r.tokens, r.data, r.path, r.size
	sum, fingerprint := r.sum, r.fingerprint
	r.path = "" // keep the file until it is read
	if data != nil {
		t.stats.HostBytes -= size
	} else {
		t.stats.DiskBytes -= size
	}
	t.lru.Remove(r.elem)
	r.elem, r.data, r.tokens = nil, nil, nil
	t.mu.Unlock()

	err := func() error {
		if fingerprint != t.cfg.Fingerprint {
			return errors.New("offloaded KV belongs to another model or context")
		}
		if data == nil {
			raw, err := os.ReadFile(path)
			os.Remove(path)
			if err != nil {
				return err
			}
			want := append([]byte(offloadMagic), header(&offloaded{fingerprint: fingerprint, sum: sum})...)
			if !bytes.HasPrefix(raw, want) {
				return errOffloadFile
			}
			data = raw[len(want):]
		}
		if int64(len(data)) != size || sha256.Sum256(data) != sum {
			return errOffloadFile
		}
		o, ok := s.(Offloader)
		if !ok {
			return errors.New("state cannot restore KV")
		}
		return o.Restore(fingerprint, tokens, data, t.failed)
	}()
	t.mu.Lock()
	defer t.mu.Unlock()
	if err != nil {
		t.stats.RestoreFailures++
		return err
	}
	t.stats.Restores++
	return nil
}

// forget drops the offloaded explicit session key of owner.
func (t *Tier) forget(owner [32]byte, key string) bool {
	return t.forgetIf(func(r *offloaded) bool { return r.handle == key && r.owner == owner })
}

// forgetIf drops every entry selected by match and reports whether any was.
func (t *Tier) forgetIf(match func(*offloaded) bool) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	found := false
	for el := t.lru.Front(); el != nil; {
		next := el.Next()
		if r := el.Value.(*offloaded); match(r) {
			t.removeLocked(r)
			found = true
		}
		el = next
	}
	return found
}
