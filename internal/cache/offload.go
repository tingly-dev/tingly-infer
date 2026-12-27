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

	"github.com/tingly-dev/tingly-infer/internal/memory"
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
	// HostBytes bounds every payload held in RAM, including payloads queued
	// for or being written to disk. A payload must fit HostBytes to be kept,
	// even when DiskBytes is larger.
	//
	// Host is the process-level ledger shared by every model's tier. Bytes
	// held in RAM, including payloads still being written to disk, are
	// charged to it until the write returns. Nil uses a private, unlimited
	// ledger.
	Host *memory.HostBudget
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
	// Disk writes run on a background writer. Their payloads stay in RAM,
	// counted in host_bytes and writing_bytes, until the file is complete.
	// An entry removed (forgotten, claimed, evicted or deduplicated) while
	// its write is in flight stays charged to host_bytes, writing_bytes,
	// disk_bytes and pending_writes until the write returns, since the
	// writer still holds both the payload and its temp file. A removed
	// onDisk entry releases its disk_bytes immediately; its file is
	// unlinked asynchronously by the writer.
	PendingWrites int    `json:"pending_writes"`
	WritingBytes  int64  `json:"writing_bytes"`
	WriteFailures uint64 `json:"write_failures"`
	// UnlinkFailures counts removed disk files that could not be unlinked
	// after retries. Their files stay in the private directory for Close or
	// the operator to remove.
	UnlinkFailures uint64 `json:"unlink_failures"`
	// Process-level host RAM held by offloaded KV across all models that
	// share the ledger, and its limit (omitted when unlimited).
	ProcessHostBytes int64 `json:"process_host_bytes"`
	ProcessHostLimit int64 `json:"process_host_limit_bytes,omitempty"`
}

var errOffloadFile = errors.New("offloaded KV file failed validation")

const offloadMagic = "TIKV1\x00"

// Tier keeps KV evicted from a model's prefix and session pools in host
// memory, then optionally on disk, in one LRU bounded by bytes. Lock order:
// Pool.mu before Tier.mu. The tier never calls back into a pool, and neither
// lock is held while a payload is copied, hashed, written, read or unlinked.
//
// An eviction first reserves a placeholder under the pool lock, so forgetting
// and expiry see it, then put copies the detached state outside both locks.
// Disk spills are queued to one background writer; the payload stays in RAM
// until the file is complete, so a restore never reads a partial file.
type Tier struct {
	mu                sync.Mutex
	cond              *sync.Cond // writer work, writer idle, Close
	cfg               OffloadConfig
	host              *memory.HostBudget
	dir               string
	lru               *list.List // front is most recently offloaded
	queue             []*offloaded
	unlinkQueue       []unlinkJob // disk files to remove on the writer
	unlinking         bool        // writer is unlinking outside the lock
	inflightDiskBytes int64       // bytes of the current disk write charged to DiskBytes
	busy              bool        // the writer holds an entry outside the lock
	nextUnlink        bool        // alternate unlinks with queued writes
	closed            bool
	done              sync.WaitGroup
	stats             OffloadStats
	// beforeWrite is a test hook run by the writer outside the lock.
	beforeWrite func()
	// beforeUnlink is a test hook run by the writer before unlinking a
	// queued KV file, outside the lock.
	beforeUnlink func(path string)
	// removeFile replaces os.Remove for KV file removal; nil uses os.Remove.
	// Tests use it to simulate filesystem errors.
	removeFile func(path string) error
}

const (
	maxUnlinkAttempts = 3
	unlinkRetryDelay  = 10 * time.Millisecond
)

type unlinkJob struct {
	path     string
	attempts uint8
}

func unlink(path string, hook func(string), remove func(string) error) error {
	if path == "" {
		return nil
	}
	if hook != nil {
		hook(path)
	}
	return removePath(path, remove)
}

// removePath removes path, treating an already missing file as success.
func removePath(path string, remove func(string) error) error {
	if remove == nil {
		remove = os.Remove
	}
	err := remove(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

// enqueueUnlinkLocked schedules path for removal by the writer, outside
// Tier.mu. The entry's bytes were released from stats.DiskBytes when it was
// removed, so pending unlinks do not count against the disk budget.
// Callers must hold t.mu.
func (t *Tier) enqueueUnlinkLocked(path string) {
	t.requeueUnlinkLocked(path, 0)
}

// requeueUnlinkLocked appends a failed unlink for the writer to retry.
// attempts is the number of attempts already made outside the queue.
// Callers must hold t.mu.
func (t *Tier) requeueUnlinkLocked(path string, attempts uint8) {
	if path == "" {
		return
	}
	t.unlinkQueue = append(t.unlinkQueue, unlinkJob{path: path, attempts: attempts})
	t.cond.Broadcast()
}

// unlinkNow removes a claimed file outside the lock. On failure the path is
// queued for the writer to retry, or counted when the tier is closed.
func (t *Tier) unlinkNow(path string) {
	if path == "" {
		return
	}
	t.mu.Lock()
	remove := t.removeFile
	t.mu.Unlock()
	if removePath(path, remove) == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		t.stats.UnlinkFailures++
		return
	}
	t.requeueUnlinkLocked(path, 1)
}

type place uint8

const (
	snapshotting place = iota // reserved at eviction, payload being copied
	inHost
	writing // in RAM and queued for, or being written to, disk
	onDisk
)

type offloaded struct {
	owner, hint [32]byte
	variant     string      // generation variant, e.g. a LoRA adapter
	scope       [32]byte    // prefix scope, for ForgetPrefixes
	ident       [3][32]byte // identity path, for ForgetIdentity
	bound       bool
	handle      string // explicit session key, empty for prefix entries
	at          place
	ready       chan struct{} // closed once put has finished
	tokens      []int
	data        []byte // nil while snapshotting or on disk
	path        string
	size        int64
	charged     bool // size is counted in stats.HostBytes and the host ledger
	inflight    bool // the writer holds data outside the lock
	sum         [32]byte
	fingerprint string
	expires     time.Time
	pins        []pin // breakpoints of a prefix entry, restored with it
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
	t := &Tier{cfg: cfg, host: cfg.Host, lru: list.New()}
	if t.host == nil {
		t.host = memory.NewHostBudget(0)
	}
	t.cond = sync.NewCond(&t.mu)
	t.stats.HostBudget, t.stats.DiskBudget = cfg.HostBytes, cfg.DiskBytes
	if cfg.Dir != "" {
		dir, err := privateDir(cfg.Dir)
		if err != nil {
			return nil, err
		}
		t.dir = dir
		t.done.Add(1)
		go t.writer()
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
	s := t.stats
	s.Entries = t.lru.Len()
	h := t.host.Status()
	t.mu.Unlock()
	s.ProcessHostBytes, s.ProcessHostLimit = h.Used, h.Limit
	return &s
}

// Close drops every entry, waits for the writer and removes the private
// disk directory. Evictions that finish copying afterwards are discarded.
func (t *Tier) Close() {
	if t == nil {
		return
	}
	t.mu.Lock()
	t.closed = true
	for t.lru.Len() > 0 {
		t.removeLocked(t.lru.Back().Value.(*offloaded))
	}
	t.cond.Broadcast()
	t.mu.Unlock()
	t.done.Wait()
	if t.dir != "" {
		os.RemoveAll(t.dir)
	}
}

// drain waits until no disk write or unlink is queued or running.
func (t *Tier) drain() {
	t.mu.Lock()
	defer t.mu.Unlock()
	for (len(t.queue) > 0 || t.busy || len(t.unlinkQueue) > 0 || t.unlinking) && !t.closed {
		t.cond.Wait()
	}
}

// failed reports a lazily applied payload that the backend rejected.
func (t *Tier) failed() {
	t.mu.Lock()
	t.stats.Restores--
	t.stats.RestoreFailures++
	t.mu.Unlock()
}

// reserve records an eviction under the pool lock, before its state is
// copied. It returns nil once the tier is closed.
func (t *Tier) reserve(e *cacheEntry, handle string, expires time.Time) *offloaded {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil
	}
	r := &offloaded{owner: e.owner, hint: e.hint, variant: e.variant, scope: e.scope, ident: e.ident, bound: e.bound, handle: handle,
		ready: make(chan struct{}), fingerprint: t.cfg.Fingerprint, expires: expires, pins: slices.Clone(e.pins)}
	r.elem = t.lru.PushFront(r)
	return r
}

// put copies a detached idle state into its placeholder. It runs without
// the pool lock and never fails the eviction: unsupported states, payloads
// above the host budget, payloads that cannot fit behind RAM still held by
// in-flight disk writes, and placeholders forgotten meanwhile are dropped.
// Every payload passes through RAM before it can reach disk, so the host
// budget also bounds what the disk tier can accept.
func (t *Tier) put(r *offloaded, s State) {
	defer close(r.ready)
	t.mu.Lock()
	live := r.elem != nil
	t.mu.Unlock()
	if !live {
		return
	}
	o, ok := s.(Offloader)
	var tokens []int
	var data []byte
	var err error
	if ok {
		tokens, data, err = o.Offload(t.cfg.Fingerprint)
	}
	size := int64(len(data))
	reject := !ok || err != nil || len(tokens) == 0 || size > t.cfg.HostBytes || !time.Now().Before(r.expires)
	var sum [32]byte
	if !reject {
		sum = sha256.Sum256(data)
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if r.elem == nil {
		return // forgotten, expired or closed while copying
	}
	// Refuse before touching other entries when only in-flight writes would
	// be left holding RAM: nothing is evicted or deduplicated for a payload
	// that cannot be kept.
	if reject || !t.canFitLocked(r, size) {
		t.stats.Rejected++
		t.removeLocked(r)
		return
	}
	// A prefix entry whose tokens this one extends is redundant. Drop it
	// before making room, so its bytes count toward the new payload instead
	// of an unrelated entry being evicted.
	if r.handle == "" {
		for el := t.lru.Front(); el != nil; {
			next := el.Next()
			if o := el.Value.(*offloaded); o != r && o.at != snapshotting && o.handle == "" && o.owner == r.owner && o.variant == r.variant && len(o.tokens) <= len(tokens) && slices.Equal(o.tokens, tokens[:len(o.tokens)]) {
				// Its breakpoints are prefixes of r and move over.
				for _, pn := range o.pins {
					r.pins, _ = addPin(r.pins, pn)
				}
				if o.expires.After(r.expires) {
					r.expires = o.expires
				}
				t.removeLocked(o)
			}
			el = next
		}
	}
	if !t.fitLocked(r, size) || !t.chargeLocked(r, size) {
		t.stats.Rejected++
		t.removeLocked(r)
		return
	}
	r.tokens, r.data, r.size, r.sum, r.at = tokens, data, size, sum, inHost
	r.charged = true
	t.lru.MoveToFront(r.elem)
	t.stats.Offloads++
	t.stats.HostBytes += size
	t.balanceLocked(size)
}

// releaseHostLocked drops the host charge of a payload that is no longer
// retained in RAM. It is idempotent so deferred writer releases and direct
// removals cannot double count.
func (t *Tier) releaseHostLocked(r *offloaded) {
	if !r.charged {
		return
	}
	r.charged = false
	t.stats.HostBytes -= r.size
	t.host.Release(r.size)
}

// fitLocked makes room for a size-byte payload under this tier's host
// budget by evicting its oldest entries whose RAM can be released at once.
// host_bytes counts every payload held in RAM, including queued and in-flight
// disk writes, so it never exceeds the budget. A payload that does not fit
// behind the writes in flight is refused rather than waiting for the disk.
func (t *Tier) fitLocked(self *offloaded, size int64) bool {
	for t.stats.HostBytes+size > t.cfg.HostBytes {
		if !t.evictOldestRAMLocked(self) {
			return false
		}
	}
	return true
}

// canFitLocked reports whether fitLocked can make room for size bytes:
// every entry other than self except in-flight writes can be released.
func (t *Tier) canFitLocked(self *offloaded, size int64) bool {
	held := t.stats.HostBytes
	for el := t.lru.Front(); el != nil; el = el.Next() {
		if r := el.Value.(*offloaded); r != self && releasable(r) {
			held -= r.size
		}
	}
	return held+size <= t.cfg.HostBytes
}

// releasable reports whether removing r frees its host RAM at once.
func releasable(r *offloaded) bool {
	return r.at == inHost || r.at == writing && !r.inflight
}

// chargeLocked reserves size bytes in the process ledger, evicting this
// tier's oldest RAM entries if the shared limit is reached.
func (t *Tier) chargeLocked(self *offloaded, size int64) bool {
	for !t.host.TryReserve(size) {
		if !t.evictOldestRAMLocked(self) {
			return false
		}
	}
	return true
}

// evictOldestRAMLocked evicts the least recently offloaded entry other than
// self whose host RAM is released immediately: one in RAM or still queued for
// disk. An in-flight write keeps its payload until the writer returns, so it
// is never chosen. It reports whether an entry was evicted.
func (t *Tier) evictOldestRAMLocked(self *offloaded) bool {
	for el := t.lru.Back(); el != nil; el = el.Prev() {
		if r := el.Value.(*offloaded); r != self && releasable(r) {
			t.stats.Evictions++
			t.removeLocked(r)
			return true
		}
	}
	return false
}

// balanceLocked queues the oldest RAM entries for disk until the entries
// left in RAM leave headroom for one more payload of the size just admitted,
// so the next offload usually finds room once the writes finish instead of
// evicting. Queued payloads stay in RAM, and in host_bytes, until written.
// Entries that cannot spill (no disk tier, larger than the disk budget, or no
// disk budget left behind a write in flight) stay in RAM; fitLocked evicts
// them when room is needed. Then the oldest disk entries are evicted until
// the disk budget holds.
func (t *Tier) balanceLocked(headroom int64) {
	if t.dir != "" && !t.closed {
		for el := t.lru.Back(); el != nil && t.stats.HostBytes-t.stats.WritingBytes > t.cfg.HostBytes-headroom; el = el.Prev() {
			// An in-flight write keeps its bytes in stats.DiskBytes until it
			// returns and cannot be evicted to make room synchronously, so a
			// spill that would exceed the disk budget waits in RAM rather
			// than displacing live cached disk entries.
			r := el.Value.(*offloaded)
			if r.at != inHost || r.size > t.cfg.DiskBytes ||
				t.inflightDiskBytes > 0 && t.stats.DiskBytes+r.size > t.cfg.DiskBytes {
				continue
			}
			r.at = writing
			t.stats.WritingBytes += r.size
			t.stats.DiskBytes += r.size
			t.stats.PendingWrites++
			t.queue = append(t.queue, r)
			t.cond.Broadcast()
		}
	}
	for el := t.lru.Back(); el != nil && t.stats.DiskBytes > t.cfg.DiskBytes; {
		prev := el.Prev()
		if r := el.Value.(*offloaded); r.at == writing || r.at == onDisk {
			t.stats.Evictions++
			t.removeLocked(r)
		}
		el = prev
	}
}

// writer moves queued payloads to disk and unlinks removed files. An entry
// that left the tier while its file was written (restored, forgotten, expired,
// evicted or closed) has the file deleted instead of published. Files are
// always unlinked with Tier.mu released, alternating with queued writes so a
// slow filesystem cannot starve either queue.
func (t *Tier) writer() {
	defer t.done.Done()
	t.mu.Lock()
	defer t.mu.Unlock()
	for {
		for len(t.queue) == 0 && len(t.unlinkQueue) == 0 && !t.closed {
			t.cond.Wait()
		}
		if len(t.unlinkQueue) > 0 && (len(t.queue) == 0 || t.nextUnlink) {
			job, hook, remove := t.unlinkQueue[0], t.beforeUnlink, t.removeFile
			t.unlinkQueue[0] = unlinkJob{}
			t.unlinkQueue = t.unlinkQueue[1:]
			t.unlinking = true
			t.mu.Unlock()
			err := unlink(job.path, hook, remove)
			t.mu.Lock()
			t.unlinking = false
			if err != nil {
				if job.attempts+1 < maxUnlinkAttempts {
					job.attempts++
					t.unlinkQueue = append(t.unlinkQueue, job)
					// Back off only when nothing else is waiting, so a slow
					// or transient failure does not spin or starve writes.
					if len(t.queue) == 0 && len(t.unlinkQueue) == 1 && !t.closed {
						delay := time.Duration(job.attempts) * unlinkRetryDelay
						t.mu.Unlock()
						time.Sleep(delay)
						t.mu.Lock()
					}
				} else {
					t.stats.UnlinkFailures++
				}
			}
			t.nextUnlink = false
			t.cond.Broadcast()
			continue
		}
		if len(t.queue) == 0 {
			return
		}
		r := t.queue[0]
		t.queue[0], t.queue = nil, t.queue[1:]
		if r.elem == nil || r.at != writing {
			t.nextUnlink = true
			t.cond.Broadcast()
			continue
		}
		data, head := r.data, header(r)
		remove := t.removeFile
		t.busy = true
		r.inflight = true
		t.inflightDiskBytes += r.size
		t.mu.Unlock()
		path, err := t.write(head, data, remove)
		t.mu.Lock()
		t.busy = false
		r.inflight = false
		t.inflightDiskBytes -= r.size
		t.nextUnlink = true
		switch {
		case r.elem == nil || r.at != writing:
			// The entry left the tier while the writer held its payload and
			// temp file. removeLocked kept every charge; release them now
			// that the write no longer holds the data.
			t.stats.WritingBytes -= r.size
			t.stats.DiskBytes -= r.size
			t.stats.PendingWrites--
			t.releaseHostLocked(r)
			if err != nil {
				t.stats.WriteFailures++
				t.requeueUnlinkLocked(path, 1)
			} else {
				t.enqueueUnlinkLocked(path)
			}
		case err != nil:
			t.stats.WriteFailures++
			t.stats.Evictions++
			t.removeLocked(r)
			t.requeueUnlinkLocked(path, 1)
		default:
			r.at, r.path, r.data = onDisk, path, nil
			t.stats.WritingBytes -= r.size
			t.stats.PendingWrites--
			t.stats.Spills++
			t.releaseHostLocked(r)
		}
		t.cond.Broadcast()
	}
}

func (t *Tier) write(head, data []byte, remove func(string) error) (string, error) {
	if t.beforeWrite != nil {
		t.beforeWrite()
	}
	f, err := os.CreateTemp(t.dir, "seq-*.kv")
	if err != nil {
		return "", err
	}
	_, err = io.WriteString(f, offloadMagic)
	if err == nil {
		_, err = f.Write(head)
	}
	if err == nil {
		_, err = f.Write(data)
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		if removePath(f.Name(), remove) != nil {
			return f.Name(), err // let the writer retry the leftover temp file
		}
		return "", err
	}
	return f.Name(), nil
}

// header binds a file to the model, context parameters and the payload.
func header(r *offloaded) []byte {
	fp := sha256.Sum256([]byte(r.fingerprint))
	return append(fp[:], r.sum[:]...)
}

// removeLocked detaches r and updates the accounting. A disk file is queued
// for the writer to unlink outside Tier.mu.
func (t *Tier) removeLocked(r *offloaded) {
	if r.elem == nil {
		return
	}
	t.lru.Remove(r.elem)
	r.elem = nil
	switch r.at {
	case inHost:
		t.releaseHostLocked(r)
	case writing:
		if !r.inflight {
			// Still queued: clearing data frees the payload now and the
			// writer skips the entry. An in-flight write keeps the same
			// bytes, temp file and pending count until it returns; the
			// writer releases them then.
			t.stats.WritingBytes -= r.size
			t.stats.DiskBytes -= r.size
			t.stats.PendingWrites--
			t.releaseHostLocked(r)
		}
	case onDisk:
		t.stats.DiskBytes -= r.size
		t.enqueueUnlinkLocked(r.path)
	}
	r.data, r.tokens, r.path = nil, nil, ""
}

// bestPrefix finds the offloaded prefix entry of owner whose reusable
// length is at least minTokens and longer than beat. Entries still being
// copied are skipped, so such a request recomputes.
func (t *Tier) bestPrefix(owner, hint [32]byte, variant string, ids []int, minTokens, beat int) *offloaded {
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
		if r.at == snapshotting || r.handle != "" || r.owner != owner || r.variant != variant {
			continue
		}
		if longestPin(r.pins, now) > commonPrefix(r.tokens, ids) {
			continue // restoring would overwrite a live breakpoint
		}
		n := ReusablePrefix(r.tokens, ids)
		same := r.hint == hint
		if n >= minTokens && (n > beat || n == beat && same && !affinity && best != nil) {
			best, beat, affinity = r, n, same
		}
	}
	return best
}

// session finds an offloaded explicit session. While its state is still
// being copied it returns a channel to wait on before looking again.
func (t *Tier) session(key string, owner [32]byte, variant string) (*offloaded, <-chan struct{}) {
	t.mu.Lock()
	defer t.mu.Unlock()
	for el := t.lru.Front(); el != nil; el = el.Next() {
		r := el.Value.(*offloaded)
		if r.handle != key || r.owner != owner || r.variant != variant {
			continue
		}
		if !time.Now().Before(r.expires) {
			t.removeLocked(r)
			return nil, nil
		}
		if r.at == snapshotting {
			return nil, r.ready
		}
		return r, nil
	}
	return nil, nil
}

// claimed is an entry taken out of the tier for restore.
type claimed struct {
	tokens      []int
	data        []byte
	path        string
	size        int64
	sum         [32]byte
	fingerprint string
	pins        []pin
}

// claim removes an entry for restore. It is cheap enough for the pool lock;
// the payload is read and validated later by load. An entry still being
// written is claimed from RAM and the writer deletes its file.
func (t *Tier) claim(r *offloaded) *claimed {
	t.mu.Lock()
	defer t.mu.Unlock()
	if r.elem == nil || r.at == snapshotting {
		// Evicted while the pool made room for it.
		return nil
	}
	c := &claimed{tokens: r.tokens, data: r.data, size: r.size, sum: r.sum, fingerprint: r.fingerprint, pins: livePins(slices.Clone(r.pins), time.Now())}
	if r.at == onDisk {
		c.path, r.path = r.path, "" // keep the file until it is read
	}
	t.removeLocked(r)
	return c
}

// load restores a claimed entry into a fresh state outside every lock. On
// error the state stays empty and runs cold.
func (t *Tier) load(c *claimed, s State) error {
	if c == nil {
		return errors.New("offloaded KV evicted")
	}
	if c.path != "" {
		defer t.unlinkNow(c.path)
	}
	err := func() error {
		if c.fingerprint != t.cfg.Fingerprint {
			return errors.New("offloaded KV belongs to another model or context")
		}
		data := c.data
		if data == nil {
			want := append([]byte(offloadMagic), header(&offloaded{fingerprint: c.fingerprint, sum: c.sum})...)
			raw, err := readBounded(c.path, int64(len(want))+c.size)
			if err != nil {
				return err
			}
			if !bytes.HasPrefix(raw, want) {
				return errOffloadFile
			}
			data = raw[len(want):]
		}
		if int64(len(data)) != c.size || sha256.Sum256(data) != c.sum {
			return errOffloadFile
		}
		o, ok := s.(Offloader)
		if !ok {
			return errors.New("state cannot restore KV")
		}
		return o.Restore(c.fingerprint, c.tokens, data, t.failed)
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

// readBounded reads a spilled file that must be exactly size bytes. A file
// grown or replaced behind the tier's back is rejected without reading more
// than one byte past the expected size.
func readBounded(path string, size int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, size+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) != size {
		return nil, errOffloadFile
	}
	return raw, nil
}

// forget drops the offloaded explicit session key of owner.
func (t *Tier) forget(owner [32]byte, key string) bool {
	return t.forgetIf(func(r *offloaded) bool { return r.handle == key && r.owner == owner })
}

// forgetIf drops every entry selected by match, including placeholders and
// entries being written, and reports whether any was.
func (t *Tier) forgetIf(match func(*offloaded) bool) bool {
	return t.forgetCountIf(match) > 0
}

// forgetCountIf drops every entry selected by match and reports how many.
func (t *Tier) forgetCountIf(match func(*offloaded) bool) int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	found := 0
	for el := t.lru.Front(); el != nil; {
		next := el.Next()
		if r := el.Value.(*offloaded); match(r) {
			t.removeLocked(r)
			found++
		}
		el = next
	}
	return found
}

// DropHost drops every offloaded entry whose host RAM can be released at
// once, including explicit session copies, and returns how many entries and
// bytes were released. Disk-resident copies are kept: they cost no RAM and
// can still be restored. Entries still being copied have no payload charged
// yet. An entry whose disk write is in flight still holds its payload in RAM
// until the write returns, so it is left to finish as a disk copy instead of
// being counted as released.
func (t *Tier) DropHost() (entries int, bytes int64) {
	if t == nil {
		return 0, 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for el := t.lru.Front(); el != nil; {
		next := el.Next()
		if r := el.Value.(*offloaded); r.at == inHost || r.at == writing && !r.inflight {
			bytes += r.size
			entries++
			t.removeLocked(r)
		}
		el = next
	}
	return entries, bytes
}

// flush drops offloaded automatic prefix copies selected by f. Explicit
// session copies are left alone: they belong to handles, not the prefix
// cache, and are revoked with Forget/ForgetIdentity.
func (t *Tier) flush(f FlushFilter) int {
	return t.forgetCountIf(func(r *offloaded) bool {
		if r.handle != "" {
			return false
		}
		if normalScope(f.Scope) != "" && r.scope != sha256.Sum256([]byte(normalScope(f.Scope))) {
			return false
		}
		if d := f.Identity.depth(); d > 0 && (!r.bound || r.ident[d-1] != f.Identity.path()[d-1]) {
			return false
		}
		return true
	})
}
