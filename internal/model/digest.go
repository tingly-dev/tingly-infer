package model

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Stage is one measured cold-start step. Cached marks a digest that came from
// the DigestCache instead of a read of the file.
type Stage struct {
	Name     string
	Duration time.Duration
	Cached   bool
}

// Trace receives the resolve stages in execution order. A nil Trace measures
// nothing, so instrumentation stays opt-in.
type Trace func(Stage)

// DigestCache reuses whole-file SHA-256 digests across cold starts. It applies
// only to files inside explicitly trusted directories, or to every path when it
// was built with NewModelDigestCache.
//
// An entry is trusted only while the file's size, modification time, device
// and inode all still match. That catches replacement, truncation and most
// in-place edits, but it is weaker than reading the bytes: an in-place rewrite
// that restores the original size and mtime keeps the cached digest. Enable it
// only for directories the operator controls, where weights are replaced by
// atomic rename. Strict mode (a nil cache) hashes every file on every open.
type DigestCache struct {
	roots    []string
	trustAll bool
	mu       sync.Mutex
	entries  map[string]digestEntry
	// persist, when non-nil, mirrors trusted entries in an operator-selected
	// file so a later process can reuse them. It is disabled by default and
	// never present in strict mode.
	persist *persistentDigestCache
}

type digestEntry struct {
	size  int64
	mtime int64
	dev   uint64
	ino   uint64
	sum   string
}

// NewDigestCache enables digest reuse for files under dirs. Every directory
// must exist and is resolved to an absolute, cleaned path. An empty list is an
// error; callers that do not want a cache keep a nil *DigestCache instead.
func NewDigestCache(dirs []string) (*DigestCache, error) {
	if len(dirs) == 0 {
		return nil, errors.New("digest cache requires at least one trusted directory")
	}
	roots := make([]string, 0, len(dirs))
	for _, dir := range dirs {
		dir = strings.TrimSpace(dir)
		if dir == "" {
			continue
		}
		abs, err := filepath.Abs(dir)
		if err != nil {
			return nil, fmt.Errorf("digest cache directory %q: %w", dir, err)
		}
		abs = filepath.Clean(abs)
		st, err := os.Stat(abs)
		if err != nil {
			return nil, fmt.Errorf("digest cache directory %q: %w", dir, err)
		}
		if !st.IsDir() {
			return nil, fmt.Errorf("digest cache path %q is not a directory", dir)
		}
		roots = append(roots, abs)
	}
	if len(roots) == 0 {
		return nil, errors.New("digest cache requires at least one trusted directory")
	}
	return &DigestCache{roots: roots, entries: make(map[string]digestEntry)}, nil
}

// NewModelDigestCache reuses digests for every path resolved by this process.
// The resolution layer only receives paths from operator configuration (model
// weights, projectors, adapters and image components); a request never supplies
// one. A serving process can therefore trust them as a group instead of naming
// their directories twice. Use NewDigestCache when a caller resolves paths from
// any other source.
func NewModelDigestCache() *DigestCache {
	return &DigestCache{trustAll: true, entries: make(map[string]digestEntry)}
}

// Roots returns the absolute trusted directories in configuration order. A
// cache built with NewModelDigestCache has no roots; TrustsAll reports that it
// applies to every path instead.
func (c *DigestCache) Roots() []string {
	if c == nil {
		return nil
	}
	return append([]string(nil), c.roots...)
}

// TrustsAll reports whether the cache applies to every resolved path rather
// than only to the directories in Roots.
func (c *DigestCache) TrustsAll() bool {
	return c != nil && c.trustAll
}

// trusted resolves path and reports whether it is inside a trusted directory.
// The relative check rejects both a parent directory and a sibling whose name
// merely shares the trusted prefix.
func (c *DigestCache) trusted(path string) (string, bool) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", false
	}
	abs = filepath.Clean(abs)
	if c.trustAll {
		return abs, true
	}
	for _, root := range c.roots {
		rel, err := filepath.Rel(root, abs)
		if err != nil || rel == "" || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			continue
		}
		return abs, true
	}
	return "", false
}

// Lookup returns the cached digest of path when cache is enabled, the file is
// trusted and size, mtime and file identity still match. A stale entry is
// dropped so a later store replaces it. A nil cache never hits.
func (c *DigestCache) Lookup(path string, st os.FileInfo) (string, bool) {
	if c == nil || st == nil || !st.Mode().IsRegular() {
		return "", false
	}
	abs, ok := c.trusted(path)
	if !ok {
		return "", false
	}
	dev, ino, ok := fileIdentity(abs, st)
	if !ok {
		// Without a device and inode the key would only be size and mtime,
		// which is too weak to justify skipping the read.
		return "", false
	}
	c.mu.Lock()
	e, ok := c.entries[abs]
	persist := c.persist
	if ok && e.size == st.Size() && e.mtime == st.ModTime().UnixNano() && e.dev == dev && e.ino == ino {
		c.mu.Unlock()
		return e.sum, true
	}
	if ok {
		delete(c.entries, abs)
	}
	c.mu.Unlock()
	// A process-local miss may still be a cross-process hit. The persistent
	// lookup re-stats the file itself and requires every key field to match.
	if persist != nil {
		if sum, ok := persist.lookup(abs, st); ok {
			c.mu.Lock()
			if c.entries == nil {
				c.entries = make(map[string]digestEntry)
			}
			c.entries[abs] = digestEntry{size: st.Size(), mtime: st.ModTime().UnixNano(), dev: dev, ino: ino, sum: sum}
			c.mu.Unlock()
			return sum, true
		}
	}
	return "", false
}

// Store records the digest of a trusted file. A file outside the trusted
// directories or without a stable file identity is ignored.
func (c *DigestCache) Store(path string, st os.FileInfo, sum string) {
	if c == nil || st == nil || sum == "" || !st.Mode().IsRegular() {
		return
	}
	abs, ok := c.trusted(path)
	if !ok {
		return
	}
	dev, ino, ok := fileIdentity(abs, st)
	if !ok {
		return
	}
	c.mu.Lock()
	if c.entries == nil {
		c.entries = make(map[string]digestEntry)
	}
	c.entries[abs] = digestEntry{size: st.Size(), mtime: st.ModTime().UnixNano(), dev: dev, ino: ino, sum: sum}
	persist := c.persist
	c.mu.Unlock()
	if persist != nil {
		persist.store(abs, st, sum)
	}
}

// Len reports how many digests the cache holds. It is used by diagnostics and
// tests.
func (c *DigestCache) Len() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries)
}

// DigestStats is a snapshot of one digest cache. PersistentHits and
// PersistentMisses count lookups that reached the persistent file after a
// process-local miss; a process-local hit is not counted again.
type DigestStats struct {
	Enabled           bool   `json:"enabled"`
	Persistent        bool   `json:"persistent"`
	PersistentHits    uint64 `json:"persistent_hits"`
	PersistentMisses  uint64 `json:"persistent_misses"`
	Entries           int    `json:"entries"`
	PersistentEntries int    `json:"persistent_entries,omitempty"`
}

// Stats returns a snapshot for /healthz and /metrics. A nil cache reports
// Enabled=false.
func (c *DigestCache) Stats() DigestStats {
	if c == nil {
		return DigestStats{}
	}
	c.mu.Lock()
	s := DigestStats{Enabled: true, Entries: len(c.entries)}
	persist := c.persist
	c.mu.Unlock()
	if persist != nil {
		persistent := persist.stats()
		s.Persistent = true
		s.PersistentHits = persistent.hits
		s.PersistentMisses = persistent.misses
		s.PersistentEntries = persistent.entries
	}
	return s
}

// PersistentEnabled reports whether entries are mirrored to a cache file.
func (c *DigestCache) PersistentEnabled() bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.persist != nil
}

// errDigestStop ends a streaming digest early when the caller already has a
// terminal error. It is never returned to callers.
var errDigestStop = errors.New("digest stopped")

// hashStream returns the SHA-256 of prefix followed by everything readable
// from r. stop, when non-nil, is checked between reads so a failed header
// parse does not have to wait for a multi-gigabyte file to finish hashing.
func hashStream(r io.Reader, prefix []byte, stop <-chan struct{}) (string, error) {
	h := sha256.New()
	if len(prefix) > 0 {
		if _, err := h.Write(prefix); err != nil {
			return "", err
		}
	}
	buf := make([]byte, 1<<20)
	for {
		if stop != nil {
			select {
			case <-stop:
				return "", errDigestStop
			default:
			}
		}
		n, err := r.Read(buf)
		if n > 0 {
			if _, werr := h.Write(buf[:n]); werr != nil {
				return "", werr
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// HashStream returns the SHA-256 of prefix followed by everything readable
// from r. Component hashing uses it when the header is already in memory, so
// the header is never read or hashed twice on one open.
func HashStream(r io.Reader, prefix []byte) (string, error) {
	return hashStream(r, prefix, nil)
}

// digestStages reports the wall time of each resolve step. Stages are emitted
// with the stage name in order; the digest stage may overlap parsing.
type digestTimer struct {
	trace Trace
	start time.Time
}

func newDigestTimer(trace Trace) *digestTimer {
	return &digestTimer{trace: trace, start: time.Now()}
}

func (t *digestTimer) stage(name string) {
	if t == nil {
		return
	}
	now := time.Now()
	t.emit(Stage{Name: name, Duration: now.Sub(t.start)})
	t.start = now
}

// emit reports a stage whose duration was measured elsewhere (the digest runs
// concurrently with parsing, so its own clock is the honest number). The next
// stage is measured from now, so a sequential resolve does not bill the digest
// time to the stage that follows it.
func (t *digestTimer) emit(s Stage) {
	if t == nil || t.trace == nil {
		return
	}
	t.start = time.Now()
	t.trace(s)
}
