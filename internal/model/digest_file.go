package model

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// The persistent file is deliberately small and schema-versioned. A deployment
// that points several processes at the same file gets cross-process reuse; an
// unrecognized schema, malformed document or oversized file is discarded and
// rebuilt by hashing.
const (
	persistentDigestSchema   = 1
	persistentDigestMaxBytes = 1 << 20
	persistentDigestMaxItems = 4096
	persistentLockTimeout    = time.Second
)

// persistentDigestFile is the on-disk document. Schema is at the file level so
// a future incompatible layout can be discarded as a unit.
type persistentDigestFile struct {
	Schema  int                     `json:"schema"`
	Entries []persistentDigestEntry `json:"entries"`
}

// persistentDigestEntry stores every key field plus the digest. Path is also
// the in-memory map key; repeating it here makes each entry self-contained and
// lets a reader reject a document whose path cannot be absolute.
type persistentDigestEntry struct {
	Path    string `json:"path"`
	Device  uint64 `json:"device"`
	Inode   uint64 `json:"inode"`
	Size    int64  `json:"size"`
	MtimeNS int64  `json:"mtime_ns"`
	SHA256  string `json:"sha256"`
}

// persistentDigestCache mirrors trusted entries to a small JSON file. It is
// shared by processes through an advisory lock on a sidecar .lock file. Any
// read, write or lock failure degrades to hashing; it never fails a resolve.
//
// Trust boundary: a cache entry only proves which bytes had a digest when it
// was written. Anyone who can write this file and preserve a file's device,
// inode, size and mtime can influence admission for that file. Keep the cache
// in a directory only the deployment operator can write, next to the model
// directory, and never in a world-writable place such as /tmp.
type persistentDigestCache struct {
	path       string
	lock       string
	mu         sync.Mutex
	entries    map[string]digestEntry
	loaded     bool
	retryAfter time.Time
	hits       uint64
	misses     uint64
}

// EnablePersistent opts this cache into a cross-process digest file. The
// parent directory must already exist and the cache path must not be a
// symlink; both are checked here so a typo or unsafe location fails at
// startup instead of silently disabling reuse. Cache-file I/O failures after
// startup only degrade to hashing.
func (c *DigestCache) EnablePersistent(path string) error {
	if c == nil {
		return errors.New("digest cache is disabled")
	}
	p, err := newPersistentDigestCache(path)
	if err != nil {
		return err
	}
	c.mu.Lock()
	c.persist = p
	c.mu.Unlock()
	return nil
}

func newPersistentDigestCache(path string) (*persistentDigestCache, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, errors.New("empty digest cache file")
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, fmt.Errorf("digest cache file %q: %w", path, err)
	}
	abs = filepath.Clean(abs)
	parent := filepath.Dir(abs)
	st, err := os.Stat(parent)
	if err != nil {
		return nil, fmt.Errorf("digest cache file %q: %w", path, err)
	}
	if !st.IsDir() {
		return nil, fmt.Errorf("digest cache parent %q is not a directory", parent)
	}
	if st, err := os.Lstat(abs); err == nil {
		if st.Mode()&os.ModeSymlink != 0 {
			return nil, fmt.Errorf("digest cache file %q is a symlink", abs)
		}
		if !st.Mode().IsRegular() {
			return nil, fmt.Errorf("digest cache file %q is not a regular file", abs)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("digest cache file %q: %w", path, err)
	}
	return &persistentDigestCache{path: abs, lock: abs + ".lock", entries: make(map[string]digestEntry)}, nil
}

// lookup checks one trusted path. The caller has already stat'ed the open
// file; this re-stats the path so a replacement between open and lookup cannot
// reuse an entry. Every key field must match exactly.
func (p *persistentDigestCache) lookup(path string, st os.FileInfo) (string, bool) {
	if p == nil || st == nil {
		return "", false
	}
	device, inode, ok := fileIdentity(path, st)
	if !ok {
		return "", false
	}
	current, err := os.Stat(path)
	if err != nil || !current.Mode().IsRegular() {
		return "", false
	}
	currentDevice, currentInode, ok := fileIdentity(path, current)
	if !ok || currentDevice != device || currentInode != inode ||
		current.Size() != st.Size() || !current.ModTime().Equal(st.ModTime()) {
		return "", false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.loadLocked()
	e, ok := p.entries[path]
	if !ok {
		p.misses++
		return "", false
	}
	if e.dev != currentDevice || e.ino != currentInode || e.size != current.Size() || e.mtime != current.ModTime().UnixNano() {
		// Never trust a partial match. Drop it so the caller's fresh digest
		// replaces it on the next Store.
		delete(p.entries, path)
		p.misses++
		return "", false
	}
	p.hits++
	return e.sum, true
}

// store merges one digest into the file. It re-reads under the lock so two
// processes writing at once keep each other's entries instead of replacing the
// whole document with a stale in-memory map.
func (p *persistentDigestCache) store(path string, st os.FileInfo, sum string) {
	if p == nil || st == nil || sum == "" {
		return
	}
	device, inode, ok := fileIdentity(path, st)
	if !ok {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	release, ok := lockDigestFile(p.lock, persistentLockTimeout)
	if !ok {
		// Another process holds the lock or locking is unavailable. The digest
		// already in memory is enough; skip the mirror instead of failing open.
		return
	}
	entries := p.readFileLocked()
	entries[path] = digestEntry{size: st.Size(), mtime: st.ModTime().UnixNano(), dev: device, ino: inode, sum: sum}
	entries = capPersistentEntries(entries, path)
	written, err := p.writeFileLocked(entries, path)
	if err != nil {
		release()
		return
	}
	release()
	p.entries = written
	p.loaded = true
}

func (p *persistentDigestCache) stats() persistentStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	// Do not load the file here: /healthz and /metrics must not take the
	// advisory lock or create the sidecar. Entries are populated by lookup.
	return persistentStats{hits: p.hits, misses: p.misses, entries: len(p.entries)}
}

type persistentStats struct {
	hits, misses uint64
	entries      int
}

// loadLocked lazily reads the file. A lock timeout leaves the cache empty for
// now and schedules a later retry; it never blocks a resolve for longer than
// the short lock timeout and never errors.
func (p *persistentDigestCache) loadLocked() {
	if p.loaded || time.Now().Before(p.retryAfter) {
		return
	}
	release, ok := lockDigestFile(p.lock, persistentLockTimeout)
	if !ok {
		p.retryAfter = time.Now().Add(persistentLockTimeout)
		return
	}
	defer release()
	p.entries = p.readFileLocked()
	p.loaded = true
}

// readFileLocked reads and validates the document while the caller holds the
// advisory lock. Invalid content is discarded so the next Store rewrites it.
func (p *persistentDigestCache) readFileLocked() map[string]digestEntry {
	entries := make(map[string]digestEntry)
	f, err := openDigestCacheFile(p.path)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			p.discard()
		}
		return entries
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() {
		p.discard()
		return entries
	}
	if st.Size() > persistentDigestMaxBytes {
		p.discard()
		return entries
	}
	data, err := io.ReadAll(io.LimitReader(f, persistentDigestMaxBytes+1))
	if err != nil || len(data) > persistentDigestMaxBytes {
		p.discard()
		return entries
	}
	var doc persistentDigestFile
	if err := json.Unmarshal(data, &doc); err != nil || doc.Schema != persistentDigestSchema {
		p.discard()
		return entries
	}
	for _, e := range doc.Entries {
		if !validPersistentEntry(e) {
			continue
		}
		entries[e.Path] = digestEntry{size: e.Size, mtime: e.MtimeNS, dev: e.Device, ino: e.Inode, sum: e.SHA256}
	}
	if len(entries) > persistentDigestMaxItems {
		entries = capPersistentEntries(entries, "")
	}
	return entries
}

func validPersistentEntry(e persistentDigestEntry) bool {
	if !filepath.IsAbs(e.Path) || e.Inode == 0 || e.Size < 0 || len(e.SHA256) != 64 {
		return false
	}
	if e.SHA256 != strings.ToLower(e.SHA256) {
		return false
	}
	_, err := hex.DecodeString(e.SHA256)
	return err == nil
}

// writeFileLocked writes a temp file in the cache directory and renames it
// over the cache file. The caller holds the advisory lock. Rename is atomic on
// the Unix targets this project serves; a failed rename leaves the old file.
func (p *persistentDigestCache) writeFileLocked(entries map[string]digestEntry, keep string) (map[string]digestEntry, error) {
	doc := persistentDigestFile{Schema: persistentDigestSchema, Entries: make([]persistentDigestEntry, 0, len(entries))}
	for path, e := range entries {
		doc.Entries = append(doc.Entries, persistentDigestEntry{
			Path: path, Device: e.dev, Inode: e.ino, Size: e.size, MtimeNS: e.mtime, SHA256: e.sum,
		})
	}
	sort.Slice(doc.Entries, func(i, j int) bool { return doc.Entries[i].Path < doc.Entries[j].Path })
	data, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	if len(data) > persistentDigestMaxBytes {
		// Long paths add up. Drop the lexicographically last entries, which
		// are no better than any other, but never the one just stored.
		for len(doc.Entries) > 1 && len(data) > persistentDigestMaxBytes {
			idx := len(doc.Entries) - 1
			for idx >= 0 && doc.Entries[idx].Path == keep {
				idx--
			}
			if idx < 0 {
				break
			}
			doc.Entries = append(doc.Entries[:idx], doc.Entries[idx+1:]...)
			if data, err = json.Marshal(doc); err != nil {
				return nil, err
			}
		}
		if len(data) > persistentDigestMaxBytes {
			return nil, fmt.Errorf("digest cache document for %q exceeds %d bytes", p.path, persistentDigestMaxBytes)
		}
	}
	// Re-check the target: a symlink swapped in after startup must not become
	// the rename destination's referent. Renaming onto the symlink itself
	// replaces the link, not its target, but refusing is clearer.
	if st, err := os.Lstat(p.path); err == nil && st.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("digest cache file %q became a symlink", p.path)
	}
	tmp, err := os.CreateTemp(filepath.Dir(p.path), "."+filepath.Base(p.path)+".tmp-*")
	if err != nil {
		return nil, err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if err := tmp.Chmod(0600); err != nil {
		tmp.Close()
		return nil, err
	}
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return nil, err
	}
	if err := tmp.Close(); err != nil {
		return nil, err
	}
	if err := os.Rename(name, p.path); err != nil {
		return nil, err
	}
	written := make(map[string]digestEntry, len(doc.Entries))
	for _, e := range doc.Entries {
		written[e.Path] = digestEntry{size: e.Size, mtime: e.MtimeNS, dev: e.Device, ino: e.Inode, sum: e.SHA256}
	}
	return written, nil
}

// discard removes an unusable file so a later Store starts clean. A removal
// failure is ignored; the next lookup simply reads the same invalid content
// again.
func (p *persistentDigestCache) discard() {
	if st, err := os.Lstat(p.path); err != nil || !st.Mode().IsRegular() {
		return
	}
	_ = os.Remove(p.path)
}

// capPersistentEntries bounds the document. keep, when set, is never dropped.
func capPersistentEntries(entries map[string]digestEntry, keep string) map[string]digestEntry {
	if len(entries) <= persistentDigestMaxItems {
		return entries
	}
	paths := make([]string, 0, len(entries))
	for path := range entries {
		if path != keep {
			paths = append(paths, path)
		}
	}
	sort.Strings(paths)
	for _, path := range paths {
		if len(entries) <= persistentDigestMaxItems {
			break
		}
		delete(entries, path)
	}
	return entries
}
