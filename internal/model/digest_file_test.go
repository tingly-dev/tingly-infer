package model

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func newPersistentCache(t *testing.T, file string) *DigestCache {
	t.Helper()
	cache := NewModelDigestCache()
	if err := cache.EnablePersistent(file); err != nil {
		t.Fatal(err)
	}
	return cache
}

// resolveCached resolves path and reports whether the digest came from a
// cache, along with the descriptor.
func resolveCached(t *testing.T, path string, cache *DigestCache) (Spec, bool) {
	t.Helper()
	cached := false
	spec, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache, Trace: func(s Stage) {
		if s.Name == "digest" {
			cached = s.Cached
		}
	}})
	if err != nil {
		t.Fatal(err)
	}
	return spec, cached
}

func readPersistentDoc(t *testing.T, file string) persistentDigestFile {
	t.Helper()
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	var doc persistentDigestFile
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("cache file is not valid JSON: %v\n%s", err, data)
	}
	return doc
}

func writePersistentDoc(t *testing.T, file string, doc persistentDigestFile) {
	t.Helper()
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestPersistentDigestCacheHitAcrossProcesses(t *testing.T) {
	dir := t.TempDir()
	path := writeDigestModel(t, dir, fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3))
	file := filepath.Join(dir, "digests.json")

	first := newPersistentCache(t, file)
	want, cached := resolveCached(t, path, first)
	if cached {
		t.Fatal("first resolve reported a cached digest")
	}
	info, err := os.Stat(file)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatalf("cache file mode %o, want 0600", info.Mode().Perm())
	}
	doc := readPersistentDoc(t, file)
	if doc.Schema != persistentDigestSchema || len(doc.Entries) != 1 || doc.Entries[0].Path != path || doc.Entries[0].SHA256 != want.SHA256 {
		t.Fatalf("persistent document: %+v", doc)
	}

	// A fresh cache models the next process: it must hit the file without
	// reading the weights again.
	second := newPersistentCache(t, file)
	got, cached := resolveCached(t, path, second)
	if !cached || got.SHA256 != want.SHA256 || got.ID != want.ID || got.TemplateSHA != want.TemplateSHA {
		t.Fatalf("cross-process resolve cached=%v sha=%s want=%s", cached, got.SHA256, want.SHA256)
	}
	stats := second.Stats()
	if !stats.Persistent || stats.PersistentHits != 1 || stats.PersistentMisses != 0 || stats.PersistentEntries != 1 {
		t.Fatalf("persistent stats: %+v", stats)
	}
}

// TestPersistentDigestCacheMismatchRehashes rewrites one key field at a time
// and keeps a poisoned entry from being trusted.
func TestPersistentDigestCacheMismatchRehashes(t *testing.T) {
	dir := t.TempDir()
	path := writeDigestModel(t, dir, fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3))
	file := filepath.Join(dir, "digests.json")
	want, _ := resolveCached(t, path, newPersistentCache(t, file))

	mutations := []struct {
		name   string
		mutate func(*persistentDigestEntry)
	}{
		{"device", func(e *persistentDigestEntry) { e.Device++ }},
		{"inode", func(e *persistentDigestEntry) { e.Inode++ }},
		{"size", func(e *persistentDigestEntry) { e.Size++ }},
		{"mtime", func(e *persistentDigestEntry) { e.MtimeNS++ }},
		{"path", func(e *persistentDigestEntry) { e.Path += ".other" }},
	}
	for _, m := range mutations {
		t.Run(m.name, func(t *testing.T) {
			// Rebuild a clean one-entry document so a previous subtest's
			// rewrite cannot hide the field under test.
			if err := os.Remove(file); err != nil {
				t.Fatal(err)
			}
			resolveCached(t, path, newPersistentCache(t, file))
			doc := readPersistentDoc(t, file)
			if len(doc.Entries) != 1 || doc.Entries[0].Path != path {
				t.Fatalf("unexpected clean document: %+v", doc)
			}
			m.mutate(&doc.Entries[0])
			writePersistentDoc(t, file, doc)

			cache := newPersistentCache(t, file)
			got, cached := resolveCached(t, path, cache)
			if cached {
				t.Fatalf("%s mismatch reused the persistent digest", m.name)
			}
			if got.SHA256 != want.SHA256 {
				t.Fatalf("%s mismatch resolved %s, want %s", m.name, got.SHA256, want.SHA256)
			}
			if stats := cache.Stats(); stats.PersistentMisses != 1 {
				t.Fatalf("%s stats: %+v", m.name, stats)
			}
			if _, cached := resolveCached(t, path, newPersistentCache(t, file)); !cached {
				t.Fatalf("%s mismatch was not rewritten", m.name)
			}
		})
	}
}

func TestPersistentDigestCacheCorruptFiles(t *testing.T) {
	cases := []struct {
		name string
		data []byte
	}{
		{"garbage", []byte("not a cache")},
		{"truncated", []byte(`{"schema":1,"entries":[{"path":"/x"`)},
		{"wrong-schema", []byte(`{"schema":99,"entries":[]}`)},
		{"oversize", bytes.Repeat([]byte(" "), persistentDigestMaxBytes+1)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			path := writeDigestModel(t, dir, fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3))
			file := filepath.Join(dir, "digests.json")
			if err := os.WriteFile(file, tc.data, 0600); err != nil {
				t.Fatal(err)
			}
			got, cached := resolveCached(t, path, newPersistentCache(t, file))
			if cached {
				t.Fatal("corrupt cache was reused")
			}
			doc := readPersistentDoc(t, file)
			if doc.Schema != persistentDigestSchema || len(doc.Entries) != 1 || doc.Entries[0].SHA256 != got.SHA256 {
				t.Fatalf("cache was not rebuilt: %+v", doc)
			}
		})
	}
}

func TestPersistentDigestCacheCapsEntries(t *testing.T) {
	dir := t.TempDir()
	path := writeDigestModel(t, dir, fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3))
	file := filepath.Join(dir, "digests.json")
	sum := strings.Repeat("a", 64)
	doc := persistentDigestFile{Schema: persistentDigestSchema}
	for i := 0; i < persistentDigestMaxItems+100; i++ {
		doc.Entries = append(doc.Entries, persistentDigestEntry{
			Path: filepath.Join(dir, "extra", strconv.Itoa(i)+".gguf"), Device: 1, Inode: uint64(i + 2), Size: 1, SHA256: sum,
		})
	}
	writePersistentDoc(t, file, doc)
	if _, cached := resolveCached(t, path, newPersistentCache(t, file)); cached {
		t.Fatal("missing path hit the cache")
	}
	if got := len(readPersistentDoc(t, file).Entries); got > persistentDigestMaxItems {
		t.Fatalf("cache holds %d entries, want <= %d", got, persistentDigestMaxItems)
	}
}

func TestPersistentDigestCacheConcurrentWriters(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "digests.json")
	const writers = 6
	paths := make([]string, writers)
	expected := make(map[string]string, writers)
	for i := range paths {
		data := fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, uint32(3+i%2))
		paths[i] = writeDigestModel(t, t.TempDir(), data)
		expected[paths[i]] = fileSum(t, data)
	}
	var wg sync.WaitGroup
	errs := make(chan error, writers)
	for i := range paths {
		wg.Add(1)
		go func(path string) {
			defer wg.Done()
			cache := NewModelDigestCache()
			if err := cache.EnablePersistent(file); err != nil {
				errs <- err
				return
			}
			spec, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache})
			if err != nil {
				errs <- err
				return
			}
			if spec.SHA256 != expected[path] {
				errs <- errDigestMismatch{path}
			}
		}(paths[i])
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	doc := readPersistentDoc(t, file)
	if len(doc.Entries) != writers {
		t.Fatalf("cache holds %d entries, want %d", len(doc.Entries), writers)
	}
	seen := make(map[string]bool, writers)
	for _, e := range doc.Entries {
		seen[e.Path] = true
	}
	for path := range expected {
		if !seen[path] {
			t.Fatalf("concurrent writers lost %s", path)
		}
	}
}

type errDigestMismatch struct{ path string }

func (e errDigestMismatch) Error() string { return "digest mismatch for " + e.path }

func TestPersistentDigestCacheRefusesSymlink(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "digests.json")
	target := filepath.Join(dir, "target.json")
	if err := os.WriteFile(target, []byte(`{"schema":1,"entries":[]}`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, file); err != nil {
		t.Fatal(err)
	}
	cache := NewModelDigestCache()
	if err := cache.EnablePersistent(file); err == nil {
		t.Fatal("symlinked cache file was accepted")
	}
}

// TestDigestMatchesSHA256Sum compares the resolver's digest with the system
// sha256sum on the same bytes. It also runs on real weights when TINGLY_QWEN
// is set, which keeps the equality check honest beyond synthetic fixtures.
func TestDigestMatchesSHA256Sum(t *testing.T) {
	sha, err := exec.LookPath("sha256sum")
	if err != nil {
		t.Skip("sha256sum not available")
	}
	check := func(path string) {
		spec, err := ResolveConfigured(path, false, nil, ResolveOptions{})
		if err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(sha, path).Output()
		if err != nil {
			t.Fatal(err)
		}
		want := strings.Fields(string(out))[0]
		if spec.SHA256 != want {
			t.Fatalf("digest %s, sha256sum %s", spec.SHA256, want)
		}
	}
	check(writeDigestModel(t, t.TempDir(), fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3)))
	if path := testassets.Getenv("TINGLY_QWEN"); path != "" {
		check(path)
	}
}
