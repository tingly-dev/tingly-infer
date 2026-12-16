package model

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func writeDigestModel(t *testing.T, dir string, data []byte) string {
	t.Helper()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func fileSum(t *testing.T, data []byte) string {
	t.Helper()
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func TestDigestCacheReusesTrustedDigest(t *testing.T) {
	dir := t.TempDir()
	data := fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3)
	path := writeDigestModel(t, dir, data)
	want := fileSum(t, data)
	cache, err := NewDigestCache([]string{dir})
	if err != nil {
		t.Fatal(err)
	}

	var stages []Stage
	var mu sync.Mutex
	trace := func(s Stage) {
		mu.Lock()
		stages = append(stages, s)
		mu.Unlock()
	}
	first, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache, Trace: trace})
	if err != nil {
		t.Fatal(err)
	}
	if first.SHA256 != want {
		t.Fatalf("digest %s, want %s", first.SHA256, want)
	}
	if hit, _ := cache.Lookup(path, mustStat(t, path)); hit != want {
		t.Fatalf("cache entry %q", hit)
	}
	if stages[len(stages)-1].Name != "digest" || stages[len(stages)-1].Cached {
		t.Fatalf("first resolve stages: %+v", stages)
	}

	stages = nil
	second, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache, Trace: trace})
	if err != nil {
		t.Fatal(err)
	}
	if second.SHA256 != first.SHA256 || second.ID != first.ID || second.TemplateSHA != first.TemplateSHA || second.Identity != first.Identity {
		t.Fatalf("cached descriptor differs: %+v vs %+v", second.Info, first.Info)
	}
	digest := stages[len(stages)-1]
	if digest.Name != "digest" || !digest.Cached {
		t.Fatalf("second resolve stages: %+v", stages)
	}
}

func TestDigestCacheIgnoresUntrustedFiles(t *testing.T) {
	trusted := t.TempDir()
	outside := t.TempDir()
	path := writeDigestModel(t, outside, fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3))
	cache, err := NewDigestCache([]string{trusted})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache}); err != nil {
		t.Fatal(err)
	}
	if got := cache.Len(); got != 0 {
		t.Fatalf("cached %d untrusted entries", got)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("untrusted file hit the cache")
	}
}

func TestDigestCacheInvalidates(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	first := bytes.Repeat([]byte("a"), 4096)
	if err := os.WriteFile(path, first, 0600); err != nil {
		t.Fatal(err)
	}
	cache, err := NewDigestCache([]string{dir})
	if err != nil {
		t.Fatal(err)
	}
	st := mustStat(t, path)
	sum := fileSum(t, first)
	cache.Store(path, st, sum)
	if hit, ok := cache.Lookup(path, st); !ok || hit != sum {
		t.Fatalf("store/lookup = %q %v", hit, ok)
	}

	// A changed size invalidates even when the path and inode are unchanged.
	second := append(append([]byte(nil), first...), 'b')
	if err := os.WriteFile(path, second, 0600); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("size change kept the cached digest")
	}

	// A changed mtime invalidates even when size and content are unchanged.
	cache.Store(path, mustStat(t, path), fileSum(t, second))
	later := time.Now().Add(time.Second)
	if err := os.Chtimes(path, later, later); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("remote mtime change kept the cached digest")
	}

	// Replacing the file with an atomic rename changes the inode, so a cached
	// digest cannot leak across a replacement.
	cache.Store(path, mustStat(t, path), fileSum(t, second))
	replacement := filepath.Join(dir, "replacement.tmp")
	if err := os.WriteFile(replacement, first, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("atomic replacement kept the cached digest")
	}

	// The cache is path and size keyed, so caching the same bytes under
	// another trusted path is an independent entry.
	other := filepath.Join(dir, "other.bin")
	if err := os.WriteFile(other, first, 0600); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Lookup(other, mustStat(t, other)); ok {
		t.Fatal("unrelated path hit the cache")
	}
}

func TestDigestCacheOffHashesEveryTime(t *testing.T) {
	path := writeDigestModel(t, t.TempDir(), fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3))
	var cached []bool
	trace := func(s Stage) {
		if s.Name == "digest" {
			cached = append(cached, s.Cached)
		}
	}
	for i := 0; i < 2; i++ {
		if _, err := ResolveConfigured(path, false, nil, ResolveOptions{Trace: trace}); err != nil {
			t.Fatal(err)
		}
	}
	if len(cached) != 2 || cached[0] || cached[1] {
		t.Fatalf("strict resolves reported cache use: %v", cached)
	}
}

func TestDigestCacheMatchesStrictResolve(t *testing.T) {
	dir := t.TempDir()
	path := writeDigestModel(t, dir, fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3))
	cache, err := NewDigestCache([]string{dir})
	if err != nil {
		t.Fatal(err)
	}
	strict, err := ResolveConfigured(path, false, nil, ResolveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		cached, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache})
		if err != nil {
			t.Fatal(err)
		}
		if cached.SHA256 != strict.SHA256 || cached.Identity != strict.Identity || cached.ID != strict.ID ||
			cached.TemplateSHA != strict.TemplateSHA || cached.Adapter != strict.Adapter || cached.Tokens == nil {
			t.Fatalf("cached resolve %d differs: %+v vs %+v", i, cached.Info, strict.Info)
		}
	}
}

func TestHashStreamMatchesWholeFile(t *testing.T) {
	data := bytes.Repeat([]byte("prefix-and-tail-"), 1000)
	for _, split := range []int{0, 1, 8, len(data) / 3, len(data) - 1, len(data)} {
		got, err := HashStream(bytes.NewReader(data[split:]), data[:split])
		if err != nil {
			t.Fatal(err)
		}
		if want := fileSum(t, data); got != want {
			t.Fatalf("split %d: %s != %s", split, got, want)
		}
	}
}

func TestDigestCacheRequiresTrustedDirectory(t *testing.T) {
	if _, err := NewDigestCache(nil); err == nil {
		t.Fatal("empty cache accepted")
	}
	if _, err := NewDigestCache([]string{filepath.Join(t.TempDir(), "missing")}); err == nil {
		t.Fatal("missing directory accepted")
	}
	if _, err := NewDigestCache([]string{"  "}); err == nil {
		t.Fatal("blank directory accepted")
	}
}

func mustStat(t *testing.T, path string) os.FileInfo {
	t.Helper()
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return st
}

// TestDigestCacheTrustRequiresBoundary keeps a sibling whose name starts with
// the trusted directory's name from counting as inside it.
func TestDigestCacheTrustRequiresBoundary(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "models")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	sibling := filepath.Join(root, "models-other")
	if err := os.Mkdir(sibling, 0700); err != nil {
		t.Fatal(err)
	}
	cache, err := NewDigestCache([]string{dir})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(sibling, "weights.bin")
	if err := os.WriteFile(path, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.trusted(path); ok {
		t.Fatal("sibling directory counted as trusted")
	}
	outside, _ := filepath.Abs(path)
	cache.Store(path, mustStat(t, path), "sum")
	if cache.Len() != 0 {
		t.Fatalf("stored outside entry for %s", outside)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("sibling path hit the cache")
	}
}

// TestModelDigestCacheTrustsConfiguredPaths covers the default serving cache:
// it applies to paths the process was configured with without a directory list.
func TestModelDigestCacheTrustsConfiguredPaths(t *testing.T) {
	dir := t.TempDir()
	data := fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3)
	path := writeDigestModel(t, dir, data)
	want := fileSum(t, data)
	cache := NewModelDigestCache()

	var stages []Stage
	first, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache, Trace: func(s Stage) {
		stages = append(stages, s)
	}})
	if err != nil {
		t.Fatal(err)
	}
	if first.SHA256 != want {
		t.Fatalf("digest %s, want %s", first.SHA256, want)
	}
	if got := stages[len(stages)-1]; got.Name != "digest" || got.Cached {
		t.Fatalf("first resolve stages: %+v", stages)
	}
	if cache.Len() != 1 {
		t.Fatalf("cache holds %d entries", cache.Len())
	}

	stages = nil
	second, err := ResolveConfigured(path, false, nil, ResolveOptions{Cache: cache, Trace: func(s Stage) {
		stages = append(stages, s)
	}})
	if err != nil {
		t.Fatal(err)
	}
	if second.SHA256 != first.SHA256 || second.ID != first.ID {
		t.Fatalf("cached descriptor differs: %+v vs %+v", second.Info, first.Info)
	}
	if got := stages[len(stages)-1]; got.Name != "digest" || !got.Cached {
		t.Fatalf("second resolve stages: %+v", stages)
	}
}

// TestModelDigestCacheStillInvalidates keeps the size/mtime/inode key in force
// for the unrestricted cache.
func TestModelDigestCacheStillInvalidates(t *testing.T) {
	dir := t.TempDir()
	data := fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3)
	path := writeDigestModel(t, dir, data)
	cache := NewModelDigestCache()
	st := mustStat(t, path)
	cache.Store(path, st, "sum")
	if _, ok := cache.Lookup(path, st); !ok {
		t.Fatal("fresh entry missed")
	}

	// Same size, new mtime.
	later := st.ModTime().Add(time.Hour)
	if err := os.Chtimes(path, later, later); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("mtime change hit the cache")
	}

	// Atomic replacement changes the inode even when size and mtime match.
	st = mustStat(t, path)
	cache.Store(path, st, "sum")
	tmp := filepath.Join(dir, "next.gguf")
	if err := os.WriteFile(tmp, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(tmp, st.ModTime(), st.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(tmp, path); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("inode change hit the cache")
	}

	// Size change.
	cache.Store(path, mustStat(t, path), "sum")
	if err := os.WriteFile(path, append(data, 0), 0600); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Lookup(path, mustStat(t, path)); ok {
		t.Fatal("size change hit the cache")
	}
}

// TestPinnedResolveIgnoresDigestCache keeps the pinned catalog check honest:
// only bytes read in this call can prove that the content is cataloged.
func TestPinnedResolveIgnoresDigestCache(t *testing.T) {
	dir := t.TempDir()
	data := fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3)
	path := writeDigestModel(t, dir, data)
	want := fileSum(t, data)
	fake := strings.Repeat("a", 64)
	cache := NewModelDigestCache()
	cache.Store(path, mustStat(t, path), fake)
	if hit, ok := cache.Lookup(path, mustStat(t, path)); !ok || hit != fake {
		t.Fatalf("seeded entry: %q %v", hit, ok)
	}

	var stages []Stage
	_, err := ResolveConfigured(path, true, nil, ResolveOptions{Cache: cache, Trace: func(s Stage) {
		stages = append(stages, s)
	}})
	if err == nil {
		t.Fatal("pinned resolution accepted a non-cataloged file")
	}
	if !strings.Contains(err.Error(), want) {
		t.Fatalf("error %v does not report the rehashed digest %s", err, want)
	}
	if strings.Contains(err.Error(), fake) {
		t.Fatalf("pinned resolution reused the cached digest: %v", err)
	}
	if got := stages[len(stages)-1]; got.Cached {
		t.Fatalf("pinned resolution reported a cached digest: %+v", stages)
	}
}
