package modelfetch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch/hubtest"
)

// setEnv points hfcache at a local mirror and cache, and clears inherited
// settings that would otherwise redirect the cache or force offline mode.
// HOME and XDG_CACHE_HOME are redirected too: hfcache searches the home cache
// in addition to HF_HUB_CACHE.
func setEnv(t *testing.T, endpoint, cache string) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, "xdg"))
	t.Setenv("HF_ENDPOINT", endpoint)
	t.Setenv("HF_HUB_CACHE", cache)
	t.Setenv("HF_HOME", "")
	t.Setenv("HF_HUB_OFFLINE", "")
	t.Setenv("HF_TOKEN", "")
}

func digest(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func mustRead(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestRequestEndpointOverridesEnv(t *testing.T) {
	const data = "endpoint override"
	hub := hubtest.New("org/model", map[string]string{"model.gguf": data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	// The environment points at a dead host; Request.Endpoint must win.
	setEnv(t, "http://127.0.0.1:1", t.TempDir())
	dest := filepath.Join(t.TempDir(), "model.gguf")
	res, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: dest,
		SHA256: digest(data), Endpoint: srv.URL,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Endpoint != srv.URL || mustRead(t, dest) != data {
		t.Fatalf("result %+v", res)
	}
}

func TestFetchFromMirrorThenOfflineCache(t *testing.T) {
	const data = "example checkpoint"
	hub := hubtest.New("org/model", map[string]string{"model.gguf": data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)

	dest := filepath.Join(t.TempDir(), "model.gguf")
	res, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: dest,
		SHA256: digest(data), MaxBytes: 1 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Source != hfcache.FromDownload || res.CacheDir != cache || res.Endpoint != srv.URL {
		t.Fatalf("result %+v", res)
	}
	if res.Revision != "main" || res.Snapshot != hub.SHA || res.Bytes != int64(len(data)) {
		t.Fatalf("result %+v", res)
	}
	if got := mustRead(t, dest); got != data {
		t.Fatalf("dest = %q", got)
	}
	if hub.Hits.Load() == 0 {
		t.Fatal("mirror was never contacted")
	}
	line := res.Describe()
	for _, want := range []string{srv.URL, cache, "downloaded", dest} {
		if !strings.Contains(line, want) {
			t.Errorf("Describe() = %q, missing %q", line, want)
		}
	}

	// Published by hard link: the destination shares an inode with the cached
	// blob, so it costs no extra space.
	real, err := filepath.EvalSymlinks(filepath.Join(cache, "models--org--model", "snapshots", hub.SHA, "model.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	srcInfo, err := os.Stat(real)
	if err != nil {
		t.Fatal(err)
	}
	dstInfo, err := os.Stat(dest)
	if err != nil {
		t.Fatal(err)
	}
	if !os.SameFile(srcInfo, dstInfo) {
		t.Fatal("destination is not hard linked to the cache blob")
	}

	// Offline with the cache present: a hit, no requests at all.
	t.Setenv("HF_HUB_OFFLINE", "1")
	before := hub.Hits.Load()
	dest2 := filepath.Join(t.TempDir(), "model2.gguf")
	res2, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: dest2, SHA256: digest(data),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res2.Source != hfcache.FromCache || !res2.Offline {
		t.Fatalf("offline result %+v", res2)
	}
	if got := hub.Hits.Load(); got != before {
		t.Fatalf("offline fetch made %d requests", got-before)
	}
	if got := mustRead(t, dest2); got != data {
		t.Fatalf("offline dest = %q", got)
	}
	if line := res2.Describe(); !strings.Contains(line, "cache hit") || !strings.Contains(line, "[offline]") {
		t.Fatalf("Describe() = %q", line)
	}
}

func TestFetchPinnedDigestMismatch(t *testing.T) {
	const data = "mirror bytes"
	hub := hubtest.New("org/model", map[string]string{"model.gguf": data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	setEnv(t, srv.URL, t.TempDir())

	dest := filepath.Join(t.TempDir(), "model.gguf")
	_, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: dest, SHA256: digest("other bytes"),
	})
	if !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("error = %v", err)
	}
	if _, err := os.Stat(dest); !os.IsNotExist(err) {
		t.Fatalf("mismatched bytes were published: %v", err)
	}
}

func TestFetchRejectsTooLarge(t *testing.T) {
	const data = "oversized"
	hub := hubtest.New("org/model", map[string]string{"model.gguf": data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)

	// The tree advertises the size, so hfcache rejects it before fetching any
	// bytes and nothing is written into the shared cache.
	dest := filepath.Join(t.TempDir(), "model.gguf")
	_, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: dest, MaxBytes: int64(len(data) - 1),
	})
	if !errors.Is(err, hfcache.ErrSizeMismatch) {
		t.Fatalf("error = %v", err)
	}
	if _, err := os.Stat(dest); !os.IsNotExist(err) {
		t.Fatalf("oversized file was published: %v", err)
	}
	if entries, err := os.ReadDir(cache); err != nil || len(entries) != 0 {
		t.Fatalf("cache was written before the size check: %v %v", entries, err)
	}

	// A cached file is accepted without a network round trip, so the limit is
	// enforced when it is published.
	first := filepath.Join(t.TempDir(), "first.gguf")
	if _, err := Fetch(context.Background(), Request{Repo: "org/model", File: "model.gguf", Dest: first}); err != nil {
		t.Fatal(err)
	}
	second := filepath.Join(t.TempDir(), "second.gguf")
	if _, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: second, MaxBytes: int64(len(data) - 1),
	}); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("cached oversized error = %v", err)
	}
	if _, err := os.Stat(second); !os.IsNotExist(err) {
		t.Fatalf("cached oversized file was published: %v", err)
	}
}

func TestFetchRecoversFromStaleCache(t *testing.T) {
	const data = "cached checkpoint"
	hub := hubtest.New("org/model", map[string]string{"model.gguf": data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)

	first := filepath.Join(t.TempDir(), "first.gguf")
	if _, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: first, SHA256: digest(data),
	}); err != nil {
		t.Fatal(err)
	}
	// Corrupt the content-addressed blob in place, keeping its size so hfcache
	// still treats it as a cache hit.
	blob := filepath.Join(cache, "models--org--model", "blobs", digest(data))
	if err := os.WriteFile(blob, []byte(strings.Repeat("x", len(data))), 0o644); err != nil {
		t.Fatal(err)
	}
	before := hub.Hits.Load()

	// The pinned digest exposes the stale cache entry; the fetch drops it and
	// downloads the file again from the mirror instead of failing forever.
	second := filepath.Join(t.TempDir(), "second.gguf")
	res, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: second, SHA256: digest(data),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Source != hfcache.FromDownload {
		t.Fatalf("source = %s, want a fresh download", res.Source)
	}
	if hub.Hits.Load() == before {
		t.Fatal("mirror was not contacted after the stale cache entry was dropped")
	}
	if got := mustRead(t, second); got != data {
		t.Fatalf("dest = %q", got)
	}
}

func TestFetchRefusesOverwrite(t *testing.T) {
	const data = "new"
	hub := hubtest.New("org/model", map[string]string{"model.gguf": data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	setEnv(t, srv.URL, t.TempDir())

	dest := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(dest, []byte("existing"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Fetch(context.Background(), Request{Repo: "org/model", File: "model.gguf", Dest: dest}); err == nil {
		t.Fatal("overwrote an existing destination")
	}
	if got := mustRead(t, dest); got != "existing" {
		t.Fatalf("dest = %q", got)
	}
}

func TestFetchNestedFile(t *testing.T) {
	const data = "nested weights"
	hub := hubtest.New("org/model", map[string]string{
		"config.json":        "{}",
		"dir/model.gguf":     data,
		"dir/tokenizer.json": "{}",
	})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	setEnv(t, srv.URL, t.TempDir())

	dest := filepath.Join(t.TempDir(), "model.gguf")
	res, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "dir/model.gguf", Dest: dest, SHA256: digest(data),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.File != "dir/model.gguf" || mustRead(t, dest) != data {
		t.Fatalf("result %+v", res)
	}
	// Escaping paths never reach the network.
	before := hub.Hits.Load()
	if _, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "../model.gguf", Dest: filepath.Join(t.TempDir(), "x"),
	}); !errors.Is(err, hfcache.ErrNotFound) {
		t.Fatalf("escaping path error = %v", err)
	}
	if hub.Hits.Load() != before {
		t.Fatal("escaping path made a request")
	}
}

// TestEndpointRedactsCredentials keeps basic-auth credentials in HF_ENDPOINT
// out of printed/structured endpoint values, matching hfcache's own errors.
func TestEndpointRedactsCredentials(t *testing.T) {
	t.Setenv("HF_ENDPOINT", "https://alice:s3cr3t@mirror.example/hf/")
	if got := Endpoint(); got != "https://mirror.example/hf" {
		t.Fatalf("Endpoint() = %q", got)
	}
	if got := RedactEndpoint("https://alice:s3cr3t@mirror.example/hf/"); got != "https://mirror.example/hf/" {
		t.Fatalf("RedactEndpoint = %q", got)
	}
	if got := RedactEndpoint("https://mirror.example/hf"); got != "https://mirror.example/hf" {
		t.Fatalf("plain endpoint changed: %q", got)
	}
}
