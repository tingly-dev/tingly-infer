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
func setEnv(t *testing.T, endpoint, cache string) {
	t.Helper()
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
	setEnv(t, srv.URL, t.TempDir())

	dest := filepath.Join(t.TempDir(), "model.gguf")
	_, err := Fetch(context.Background(), Request{
		Repo: "org/model", File: "model.gguf", Dest: dest, MaxBytes: int64(len(data) - 1),
	})
	if !errors.Is(err, ErrTooLarge) {
		t.Fatalf("error = %v", err)
	}
	if _, err := os.Stat(dest); !os.IsNotExist(err) {
		t.Fatalf("oversized file was published: %v", err)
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
