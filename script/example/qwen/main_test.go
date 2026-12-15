package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer/hfcache"
	"github.com/tingly-dev/tingly-infer/internal/modelfetch/hubtest"
)

// TestFetchFromFakeMirror exercises the task's fetch path against a local
// mirror, so it proves the pinned repo and file are resolved through hfcache
// without external network access.
func TestFetchFromFakeMirror(t *testing.T) {
	const data = "fake qwen checkpoint"
	hub := hubtest.New(qwenRepo, map[string]string{qwenFile: data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, "xdg"))
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_CACHE", t.TempDir())
	t.Setenv("HF_HOME", "")
	t.Setenv("HF_HUB_OFFLINE", "")

	dest := filepath.Join(t.TempDir(), "qwen.gguf")
	sum := sha256.Sum256([]byte(data))
	res, err := fetchModel(context.Background(), dest, hex.EncodeToString(sum[:]))
	if err != nil {
		t.Fatal(err)
	}
	if res.Repo != qwenRepo || res.File != qwenFile || res.Endpoint != srv.URL {
		t.Fatalf("result %+v", res)
	}
	if b, err := os.ReadFile(dest); err != nil || string(b) != data {
		t.Fatalf("dest = %q, %v", b, err)
	}
	t.Log(res.Describe())

	// The same cache serves a second fetch offline with no requests.
	t.Setenv("HF_HUB_OFFLINE", "1")
	before := hub.Hits.Load()
	dest2 := filepath.Join(t.TempDir(), "qwen2.gguf")
	res2, err := fetchModel(context.Background(), dest2, hex.EncodeToString(sum[:]))
	if err != nil {
		t.Fatal(err)
	}
	if res2.Source != hfcache.FromCache || !res2.Offline || hub.Hits.Load() != before {
		t.Fatalf("offline result %+v, hits %d -> %d", res2, before, hub.Hits.Load())
	}
	if b, err := os.ReadFile(dest2); err != nil || string(b) != data {
		t.Fatalf("offline dest = %q, %v", b, err)
	}
	t.Log(res2.Describe())
}
