package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/modelfetch/hubtest"
)

// TestFetchFromFakeMirror resolves the pinned HY-MT revision and file through a
// local mirror. The real 1.06 GiB weights are not needed: the test supplies
// its own bytes and digest, while the repo/revision/file wiring stays fixed.
func TestFetchFromFakeMirror(t *testing.T) {
	const data = "fake hy checkpoint"
	hub := hubtest.New(hyRepo, map[string]string{hyFile: data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, "xdg"))
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_CACHE", t.TempDir())
	t.Setenv("HF_HOME", "")
	t.Setenv("HF_HUB_OFFLINE", "")

	dest := filepath.Join(t.TempDir(), "hy.gguf")
	sum := sha256.Sum256([]byte(data))
	res, err := fetchModel(context.Background(), dest, hex.EncodeToString(sum[:]))
	if err != nil {
		t.Fatal(err)
	}
	if res.Repo != hyRepo || res.Revision != hyRevision || res.File != hyFile || res.Endpoint != srv.URL {
		t.Fatalf("result %+v", res)
	}
	if b, err := os.ReadFile(dest); err != nil || string(b) != data {
		t.Fatalf("dest = %q, %v", b, err)
	}
	t.Log(res.Describe())
}
