package weights

import (
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestDownloadRejectsCorruptionAndOverwrite(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "qwen.gguf")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("bad checkpoint")) }))
	defer server.Close()
	if err := Download(path, server.URL, "invalid", 100); err == nil {
		t.Fatal("accepted bad checksum")
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 0 {
		t.Fatal(files, err)
	}
	if err := os.WriteFile(path, []byte("existing"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := Download(path, server.URL, "invalid", 100); err == nil {
		t.Fatal("accepted existing path")
	}
	if got, err := os.ReadFile(path); err != nil || string(got) != "existing" {
		t.Fatal(string(got), err)
	}
}

func TestDownloadPublishesOnlyExactBytes(t *testing.T) {
	const data = "example checkpoint"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, data) }))
	defer server.Close()
	path := filepath.Join(t.TempDir(), "model.gguf")
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(data)))
	if err := Download(path, server.URL, digest, int64(len(data)-2)); err == nil {
		t.Fatal("accepted oversized checkpoint")
	}
	if err := Download(path, server.URL, digest, int64(len(data))); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil || string(b) != data {
		t.Fatal(err)
	}
}

// hubFixture lays out a huggingface_hub cache entry for url holding data:
// a content-addressed blob plus a snapshot symlink under refs/main.
func hubFixture(t *testing.T, data string, blob bool) (cache, url, digest string) {
	t.Helper()
	cache = t.TempDir()
	digest = fmt.Sprintf("%x", sha256.Sum256([]byte(data)))
	repo := filepath.Join(cache, "models--org--repo")
	name := digest
	if !blob {
		name = "not-a-digest"
	}
	for _, dir := range []string{"blobs", "refs", "snapshots/abc123/sub"} {
		if err := os.MkdirAll(filepath.Join(repo, dir), 0755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(repo, "blobs", name), []byte(data), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "refs", "main"), []byte("abc123\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join("..", "..", "..", "blobs", name), filepath.Join(repo, "snapshots/abc123/sub/model.gguf")); err != nil {
		t.Fatal(err)
	}
	return cache, "https://huggingface.co/org/repo/resolve/main/sub/model.gguf", digest
}

func TestDownloadReusesHubCache(t *testing.T) {
	for _, blob := range []bool{true, false} {
		const data = "cached checkpoint"
		cache, url, digest := hubFixture(t, data, blob)
		t.Setenv("HF_HUB_CACHE", cache)
		path := filepath.Join(t.TempDir(), "model.gguf")
		// A real download would return other bytes and fail the digest, so
		// success means the cache was used.
		if err := Download(path, url, digest, 100); err != nil {
			t.Fatalf("blob=%v: %v", blob, err)
		}
		if b, err := os.ReadFile(path); err != nil || string(b) != data {
			t.Fatalf("blob=%v: %q %v", blob, b, err)
		}
	}
}

func TestDownloadSkipsMismatchedHubCache(t *testing.T) {
	cache, _, _ := hubFixture(t, "stale checkpoint", false)
	t.Setenv("HF_HUB_CACHE", cache)
	const data = "fresh checkpoint"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, data) }))
	defer server.Close()
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(data)))
	if got := cachedCandidates(cache, "https://huggingface.co/org/repo/resolve/main/sub/model.gguf", digest); len(got) != 2 {
		t.Fatal(got)
	}
	if ok, err := fromCache(filepath.Join(t.TempDir(), "m.gguf"), "https://huggingface.co/org/repo/resolve/main/sub/model.gguf", digest, 100); ok || err != nil {
		t.Fatal("reused a cache file with the wrong digest", err)
	}
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := Download(path, server.URL, digest, 100); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != data {
		t.Fatalf("%q", b)
	}
}

func TestCachedCandidatesRejectsOtherHostsAndTraversal(t *testing.T) {
	for _, u := range []string{
		"https://example.com/org/repo/resolve/main/model.gguf",
		"https://huggingface.co/org/../resolve/main/model.gguf",
		"https://huggingface.co/org/repo/blob/main/model.gguf",
		"https://huggingface.co/a%2Fb/repo/resolve/main/model.gguf",
		"https://huggingface.co/a%5C../repo/resolve/main/model.gguf",
		"https://huggingface.co/org/repo/resolve/main/../model.gguf",
	} {
		if got := cachedCandidates("/cache", u, "d"); got != nil {
			t.Fatal(u, got)
		}
	}
}
