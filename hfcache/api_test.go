package hfcache_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tingly-dev/tingly-infer/hfcache"
)

const apiSHA = "89abcdef0123456789abcdef0123456789abcdef"

// apiHub is a minimal hub implementing the endpoints the public API needs.
type apiHub struct {
	files    map[string]string
	oid      map[string]string // optional LFS oid override
	notFound atomic.Bool
	hits     atomic.Int32
}

func (h *apiHub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.hits.Add(1)
	p := r.URL.Path
	switch {
	case h.notFound.Load():
		http.NotFound(w, r)
	case strings.HasPrefix(p, "/api/models/org/name/revision/"):
		io.WriteString(w, `{"sha":"`+apiSHA+`"}`)
	case strings.HasPrefix(p, "/api/models/org/name/tree/"):
		var out []map[string]any
		for name, body := range h.files {
			e := map[string]any{"type": "file", "path": name, "size": len(body)}
			if strings.HasSuffix(name, ".safetensors") {
				oid := h.oid[name]
				if oid == "" {
					sum := sha256.Sum256([]byte(body))
					oid = hex.EncodeToString(sum[:])
				}
				e["lfs"] = map[string]any{"oid": oid, "size": len(body)}
			}
			out = append(out, e)
		}
		json.NewEncoder(w).Encode(out)
	case strings.HasPrefix(p, "/org/name/resolve/"+apiSHA+"/"):
		name := strings.TrimPrefix(p, "/org/name/resolve/"+apiSHA+"/")
		body, ok := h.files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		io.WriteString(w, body)
	default:
		http.NotFound(w, r)
	}
}

func newAPIHub(t *testing.T, files map[string]string) (*apiHub, *httptest.Server) {
	t.Helper()
	h := &apiHub{files: files, oid: map[string]string{}}
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return h, srv
}

func apiFiles() map[string]string {
	return map[string]string{
		"config.json":       `{"model_type":"qwen2"}`,
		"tokenizer.json":    `{"model":{}}`,
		"model.safetensors": "weights",
	}
}

// TestPublicAPI exercises only exported names, as an external consumer would.
func TestPublicAPI(t *testing.T) {
	_, srv := newAPIHub(t, apiFiles())
	root := t.TempDir()
	var progress []hfcache.Progress
	r, err := hfcache.New(hfcache.Options{
		Endpoint: srv.URL, CacheDir: root,
		Progress: func(p hfcache.Progress) { progress = append(progress, p) },
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.Resolve(context.Background(), "org/name", "")
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != hfcache.FromDownload || got.Revision != apiSHA {
		t.Fatalf("result %+v", got)
	}
	if _, err := os.Stat(filepath.Join(got.Dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
	if len(progress) != len(apiFiles()) {
		t.Fatalf("progress events = %d", len(progress))
	}
	if _, err := os.Stat(filepath.Join(root, "models--org--name", "refs", "main")); err != nil {
		t.Fatal(err)
	}

	// DownloadFile into a fresh cache returns the snapshot path.
	root2 := t.TempDir()
	r2, err := hfcache.New(hfcache.Options{Endpoint: srv.URL, CacheDir: root2})
	if err != nil {
		t.Fatal(err)
	}
	path, err := r2.DownloadFile(context.Background(), "org/name", "", "tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(path); err != nil || !strings.Contains(string(b), "model") {
		t.Fatalf("DownloadFile = %q, %v", b, err)
	}

	// Download a list, then Resolve completes the same snapshot.
	root3 := t.TempDir()
	r3, err := hfcache.New(hfcache.Options{Endpoint: srv.URL, CacheDir: root3})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r3.Download(context.Background(), "org/name", "main", []string{"config.json"}); err != nil {
		t.Fatal(err)
	}
	got3, err := r3.Resolve(context.Background(), "org/name", "main")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(got3.Dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
}

// TestNestedFilePaths covers repository files below a subdirectory, such as
// the Qwen-Image VAE at VAE/Qwen_Image-VAE.safetensors, and rejects traversal.
func TestNestedFilePaths(t *testing.T) {
	files := apiFiles()
	files["VAE/vae.safetensors"] = "vae-weights"
	_, srv := newAPIHub(t, files)
	root := t.TempDir()
	r, err := hfcache.New(hfcache.Options{Endpoint: srv.URL, CacheDir: root})
	if err != nil {
		t.Fatal(err)
	}
	path, err := r.DownloadFile(context.Background(), "org/name", "", "VAE/vae.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	// Reading through the snapshot symlink proves its relative target is right.
	if b, err := os.ReadFile(path); err != nil || string(b) != "vae-weights" {
		t.Fatalf("nested file = %q, %v", b, err)
	}

	// The same file is a cache hit offline, including for Download lists.
	offline, err := hfcache.New(hfcache.Options{CacheDir: root, Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	got, err := offline.Download(context.Background(), "org/name", "", []string{"VAE/vae.safetensors"})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != hfcache.FromCache {
		t.Fatalf("offline source = %q", got.Source)
	}

	for _, bad := range []string{"../x", "/abs", "VAE/../../x", `VAE\x`, "VAE//x", "VAE/"} {
		if _, err := r.DownloadFile(context.Background(), "org/name", "", bad); !errors.Is(err, hfcache.ErrNotFound) {
			t.Errorf("DownloadFile(%q) error = %v, want ErrNotFound", bad, err)
		}
	}
}

func TestPublicTypedErrors(t *testing.T) {
	_, srv := newAPIHub(t, apiFiles())
	offline, err := hfcache.New(hfcache.Options{CacheDir: t.TempDir(), Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := offline.Resolve(context.Background(), "org/name", ""); !errors.Is(err, hfcache.ErrOffline) {
		t.Errorf("offline error = %v", err)
	}

	h, srv2 := newAPIHub(t, apiFiles())
	h.notFound.Store(true)
	r, err := hfcache.New(hfcache.Options{Endpoint: srv2.URL, CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	_, err = r.Resolve(context.Background(), "org/name", "")
	if !errors.Is(err, hfcache.ErrNotFound) {
		t.Errorf("404 error = %v", err)
	}
	var he *hfcache.HTTPError
	if !errors.As(err, &he) || he.Code != http.StatusNotFound {
		t.Errorf("404 is not an HTTPError: %#v", he)
	}

	h3, srv3 := newAPIHub(t, apiFiles())
	h3.oid["model.safetensors"] = strings.Repeat("0", 64)
	r3, err := hfcache.New(hfcache.Options{Endpoint: srv3.URL, CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r3.Resolve(context.Background(), "org/name", ""); !errors.Is(err, hfcache.ErrDigestMismatch) {
		t.Errorf("digest error = %v", err)
	}

	// A requested file absent from the tree is not found.
	r4, err := hfcache.New(hfcache.Options{Endpoint: srv.URL, CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r4.DownloadFile(context.Background(), "org/name", "", "README.md"); !errors.Is(err, hfcache.ErrNotFound) {
		t.Errorf("missing file error = %v", err)
	}
}

// Example shows mirror configuration and a resolve through the public API.
func Example() {
	files := map[string]string{"config.json": "{}", "model.safetensors": "w"}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/org/name/revision/"):
			fmt.Fprintf(w, `{"sha":%q}`, apiSHA)
		case strings.HasPrefix(r.URL.Path, "/api/models/org/name/tree/"):
			fmt.Fprint(w, `[{"type":"file","path":"config.json","size":2},{"type":"file","path":"model.safetensors","size":1,"lfs":{"oid":"`+
				digest("w")+`","size":1}}]`)
		default:
			name := filepath.Base(r.URL.Path)
			if body, ok := files[name]; ok {
				io.WriteString(w, body)
				return
			}
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	cache, err := os.MkdirTemp("", "hfcache-example-")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	defer os.RemoveAll(cache)
	r, err := hfcache.New(hfcache.Options{
		Endpoint: srv.URL, // HF_ENDPOINT does the same for the CLI.
		CacheDir: cache,
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	got, err := r.Resolve(context.Background(), "org/name", "main")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(got.Source)
	// Output: download
}

func digest(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

// TestOnBytesProgress proves byte-level progress is delivered for a large
// single file, including the final offset and expected total.
func TestOnBytesProgress(t *testing.T) {
	body := strings.Repeat("x", 3<<20)
	_, srv := newAPIHub(t, map[string]string{
		"config.json":       `{"model_type":"qwen2"}`,
		"model.safetensors": body,
	})
	var mu sync.Mutex
	var updates []hfcache.ByteProgress
	r, err := hfcache.New(hfcache.Options{
		CacheDir: t.TempDir(), Endpoint: srv.URL,
		OnBytes: func(p hfcache.ByteProgress) {
			mu.Lock()
			updates = append(updates, p)
			mu.Unlock()
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Download(context.Background(), "org/name", "main", []string{"model.safetensors"}); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(updates) < 2 {
		t.Fatalf("got %d OnBytes update(s), want at least 2", len(updates))
	}
	var prev int64 = -1
	for _, p := range updates {
		if p.Path != "model.safetensors" {
			t.Fatalf("path = %q", p.Path)
		}
		if p.Total != int64(len(body)) {
			t.Fatalf("total = %d, want %d", p.Total, len(body))
		}
		if p.Have <= prev {
			t.Fatalf("updates not increasing: %d after %d", p.Have, prev)
		}
		prev = p.Have
	}
	if last := updates[len(updates)-1]; last.Have != int64(len(body)) {
		t.Fatalf("final Have = %d, want %d", last.Have, len(body))
	}
}
