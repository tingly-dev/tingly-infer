package hfcache

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testSHA = "0123456789abcdef0123456789abcdef01234567"

type fakeHub struct {
	t            *testing.T
	mu           sync.Mutex
	sha          string
	files        map[string]string
	sizes        map[string]int64
	oids         map[string]string
	requests     int
	resolvePaths []string
	page2        bool // serve the tree in two pages
	canonical    bool // pagination Link points at huggingface.co
	noLFS        bool // omit LFS metadata, like some mirrors
	lastTreeHits int
}

func newFakeHub(t *testing.T, files map[string]string) *fakeHub {
	return &fakeHub{t: t, sha: testSHA, files: files, sizes: map[string]int64{}, oids: map[string]string{}}
}

func (f *fakeHub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	f.requests++
	f.mu.Unlock()
	p := r.URL.Path
	switch {
	case strings.HasPrefix(p, "/api/models/org/name/revision/"):
		json.NewEncoder(w).Encode(map[string]string{"sha": f.sha})
	case strings.HasPrefix(p, "/api/models/org/name/tree/"):
		f.mu.Lock()
		f.lastTreeHits++
		f.mu.Unlock()
		if f.page2 && r.URL.Query().Get("page") == "" {
			host := "http://" + r.Host
			if f.canonical {
				host = "https://huggingface.co"
			}
			w.Header().Set("Link", fmt.Sprintf(`<%s/api/models/org/name/tree/%s?page=2>; rel="next"`, host, f.sha))
			f.writeTree(w, []string{"config.json"})
			return
		}
		names := make([]string, 0, len(f.files))
		for name := range f.files {
			if f.page2 && name == "config.json" {
				continue
			}
			names = append(names, name)
		}
		f.writeTree(w, names)
	case strings.HasPrefix(p, "/org/name/resolve/"+f.sha+"/"):
		name := strings.TrimPrefix(p, "/org/name/resolve/"+f.sha+"/")
		f.mu.Lock()
		f.resolvePaths = append(f.resolvePaths, name)
		f.mu.Unlock()
		body, ok := f.files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write([]byte(body))
	default:
		http.NotFound(w, r)
	}
}

func (f *fakeHub) writeTree(w http.ResponseWriter, names []string) {
	var entries []map[string]any
	for _, name := range names {
		body := f.files[name]
		size := int64(len(body))
		if v, ok := f.sizes[name]; ok {
			size = v
		}
		e := map[string]any{"type": "file", "path": name, "size": size}
		if strings.HasSuffix(name, ".safetensors") && !f.noLFS {
			oid := f.oids[name]
			if oid == "" {
				sum := sha256.Sum256([]byte(body))
				oid = hex.EncodeToString(sum[:])
			}
			e["lfs"] = map[string]any{"oid": oid, "size": size}
		}
		entries = append(entries, e)
	}
	json.NewEncoder(w).Encode(entries)
}

func startHub(t *testing.T, h *fakeHub) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return srv
}

func writeModelDir(t *testing.T, dir string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{"config.json": `{}`, "model.safetensors": "w"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestResolveDirectory(t *testing.T) {
	dir := t.TempDir()
	writeModelDir(t, dir)
	got, err := Resolve(context.Background(), dir, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDirectory || got.Dir != dir || got.Bytes != 0 {
		t.Fatalf("got %+v", got)
	}
	missing := filepath.Join(t.TempDir(), "absent")
	if _, err := Resolve(context.Background(), missing, Options{}); err == nil || !strings.Contains(err.Error(), "does not exist") {
		t.Fatalf("missing dir error = %v", err)
	}
}

func TestResolveRevisionDoesNotFallBack(t *testing.T) {
	root := t.TempDir()
	writeModelDir(t, filepath.Join(root, "models--org--name", "snapshots", testSHA))
	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Offline: true, Revision: "v1"})
	if err == nil || !strings.Contains(err.Error(), "downloads are disabled") {
		t.Fatalf("revision v1 reused another snapshot: %v", err)
	}
}

func TestResolveCacheFirst(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "models--org--name", "snapshots", testSHA)
	writeModelDir(t, dir)
	// A server that must not be contacted.
	srv := startHub(t, newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"}))
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL, Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromCache || got.Dir != dir || got.Revision != testSHA {
		t.Fatalf("got %+v", got)
	}
}

func TestResolveRootsOrder(t *testing.T) {
	a := t.TempDir()
	hfHome := t.TempDir()
	b := filepath.Join(hfHome, "hub")
	writeModelDir(t, filepath.Join(a, "models--org--name", "snapshots", testSHA))
	writeModelDir(t, filepath.Join(b, "models--org--name", "snapshots", testSHA))
	t.Setenv("HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("HF_HUB_CACHE", a)
	t.Setenv("HF_HOME", hfHome)
	got, err := Resolve(context.Background(), "org/name", Options{Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(got.Dir, a+string(os.PathSeparator)) {
		t.Fatalf("resolved %s, want under %s", got.Dir, a)
	}
	// With the first root empty, the second root (HF_HOME/hub) is searched.
	if err := os.RemoveAll(filepath.Join(a, "models--org--name")); err != nil {
		t.Fatal(err)
	}
	got, err = Resolve(context.Background(), "org/name", Options{Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(got.Dir, b+string(os.PathSeparator)) {
		t.Fatalf("resolved %s, want under %s", got.Dir, b)
	}
}

func TestResolveDownloadAndCacheHit(t *testing.T) {
	files := map[string]string{
		"config.json":                  `{"model_type":"qwen2"}`,
		"tokenizer.json":               `{"model":{}}`,
		"chat_template.jinja":          "{{ messages }}",
		"model.safetensors":            "weights",
		"model.safetensors.index.json": `{"weight_map":{"w":"model.safetensors"}}`,
	}
	h := newFakeHub(t, files)
	srv := startHub(t, h)
	root := t.TempDir()
	var progress []Progress
	got, err := Resolve(context.Background(), "org/name", Options{
		CacheDir: root, Endpoint: srv.URL,
		Progress: func(p Progress) { progress = append(progress, p) },
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDownload || got.Revision != testSHA || got.Root != root {
		t.Fatalf("got %+v", got)
	}
	wantBytes := int64(len(files["config.json"]) + len(files["tokenizer.json"]) + len(files["chat_template.jinja"]) + len(files["model.safetensors"]) + len(files["model.safetensors.index.json"]))
	if got.Bytes != wantBytes {
		t.Fatalf("downloaded %d bytes, want %d", got.Bytes, wantBytes)
	}
	if got.Verified != 1 || got.SizeOnly != 4 {
		t.Fatalf("verified %d size-only %d, want 1/4", got.Verified, got.SizeOnly)
	}
	if len(progress) != len(files) || progress[len(progress)-1].TotalBytes != wantBytes {
		t.Fatalf("progress %+v", progress)
	}
	for name := range files {
		b, err := os.ReadFile(filepath.Join(got.Dir, name))
		if err != nil || string(b) != files[name] {
			t.Fatalf("%s: %q, %v", name, b, err)
		}
	}
	ref, err := os.ReadFile(filepath.Join(root, "models--org--name", "refs", "main"))
	if err != nil || strings.TrimSpace(string(ref)) != testSHA {
		t.Fatalf("refs/main = %q, %v", ref, err)
	}
	if _, err := os.Stat(got.Dir + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("temp snapshot left behind: %v", err)
	}

	// Second run is a cache hit and does not touch the network.
	before := h.requests
	got2, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if got2.Source != FromCache || got2.Bytes != 0 || h.requests != before {
		t.Fatalf("second run: %+v, requests %d -> %d", got2, before, h.requests)
	}
}

func TestResolvePagination(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	h.page2 = true
	srv := startHub(t, h)
	root := t.TempDir()
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if h.lastTreeHits != 2 {
		t.Fatalf("tree pages %d, want 2", h.lastTreeHits)
	}
	if _, err := os.Stat(filepath.Join(got.Dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
}

func TestResolveOffline(t *testing.T) {
	root := t.TempDir()
	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Offline: true})
	if err == nil || !strings.Contains(err.Error(), "downloads are disabled") {
		t.Fatalf("offline error = %v", err)
	}
	if !errors.Is(err, ErrOffline) {
		t.Errorf("offline error does not wrap ErrOffline: %v", err)
	}
	t.Setenv("HF_HUB_OFFLINE", "1")
	_, err = Resolve(context.Background(), "org/name", Options{CacheDir: root})
	if err == nil || !strings.Contains(err.Error(), "HF_HUB_OFFLINE") {
		t.Fatalf("env offline error = %v", err)
	}
}

func TestResolveSHA256Mismatch(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	h.oids["model.safetensors"] = strings.Repeat("0", 64)
	srv := startHub(t, h)
	root := t.TempDir()
	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("sha mismatch error = %v", err)
	}
	if !errors.Is(err, ErrDigestMismatch) {
		t.Errorf("sha mismatch does not wrap ErrDigestMismatch: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "models--org--name", "snapshots", testSHA)); !os.IsNotExist(err) {
		t.Fatalf("snapshot written despite bad sha: %v", err)
	}
}

func TestResolveSizeMismatch(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	h.sizes["config.json"] = 99
	srv := startHub(t, h)
	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "got 2 of 99") {
		t.Fatalf("size mismatch error = %v", err)
	}
	if !errors.Is(err, ErrSizeMismatch) {
		t.Errorf("size mismatch does not wrap ErrSizeMismatch: %v", err)
	}
}

func TestResolveIgnoresEscapingTreeEntries(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	// Inject entries that must never be fetched or written.
	h.files["../evil"] = "x"
	srv := startHub(t, h)
	root := t.TempDir()
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	snapshots := filepath.Join(root, "models--org--name", "snapshots")
	for _, p := range []string{filepath.Join(snapshots, "evil"), filepath.Join(root, "evil")} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatalf("escaping entry was written to %s: %v", p, err)
		}
	}
	for _, p := range h.resolvePaths {
		if strings.Contains(p, "..") {
			t.Fatalf("resolver fetched escaping path %q", p)
		}
	}
	if strings.Contains(got.Dir, "..") {
		t.Fatalf("resolved dir %s", got.Dir)
	}
}

func TestResolveRejectsNonModelWeights(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "weights.safetensors": "w"})
	srv := startHub(t, h)
	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "model*.safetensors") {
		t.Fatalf("non-model weights error = %v", err)
	}
}

func TestResolveRevisionBranch(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	srv := startHub(t, h)
	root := t.TempDir()
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL, Revision: "v1"})
	if err != nil {
		t.Fatal(err)
	}
	if got.Revision != testSHA {
		t.Fatalf("revision %q", got.Revision)
	}
	b, err := os.ReadFile(filepath.Join(root, "models--org--name", "refs", "v1"))
	if err != nil || strings.TrimSpace(string(b)) != testSHA {
		t.Fatalf("refs/v1 = %q, %v", b, err)
	}
	if _, err := os.Stat(filepath.Join(root, "models--org--name", "refs", "main")); !os.IsNotExist(err) {
		t.Fatalf("a non-main revision wrote refs/main: %v", err)
	}
}

func TestResolveInvalidRevision(t *testing.T) {
	root := t.TempDir()
	for _, rev := range []string{"..", "feature/x", `a\b`, "bad\x00rev"} {
		if _, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Offline: true, Revision: rev}); err == nil || !strings.Contains(err.Error(), "invalid revision") {
			t.Errorf("revision %q error = %v", rev, err)
		}
	}
}

func TestDedupeDoesNotMutate(t *testing.T) {
	in := []string{"/a", "/a", "/b"}
	got := dedupe(in)
	if strings.Join(got, ",") != "/a,/b" {
		t.Fatalf("dedupe = %v", got)
	}
	if strings.Join(in, ",") != "/a,/a,/b" {
		t.Fatalf("dedupe mutated its input: %v", in)
	}
}

func TestResolveBadSpec(t *testing.T) {
	for _, spec := range []string{"", "no-slash", "org/name/extra", "org/../x", "org/na me"} {
		if _, err := Resolve(context.Background(), spec, Options{CacheDir: t.TempDir()}); err == nil {
			t.Errorf("%q was accepted", spec)
		}
	}
}

func TestDefaultCacheDirsEnv(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("HF_HUB_CACHE", "/cache/hub")
	t.Setenv("HF_HOME", "/home/hf")
	t.Setenv("XDG_CACHE_HOME", "/cache/xdg")
	got := DefaultCacheDirs()
	want := []string{"/cache/hub", "/home/hf/hub", "/cache/xdg/huggingface/hub", filepath.Join(home, ".cache", "huggingface", "hub")}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("DefaultCacheDirs() = %v, want %v", got, want)
	}
}

func TestUsableRequiresAllIndexShards(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0o644)
	os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(`{"weight_map":{"a":"model-1.safetensors","b":"model-2.safetensors"}}`), 0o644)
	os.WriteFile(filepath.Join(dir, "model-1.safetensors"), []byte("1"), 0o644)
	if usable(dir) {
		t.Fatal("incomplete shard set is usable")
	}
	os.WriteFile(filepath.Join(dir, "model-2.safetensors"), []byte("2"), 0o644)
	if !usable(dir) {
		t.Fatal("complete shard set is not usable")
	}
}

func TestHTTP502Context(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusBadGateway)
		io.WriteString(w, "bad gateway from proxy")
	}))
	t.Cleanup(srv.Close)
	t.Setenv("HTTP_PROXY", "")
	t.Setenv("http_proxy", "")
	t.Setenv("ALL_PROXY", "")
	t.Setenv("all_proxy", "")
	t.Setenv("HTTPS_PROXY", "http://user:secret@proxy.example:8080")

	ep, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	ep.User = url.UserPassword("bob", "hunter2")
	_, err = Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: ep.String()})
	if err == nil {
		t.Fatal("502 was accepted")
	}
	msg := err.Error()
	for _, want := range []string{
		srv.URL + "/api/models/org/name/revision/main",
		"host=127.0.0.1",
		"HTTP 502 Bad Gateway",
		"bad gateway from proxy",
		"after ",
		"endpoint=" + srv.URL,
		"proxy=HTTPS_PROXY=http://proxy.example:8080",
		"hf-mirror.com",
		"3 attempts",
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("error lacks %q:\n%s", want, msg)
		}
	}
	if strings.Contains(msg, "secret") || strings.Contains(msg, "hunter2") {
		t.Errorf("credentials leaked:\n%s", msg)
	}
	if hits.Load() != 3 {
		t.Errorf("revision hits = %d, want 3 attempts", hits.Load())
	}
	var he *HTTPError
	if !errors.As(err, &he) || he.Code != http.StatusBadGateway {
		t.Errorf("error is not an HTTPError with code 502: %#v", he)
	}
}

func TestRetry429ThenOK(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	var revHits atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/org/name/revision/", func(w http.ResponseWriter, r *http.Request) {
		if revHits.Add(1) == 1 {
			w.WriteHeader(http.StatusTooManyRequests)
			io.WriteString(w, "retry later")
			return
		}
		hub.ServeHTTP(w, r)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDownload || revHits.Load() != 2 {
		t.Fatalf("source %s, revision hits %d", got.Source, revHits.Load())
	}
}

func TestRedirectToOtherHost(t *testing.T) {
	var blobHits atomic.Int32
	blob := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		blobHits.Add(1)
		io.WriteString(w, "weights")
	}))
	t.Cleanup(blob.Close)

	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	mux := http.NewServeMux()
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/model.safetensors", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, blob.URL+"/blob", http.StatusTemporaryRedirect)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(got.Dir, "model.safetensors"))
	if err != nil || string(b) != "weights" {
		t.Fatalf("redirected content %q, %v", b, err)
	}
	if blobHits.Load() != 1 {
		t.Fatalf("blob hits = %d", blobHits.Load())
	}
}

func TestHFEndpointMirrorPagination(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	hub.page2, hub.canonical = true, true
	srv := startHub(t, hub)
	t.Setenv("HF_ENDPOINT", srv.URL)

	// Options.Endpoint is empty: HF_ENDPOINT must apply to metadata, links and
	// downloads. The canonical huggingface.co Link is rewritten to the mirror.
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if hub.lastTreeHits != 2 || got.Source != FromDownload {
		t.Fatalf("tree pages %d, source %s", hub.lastTreeHits, got.Source)
	}
	if _, err := os.Stat(filepath.Join(got.Dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
}

func TestRewriteURL(t *testing.T) {
	ep, _ := url.Parse("https://hf-mirror.com/hf")
	cases := map[string]string{
		"https://huggingface.co/api/models/x":         "https://hf-mirror.com/hf/api/models/x",
		"http://www.huggingface.co/a?b=1":             "https://hf-mirror.com/hf/a?b=1",
		"https://hf-mirror.com/hf/api/models/x":       "https://hf-mirror.com/hf/api/models/x",
		"https://hf-mirror.com/api/models/x":          "https://hf-mirror.com/hf/api/models/x",
		"https://cdn-lfs.huggingface.co/blob":         "https://cdn-lfs.huggingface.co/blob",
		"https://huggingface.co.evil.example/api":     "https://huggingface.co.evil.example/api",
		"https://hf-mirror.com/hf-other/api/models/x": "https://hf-mirror.com/hf/hf-other/api/models/x",
	}
	for in, want := range cases {
		u, err := url.Parse(in)
		if err != nil {
			t.Fatal(err)
		}
		got, _ := rewriteURL(u, ep)
		if got.String() != want {
			t.Errorf("rewriteURL(%s) = %s, want %s", in, got, want)
		}
	}
}

func TestEscapePathName(t *testing.T) {
	cases := map[string]string{
		"weights.gguf":        "weights.gguf",
		"VAE/vae.safetensors": "VAE-1vae.safetensors",
		"a-b":                 "a-0b",
		"a--b":                "a-0-0b",
		"a/-/b":               "a-1-0-1b",
		"a/b--c":              "a-1b-0-0c",
		"a--b/c":              "a-0-0b-1c",
	}
	seen := map[string]string{}
	for in, want := range cases {
		got := escapePathName(in)
		if got != want {
			t.Errorf("escapePathName(%q) = %q, want %q", in, got, want)
		}
		if prev, ok := seen[got]; ok {
			t.Errorf("%q and %q both escape to %q", prev, in, got)
		}
		seen[got] = in
	}
}

func TestRedirectTo(t *testing.T) {
	parse := func(s string) *url.URL {
		u, err := url.Parse(s)
		if err != nil {
			t.Fatal(err)
		}
		return u
	}
	ep := parse("https://hf-mirror.com")
	hf := parse("https://huggingface.co/org/name/resolve/x")
	mirror := parse("https://hf-mirror.com/org/name/resolve/x")

	// The mirror redirects to upstream at the same path. Rewriting it back
	// would loop, so the upstream target is followed.
	if got, changed := redirectTo(hf, mirror, ep); changed || got.String() != hf.String() {
		t.Errorf("redirectTo(upstream, mirror) = %s, %v; want the upstream target", got, changed)
	}
	// A redirect to a different path is still moved onto the mirror.
	got, changed := redirectTo(hf, parse("https://hf-mirror.com/other"), ep)
	if !changed || got.Host != "hf-mirror.com" || got.Path != hf.Path {
		t.Errorf("redirectTo(other path) = %s, %v", got, changed)
	}
	// A path-prefixed mirror gets the prefix.
	prefixed := parse("https://mirror.example/hf")
	got, changed = redirectTo(hf, parse("https://mirror.example/hf/other"), prefixed)
	if !changed || got.Path != "/hf/org/name/resolve/x" {
		t.Errorf("redirectTo(prefixed) = %s, %v", got, changed)
	}
	// A same-host redirect that drops the path prefix rewrites back to prev,
	// which the caller reports as a self-redirect instead of following it.
	prev := parse("https://mirror.example/hf/org/name/resolve/x")
	if got, changed := redirectTo(parse("https://mirror.example/org/name/resolve/x"), prev, prefixed); !changed || got.String() != prev.String() {
		t.Errorf("redirectTo(prefix drop) = %s, %v; want the prefixed URL", got, changed)
	}
	// CDN hosts keep their own host.
	cdn := parse("https://cas-bridge.xethub.hf.co/blob")
	if got, changed := redirectTo(cdn, mirror, ep); changed || got.String() != cdn.String() {
		t.Errorf("redirectTo(cdn) = %s, %v", got, changed)
	}
}

func TestProxyRedaction(t *testing.T) {
	got := redactProxy("http://user:secret@proxy.example:8080")
	if got != "http://proxy.example:8080" || strings.Contains(got, "secret") {
		t.Fatalf("redactProxy = %q", got)
	}
	if got := redactProxy("user:secret@proxy.example:8080"); strings.Contains(got, "secret") {
		t.Fatalf("schemeless proxy leaked credentials: %q", got)
	}
}

func TestNetworkErrorContext(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	ln.Close()
	endpoint := "http://" + addr
	if _, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: endpoint}); err == nil {
		t.Fatal("closed port was reachable")
	} else {
		msg := err.Error()
		for _, want := range []string{endpoint + "/api/models/org/name/revision/main", "host=" + addr, "3 attempts", "endpoint=" + endpoint, "hint:"} {
			if !strings.Contains(msg, want) {
				t.Errorf("network error lacks %q:\n%s", want, msg)
			}
		}
	}
}

func TestPartialStateCleanup(t *testing.T) {
	root := t.TempDir()
	snapshots := filepath.Join(root, "models--org--name", "snapshots")
	incomplete := filepath.Join(snapshots, testSHA)
	if err := os.MkdirAll(incomplete, 0o755); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(incomplete, "config.json"), []byte("stale"), 0o644)
	stale := filepath.Join(snapshots, testSHA+".tmp-stale")
	os.MkdirAll(stale, 0o755)
	os.WriteFile(filepath.Join(stale, "junk"), []byte("x"), 0o644)
	old := time.Now().Add(-2 * time.Hour)
	os.Chtimes(filepath.Join(stale, "junk"), old, old)
	os.Chtimes(stale, old, old)

	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	srv := startHub(t, hub)
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDownload || !usable(got.Dir) {
		t.Fatalf("got %+v", got)
	}
	if _, err := os.Stat(stale); !os.IsNotExist(err) {
		t.Fatalf("stale temp remains: %v", err)
	}
	entries, _ := os.ReadDir(snapshots)
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp-") {
			t.Errorf("temporary snapshot left behind: %s", e.Name())
		}
	}
}

func TestRedirectLoopFailsFast(t *testing.T) {
	files := map[string]string{"config.json": "{}", "model.safetensors": "w"}
	hub := newFakeHub(t, files)
	var resolveHits atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("/org/name/resolve/", func(w http.ResponseWriter, r *http.Request) {
		resolveHits.Add(1)
		// A redirect to the same URL is a loop and must not be retried.
		http.Redirect(w, r, r.URL.String(), http.StatusFound)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "redirect loop") {
		t.Fatalf("redirect error = %v", err)
	}
	if !errors.Is(err, errRedirectLoop) {
		t.Errorf("error does not wrap errRedirectLoop: %v", err)
	}
	// Concurrent file downloads may both reach the looping endpoint before the
	// first failure cancels the other, but a loop is never retried per file.
	if n := int(resolveHits.Load()); n < 1 || n > len(files) {
		t.Errorf("resolve attempts = %d, want 1 per file at most", n)
	}
}

func TestEndpointValidation(t *testing.T) {
	if _, err := endpointFrom(Options{Endpoint: "https://mirror.example/hf?x=1"}); err == nil || !strings.Contains(err.Error(), "query") {
		t.Fatalf("endpoint query error = %v", err)
	}
	// A path prefix is a first-class mirror layout, not an error.
	ep, err := endpointFrom(Options{Endpoint: "https://mirror.example/hf/"})
	if err != nil {
		t.Fatalf("endpoint path prefix rejected: %v", err)
	}
	if ep.Path != "/hf" {
		t.Fatalf("endpoint path = %q, want /hf", ep.Path)
	}
	// A malformed endpoint must not prevent a local directory from resolving.
	dir := t.TempDir()
	writeModelDir(t, dir)
	r, err := New(Options{Endpoint: "https://mirror.example/hf?x=1"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resolve(context.Background(), dir, ""); err != nil {
		t.Fatalf("local directory with a bad endpoint: %v", err)
	}
}

func TestMetadataBodyRetry(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	var revHits atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/org/name/revision/", func(w http.ResponseWriter, r *http.Request) {
		if revHits.Add(1) != 1 {
			hub.ServeHTTP(w, r)
			return
		}
		hj, ok := w.(http.Hijacker)
		if !ok {
			t.Error("response is not hijackable")
			return
		}
		conn, buf, err := hj.Hijack()
		if err != nil {
			t.Error(err)
			return
		}
		// Promise 100 bytes, send a prefix, then drop the connection.
		buf.WriteString("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"sha\":\"")
		buf.Flush()
		conn.Close()
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDownload || revHits.Load() != 2 {
		t.Fatalf("source %s, revision hits %d", got.Source, revHits.Load())
	}
}

func TestTokenAndHeaders(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	var auth, ua, clientInfo string
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/org/name/revision/", func(w http.ResponseWriter, r *http.Request) {
		auth, ua, clientInfo = r.Header.Get("Authorization"), r.Header.Get("User-Agent"), r.Header.Get("X-Client-Info")
		hub.ServeHTTP(w, r)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	t.Setenv("HF_TOKEN", "tok-123")
	t.Setenv("HF_TOKEN_PATH", "")
	if _, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL}); err != nil {
		t.Fatal(err)
	}
	if auth != "Bearer tok-123" {
		t.Errorf("Authorization = %q", auth)
	}
	if !strings.HasPrefix(ua, "huggingface_hub/") {
		t.Errorf("User-Agent = %q", ua)
	}
	if !strings.HasPrefix(clientInfo, "huggingface_hub/") {
		t.Errorf("X-Client-Info = %q", clientInfo)
	}
}

func TestTokenFile(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	var auth string
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/org/name/revision/", func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		hub.ServeHTTP(w, r)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	tokenPath := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(tokenPath, []byte("file-token\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HF_TOKEN", "")
	t.Setenv("HF_TOKEN_PATH", tokenPath)
	if _, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL}); err != nil {
		t.Fatal(err)
	}
	if auth != "Bearer file-token" {
		t.Fatalf("Authorization = %q", auth)
	}
}

func TestOfficialBlobLayoutAndResume(t *testing.T) {
	const content = "0123456789"
	sum := sha256.Sum256([]byte(content))
	oid := hex.EncodeToString(sum[:])
	root := t.TempDir()
	blobs := filepath.Join(root, "models--org--name", "blobs")
	if err := os.MkdirAll(blobs, 0o755); err != nil {
		t.Fatal(err)
	}
	// Always create a fresh temp root for the partial blob: the global t.TempDir
	// above is the cache root.
	if err := os.WriteFile(filepath.Join(blobs, oid+".incomplete"), []byte(content[:4]), 0o644); err != nil {
		t.Fatal(err)
	}

	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": content})
	var rangeHits, fullHits atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/model.safetensors", func(w http.ResponseWriter, r *http.Request) {
		if rg := r.Header.Get("Range"); rg != "" {
			rangeHits.Add(1)
			w.Header().Set("Content-Range", fmt.Sprintf("bytes 4-%d/%d", len(content)-1, len(content)))
			w.WriteHeader(http.StatusPartialContent)
			io.WriteString(w, content[4:])
			return
		}
		fullHits.Add(1)
		io.WriteString(w, content)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if rangeHits.Load() != 1 || fullHits.Load() != 0 {
		t.Fatalf("range %d full %d, want a resumed download", rangeHits.Load(), fullHits.Load())
	}
	wantBytes := int64(len(content)-4) + int64(len("{}"))
	if got.Bytes != wantBytes {
		t.Fatalf("downloaded %d bytes, want %d", got.Bytes, wantBytes)
	}
	b, err := os.ReadFile(filepath.Join(got.Dir, "model.safetensors"))
	if err != nil || string(b) != content {
		t.Fatalf("content %q, %v", b, err)
	}
	target, err := os.Readlink(filepath.Join(got.Dir, "model.safetensors"))
	if err != nil || target != filepath.Join("..", "..", "blobs", oid) {
		t.Fatalf("snapshot link %q, %v", target, err)
	}
	if fileSize(filepath.Join(blobs, oid)) != int64(len(content)) {
		t.Fatal("LFS blob was not installed under its oid")
	}
	if got.Verified != 1 {
		t.Fatalf("verified %d files, want 1", got.Verified)
	}
}

func TestLockContention(t *testing.T) {
	const content = "weights"
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": content})
	var fullHits atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/model.safetensors", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") == "" {
			fullHits.Add(1)
			time.Sleep(300 * time.Millisecond)
		}
		hub.ServeHTTP(w, r)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	root := t.TempDir()
	var wg sync.WaitGroup
	errs := make([]error, 2)
	for i := range errs {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, errs[i] = Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
		}(i)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("resolver %d: %v", i, err)
		}
	}
	if fullHits.Load() != 1 {
		t.Fatalf("full shard downloads = %d, want 1 under the per-file lock", fullHits.Load())
	}
}

func TestRetryAfter(t *testing.T) {
	r := &http.Response{Header: http.Header{}}
	r.Header.Set("Retry-After", "1")
	if d, ok := retryAfter(r); !ok || d != time.Second {
		t.Errorf("seconds: %v %v", d, ok)
	}
	r.Header.Set("Retry-After", "120")
	if d, _ := retryAfter(r); d != time.Minute {
		t.Errorf("cap: %v", d)
	}
	r.Header.Set("Retry-After", time.Now().Add(2*time.Second).UTC().Format(http.TimeFormat))
	if d, ok := retryAfter(r); !ok || d < time.Second || d > 3*time.Second {
		t.Errorf("date: %v %v", d, ok)
	}
	r.Header.Set("Retry-After", "later")
	if _, ok := retryAfter(r); ok {
		t.Error("invalid Retry-After accepted")
	}
}

func TestMirrorPathPrefixMissingLFSAndNoRange(t *testing.T) {
	const content = "0123456789"
	files := map[string]string{
		"config.json":       `{"model_type":"qwen2"}`,
		"model.safetensors": content,
		"added_tokens.json": "",
	}
	hub := newFakeHub(t, files)
	hub.noLFS = true
	hub.sizes["model.safetensors"] = 0 // size must come from the response

	var rangeHits, fullHits atomic.Int32
	var ua, acceptEncoding, cookie string
	mux := http.NewServeMux()
	mux.HandleFunc("/mirror/org/name/resolve/"+testSHA+"/model.safetensors", func(w http.ResponseWriter, r *http.Request) {
		ua, acceptEncoding, cookie = r.Header.Get("User-Agent"), r.Header.Get("Accept-Encoding"), r.Header.Get("Cookie")
		if r.Header.Get("Range") != "" {
			rangeHits.Add(1)
		} else {
			fullHits.Add(1)
		}
		// A mirror without Range support ignores Range and returns the whole
		// file, with ETag/size headers instead of LFS tree metadata.
		w.Header().Set("ETag", `"etag-0123"`)
		w.Header().Set("X-Linked-Size", strconv.Itoa(len(content)))
		io.WriteString(w, content)
	})
	mux.Handle("/mirror/", http.StripPrefix("/mirror", hub))
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	root := t.TempDir()
	blobs := filepath.Join(root, "models--org--name", "blobs")
	if err := os.MkdirAll(blobs, 0o755); err != nil {
		t.Fatal(err)
	}
	// A partial from the same revision, but the server cannot resume.
	if err := os.WriteFile(filepath.Join(blobs, "model.safetensors."+testSHA+".incomplete"), []byte(content[:4]), 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := New(Options{Endpoint: srv.URL + "/mirror/", CacheDir: root})
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.Resolve(context.Background(), "org/name", "")
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDownload {
		t.Fatalf("source = %s", got.Source)
	}
	if rangeHits.Load() != 1 || fullHits.Load() != 0 {
		t.Fatalf("range %d full %d, want one Range request", rangeHits.Load(), fullHits.Load())
	}
	b, err := os.ReadFile(filepath.Join(got.Dir, "model.safetensors"))
	if err != nil || string(b) != content {
		t.Fatalf("content %q, %v", b, err)
	}
	if fi, err := os.Stat(filepath.Join(got.Dir, "added_tokens.json")); err != nil || fi.Size() != 0 {
		t.Fatalf("zero-byte file: %v, %v", fi, err)
	}
	if !strings.HasPrefix(ua, "huggingface_hub/") {
		t.Errorf("User-Agent = %q", ua)
	}
	if acceptEncoding != "identity" {
		t.Errorf("Accept-Encoding = %q, want identity", acceptEncoding)
	}
	if cookie != "" {
		t.Errorf("request carried a cookie: %q", cookie)
	}
}

type testLogger struct{ b *strings.Builder }

func (l testLogger) Printf(format string, args ...any) { fmt.Fprintf(l.b, format+"\n", args...) }

func TestMirrorRedirectToUpstreamRewritten(t *testing.T) {
	const content = "weights"
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": content})
	var redirects atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("/upstream/org/name/resolve/"+testSHA+"/model.safetensors", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, content)
	})
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/model.safetensors", func(w http.ResponseWriter, r *http.Request) {
		redirects.Add(1)
		http.Redirect(w, r, "https://huggingface.co/upstream"+r.URL.Path, http.StatusFound)
	})
	mux.Handle("/", hub)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	var logs strings.Builder
	r, err := New(Options{Endpoint: srv.URL, CacheDir: t.TempDir(), Logger: testLogger{&logs}})
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.Resolve(context.Background(), "org/name", "")
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(got.Dir, "model.safetensors"))
	if err != nil || string(b) != content {
		t.Fatalf("content %q, %v", b, err)
	}
	if redirects.Load() != 1 {
		t.Fatalf("redirects = %d", redirects.Load())
	}
	if !strings.Contains(logs.String(), "mirror rewrite") {
		t.Fatalf("mirror rewrite was not logged: %s", logs.String())
	}
}

func TestNonLFSResumeIsRevisionScoped(t *testing.T) {
	const content = "weights"
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": content})
	hub.noLFS = true
	srv := startHub(t, hub)
	root := t.TempDir()
	blobs := filepath.Join(root, "models--org--name", "blobs")
	if err := os.MkdirAll(blobs, 0o755); err != nil {
		t.Fatal(err)
	}
	// The pre-fix name was not revision scoped; a stale complete-looking file
	// from another revision must never be installed.
	if err := os.WriteFile(filepath.Join(blobs, "model.safetensors.incomplete"), []byte("garbage"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(got.Dir, "model.safetensors"))
	if err != nil || string(b) != content {
		t.Fatalf("stale partial was reused: %q, %v", b, err)
	}
}

func TestStaleLockReclaimed(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	srv := startHub(t, hub)
	root := t.TempDir()
	lockDir := filepath.Join(root, ".locks", "models--org--name")
	if err := os.MkdirAll(lockDir, 0o755); err != nil {
		t.Fatal(err)
	}
	lock := filepath.Join(lockDir, testSHA+"--model.safetensors.lock")
	if err := os.WriteFile(lock, []byte("dead process"), 0o644); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-time.Hour)
	if err := os.Chtimes(lock, old, old); err != nil {
		t.Fatal(err)
	}
	if _, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(lock); !os.IsNotExist(err) {
		t.Fatalf("stale lock remains: %v", err)
	}
}

func TestDownloadEmptyListFillsEmptySnapshot(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	srv := startHub(t, hub)
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "models--org--name", "snapshots", testSHA), 0o755); err != nil {
		t.Fatal(err)
	}
	r, err := New(Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.Download(context.Background(), "org/name", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDownload {
		t.Fatalf("source = %s; an empty snapshot was mistaken for a cache hit", got.Source)
	}
	if _, err := os.Stat(filepath.Join(got.Dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
}

func TestDownloadFileCacheFirstOffline(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "models--org--name", "snapshots", testSHA)
	writeModelDir(t, dir)
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := New(Options{CacheDir: root, Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.DownloadFile(context.Background(), "org/name", "main", "tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	if got != filepath.Join(dir, "tokenizer.json") {
		t.Fatalf("DownloadFile = %s, want %s", got, filepath.Join(dir, "tokenizer.json"))
	}
}

func TestTreePaginationLoopRejected(t *testing.T) {
	hub := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/org/name/tree/"):
			// An empty page that links back to itself must not loop forever.
			w.Header().Set("Link", fmt.Sprintf(`<http://%s%s>; rel="next"`, r.Host, r.URL.RequestURI()))
			io.WriteString(w, "[]")
		default:
			hub.ServeHTTP(w, r)
		}
	}))
	t.Cleanup(srv.Close)

	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "pagination") {
		t.Fatalf("pagination loop error = %v", err)
	}
}

func TestDownloadNoFilesIsNotACacheHit(t *testing.T) {
	// README is not one of the files Resolve downloads, so an empty filter
	// selects nothing; that must be an error, not a FromCache result pointing
	// at a snapshot directory that was never created.
	hub := newFakeHub(t, map[string]string{"README.md": "docs"})
	srv := startHub(t, hub)
	r, err := New(Options{CacheDir: t.TempDir(), Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Download(context.Background(), "org/name", "", nil); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Download of a repo with no model files = %v", err)
	}
}

// TestDownloadFileNested resolves a file in a repository subdirectory, keeping
// the subdirectory in the snapshot and the resolve URL.
func TestDownloadFileNested(t *testing.T) {
	h := newFakeHub(t, map[string]string{
		"config.json":            "{}",
		"model.safetensors":      "w",
		"stories260K/story.bin":  "story",
		"stories260K/tok512.bin": "tokens",
	})
	srv := startHub(t, h)
	root := t.TempDir()
	r, err := New(Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.DownloadFile(context.Background(), "org/name", "main", "stories260K/story.bin")
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(root, "models--org--name", "snapshots", testSHA, "stories260K", "story.bin"); got != want {
		t.Fatalf("DownloadFile = %s, want %s", got, want)
	}
	if b, err := os.ReadFile(got); err != nil || string(b) != "story" {
		t.Fatalf("nested file = %q, %v", b, err)
	}
	if len(h.resolvePaths) != 1 || h.resolvePaths[0] != "stories260K/story.bin" {
		t.Fatalf("resolve paths = %q", h.resolvePaths)
	}
	// A path that leaves the snapshot is rejected before any request.
	for _, bad := range []string{"../evil", "a/../../evil", "/abs", `a\b`} {
		if _, err := r.DownloadFile(context.Background(), "org/name", "main", bad); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}

// TestDownloadMaxFileBytes rejects an oversized file before writing any bytes:
// from the tree-published size and, when the tree omits it, from the response
// headers.
func TestDownloadMaxFileBytes(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.bin": "0123456789"})
	srv := startHub(t, h)
	root := t.TempDir()
	r, err := New(Options{CacheDir: root, Endpoint: srv.URL, MaxFileBytes: 5})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Download(context.Background(), "org/name", "main", []string{"model.bin"}); !errors.Is(err, ErrSizeMismatch) {
		t.Fatalf("tree size error = %v", err)
	}
	if len(h.resolvePaths) != 0 {
		t.Fatalf("fetched bytes for an oversized file: %q", h.resolvePaths)
	}

	// Omit the tree size: the limit must still stop the write after the
	// response advertises the real length.
	h2 := newFakeHub(t, map[string]string{"config.json": "{}", "model.bin": "0123456789"})
	h2.sizes["model.bin"] = 0
	srv2 := startHub(t, h2)
	root2 := t.TempDir()
	r2, err := New(Options{CacheDir: root2, Endpoint: srv2.URL, MaxFileBytes: 5})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r2.Download(context.Background(), "org/name", "main", []string{"model.bin"}); !errors.Is(err, ErrSizeMismatch) {
		t.Fatalf("header size error = %v", err)
	}
	blobs := filepath.Join(root2, "models--org--name", "blobs")
	if names, err := os.ReadDir(blobs); err != nil && !os.IsNotExist(err) {
		t.Fatal(err)
	} else if len(names) != 0 {
		t.Fatalf("oversized blob was written: %v", names)
	}
}

// TestDownloadFileLongNestedPath checks that a long nested path does not
// overflow the cache-side lock or incomplete file name.
func TestDownloadFileLongNestedPath(t *testing.T) {
	long := strings.Repeat("d/", 120) + "f.bin"
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w", long: "long"})
	srv := startHub(t, h)
	root := t.TempDir()
	r, err := New(Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	got, err := r.DownloadFile(context.Background(), "org/name", "main", long)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(got); err != nil || string(b) != "long" {
		t.Fatalf("nested file = %q, %v", b, err)
	}
}
