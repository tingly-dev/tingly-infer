package hfcache

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testSHA = "0123456789abcdef0123456789abcdef01234567"

type fakeHub struct {
	t            *testing.T
	sha          string
	files        map[string]string
	sizes        map[string]int64
	oids         map[string]string
	requests     int
	resolvePaths []string
	page2        bool // serve the tree in two pages
	lastTreeHits int
}

func newFakeHub(t *testing.T, files map[string]string) *fakeHub {
	return &fakeHub{t: t, sha: testSHA, files: files, sizes: map[string]int64{}, oids: map[string]string{}}
}

func (f *fakeHub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.requests++
	p := r.URL.Path
	switch {
	case strings.HasPrefix(p, "/api/models/org/name/revision/"):
		json.NewEncoder(w).Encode(map[string]string{"sha": f.sha})
	case strings.HasPrefix(p, "/api/models/org/name/tree/"):
		f.lastTreeHits++
		if f.page2 && r.URL.Query().Get("page") == "" {
			w.Header().Set("Link", fmt.Sprintf(`<%s/api/models/org/name/tree/%s?page=2>; rel="next"`, "http://"+r.Host, f.sha))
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
		f.resolvePaths = append(f.resolvePaths, name)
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
		if strings.HasSuffix(name, ".safetensors") {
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
	_, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Offline: true, Revision: "v1"})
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
	got, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Endpoint: srv.URL, Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromCache || got.Dir != dir || got.Revision != testSHA {
		t.Fatalf("got %+v", got)
	}
}

func TestResolveRootsOrder(t *testing.T) {
	a, b := t.TempDir(), t.TempDir()
	writeModelDir(t, filepath.Join(a, "models--org--name", "snapshots", testSHA))
	writeModelDir(t, filepath.Join(b, "models--org--name", "snapshots", testSHA))
	got, err := Resolve(context.Background(), "org/name", Options{Roots: []string{a, b}, Offline: true})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(got.Dir, a+string(os.PathSeparator)) {
		t.Fatalf("resolved %s, want under %s", got.Dir, a)
	}
	got, err = Resolve(context.Background(), "org/name", Options{Roots: []string{b, a}, Offline: true})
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
		Roots: []string{root}, Endpoint: srv.URL,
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
	got2, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Endpoint: srv.URL})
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
	got, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Endpoint: srv.URL})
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
	_, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Offline: true})
	if err == nil || !strings.Contains(err.Error(), "downloads are disabled") {
		t.Fatalf("offline error = %v", err)
	}
	t.Setenv("HF_HUB_OFFLINE", "1")
	_, err = Resolve(context.Background(), "org/name", Options{Roots: []string{root}})
	if err == nil || !strings.Contains(err.Error(), "HF_HUB_OFFLINE") {
		t.Fatalf("env offline error = %v", err)
	}
}

func TestResolveSHA256Mismatch(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	h.oids["model.safetensors"] = strings.Repeat("0", 64)
	srv := startHub(t, h)
	root := t.TempDir()
	_, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("sha mismatch error = %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "models--org--name", "snapshots", testSHA)); !os.IsNotExist(err) {
		t.Fatalf("snapshot written despite bad sha: %v", err)
	}
}

func TestResolveSizeMismatch(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	h.sizes["config.json"] = 99
	srv := startHub(t, h)
	_, err := Resolve(context.Background(), "org/name", Options{Roots: []string{t.TempDir()}, Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "tree says") {
		t.Fatalf("size mismatch error = %v", err)
	}
}

func TestResolveIgnoresEscapingTreeEntries(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "weights"})
	// Inject entries that must never be fetched or written.
	h.files["../evil"] = "x"
	srv := startHub(t, h)
	root := t.TempDir()
	got, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Endpoint: srv.URL})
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
	_, err := Resolve(context.Background(), "org/name", Options{Roots: []string{t.TempDir()}, Endpoint: srv.URL})
	if err == nil || !strings.Contains(err.Error(), "model*.safetensors") {
		t.Fatalf("non-model weights error = %v", err)
	}
}

func TestResolveRevisionBranch(t *testing.T) {
	h := newFakeHub(t, map[string]string{"config.json": "{}", "model.safetensors": "w"})
	srv := startHub(t, h)
	root := t.TempDir()
	got, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Endpoint: srv.URL, Revision: "v1"})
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
		if _, err := Resolve(context.Background(), "org/name", Options{Roots: []string{root}, Offline: true, Revision: rev}); err == nil || !strings.Contains(err.Error(), "invalid revision") {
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
		if _, err := Resolve(context.Background(), spec, Options{Roots: []string{t.TempDir()}}); err == nil {
			t.Errorf("%q was accepted", spec)
		}
	}
}

func TestRootsEnv(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("HF_HUB_CACHE", "/cache/hub")
	t.Setenv("HF_HOME", "/home/hf")
	got := Roots()
	want := []string{"/cache/hub", "/home/hf/hub", filepath.Join(home, ".cache", "huggingface", "hub")}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("Roots() = %v, want %v", got, want)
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
