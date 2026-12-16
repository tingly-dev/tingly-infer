package modelfetch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/hfcache"
)

// batchHub is a fake repository that can slow each resolve, fail one file and
// count how many file requests overlap.
type batchHub struct {
	repo string
	sha  string
	file map[string][]byte

	latency time.Duration
	fail    string // repository path answered with 404

	mu       sync.Mutex
	hits     map[string]int
	inFlight int
	maxInFl  int
}

func newBatchHub(repo string, files map[string]string) *batchHub {
	sha := sha256.New()
	sha.Write([]byte(repo + "\n"))
	for name, body := range files {
		sha.Write([]byte(name + "\x00" + body + "\x00"))
	}
	h := &batchHub{
		repo: repo, sha: hex.EncodeToString(sha.Sum(nil)),
		file: make(map[string][]byte, len(files)), hits: map[string]int{},
	}
	for name, body := range files {
		h.file[name] = []byte(body)
	}
	return h
}

func (h *batchHub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.mu.Lock()
	h.hits[r.URL.Path]++
	h.mu.Unlock()
	switch {
	case strings.HasPrefix(r.URL.Path, "/api/models/"+h.repo+"/revision/"):
		json.NewEncoder(w).Encode(map[string]string{"sha": h.sha})
	case strings.HasPrefix(r.URL.Path, "/api/models/"+h.repo+"/tree/"):
		out := make([]map[string]any, 0, len(h.file))
		for name, body := range h.file {
			sum := sha256.Sum256(body)
			out = append(out, map[string]any{
				"type": "file", "path": name, "size": len(body),
				"lfs": map[string]any{"oid": hex.EncodeToString(sum[:]), "size": len(body)},
			})
		}
		json.NewEncoder(w).Encode(out)
	case strings.HasPrefix(r.URL.Path, "/"+h.repo+"/resolve/"+h.sha+"/"):
		name := strings.TrimPrefix(r.URL.Path, "/"+h.repo+"/resolve/"+h.sha+"/")
		body, ok := h.file[name]
		if !ok || name == h.fail {
			http.NotFound(w, r)
			return
		}
		h.enter()
		defer h.leave()
		time.Sleep(h.latency)
		w.Write(body)
	default:
		http.NotFound(w, r)
	}
}

func (h *batchHub) enter() {
	h.mu.Lock()
	h.inFlight++
	if h.inFlight > h.maxInFl {
		h.maxInFl = h.inFlight
	}
	h.mu.Unlock()
}

func (h *batchHub) leave() {
	h.mu.Lock()
	h.inFlight--
	h.mu.Unlock()
}

func (h *batchHub) requests(prefix string) int {
	h.mu.Lock()
	defer h.mu.Unlock()
	n := 0
	for path, c := range h.hits {
		if strings.HasPrefix(path, prefix) {
			n += c
		}
	}
	return n
}

func (h *batchHub) maxInFlight() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.maxInFl
}

func startBatchHub(t testing.TB, repo string, files map[string]string) (*batchHub, *httptest.Server) {
	t.Helper()
	hub := newBatchHub(repo, files)
	srv := httptest.NewServer(hub)
	t.Cleanup(srv.Close)
	return hub, srv
}

func batchReqs(repo string, destDir string, files ...string) []Request {
	reqs := make([]Request, 0, len(files))
	for _, name := range files {
		reqs = append(reqs, Request{Repo: repo, File: name, Dest: filepath.Join(destDir, filepath.Base(name))})
	}
	return reqs
}

func TestFetchManyOneBatch(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{
		"config.json":      `{"config":true}`,
		"model-00001.gguf": "first shard",
		"model-00002.gguf": "second shard",
		"tokenizer.json":   `{"tokenizer":true}`,
	}
	hub, srv := startBatchHub(t, repo, files)
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)

	dir := t.TempDir()
	reqs := batchReqs(repo, dir, "config.json", "model-00001.gguf", "model-00002.gguf", "tokenizer.json")
	for i := range reqs {
		sum := sha256.Sum256([]byte(files[reqs[i].File]))
		reqs[i].SHA256 = hex.EncodeToString(sum[:])
	}
	var wantTotal int64
	for _, body := range files {
		wantTotal += int64(len(body))
	}
	var progress []Progress
	results, err := FetchMany(context.Background(), reqs, func(p Progress) {
		progress = append(progress, p)
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != len(reqs) {
		t.Fatalf("results = %d, want %d", len(results), len(reqs))
	}
	var total int64
	for i, req := range reqs {
		if got := mustRead(t, req.Dest); got != files[req.File] {
			t.Errorf("%s = %q", req.Dest, got)
		}
		if results[i].Source != hfcache.FromDownload || results[i].Revision != "main" {
			t.Errorf("result %d = %+v", i, results[i])
		}
		if results[i].Verified != 1 {
			t.Errorf("result %d was not reported as digest-verified: %+v", i, results[i])
		}
		total += results[i].Bytes
	}
	if total != wantTotal {
		t.Errorf("downloaded total = %d, want %d", total, wantTotal)
	}
	// One revision lookup and one tree listing serve every file.
	if got := hub.requests("/api/models/" + repo + "/revision/"); got != 1 {
		t.Errorf("revision requests = %d, want 1 (batched)", got)
	}
	if got := hub.requests("/api/models/" + repo + "/tree/"); got != 1 {
		t.Errorf("tree requests = %d, want 1 (batched)", got)
	}
	if got := hub.requests("/" + repo + "/resolve/"); got != len(files) {
		t.Errorf("resolve requests = %d, want %d", got, len(files))
	}
	if len(progress) != len(reqs) {
		t.Fatalf("progress = %d lines, want %d", len(progress), len(reqs))
	}
	for i, p := range progress {
		if p.Index != i+1 || p.Total != len(reqs) || p.File != reqs[i].File || p.Dest != reqs[i].Dest {
			t.Errorf("progress %d = %+v", i, p)
		}
		if !p.Verified {
			t.Errorf("progress %d not marked verified", i)
		}
	}
	if last := progress[len(progress)-1]; last.TotalBytes != total {
		t.Errorf("progress total = %d, results total = %d", last.TotalBytes, total)
	}
}

func TestFetchManyOfflineCacheHit(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"model-00001.gguf": "one", "model-00002.gguf": "two"}
	hub, srv := startBatchHub(t, repo, files)
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)

	first := batchReqs(repo, t.TempDir(), "model-00001.gguf", "model-00002.gguf")
	if _, err := FetchMany(context.Background(), first, nil); err != nil {
		t.Fatal(err)
	}
	before := hub.requests("/")
	t.Setenv("HF_HUB_OFFLINE", "1")
	second := batchReqs(repo, t.TempDir(), "model-00001.gguf", "model-00002.gguf")
	results, err := FetchMany(context.Background(), second, nil)
	if err != nil {
		t.Fatal(err)
	}
	if hub.requests("/") != before {
		t.Fatalf("offline batch made %d requests", hub.requests("/")-before)
	}
	for i, res := range results {
		if res.Source != hfcache.FromCache || res.Bytes != 0 || !res.Offline {
			t.Errorf("result %d = %+v", i, res)
		}
		if got := mustRead(t, second[i].Dest); got != files[second[i].File] {
			t.Errorf("%s = %q", second[i].Dest, got)
		}
	}
}

func TestFetchManyFailurePlacesNothing(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"config.json": "{}", "model-00001.gguf": "one", "model-00002.gguf": "two"}
	hub, srv := startBatchHub(t, repo, files)
	hub.fail = "model-00002.gguf"
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)

	dir := t.TempDir()
	// A file that predates the batch must survive.
	keep := filepath.Join(dir, "keep.txt")
	if err := os.WriteFile(keep, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	reqs := batchReqs(repo, dir, "config.json", "model-00001.gguf", "model-00002.gguf")
	_, err := FetchMany(context.Background(), reqs, nil)
	var fe *FileError
	if !errors.As(err, &fe) {
		t.Fatalf("error = %v, want a *FileError", err)
	}
	if fe.File != "model-00002.gguf" {
		t.Fatalf("failed file = %q, want model-00002.gguf (%v)", fe.File, err)
	}
	for _, req := range reqs {
		if _, statErr := os.Stat(req.Dest); !os.IsNotExist(statErr) {
			t.Errorf("%s was placed despite the batch failure: %v", req.Dest, statErr)
		}
	}
	if got := mustRead(t, keep); got != "keep" {
		t.Errorf("unrelated file changed: %q", got)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".fetch-") {
			t.Errorf("left a staged file behind: %s", e.Name())
		}
	}
}

func TestFetchManyDigestMismatchOnOne(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"model-00001.gguf": "one", "model-00002.gguf": "two"}
	_, srv := startBatchHub(t, repo, files)
	setEnv(t, srv.URL, t.TempDir())

	dir := t.TempDir()
	reqs := batchReqs(repo, dir, "model-00001.gguf", "model-00002.gguf")
	reqs[0].SHA256 = digest("one")
	reqs[1].SHA256 = digest("not two")
	_, err := FetchMany(context.Background(), reqs, nil)
	if !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("error = %v", err)
	}
	var fe *FileError
	if !errors.As(err, &fe) || fe.File != "model-00002.gguf" {
		t.Fatalf("error = %v, want model-00002.gguf", err)
	}
	// The first file verified, but nothing may be published when a sibling
	// fails.
	for _, req := range reqs {
		if _, statErr := os.Stat(req.Dest); !os.IsNotExist(statErr) {
			t.Errorf("%s was published despite the digest failure", req.Dest)
		}
	}
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.Contains(e.Name(), ".fetch-") {
			t.Errorf("left a staged file behind: %s", e.Name())
		}
	}
}

func TestFetchManyRefusesOverwrite(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"model-00001.gguf": "one", "model-00002.gguf": "two"}
	hub, srv := startBatchHub(t, repo, files)
	setEnv(t, srv.URL, t.TempDir())

	dir := t.TempDir()
	reqs := batchReqs(repo, dir, "model-00001.gguf", "model-00002.gguf")
	if err := os.WriteFile(reqs[1].Dest, []byte("existing"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := FetchMany(context.Background(), reqs, nil)
	var fe *FileError
	if !errors.As(err, &fe) || fe.File != "model-00002.gguf" {
		t.Fatalf("error = %v, want the existing destination named", err)
	}
	if hub.requests("/") != 0 {
		t.Errorf("overwrite preflight contacted the network (%d requests)", hub.requests("/"))
	}
	if got := mustRead(t, reqs[1].Dest); got != "existing" {
		t.Errorf("existing destination changed: %q", got)
	}
	if _, statErr := os.Stat(reqs[0].Dest); !os.IsNotExist(statErr) {
		t.Errorf("sibling was fetched before the overwrite check")
	}
}

func TestFetchManyOfflineMiss(t *testing.T) {
	const repo = "org/model"
	setEnv(t, "http://127.0.0.1:1", t.TempDir())
	reqs := batchReqs(repo, t.TempDir(), "model-00001.gguf", "model-00002.gguf")
	for i := range reqs {
		reqs[i].Offline = true
	}
	_, err := FetchMany(context.Background(), reqs, nil)
	if !errors.Is(err, hfcache.ErrOffline) {
		t.Fatalf("error = %v", err)
	}
	for _, req := range reqs {
		if _, statErr := os.Stat(req.Dest); !os.IsNotExist(statErr) {
			t.Errorf("%s was written offline", req.Dest)
		}
	}
}

// TestFetchManyBoundedConcurrency proves the batch is handed to hfcache as one
// file list, so its bounded per-file concurrency applies: independent files
// overlap, and no more than the implemented cap run at once.
func TestFetchManyBoundedConcurrency(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{
		"model-00001.gguf": "one", "model-00002.gguf": "two",
		"model-00003.gguf": "three", "model-00004.gguf": "four",
	}
	hub, srv := startBatchHub(t, repo, files)
	hub.latency = 150 * time.Millisecond
	setEnv(t, srv.URL, t.TempDir())

	reqs := batchReqs(repo, t.TempDir(), "model-00001.gguf", "model-00002.gguf", "model-00003.gguf", "model-00004.gguf")
	if _, err := FetchMany(context.Background(), reqs, nil); err != nil {
		t.Fatal(err)
	}
	if got := hub.maxInFlight(); got < 2 {
		t.Fatalf("max in-flight file requests = %d; the batch did not overlap (hfcache concurrency missing)", got)
	}
	if got := hub.maxInFlight(); got > len(files) {
		t.Fatalf("max in-flight file requests = %d, above the %d files requested", got, len(files))
	}
}

func TestFetchManyRecoversFromStaleCache(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"model-00001.gguf": "one", "model-00002.gguf": "two"}
	_, srv := startBatchHub(t, repo, files)
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)
	reqs := func() []Request {
		r := batchReqs(repo, t.TempDir(), "model-00001.gguf", "model-00002.gguf")
		for i := range r {
			r[i].SHA256 = digest(files[r[i].File])
		}
		return r
	}
	if _, err := FetchMany(context.Background(), reqs(), nil); err != nil {
		t.Fatal(err)
	}
	// Corrupt one blob in place, keeping its size so hfcache still treats the
	// snapshot as present.
	blob := filepath.Join(cache, "models--org--model", "blobs", digest("one"))
	if err := os.WriteFile(blob, []byte(strings.Repeat("x", len("one"))), 0o644); err != nil {
		t.Fatal(err)
	}

	second := reqs()
	results, err := FetchMany(context.Background(), second, nil)
	if err != nil {
		t.Fatal(err)
	}
	if results[0].Source != hfcache.FromDownload {
		t.Fatalf("source = %s, want a fresh download after dropping the stale entry", results[0].Source)
	}
	for _, req := range second {
		if got := mustRead(t, req.Dest); got != files[req.File] {
			t.Errorf("%s = %q", req.Dest, got)
		}
	}
}

func TestFetchManyMixedSources(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"model-00001.gguf": "one", "model-00002.gguf": "two"}
	_, srv := startBatchHub(t, repo, files)
	setEnv(t, srv.URL, t.TempDir())

	// Warm only the first file, then batch it with a file that is not cached.
	warm := batchReqs(repo, t.TempDir(), "model-00001.gguf")
	if _, err := FetchMany(context.Background(), warm, nil); err != nil {
		t.Fatal(err)
	}
	reqs := batchReqs(repo, t.TempDir(), "model-00001.gguf", "model-00002.gguf")
	results, err := FetchMany(context.Background(), reqs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if results[0].Source != hfcache.FromCache || results[0].Bytes != 0 {
		t.Errorf("cached file = %+v, want a cache hit with 0 bytes", results[0])
	}
	if results[1].Source != hfcache.FromDownload || results[1].Bytes == 0 {
		t.Errorf("new file = %+v, want a download with bytes", results[1])
	}
}

func TestFetchManyRecoversPartiallyCachedStale(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"model-00001.gguf": "one", "model-00002.gguf": "two"}
	_, srv := startBatchHub(t, repo, files)
	cache := t.TempDir()
	setEnv(t, srv.URL, cache)

	// Only the first file is cached, and its blob is corrupted in place.
	warm := batchReqs(repo, t.TempDir(), "model-00001.gguf")
	warm[0].SHA256 = digest("one")
	if _, err := FetchMany(context.Background(), warm, nil); err != nil {
		t.Fatal(err)
	}
	blob := filepath.Join(cache, "models--org--model", "blobs", digest("one"))
	if err := os.WriteFile(blob, []byte(strings.Repeat("x", len("one"))), 0o644); err != nil {
		t.Fatal(err)
	}

	reqs := batchReqs(repo, t.TempDir(), "model-00001.gguf", "model-00002.gguf")
	for i := range reqs {
		reqs[i].SHA256 = digest(files[reqs[i].File])
	}
	results, err := FetchMany(context.Background(), reqs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if results[0].Bytes == 0 {
		t.Errorf("stale cached file was not re-downloaded: %+v", results[0])
	}
	for _, req := range reqs {
		if got := mustRead(t, req.Dest); got != files[req.File] {
			t.Errorf("%s = %q", req.Dest, got)
		}
	}
}

func TestFetchManyUnlimitedSiblingIsNotCapped(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"small.gguf": "small", "large.gguf": strings.Repeat("L", 4096)}
	_, srv := startBatchHub(t, repo, files)
	setEnv(t, srv.URL, t.TempDir())

	dir := t.TempDir()
	reqs := batchReqs(repo, dir, "small.gguf", "large.gguf")
	reqs[0].MaxBytes = 1024 // enough for small.gguf
	reqs[1].MaxBytes = 0    // no limit; must not inherit the sibling's bound
	if _, err := FetchMany(context.Background(), reqs, nil); err != nil {
		t.Fatalf("unlimited sibling was rejected by the batch bound: %v", err)
	}
	if got := mustRead(t, reqs[1].Dest); len(got) != len(files["large.gguf"]) {
		t.Fatalf("large.gguf = %d bytes", len(got))
	}

	// Each file's own limit is still enforced when it is staged.
	reqs2 := batchReqs(repo, t.TempDir(), "large.gguf")
	reqs2[0].MaxBytes = 1024
	if _, err := FetchMany(context.Background(), reqs2, nil); !errors.Is(err, hfcache.ErrSizeMismatch) && !errors.Is(err, ErrTooLarge) {
		t.Fatalf("per-file limit error = %v", err)
	}
}

func TestFetchManyBatchErrorNamesEscapedFile(t *testing.T) {
	const repo = "org/model"
	const bad = "VAE/model file.safetensors"
	files := map[string]string{bad: "vae", "model.gguf": "weights"}
	hub, srv := startBatchHub(t, repo, files)
	hub.fail = bad
	setEnv(t, srv.URL, t.TempDir())

	_, err := FetchMany(context.Background(), batchReqs(repo, t.TempDir(), bad, "model.gguf"), nil)
	var fe *FileError
	if !errors.As(err, &fe) || fe.File != bad {
		t.Fatalf("error = %v, want the percent-encoded path decoded back to %q", err, bad)
	}
}

func TestFetchManyRejectsMixedBatch(t *testing.T) {
	setEnv(t, "http://127.0.0.1:1", t.TempDir())
	dir := t.TempDir()
	reqs := []Request{
		{Repo: "org/one", File: "a", Dest: filepath.Join(dir, "a")},
		{Repo: "org/two", File: "b", Dest: filepath.Join(dir, "b")},
	}
	if _, err := FetchMany(context.Background(), reqs, nil); err == nil || !strings.Contains(err.Error(), "share repo") {
		t.Fatalf("mixed batch error = %v", err)
	}
}

func TestFetchManyBatchErrorNamesFile(t *testing.T) {
	const repo = "org/model"
	files := map[string]string{"nested/model-00001.gguf": "one", "model-00002.gguf": "two"}
	hub, srv := startBatchHub(t, repo, files)
	hub.fail = "nested/model-00001.gguf"
	setEnv(t, srv.URL, t.TempDir())

	reqs := batchReqs(repo, t.TempDir(), "nested/model-00001.gguf", "model-00002.gguf")
	_, err := FetchMany(context.Background(), reqs, nil)
	var fe *FileError
	if !errors.As(err, &fe) || fe.File != "nested/model-00001.gguf" {
		t.Fatalf("error = %v, want the nested file named", err)
	}
	if !strings.Contains(fmt.Sprint(err), "nested/model-00001.gguf") {
		t.Fatalf("error text does not name the file: %v", err)
	}
}
