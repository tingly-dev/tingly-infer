package hfcache

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// startSlowHub starts srv for h and resets its request counters.
func startSlowHub(t *testing.T, h *slowHub) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	h.reset()
	return srv
}

func TestConcurrencyNormalization(t *testing.T) {
	cases := map[int]int{
		-5: DefaultConcurrency, 0: DefaultConcurrency, 1: 1, 4: 4,
		MaxConcurrency: MaxConcurrency, MaxConcurrency + 1: MaxConcurrency,
	}
	for in, want := range cases {
		if got := concurrency(in); got != want {
			t.Errorf("concurrency(%d) = %d, want %d", in, got, want)
		}
	}
	if DefaultConcurrency != 4 || MaxConcurrency != 16 {
		t.Fatalf("documented defaults changed: %d/%d", DefaultConcurrency, MaxConcurrency)
	}
}

// TestDownloadParallelOverlaps checks that independent files are really fetched
// at the same time rather than merely being handed to goroutines.
func TestDownloadParallelOverlaps(t *testing.T) {
	h := newSlowHub(6, 64<<10)
	h.latency, h.chunk, h.chunkWait = 40*time.Millisecond, 32<<10, 10*time.Millisecond
	srv := startSlowHub(t, h)
	root := t.TempDir()
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if got.Source != FromDownload {
		t.Fatalf("source = %s", got.Source)
	}
	h.mu.Lock()
	peak := h.maxInFl
	h.mu.Unlock()
	if peak < 2 {
		t.Fatalf("peak concurrent file requests = %d, want overlap with the default concurrency", peak)
	}
	if peak > DefaultConcurrency {
		t.Fatalf("peak concurrency %d exceeds the default %d", peak, DefaultConcurrency)
	}
	for _, name := range []string{"config.json", "model.safetensors.index.json", "model-00000006-of-00000006.safetensors"} {
		if _, err := os.Stat(filepath.Join(got.Dir, name)); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

// TestDownloadBoundedConcurrency checks both an explicit limit and the package
// cap: more files than workers must never open more than the configured number
// of simultaneous connections.
func TestDownloadBoundedConcurrency(t *testing.T) {
	for _, tc := range []struct {
		name  string
		conc  int
		shard int
		want  int // exact peak expected with enough files queued
	}{
		{"explicit-2", 2, 8, 2},
		{"capped", 99, 24, MaxConcurrency},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newSlowHub(tc.shard, 4<<10)
			h.latency, h.chunk, h.chunkWait = 50*time.Millisecond, 2<<10, 10*time.Millisecond
			srv := startSlowHub(t, h)
			root := t.TempDir()
			if _, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL, Concurrency: tc.conc}); err != nil {
				t.Fatal(err)
			}
			h.mu.Lock()
			peak := h.maxInFl
			h.mu.Unlock()
			if peak > tc.want {
				t.Fatalf("peak concurrency = %d, want at most %d", peak, tc.want)
			}
			if peak < 2 {
				t.Fatalf("peak concurrency = %d; files were not overlapped at all", peak)
			}
		})
	}
}

// TestDownloadFailureCancelsSiblings makes one shard fail while another streams
// for several seconds. The resolver must return the failure promptly (the
// sibling request is canceled before it finishes), install no snapshot, and
// succeed on a retry once the server is healthy.
func TestDownloadFailureCancelsSiblings(t *testing.T) {
	h := newSlowHub(4, 128<<10)
	// 8 chunks x 300 ms dominates the test if the sibling is not canceled.
	h.latency, h.chunk, h.chunkWait = 20*time.Millisecond, 16<<10, 300*time.Millisecond
	var slowHits, failHits atomic.Int32
	slowName := "model-00000001-of-00000004.safetensors"
	failName := "model-00000002-of-00000004.safetensors"
	slowBytes := atomic.Int64{}
	handlerDone := make(chan struct{})

	mux := http.NewServeMux()
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/"+failName, func(w http.ResponseWriter, r *http.Request) {
		failHits.Add(1)
		http.NotFound(w, r)
	})
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/"+slowName, func(w http.ResponseWriter, r *http.Request) {
		slowHits.Add(1)
		cw := &countingWriter{ResponseWriter: w}
		h.ServeHTTP(cw, r)
		slowBytes.Store(cw.n.Load())
		close(handlerDone)
	})
	mux.Handle("/", h)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	h.reset()

	root := t.TempDir()
	start := time.Now()
	_, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL, Concurrency: 2})
	elapsed := time.Since(start)
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("error = %v, want ErrNotFound from the failing shard", err)
	}
	if failHits.Load() < 1 || slowHits.Load() < 1 {
		t.Fatalf("failing hits=%d slow hits=%d; both files were not attempted", failHits.Load(), slowHits.Load())
	}
	// The slow shard alone would take over 2.4s; returning quickly means the
	// sibling request was canceled instead of draining.
	if elapsed > time.Second {
		t.Fatalf("resolve took %v; the slow sibling was not canceled", elapsed)
	}
	// The handler must have stopped before writing the whole shard: a canceled
	// request makes the next chunk write fail.
	select {
	case <-handlerDone:
	case <-time.After(2 * time.Second):
		t.Fatal("slow sibling handler did not finish after cancellation")
	}
	if got, full := slowBytes.Load(), int64(len(h.payload[slowName])); got >= full {
		t.Fatalf("slow sibling wrote %d of %d bytes; it was not canceled", got, full)
	}
	snapshots := filepath.Join(root, "models--org--name", "snapshots")
	if entries, err := os.ReadDir(snapshots); err == nil && len(entries) > 0 {
		t.Fatalf("a snapshot was installed after a failed download: %v", entries)
	}
	// A partial blob is expected and resumable; a snapshot must not exist.
	if _, err := os.Stat(filepath.Join(root, "models--org--name", "refs", "main")); err == nil {
		t.Fatal("refs/main was written after a failed download")
	}

	// Retry after the failure against a healthy, fast server. newSlowHub is
	// deterministic, so the payloads and LFS oids match the first attempt; the
	// same cache is reused and the completed shards are not fetched again.
	fast := newSlowHub(4, 128<<10)
	fast.latency, fast.chunk, fast.chunkWait = 10*time.Millisecond, 32<<10, 5*time.Millisecond
	fastSrv := startSlowHub(t, fast)
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: fastSrv.URL, Concurrency: 2})
	if err != nil {
		t.Fatalf("retry: %v", err)
	}
	if got.Source != FromDownload || !usable(got.Dir) {
		t.Fatalf("retry result %+v", got)
	}
	for _, shard := range []string{"model-00000003-of-00000004.safetensors", "model-00000004-of-00000004.safetensors"} {
		if _, err := os.Stat(filepath.Join(got.Dir, shard)); err != nil {
			t.Fatalf("%s: %v", shard, err)
		}
	}
}

// TestDownloadIdenticalLFSContentSharedBlob covers two paths whose bytes are
// identical: they share one LFS oid, one blob and one .incomplete part. The
// digest lock must let only one of them download, and both snapshot entries
// must point at the same verified blob.
func TestDownloadIdenticalLFSContentSharedBlob(t *testing.T) {
	h := newSlowHub(2, 64<<10)
	first := "model-00000001-of-00000002.safetensors"
	second := "model-00000002-of-00000002.safetensors"
	h.payload[second] = h.payload[first]
	h.latency, h.chunk, h.chunkWait = 20*time.Millisecond, 16<<10, 10*time.Millisecond

	var mu sync.Mutex
	hits := map[string]int{}
	mux := http.NewServeMux()
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/", func(w http.ResponseWriter, r *http.Request) {
		if name := filepath.Base(r.URL.Path); name == first || name == second {
			mu.Lock()
			hits[name]++
			mu.Unlock()
		}
		h.ServeHTTP(w, r)
	})
	mux.Handle("/", h)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	h.reset()

	root := t.TempDir()
	got, err := Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL, Concurrency: 4})
	if err != nil {
		t.Fatalf("identical content failed to resolve: %v", err)
	}
	if !usable(got.Dir) {
		t.Fatalf("snapshot is not usable: %s", got.Dir)
	}
	for _, name := range []string{first, second} {
		b, err := os.ReadFile(filepath.Join(got.Dir, name))
		if err != nil || len(b) != 64<<10 {
			t.Fatalf("%s: %d bytes, %v", name, len(b), err)
		}
	}
	mu.Lock()
	total := hits[first] + hits[second]
	mu.Unlock()
	if total != 1 {
		t.Fatalf("identical shards were fetched %d times (hits %v), want 1", total, hits)
	}
	one, err := os.Readlink(filepath.Join(got.Dir, first))
	if err != nil {
		t.Fatal(err)
	}
	two, err := os.Readlink(filepath.Join(got.Dir, second))
	if err != nil {
		t.Fatal(err)
	}
	if one != two {
		t.Fatalf("identical shards use different blobs: %s vs %s", one, two)
	}
}

// TestLoggerSerialized checks that a Logger cannot be entered concurrently when
// files download in parallel.
func TestLoggerSerialized(t *testing.T) {
	var (
		inFlight, peak atomic.Int32
	)
	l := loggerFunc(func(string, ...any) {
		n := inFlight.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
		inFlight.Add(-1)
	})
	c, err := newClient(Options{Endpoint: "http://example.invalid", Logger: l, Concurrency: 8})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			c.logf("worker %d", i)
		}(i)
	}
	wg.Wait()
	if peak.Load() != 1 {
		t.Fatalf("Logger entered by %d goroutines at once", peak.Load())
	}
}

type loggerFunc func(format string, args ...any)

func (f loggerFunc) Printf(format string, args ...any) { f(format, args...) }

// countingWriter counts body bytes and keeps Flush available to the handler.
type countingWriter struct {
	http.ResponseWriter
	n atomic.Int64
}

func (w *countingWriter) Write(p []byte) (int, error) {
	n, err := w.ResponseWriter.Write(p)
	w.n.Add(int64(n))
	return n, err
}

func (w *countingWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// TestDownloadProgressCoherentUnderConcurrency collects Progress callbacks from
// parallel downloads and checks that they form one coherent, gap-free sequence:
// unique completion indices, a monotonically increasing running total and a
// final total that matches the result.
func TestDownloadProgressCoherentUnderConcurrency(t *testing.T) {
	h := newSlowHub(6, 48<<10)
	h.latency, h.chunk, h.chunkWait = 30*time.Millisecond, 16<<10, 10*time.Millisecond
	srv := startSlowHub(t, h)
	root := t.TempDir()
	var (
		mu       sync.Mutex
		progress []Progress
	)
	got, err := Resolve(context.Background(), "org/name", Options{
		CacheDir: root, Endpoint: srv.URL, Concurrency: 4,
		Progress: func(p Progress) {
			mu.Lock()
			progress = append(progress, p)
			mu.Unlock()
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(progress) != 10 {
		t.Fatalf("progress events = %d, want 10 (config, tokenizer, tokenizer_config, index and 6 shards)", len(progress))
	}
	seen := map[int]bool{}
	var running int64
	for _, p := range progress {
		if p.Index < 1 || p.Index > len(progress) || seen[p.Index] {
			t.Fatalf("index %d is not a unique completion count: %+v", p.Index, progress)
		}
		seen[p.Index] = true
		if p.Path == "" || p.Total != len(progress) {
			t.Fatalf("incoherent event: %+v", p)
		}
		running += p.Bytes
		if p.TotalBytes != running {
			t.Fatalf("TotalBytes = %d, want running total %d in %+v", p.TotalBytes, running, p)
		}
	}
	if progress[len(progress)-1].TotalBytes != got.Bytes {
		t.Fatalf("final progress total %d, result %d", progress[len(progress)-1].TotalBytes, got.Bytes)
	}
	h.mu.Lock()
	peak := h.maxInFl
	h.mu.Unlock()
	if peak < 2 {
		t.Fatalf("peak concurrency = %d; the progress check did not run concurrently", peak)
	}
}

// TestFetchAllCanceledContext checks that a context canceled before any worker
// starts fails the download instead of returning an empty success that could be
// installed as a snapshot.
func TestFetchAllCanceledContext(t *testing.T) {
	h := newSlowHub(2, 1<<10)
	srv := startSlowHub(t, h)
	c, err := newClient(Options{Endpoint: srv.URL, CacheDir: t.TempDir(), Concurrency: 2})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	dir := t.TempDir()
	files := []apiFile{{Path: "config.json"}, {Path: "model-00000001-of-00000002.safetensors"}}
	if _, _, _, _, err := c.fetchAll(ctx, "org/name", testSHA, files, dir, dir); !errors.Is(err, context.Canceled) {
		t.Fatalf("fetchAll with a canceled context = %v, want context.Canceled", err)
	}
}

// TestConcurrentResolversDoNotDuplicateShards runs two resolvers (standing in
// for two processes) against the same cache with concurrency enabled. The
// per-file locks must still collapse the work to one download per shard.
func TestConcurrentResolversDoNotDuplicateShards(t *testing.T) {
	h := newSlowHub(4, 64<<10)
	h.latency, h.chunk, h.chunkWait = 30*time.Millisecond, 32<<10, 10*time.Millisecond

	var mu sync.Mutex
	fullHits := map[string]int{}
	mux := http.NewServeMux()
	mux.HandleFunc("/org/name/resolve/"+testSHA+"/", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") == "" {
			mu.Lock()
			fullHits[filepath.Base(r.URL.Path)]++
			mu.Unlock()
		}
		h.ServeHTTP(w, r)
	})
	mux.Handle("/", h)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	h.reset()

	root := t.TempDir()
	var wg sync.WaitGroup
	errs := make([]error, 2)
	for i := range errs {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, errs[i] = Resolve(context.Background(), "org/name", Options{CacheDir: root, Endpoint: srv.URL, Concurrency: 4})
		}(i)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("resolver %d: %v", i, err)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	for shard := 1; shard <= 4; shard++ {
		name := fmt.Sprintf("model-%08d-of-%08d.safetensors", shard, 4)
		if fullHits[name] != 1 {
			t.Errorf("%s full downloads = %d, want 1 despite two concurrent resolvers", name, fullHits[name])
		}
	}
}
