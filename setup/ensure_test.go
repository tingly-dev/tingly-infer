package setup

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

type eventLog struct {
	events []Event
}

func (l *eventLog) add(e Event) { l.events = append(l.events, e) }

func (l *eventLog) find(stage Stage, action Action) []Event {
	var out []Event
	for _, e := range l.events {
		if e.Stage == stage && e.Action == action {
			out = append(out, e)
		}
	}
	return out
}

func (l *eventLog) has(stage Stage, action Action) bool { return len(l.find(stage, action)) > 0 }

func TestEnsureDownloadProgressAndIdempotence(t *testing.T) {
	body := bytes.Repeat([]byte("0123456789abcdef"), 128<<10) // 2 MiB
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	hf := newFakeHF(t, map[string][]byte{"tiny.gguf": body})
	srv := httptest.NewServer(hf)
	defer srv.Close()
	cache := hfCacheDir(t)
	dir := t.TempDir()
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	var events eventLog
	res, err := Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: cache, Endpoint: srv.URL, SkipRuntimes: true,
		Concurrency: 1, Progress: events.add,
	})
	if err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(dir, "models", "tiny", "model.gguf")
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatalf("dest = %d bytes, err %v", len(got), err)
	}
	if res.Path != dest || res.Dir != filepath.Dir(dest) {
		t.Fatalf("result paths = %q %q", res.Path, res.Dir)
	}
	if len(res.Files) != 1 || res.Files[0].State != StateFetched || res.Files[0].FromCache || res.Files[0].Bytes == 0 {
		t.Fatalf("file result = %+v", res.Files)
	}
	if res.Runtimes[0].State != StateSkipped {
		t.Fatalf("runtime = %+v", res.Runtimes[0])
	}
	if !events.has(StageModel, ActionStart) || !events.has(StageModel, ActionProgress) || !events.has(StageModel, ActionFetched) {
		t.Fatalf("events = %+v", events.events)
	}
	var sawProgress bool
	for _, e := range events.find(StageModel, ActionProgress) {
		if e.Total != int64(len(body)) || e.Done <= 0 || e.Done > e.Total || e.Path != "tiny.gguf" {
			t.Fatalf("progress event = %+v", e)
		}
		sawProgress = true
	}
	if !sawProgress {
		t.Fatal("no byte progress emitted")
	}

	// Second run verifies the existing file and makes no network request.
	hits := hf.hits.Load()
	events.events = nil
	res, err = Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: cache, Endpoint: srv.URL, SkipRuntimes: true, Offline: true, Progress: events.add,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Files[0].State != StatePresent || res.Files[0].Bytes != 0 {
		t.Fatalf("second run = %+v", res.Files[0])
	}
	if hf.hits.Load() != hits {
		t.Fatalf("second run made %d network request(s)", hf.hits.Load()-hits)
	}
	if !events.has(StageModel, ActionPresent) {
		t.Fatalf("second run events = %+v", events.events)
	}

	// A fresh install dir reuses the HF cache offline.
	srv.Close()
	fresh := t.TempDir()
	res, err = Ensure(context.Background(), plan, Options{
		Dir: fresh, CacheDir: cache, Endpoint: srv.URL, SkipRuntimes: true, Offline: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Files[0].State != StateFetched || !res.Files[0].FromCache || res.Files[0].Bytes != 0 {
		t.Fatalf("offline cache hit = %+v", res.Files[0])
	}
	if got, err := os.ReadFile(filepath.Join(fresh, "models", "tiny", "model.gguf")); err != nil || !bytes.Equal(got, body) {
		t.Fatal("offline cache hit did not publish the file")
	}

	// Offline with an empty cache is an ErrOffline.
	_, err = Ensure(context.Background(), plan, Options{
		Dir: t.TempDir(), CacheDir: hfCacheDir(t), SkipRuntimes: true, Offline: true,
	})
	if !errors.Is(err, ErrOffline) {
		t.Fatalf("offline miss error = %v", err)
	}
}

func TestEnsureCancelThenResume(t *testing.T) {
	body := bytes.Repeat([]byte("abcdefgh"), 512<<10) // 4 MiB
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	hf := newFakeHF(t, map[string][]byte{"tiny.gguf": body})
	release := make(chan struct{})
	hf.pause["tiny.gguf"] = release
	srv := httptest.NewServer(hf)
	defer srv.Close()
	cache := hfCacheDir(t)
	dir := t.TempDir()
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	var events eventLog
	ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel()
	_, err = Ensure(ctx, plan, Options{
		Dir: dir, CacheDir: cache, Endpoint: srv.URL, SkipRuntimes: true, Progress: events.add,
	})
	if err == nil {
		t.Fatal("expected cancellation")
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("error = %v, want deadline exceeded", err)
	}
	dest := filepath.Join(dir, "models", "tiny", "model.gguf")
	if _, err := os.Stat(dest); !os.IsNotExist(err) {
		t.Fatalf("canceled download published %s", dest)
	}
	if !events.has(StageModel, ActionProgress) {
		t.Fatalf("no progress before cancel: %+v", events.events)
	}
	// Partial bytes stay in the HF cache for the next run.
	close(release)
	res, err := Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: cache, Endpoint: srv.URL, SkipRuntimes: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatalf("resumed file differs: %d bytes, %v", len(got), err)
	}
	if res.Files[0].State != StateFetched {
		t.Fatalf("state = %s", res.Files[0].State)
	}
	hf.mu.Lock()
	ranges := append([]string(nil), hf.ranges...)
	hf.mu.Unlock()
	found := false
	for _, r := range ranges {
		if strings.HasPrefix(r, "bytes=") && r != "bytes=0-" {
			found = true
		}
	}
	if !found {
		t.Fatalf("resume did not send a Range request with an offset: %v", ranges)
	}
}

func TestEnsureRejectsWrongBytesAndExistingMismatch(t *testing.T) {
	body := []byte("expected-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)

	t.Run("server", func(t *testing.T) {
		hf := newFakeHF(t, map[string][]byte{"tiny.gguf": body})
		hf.wrong = map[string][]byte{"tiny.gguf": bytes.Repeat([]byte("x"), len(body))}
		srv := httptest.NewServer(hf)
		defer srv.Close()
		plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		_, err = Ensure(context.Background(), plan, Options{
			Dir: dir, CacheDir: hfCacheDir(t), Endpoint: srv.URL, SkipRuntimes: true,
		})
		if !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("error = %v, want ErrDigestMismatch", err)
		}
		if _, err := os.Stat(filepath.Join(dir, "models", "tiny", "model.gguf")); !os.IsNotExist(err) {
			t.Fatal("wrong bytes were published")
		}
	})

	t.Run("existing", func(t *testing.T) {
		hf := newFakeHF(t, map[string][]byte{"tiny.gguf": body})
		srv := httptest.NewServer(hf)
		defer srv.Close()
		plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		dest := filepath.Join(dir, "models", "tiny", "model.gguf")
		if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(dest, []byte("tampered"), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err = Ensure(context.Background(), plan, Options{
			Dir: dir, CacheDir: hfCacheDir(t), Endpoint: srv.URL, SkipRuntimes: true,
		})
		if !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("error = %v, want ErrDigestMismatch", err)
		}
		if got, _ := os.ReadFile(dest); string(got) != "tampered" {
			t.Fatal("Ensure overwrote an existing mismatched file")
		}
		if hf.hits.Load() != 0 {
			t.Fatalf("existing file still contacted the Hub (%d hits)", hf.hits.Load())
		}
	})
}

// useFakeLlamaArchive pins the linux-amd64-cpu llama.cpp assets to one tiny
// archive served by srv, so Ensure exercises the real runtime installer
// offline of GitHub.
func useFakeLlamaArchive(t *testing.T, srvURL, name string, data []byte) {
	t.Helper()
	const target = "linux-amd64-cpu"
	saved, had := llamapack.Packages[target]
	savedURL := llamapack.ReleaseURL
	llamapack.Packages[target] = []llamapack.Asset{{Name: name, Size: int64(len(data)), SHA256: shaHex(data)}}
	llamapack.ReleaseURL = func(n string) string { return srvURL + "/" + n }
	t.Cleanup(func() {
		llamapack.ReleaseURL = savedURL
		if had {
			llamapack.Packages[target] = saved
		} else {
			delete(llamapack.Packages, target)
		}
	})
}

func TestEnsureInstallsRuntimeAndBuildsModelConfig(t *testing.T) {
	archive := llamaArchive(t, map[string]string{"libllama.so": "llama", "ggml-cpu.so": "ggml"})
	var archiveHits atomic.Int64
	archiveSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		archiveHits.Add(1)
		_, _ = w.Write(archive)
	}))
	defer archiveSrv.Close()
	useFakeLlamaArchive(t, archiveSrv.URL, "fake-llama.tar.gz", archive)

	body := []byte("tiny-model-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	hf := newFakeHF(t, map[string][]byte{"tiny.gguf": body})
	hfSrv := httptest.NewServer(hf)
	defer hfSrv.Close()
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	var events eventLog
	res, err := Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: hfCacheDir(t), Endpoint: hfSrv.URL,
		HTTPClient: archiveSrv.Client(), Progress: events.add,
	})
	if err != nil {
		t.Fatal(err)
	}
	runtimeDir := filepath.Join(dir, "lib", llamapack.Version, "linux-amd64-cpu")
	if res.Runtimes[0].State != StateInstalled || res.Runtimes[0].Dir != runtimeDir {
		t.Fatalf("runtime result = %+v", res.Runtimes[0])
	}
	if err := llamapack.Verify(runtimeDir, "linux-amd64-cpu"); err != nil {
		t.Fatalf("installed runtime does not verify: %v", err)
	}
	for _, want := range []Action{ActionStart, ActionDownloaded, ActionInstall, ActionInstalled} {
		if !events.has(StageRuntime, want) {
			t.Errorf("runtime events missing %q: %+v", want, events.events)
		}
	}
	if !events.has(StageModel, ActionFetched) {
		t.Errorf("model events missing fetched: %+v", events.events)
	}

	cfg, err := res.ModelConfig("local-chat")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ID != "local-chat" || cfg.Path != filepath.Join(dir, "models", "tiny", "model.gguf") || cfg.Options.Library != runtimeDir {
		t.Fatalf("ModelConfig = %+v", cfg)
	}
	if cfg.Options.MMProj != "" {
		t.Fatalf("unexpected MMProj %q", cfg.Options.MMProj)
	}

	// A second run reuses both the runtime and the model file offline.
	hits := archiveHits.Load()
	hitsHF := hf.hits.Load()
	res, err = Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: hfCacheDir(t), Endpoint: hfSrv.URL, Offline: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Runtimes[0].State != StatePresent || res.Files[0].State != StatePresent {
		t.Fatalf("second run = %+v %+v", res.Runtimes[0], res.Files[0])
	}
	if archiveHits.Load() != hits || hf.hits.Load() != hitsHF {
		t.Fatal("second run contacted the network")
	}

	// A damaged runtime is reported with NoRepair and repaired otherwise.
	if err := os.WriteFile(filepath.Join(runtimeDir, "libllama.so"), []byte("bad"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: hfCacheDir(t), Endpoint: hfSrv.URL, NoRepair: true,
	}); err == nil {
		t.Fatal("NoRepair accepted a damaged runtime")
	}
	res, err = Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: hfCacheDir(t), Endpoint: hfSrv.URL, HTTPClient: archiveSrv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Runtimes[0].State != StateInstalled || llamapack.Verify(runtimeDir, "linux-amd64-cpu") != nil {
		t.Fatalf("runtime was not repaired: %+v", res.Runtimes[0])
	}
}

func TestEnsureRuntimeExplicit(t *testing.T) {
	archive := llamaArchive(t, map[string]string{"libllama.so": "llama"})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(archive)
	}))
	defer srv.Close()
	useFakeLlamaArchive(t, srv.URL, "fake-llama.tar.gz", archive)
	rt, err := PlanRuntime(RuntimeLlama, hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	rr, err := EnsureRuntime(context.Background(), rt, Options{Dir: dir, HTTPClient: srv.Client()})
	if err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(dir, "lib", llamapack.Version, "linux-amd64-cpu")
	if rr.State != StateInstalled || rr.Dir != want {
		t.Fatalf("runtime = %+v", rr)
	}
	// Explicit EnsureRuntime rejects an unsupported target.
	bad, err := PlanRuntime(RuntimeMLX, hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := EnsureRuntime(context.Background(), bad, Options{Dir: dir}); err == nil {
		t.Fatal("EnsureRuntime accepted an unsupported target")
	}
}

func TestEnsureSkipsUnsupportedRuntime(t *testing.T) {
	body := []byte("tiny-model-bytes")
	cat := oneFileCatalog("tiny", catalog.HardwareCPU, body)
	hf := newFakeHF(t, map[string][]byte{"tiny.gguf": body})
	srv := httptest.NewServer(hf)
	defer srv.Close()
	plan, err := PlanFromCatalog(context.Background(), cat, "tiny", Host{GOOS: "plan9", GOARCH: "mips", Profile: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	var events eventLog
	dir := t.TempDir()
	res, err := Ensure(context.Background(), plan, Options{
		Dir: dir, CacheDir: hfCacheDir(t), Endpoint: srv.URL, Progress: events.add,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Runtimes[0].State != StateSkipped || res.Runtimes[0].Dir != "" || res.Files[0].State != StateFetched {
		t.Fatalf("result = %+v %+v", res.Runtimes[0], res.Files[0])
	}
	if !events.has(StageRuntime, ActionSkip) {
		t.Fatalf("events = %+v", events.events)
	}
	// There is no pure-Go engine: without llama.cpp the GGUF has no config.
	if _, err := res.ModelConfig("local-chat"); err == nil || !strings.Contains(err.Error(), "needs the llama.cpp runtime") {
		t.Fatalf("CPU text model without llama.cpp: %v", err)
	}
}

func TestEnsureRefusesEscapingPaths(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	cases := []*ModelPlan{
		{Model: catalog.Model{Name: "x", Hardware: catalog.HardwareCPU}, Files: []FilePlan{{Role: catalog.RoleWeights, RelPath: "../outside"}}},
		{Model: catalog.Model{Name: "../../outside", Hardware: catalog.HardwareCPU}, Files: []FilePlan{{Role: catalog.RoleWeights, RelPath: "models/x/model.gguf"}}},
		{Model: catalog.Model{Name: "x", Hardware: catalog.HardwareCPU}, Runtimes: []RuntimePlan{{Runtime: RuntimeLlama, Version: llamapack.Version, Target: "linux-amd64-cpu", RelDir: "../../escape"}}},
	}
	for i, plan := range cases {
		if _, err := Ensure(ctx, plan, Options{Dir: dir, SkipRuntimes: i == 2}); err == nil || !strings.Contains(err.Error(), "escapes") {
			t.Errorf("case %d: err = %v, want escaping path error", i, err)
		}
	}
	rt := RuntimePlan{Runtime: RuntimeLlama, Version: llamapack.Version, Target: "linux-amd64-cpu", RelDir: "../../escape"}
	if _, err := EnsureRuntime(ctx, rt, Options{Dir: dir}); err == nil || !strings.Contains(err.Error(), "escapes") {
		t.Errorf("EnsureRuntime err = %v", err)
	}
}

func TestEnsureRuntimeExplicitLibDirNeedsNoHome(t *testing.T) {
	t.Setenv("HOME", "")
	t.Setenv("TINGLY_INFER_DIR", "")
	archive := llamaArchive(t, map[string]string{"libllama.so": "llama"})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(archive)
	}))
	defer srv.Close()
	useFakeLlamaArchive(t, srv.URL, "fake-llama.tar.gz", archive)
	rt, err := PlanRuntime(RuntimeLlama, hostLinuxCPU())
	if err != nil {
		t.Fatal(err)
	}
	libDir := t.TempDir()
	rr, err := EnsureRuntime(context.Background(), rt, Options{LibDir: libDir, HTTPClient: srv.Client()})
	if err != nil {
		t.Fatal(err)
	}
	if rr.Dir != filepath.Join(libDir, llamapack.Version, "linux-amd64-cpu") {
		t.Fatalf("runtime dir = %q", rr.Dir)
	}
}
