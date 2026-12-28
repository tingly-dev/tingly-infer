package runtime

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/parallel"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

func TestPrepareRollback(t *testing.T) {
	closed := 0
	keep := &endpoint{close: func() error { t.Fatal("closed active model"); return nil }}
	old := map[string]*endpoint{"a": keep}
	paths := map[string]string{"a": "same", "b": "new", "c": "broken"}
	loadErr := errors.New("load failed")
	_, err := prepareRoutes(paths, old, func(path, id string) (*endpoint, error) {
		switch id {
		case "a":
			t.Fatal("reloaded unchanged model")
		case "b":
			return &endpoint{close: func() error { closed++; return nil }}, nil
		}
		return nil, loadErr
	})
	if !errors.Is(err, loadErr) || closed != 1 {
		t.Fatalf("error %v, closed %d", err, closed)
	}
}

func TestDirectorySwap(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		closed := false
		keep := &endpoint{admission: scheduler.NewAdmission(1, 0, 0), close: func() error { return nil }}
		old := &endpoint{caps: Capabilities{Streaming: true}, admission: scheduler.NewAdmission(1, 0, 0), close: func() error { closed = true; return nil },
			generate: func(_ context.Context, _ []contracts.Message, _ contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
				if err := emit("begin"); err != nil {
					return contracts.Result{}, err
				}
				<-release
				return contracts.Result{FinishReason: "stop"}, emit("end")
			}}
		routes := map[string]*endpoint{"old": old, "keep": keep}
		d := &Directory{current: &snapshot{routes: routes, handler: modelHandler(routes)}}
		call := func(w *httptest.ResponseRecorder) {
			d.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"old","stream":true}`)))
		}
		stream := httptest.NewRecorder()
		go call(stream)
		synctest.Wait()
		if !stream.Flushed {
			t.Fatal("stream not started")
		}
		next := map[string]*endpoint{"keep": keep}
		go func() {
			d.change.Lock()
			defer d.change.Unlock()
			if err := d.replace(&snapshot{routes: next, handler: modelHandler(next)}); err != nil {
				t.Error(err)
			}
		}()
		synctest.Wait()
		if closed || !slices.Equal(d.IDs(), []string{"keep"}) {
			t.Fatal("failed to publish while draining")
		}
		retired := httptest.NewRecorder()
		call(retired)
		if retired.Code != 404 {
			t.Fatal(retired.Code)
		}
		close(release)
		synctest.Wait()
		if !closed || !strings.Contains(stream.Body.String(), "[DONE]") {
			t.Fatal("stream did not drain before close")
		}
		if err := d.Close(); err != nil {
			t.Fatal(err)
		}
		if !errors.Is(d.Reload(), os.ErrClosed) {
			t.Fatal("reopened after close")
		}
	})
}

func TestDirectoryRejectsEmptyAndBadReload(t *testing.T) {
	path := t.TempDir()
	if _, err := OpenDirectory(path); err == nil {
		t.Fatal("empty directory accepted")
	}
	routes := map[string]*endpoint{"active": {close: func() error { return nil }}}
	d := &Directory{path: path, current: &snapshot{routes: routes, handler: modelHandler(routes)}}
	defer d.Close()
	if err := os.WriteFile(filepath.Join(path, "unknown.GGUF"), []byte("bad"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := d.Reload(); err == nil {
		t.Fatal("accepted invalid file")
	}
	w := httptest.NewRecorder()
	d.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if w.Code != 200 || !strings.Contains(w.Body.String(), `"id":"active"`) {
		t.Fatal(w.Body)
	}
}

// TestDirectoryCheckpoints exercises real llama.cpp checkpoints in the same
// process. The fixture directory is temporary and never modifies the source
// weights.
func TestDirectoryCheckpoints(t *testing.T) {
	a, b, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("TINGLY_QWEN3"), testassets.Getenv("YZMA_LIB")
	if a == "" || b == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN, TINGLY_QWEN3 and YZMA_LIB")
	}
	path := t.TempDir()
	add := func(name, src string) { t.Helper(); addCheckpoint(t, path, name, src) }
	add("first.gguf", a)
	d, err := OpenDirectoryWithOptions(path, CPUOptions{Library: lib})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	list := func(want ...string) {
		w := httptest.NewRecorder()
		d.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
		var resp struct{ Data []struct{ ID string } }
		if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, item := range resp.Data {
			ids = append(ids, item.ID)
		}
		if !slices.Equal(ids, want) {
			t.Fatalf("listed %v, want %v", ids, want)
		}
	}
	list(model.QwenID)
	add("second.gguf", b)
	if err := d.Reload(); err != nil {
		t.Fatal(err)
	}
	list(model.QwenID, model.Qwen3ID)
	ask := func(id string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		body := `{"model":"` + id + `","messages":[{"role":"user","content":"中国的首都是哪里？请简短回答。"}],"max_tokens":32}`
		d.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
		return w
	}
	t.Run("parallel", func(t *testing.T) {
		for _, id := range d.IDs() {
			t.Run(id, func(t *testing.T) {
				t.Parallel()
				w := ask(id)
				if w.Code != 200 || !strings.Contains(w.Body.String(), "北京") || !strings.Contains(w.Body.String(), `"model":"`+id+`"`) {
					t.Errorf("%s: %d %s", id, w.Code, w.Body)
				}
			})
		}
	})
	add("duplicate.gguf", b)
	if err := d.Reload(); err == nil {
		t.Fatal("accepted duplicate model")
	}
	list(model.QwenID, model.Qwen3ID)
	for _, name := range []string{"duplicate.gguf", "first.gguf"} {
		if err := os.Rename(filepath.Join(path, name), filepath.Join(path, name+".disabled")); err != nil {
			t.Fatal(err)
		}
	}
	if err := d.Reload(); err != nil {
		t.Fatal(err)
	}
	list(model.Qwen3ID)
	if w := ask(model.QwenID); w.Code != 404 {
		t.Fatal(w.Code)
	}
	if w := ask(model.Qwen3ID); w.Code != 200 {
		t.Fatal(w.Body)
	}
}

func addCheckpoint(t *testing.T, path, name, src string) {
	t.Helper()
	dst := filepath.Join(path, name)
	src, err := filepath.EvalSymlinks(src)
	if err != nil {
		t.Fatal(err)
	}
	if os.Link(src, dst) == nil {
		return
	}
	in, err := os.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		t.Fatal(err)
	}
	_, err = io.Copy(out, in)
	if err = errors.Join(err, out.Close()); err != nil {
		t.Fatal(err)
	}
}
func TestUnpinnedReload(t *testing.T) {
	file, lib := os.Getenv("TINGLY_SMOL_Q4"), testassets.Getenv("YZMA_LIB")
	if file == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_SMOL_Q4 and YZMA_LIB")
	}
	dir := t.TempDir()
	addCheckpoint(t, dir, "one.gguf", file)
	opts := CPUOptions{Library: lib, Context: 512}
	d, err := OpenDirectoryWithOptions(dir, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	id := d.IDs()[0]
	before := d.current.routes[id]
	if before.spec.Pinned {
		t.Fatal("expected an unpinned checkpoint")
	}
	if err := os.Rename(filepath.Join(dir, "one.gguf"), filepath.Join(dir, "two.gguf")); err != nil {
		t.Fatal(err)
	}
	if err := d.Reload(); err != nil || d.current.routes[id] != before {
		t.Fatal("rename reloaded model", err)
	}
	addCheckpoint(t, dir, "duplicate.gguf", file)
	if err := d.Reload(); err == nil || !strings.Contains(err.Error(), "duplicate") || d.current.routes[id] != before {
		t.Fatal("duplicate changed snapshot", err)
	}
}

func TestTemplateReload(t *testing.T) {
	file, lib := os.Getenv("TINGLY_SMOL_Q4"), testassets.Getenv("YZMA_LIB")
	if file == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_SMOL_Q4 and YZMA_LIB")
	}
	dir := t.TempDir()
	addCheckpoint(t, dir, "one.gguf", file)
	opts := CPUOptions{Library: lib, Context: 512, PrefixSlots: 1}
	opts.Template.File = filepath.Join(dir, "override.jinja")
	write := func(s string) {
		t.Helper()
		if err := os.WriteFile(opts.Template.File, []byte(s), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("first{{messages[0].content}}")
	d, err := OpenDirectoryWithOptions(dir, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	id := d.IDs()[0]
	old := d.current.routes[id]
	write("{{ messages")
	if err := d.Reload(); err == nil || d.current.routes[id] != old {
		t.Fatal("malformed template replaced working snapshot", err)
	}
	write("second{{messages[0].content}}")
	if err := d.Reload(); err != nil {
		t.Fatal(err)
	}
	next := d.current.routes[id]
	if next == old || next.prefixes == old.prefixes || next.spec.TemplateSHA == old.spec.TemplateSHA {
		t.Fatal("stale template cache")
	}
}

// textFixture builds the same metadata-only decoder header used by model
// tests, so directory scans can run without a native library.
func textFixture(t testing.TB, rows uint32) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		t.Helper()
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(2))
	write(uint64(9))
	for _, kv := range [][2]string{
		{"general.name", "Qwen / FAKE!"}, {"general.architecture", "llama"},
		{"tokenizer.ggml.model", "gpt2"}, {"tokenizer.ggml.pre", "smollm"},
		{"tokenizer.chat_template", "<|im_start|>user<|im_end|>"},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	for _, kv := range []struct {
		key string
		n   uint32
	}{{"llama.context_length", 1024}, {"general.file_type", 15}, {"split.count", 1}} {
		str(kv.key)
		write(uint32(4))
		write(kv.n)
	}
	str("tokenizer.ggml.tokens")
	write(uint32(9))
	write(uint32(8))
	write(uint64(3))
	str("<|im_start|>")
	str("<|im_end|>")
	str("x")
	str("token_embd.weight")
	write(uint32(2))
	write(uint64(2))
	write(uint64(rows))
	write(uint32(0))
	write(uint64(0))
	str("blk.0.attn_norm.weight")
	write(uint32(1))
	write(uint64(2))
	write(uint32(0))
	write(uint64(32))
	return append(b.Bytes(), make([]byte, 96)...)
}

// TestDirectoryAudioProjectorSwap mirrors the vision reload test with an
// audio-only projector: a rename reuses the instance, while the same weights
// with changed audio projector content refuses the update.
func TestDirectoryAudioProjectorSwap(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(modelPath, textFixture(t, 3), 0o600); err != nil {
		t.Fatal(err)
	}
	projPath := filepath.Join(dir, "audio.gguf")
	if err := os.WriteFile(projPath, audioProjectorFixture(t, 1), 0o600); err != nil {
		t.Fatal(err)
	}
	opts := CPUOptions{MMProj: projPath}
	spec, err := model.ResolveWith(modelPath, false, nil, opts.Template)
	if err != nil {
		t.Fatal(err)
	}
	if spec, err = model.WithProjector(spec, projPath, false); err != nil {
		t.Fatal(err)
	}
	if !spec.Audio || spec.Vision || spec.Projector.Role != model.RoleAudioProjector {
		t.Fatalf("audio projector not declared: %+v", spec.Info)
	}
	old := map[string]*endpoint{spec.ID: {spec: spec}}

	routes, err := scanModels(dir, old, opts, false)
	if err != nil || routes[spec.ID] != old[spec.ID] {
		t.Fatalf("unchanged audio projector did not reuse the instance: %v", err)
	}

	// Renaming the audio projector keeps its content identity.
	renamed := filepath.Join(dir, "audio-renamed.gguf")
	if err := os.Rename(projPath, renamed); err != nil {
		t.Fatal(err)
	}
	opts.MMProj = renamed
	if routes, err = scanModels(dir, old, opts, false); err != nil || routes[spec.ID] != old[spec.ID] {
		t.Fatalf("renamed audio projector did not reuse the instance: %v", err)
	}

	// Same weights, different audio projector: refuse the whole update.
	if err := os.WriteFile(renamed, audioProjectorFixture(t, 2), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := scanModels(dir, old, opts, false); err == nil || !strings.Contains(err.Error(), "projector changed") || !strings.Contains(err.Error(), spec.ID) {
		t.Fatalf("swapped audio projector accepted: %v", err)
	}
}

func audioProjectorFixture(t testing.TB, marker byte) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		t.Helper()
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(0))
	write(uint64(5))
	for _, kv := range [][2]string{
		{"general.architecture", "clip"}, {"general.type", "mmproj"},
		{"clip.projector_type", "lfm2a"},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	str("clip.has_vision_encoder")
	write(uint32(7))
	b.WriteByte(0)
	str("clip.has_audio_encoder")
	write(uint32(7))
	b.WriteByte(1)
	b.Write(bytes.Repeat([]byte{marker}, 64))
	return b.Bytes()
}

func projectorFixture(t testing.TB, marker byte) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		t.Helper()
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(0))
	write(uint64(3))
	for _, kv := range [][2]string{
		{"general.architecture", "clip"}, {"general.type", "mmproj"},
		{"clip.projector_type", "mlp"},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	b.Write(bytes.Repeat([]byte{marker}, 64))
	return b.Bytes()
}

// TestDirectoryProjectorSwap proves the scanner re-hashes the projector on
// every scan, reuses the instance when both digests match, and refuses a
// same-weights update whose projector changed.
func TestDirectoryProjectorSwap(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(modelPath, textFixture(t, 3), 0o600); err != nil {
		t.Fatal(err)
	}
	// Deliberately keep the projector in the scanned directory: it is a
	// declared component, not a checkpoint of its own.
	projPath := filepath.Join(dir, "proj.gguf")
	if err := os.WriteFile(projPath, projectorFixture(t, 1), 0o600); err != nil {
		t.Fatal(err)
	}
	opts := CPUOptions{MMProj: projPath}
	spec, err := model.ResolveWith(modelPath, false, nil, opts.Template)
	if err != nil {
		t.Fatal(err)
	}
	if spec, err = model.WithProjector(spec, projPath, false); err != nil {
		t.Fatal(err)
	}
	old := map[string]*endpoint{spec.ID: {spec: spec}}

	routes, err := scanModels(dir, old, opts, false)
	if err != nil || routes[spec.ID] != old[spec.ID] {
		t.Fatalf("unchanged projector did not reuse the instance: %v", err)
	}

	// Renaming the projector keeps its content identity.
	renamed := filepath.Join(dir, "proj-renamed.gguf")
	if err := os.Rename(projPath, renamed); err != nil {
		t.Fatal(err)
	}
	opts.MMProj = renamed
	if routes, err = scanModels(dir, old, opts, false); err != nil || routes[spec.ID] != old[spec.ID] {
		t.Fatalf("renamed projector did not reuse the instance: %v", err)
	}

	// Same weights, different projector: refuse the whole update.
	if err := os.WriteFile(renamed, projectorFixture(t, 2), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := scanModels(dir, old, opts, false); err == nil || !strings.Contains(err.Error(), "projector changed") || !strings.Contains(err.Error(), spec.ID) {
		t.Fatalf("swapped projector accepted: %v", err)
	}
}

// writeScannedModels creates one metadata-only checkpoint per row count, so
// every file has a distinct content digest, ID and spec.
func writeScannedModels(t *testing.T, dir string, rows ...uint32) {
	t.Helper()
	for i, n := range rows {
		name := string(rune('a'+i)) + ".gguf"
		if err := os.WriteFile(filepath.Join(dir, name), textFixture(t, n), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

// TestDirectoryScanResolvesConcurrently proves the pool starts several
// resolvers at once while endpoint loading stays serial.
func TestDirectoryScanResolvesConcurrently(t *testing.T) {
	dir := t.TempDir()
	writeScannedModels(t, dir, 3, 4, 5)
	workers := parallel.Workers(3)
	if workers < 2 {
		t.Skipf("host allows %d resolver", workers)
	}

	var active, peak, loads, loadPeak atomic.Int64
	release := make(chan struct{})
	var arrived atomic.Int64
	resolve := func(file string, live map[string]*model.Spec, o model.ResolveOptions) (model.Spec, error) {
		n := active.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		if arrived.Add(1) == int64(workers) {
			close(release)
		}
		select {
		case <-release:
		case <-time.After(10 * time.Second):
			t.Errorf("only %d of %d resolvers started", arrived.Load(), workers)
		}
		active.Add(-1)
		return model.ResolveConfigured(file, false, live, o)
	}
	load := func(path string, spec model.Spec) (*endpoint, error) {
		n := loads.Add(1)
		for {
			p := loadPeak.Load()
			if n <= p || loadPeak.CompareAndSwap(p, n) {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
		loads.Add(-1)
		return &endpoint{spec: spec, close: func() error { return nil }}, nil
	}
	routes, stats, err := scanModelsWith(dir, nil, CPUOptions{}, false, resolve, load)
	if err != nil {
		t.Fatal(err)
	}
	if got := peak.Load(); got != int64(workers) {
		t.Fatalf("peak resolvers %d, want %d", got, workers)
	}
	if stats.models != 3 || stats.workers != workers {
		t.Fatalf("stats %+v", stats)
	}
	if routes == nil || len(routes) != 3 {
		t.Fatalf("routes %v", routes)
	}
	if got := loadPeak.Load(); got != 1 {
		t.Fatalf("loads overlapped: peak %d", got)
	}
}

// TestDirectoryScanFailureJoinsWorkers proves a failing file is reported, no
// new work starts after it, and every resolver that did start has exited
// before the scan returns.
func TestDirectoryScanFailureJoinsWorkers(t *testing.T) {
	dir := t.TempDir()
	writeScannedModels(t, dir, 3, 4)
	if workers := parallel.Workers(2); workers < 2 {
		t.Skipf("host allows %d resolver", workers)
	}
	var active, begun atomic.Int64
	release := make(chan struct{})
	failed := make(chan struct{})
	resolve := func(file string, live map[string]*model.Spec, o model.ResolveOptions) (model.Spec, error) {
		active.Add(1)
		defer active.Add(-1)
		begun.Add(1)
		if filepath.Base(file) == "a.gguf" {
			// Let the other file enter the pool first, so the test observes a
			// failure while a resolver is still running.
			deadline := time.Now().Add(10 * time.Second)
			for begun.Load() < 2 && time.Now().Before(deadline) {
				time.Sleep(time.Millisecond)
			}
			close(failed)
			return model.Spec{}, errors.New("injected resolve failure")
		}
		select {
		case <-release:
		case <-time.After(10 * time.Second):
		}
		return model.Spec{}, nil
	}
	var loads atomic.Int64
	load := func(path string, spec model.Spec) (*endpoint, error) {
		loads.Add(1)
		return &endpoint{spec: spec, close: func() error { return nil }}, nil
	}
	done := make(chan struct{})
	var err error
	go func() {
		defer close(done)
		_, _, err = scanModelsWith(dir, nil, CPUOptions{}, false, resolve, load)
	}()
	<-failed
	// The failure is known, but the scan still has to join the resolver it
	// started instead of returning over a live goroutine.
	select {
	case <-done:
		// Only reachable if the other resolver finished on its own; with the
		// release channel still open that would mean it was abandoned.
		t.Fatal("scan returned before joining running resolvers")
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	<-done
	if err == nil || !strings.Contains(err.Error(), "injected resolve failure") {
		t.Fatalf("error %v", err)
	}
	if n := loads.Load(); n != 0 {
		t.Fatalf("loaded %d endpoints after a failed resolve", n)
	}
	if n := active.Load(); n != 0 {
		t.Fatalf("%d resolvers still running", n)
	}
}

// TestDirectoryScanDuplicateRejected covers a duplicate ID found after the
// concurrent resolve: the whole update is rejected and nothing is loaded.
func TestDirectoryScanDuplicateRejected(t *testing.T) {
	dir := t.TempDir()
	fixture := textFixture(t, 3)
	for _, name := range []string{"a.gguf", "b.gguf"} {
		if err := os.WriteFile(filepath.Join(dir, name), fixture, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var loads atomic.Int64
	routes, _, err := scanModelsWith(dir, nil, CPUOptions{}, false,
		func(file string, live map[string]*model.Spec, o model.ResolveOptions) (model.Spec, error) {
			return model.ResolveConfigured(file, false, live, o)
		},
		func(path string, spec model.Spec) (*endpoint, error) {
			loads.Add(1)
			return &endpoint{spec: spec, close: func() error { return nil }}, nil
		})
	if err == nil || !strings.Contains(err.Error(), "duplicate checkpoint") {
		t.Fatalf("duplicate accepted: %v", err)
	}
	if routes != nil || loads.Load() != 0 {
		t.Fatalf("published %v after %d loads", routes, loads.Load())
	}
}

// TestDirectoryConcurrentReloadKeepsSnapshot proves a scan failure leaves the
// live snapshot and its instances untouched.
func TestDirectoryConcurrentReloadKeepsSnapshot(t *testing.T) {
	dir := t.TempDir()
	writeScannedModels(t, dir, 3)
	if err := os.WriteFile(filepath.Join(dir, "zz-bad.gguf"), []byte("not a GGUF"), 0o600); err != nil {
		t.Fatal(err)
	}
	keep := &endpoint{close: func() error { return nil }}
	routes := map[string]*endpoint{"active": keep}
	d := &Directory{path: dir, current: &snapshot{routes: routes, handler: modelHandler(routes)}}
	defer d.Close()
	if err := d.Reload(); err == nil {
		t.Fatal("accepted a corrupt checkpoint")
	}
	if d.current.routes["active"] != keep || len(d.IDs()) != 1 {
		t.Fatalf("snapshot changed: %v", d.IDs())
	}
}

// TestDirectoryScanReusesInstances covers the reuse rule under the pool: an
// unchanged model keeps its endpoint, tokenizer, cache and admission slot.
func TestDirectoryScanReusesInstances(t *testing.T) {
	dir := t.TempDir()
	writeScannedModels(t, dir, 3, 4)
	old := map[string]*endpoint{}
	for _, name := range []string{"a.gguf", "b.gguf"} {
		file := filepath.Join(dir, name)
		spec, err := model.ResolveConfigured(file, false, nil, model.ResolveOptions{})
		if err != nil {
			t.Fatal(err)
		}
		old[spec.ID] = &endpoint{spec: spec, close: func() error { return nil }}
	}
	var loads atomic.Int64
	routes, _, err := scanModelsWith(dir, old, CPUOptions{}, false,
		func(file string, live map[string]*model.Spec, o model.ResolveOptions) (model.Spec, error) {
			return model.ResolveConfigured(file, false, live, o)
		},
		func(path string, spec model.Spec) (*endpoint, error) {
			loads.Add(1)
			return &endpoint{spec: spec, close: func() error { return nil }}, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	if loads.Load() != 0 || len(routes) != 2 {
		t.Fatalf("loads %d routes %d", loads.Load(), len(routes))
	}
	for id, ep := range old {
		if routes[id] != ep {
			t.Fatalf("%s was not reused", id)
		}
	}
}

// TestPinnedScanRehashesProjector proves pinned admission never trusts the
// digest cache for the projector, while an unpinned scan may reuse it.
func TestPinnedScanRehashesProjector(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "proj.gguf")
	if err := os.WriteFile(file, projectorFixture(t, 1), 0o600); err != nil {
		t.Fatal(err)
	}
	st, err := os.Stat(file)
	if err != nil {
		t.Fatal(err)
	}
	cache := model.NewModelDigestCache()
	fake := strings.Repeat("0", 64)
	cache.Store(file, st, fake)
	opts := CPUOptions{}
	opts.SetDigestCache(cache)

	info, err := model.ResolveProjectorCached(file, projectorCache(opts, true))
	if err != nil || info.SHA256 == fake {
		t.Fatalf("pinned scan trusted the cache: %+v %v", info, err)
	}
	if info, err = model.ResolveProjectorCached(file, projectorCache(opts, false)); err != nil || info.SHA256 != fake {
		t.Fatalf("unpinned scan did not reuse the cache: %+v %v", info, err)
	}
}

// TestDirectoryScanProjectorErrorWins covers the preserved error precedence:
// a bad projector is reported even when a checkpoint also fails.
func TestDirectoryScanProjectorErrorWins(t *testing.T) {
	dir := t.TempDir()
	writeScannedModels(t, dir, 3)
	opts := CPUOptions{MMProj: filepath.Join(dir, "missing.gguf")}
	_, _, err := scanModelsWith(dir, nil, opts, false,
		func(file string, live map[string]*model.Spec, o model.ResolveOptions) (model.Spec, error) {
			return model.Spec{}, errors.New("checkpoint failure")
		},
		func(path string, spec model.Spec) (*endpoint, error) {
			t.Fatal("loaded a model after a projector failure")
			return nil, nil
		})
	if err == nil || !strings.Contains(err.Error(), "projector") || strings.Contains(err.Error(), "checkpoint") {
		t.Fatalf("error %v", err)
	}
}
