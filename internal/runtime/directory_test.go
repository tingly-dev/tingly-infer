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
	"testing"
	"testing/synctest"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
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

// TestDirectoryCheckpoints exercises the real CPU decoders in the same process.
// The fixture directory is temporary and never modifies the source weights.
func TestDirectoryCheckpoints(t *testing.T) {
	a, b := os.Getenv("TINGLY_QWEN"), os.Getenv("TINGLY_QWEN3")
	if a == "" || b == "" {
		t.Skip("set TINGLY_QWEN and TINGLY_QWEN3")
	}
	path := t.TempDir()
	add := func(name, src string) { t.Helper(); addCheckpoint(t, path, name, src) }
	add("first.gguf", a)
	d, err := OpenDirectory(path)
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
	file, lib := os.Getenv("TINGLY_SMOL_Q4"), os.Getenv("YZMA_LIB")
	if file == "" || lib == "" {
		t.Skip("set TINGLY_SMOL_Q4 and YZMA_LIB")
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
	file, lib := os.Getenv("TINGLY_SMOL_Q4"), os.Getenv("YZMA_LIB")
	if file == "" || lib == "" {
		t.Skip("set TINGLY_SMOL_Q4 and YZMA_LIB")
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
