package eval

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// ggufFixture builds a minimal valid GGUF header: no tensors and either no
// metadata (a stable-diffusion.cpp diffusion fixture) or one
// general.architecture string entry.
func ggufFixture(t *testing.T, arch string) []byte {
	t.Helper()
	var b bytes.Buffer
	b.WriteString("GGUF")
	write := func(v any) {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) {
		write(uint64(len(s)))
		b.WriteString(s)
	}
	write(uint32(3))
	write(uint64(0)) // tensor count
	if arch != "" {
		write(uint64(1))
		str("general.architecture")
		write(uint32(8)) // GGUF string value type
		str(arch)
	} else {
		write(uint64(0)) // metadata kv count
	}
	// The parser requires the tensor data section start (32-byte aligned)
	// to be within the buffer.
	if rem := b.Len() % 32; rem != 0 {
		b.Write(make([]byte, 32-rem))
	}
	return b.Bytes()
}

func writeTemp(t *testing.T, dir, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestIsImageModelPath(t *testing.T) {
	dir := t.TempDir()
	diffusion := writeTemp(t, dir, "sd-turbo.gguf", ggufFixture(t, ""))
	text := writeTemp(t, dir, "qwen.gguf", ggufFixture(t, "qwen2"))
	sdArch := writeTemp(t, dir, "sd-arch.gguf", ggufFixture(t, "sd"))
	sd3Arch := writeTemp(t, dir, "sd3.gguf", ggufFixture(t, "sd3"))
	fluxArch := writeTemp(t, dir, "flux.gguf", ggufFixture(t, "flux"))
	safetensors := writeTemp(t, dir, "component.safetensors", append(func() []byte {
		b := make([]byte, 8)
		binary.LittleEndian.PutUint64(b, 8)
		return b
	}(), []byte(`{"x":{}}`)...))
	garbage := writeTemp(t, dir, "garbage.gguf", []byte("not a model"))
	truncated := writeTemp(t, dir, "truncated.gguf", []byte("GG"))

	cases := []struct {
		path string
		want bool
	}{
		{diffusion, true},
		{text, false},
		{sdArch, true},
		{sd3Arch, true},
		{fluxArch, true},
		{safetensors, true},
		{garbage, false},
		{truncated, false},
	}
	for _, tc := range cases {
		if got := isImageModelPath(tc.path); got != tc.want {
			t.Errorf("isImageModelPath(%s) = %v, want %v", filepath.Base(tc.path), got, tc.want)
		}
	}

	ref, err := ResolveModel(context.Background(), diffusion, nil)
	if err != nil {
		t.Fatalf("resolve diffusion path: %v", err)
	}
	if !ref.Image || ref.Source != "path" {
		t.Fatalf("diffusion ref: %+v", ref)
	}
	ref, err = ResolveModel(context.Background(), text, nil)
	if err != nil || ref.Image {
		t.Fatalf("text ref: %+v %v", ref, err)
	}
	t.Setenv("TINGLY_IMG_PATH", diffusion)
	ref, err = ResolveModel(context.Background(), "env:TINGLY_IMG_PATH", nil)
	if err != nil || !ref.Image || ref.Source != "env" {
		t.Fatalf("env image ref: %+v %v", ref, err)
	}
}

func TestHintsApplyToPathAndEnvModels(t *testing.T) {
	dir := t.TempDir()
	emptyHome := t.TempDir()
	t.Setenv("HOME", emptyHome)
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "install"))
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")

	model := writeTemp(t, dir, "weights/model.gguf", []byte("weights"))
	projector := writeTemp(t, dir, "weights/mmproj.gguf", []byte("projector"))
	adapter := writeTemp(t, dir, "weights/adapter.gguf", []byte("adapter"))
	hints := []ModelHint{{
		Catalog:      "smolvlm-256m",
		Env:          "TINGLY_EVAL_VLM",
		ProjectorEnv: "TINGLY_EVAL_MMPROJ",
		AdapterEnv:   "TINGLY_EVAL_LORA",
		Adapter:      "astro",
	}}
	t.Setenv("TINGLY_EVAL_VLM", model)
	t.Setenv("TINGLY_EVAL_MMPROJ", projector)
	t.Setenv("TINGLY_EVAL_LORA", adapter)

	// Direct path: projector and adapter env hints both apply.
	ref, err := ResolveModel(context.Background(), model, hints)
	if err != nil {
		t.Fatalf("path with hints: %v", err)
	}
	if ref.Source != "path" || ref.ProjectorPath != projector {
		t.Fatalf("path ref projector: %+v", ref)
	}
	wantSHA, _ := FileSHA256(adapter)
	if ref.AdapterName != "astro" || ref.AdapterPath != adapter || ref.AdapterSHA256 != wantSHA {
		t.Fatalf("path ref adapter: %+v", ref)
	}

	// env:VAR model value: hints apply the same way.
	ref, err = ResolveModel(context.Background(), "env:TINGLY_EVAL_VLM", hints)
	if err != nil {
		t.Fatalf("env model with hints: %v", err)
	}
	if ref.Source != "env" || ref.ProjectorPath != projector || ref.AdapterPath != adapter {
		t.Fatalf("env ref: %+v", ref)
	}

	// A configured projector_env pointing at a missing file is an explicit error.
	t.Setenv("TINGLY_EVAL_MMPROJ", filepath.Join(dir, "weights/missing-proj.gguf"))
	if _, err := ResolveModel(context.Background(), model, hints); err == nil || !IsModelNotFound(err) || !strings.Contains(err.Error(), "TINGLY_EVAL_MMPROJ") {
		t.Fatalf("missing projector env file: %v", err)
	}

	// Unset projector_env: a direct-path model that does not match the
	// hinted catalog must not pick up (or fail on) the catalog projector.
	t.Setenv("TINGLY_EVAL_MMPROJ", "")
	installed := writeTemp(t, filepath.Join(dir, "install"), "models/smolvlm-256m/mmproj.gguf", []byte("installed-projector"))
	t.Setenv("TINGLY_EVAL_LORA", "")
	ref, err = ResolveModel(context.Background(), model, hints)
	if err != nil {
		t.Fatalf("unknown path with catalog hint: %v", err)
	}
	if ref.ProjectorPath != "" {
		t.Fatalf("unrelated path got catalog projector %q", ref.ProjectorPath)
	}

	// Only a path whose catalog identity matches the hint uses the catalog projector.
	origIdentity := catalogIdentity
	catalogIdentity = func(context.Context, string, []ModelHint) string { return "smolvlm-256m" }
	t.Cleanup(func() { catalogIdentity = origIdentity })
	ref, err = ResolveModel(context.Background(), model, hints)
	if err != nil {
		t.Fatalf("catalog projector fallback: %v", err)
	}
	if ref.ProjectorPath != installed {
		t.Fatalf("fallback projector = %q, want %q", ref.ProjectorPath, installed)
	}

	// A missing catalog projector error names the catalog model, not the file.
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "empty-install"))
	if _, err := ResolveModel(context.Background(), model, hints); err == nil || !strings.Contains(err.Error(), "smolvlm-256m") {
		t.Fatalf("missing catalog projector error: %v", err)
	}
}

func TestImageLibraryAcceptsFileOrDir(t *testing.T) {
	dir := t.TempDir()
	imagePath := writeTemp(t, dir, "sd.gguf", ggufFixture(t, ""))
	libFile := writeTemp(t, dir, "libstable-diffusion.so", []byte("not a real library"))
	ref, err := ResolveModel(context.Background(), imagePath, nil)
	if err != nil || !ref.Image {
		t.Fatalf("resolve image: %+v %v", ref, err)
	}
	_, err = OpenProcessEngine(ref, "cpu", libFile, "auto", 0)
	if err == nil {
		t.Fatal("loading a bogus library should fail")
	}
	if IsEngineUnavailable(err) || strings.Contains(err.Error(), "is not available") {
		t.Fatalf("existing library file must not be reported unavailable: %v", err)
	}
	// Existing empty directories are unavailable too: the shared library
	// file must actually be present inside.
	_, err = OpenProcessEngine(ref, "cpu", t.TempDir(), "auto", 0)
	if !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "is not available") {
		t.Fatalf("empty library dir should be unavailable: %v", err)
	}
	_, err = OpenProcessEngine(ref, "cpu", filepath.Join(dir, "missing-lib"), "auto", 0)
	if !IsEngineUnavailable(err) || !strings.Contains(err.Error(), "is not available") {
		t.Fatalf("missing library path should be unavailable: %v", err)
	}
}

func TestCatalogIdentityAndSkipReasonForModel(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TINGLY_INFER_DIR", dir)
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")

	if got := CatalogIdentity(context.Background(), "qwen2.5-0.5b", nil); got != "qwen2.5-0.5b" {
		t.Fatalf("catalog name identity = %q", got)
	}
	if got := CatalogIdentity(context.Background(), "no-such-model", nil); got != "" {
		t.Fatalf("unknown model identity = %q", got)
	}
	if got := CatalogIdentity(context.Background(), "env:TINGLY_EVAL_UNSET_ID", nil); got != "" {
		t.Fatalf("unset env identity = %q", got)
	}
	dummy := writeTemp(t, dir, "dummy.gguf", []byte("tiny"))
	if got := CatalogIdentity(context.Background(), dummy, nil); got != "" {
		t.Fatalf("unknown file identity = %q", got)
	}
	if got := CatalogIdentity(context.Background(), "TINGLY_EVAL_UNSET_ID", nil); got != "" {
		t.Fatalf("unset bare env identity = %q", got)
	}

	vision := mustParse(t, suiteYAML(`
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
`))
	vision.Models = ModelHint{Catalog: "smolvlm-256m", Env: "TINGLY_VLM", ProjectorEnv: "TINGLY_MMPROJ"}
	if r := vision.SkipReasonForModel("smolvlm-256m"); r != "" {
		t.Fatalf("matching catalog skipped: %q", r)
	}
	r := vision.SkipReasonForModel("qwen2.5-0.5b")
	if !strings.Contains(r, "smolvlm-256m") || !strings.Contains(r, "qwen2.5-0.5b") {
		t.Fatalf("mismatch reason = %q", r)
	}
	if r := vision.SkipReasonForModel(""); r != "" {
		t.Fatalf("unknown requested catalog skipped: %q", r)
	}

	adapter := mustParse(t, `
suite: lora
version: 1
model_hint:
  catalog: qwen2.5-0.5b
  env: TINGLY_QWEN
  adapter_env: TINGLY_EVAL_UNSET_LORA
  adapter: astro
cases:
  - id: one
    tags: [t]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: a, value: hi}]
`)
	t.Setenv("TINGLY_EVAL_UNSET_LORA", "")
	if r := adapter.SkipReasonForModel("qwen2.5-0.5b"); !strings.Contains(r, "TINGLY_EVAL_UNSET_LORA") {
		t.Fatalf("adapter skip reason = %q", r)
	}
	// A catalog mismatch is reported first so the user does not chase the
	// adapter env only to hit a different skip afterwards.
	if r := adapter.SkipReasonForModel("qwen3-0.6b"); !strings.Contains(r, "needs catalog model") || strings.Contains(r, "TINGLY_EVAL_UNSET_LORA") {
		t.Fatalf("catalog mismatch should precede adapter reason: %q", r)
	}
}

func TestAudioEnvOverride(t *testing.T) {
	root := t.TempDir()
	original := writeTemp(t, root, "benchmark/media/original.wav", []byte("original-wav"))
	overrideRel := "benchmark/media/override.wav"
	writeTemp(t, root, overrideRel, []byte("override-wav"))
	suite := mustParse(t, `
suite: audio
version: 1
models:
  env: TINGLY_EVAL_AUDIO_MODEL
  audio_env: TINGLY_EVAL_AUDIO_OVERRIDE
cases:
  - id: a
    tags: [audio]
    messages:
      - role: user
        content:
          - {type: text, text: hi}
          - {type: audio, path: benchmark/media/original.wav}
    checks: [{type: contains, name: ok, value: ok}]
`)
	eng := newFakeEngine(func(context.Context, []contracts.Message, contracts.ChatOptions) (ChatResult, error) {
		return ChatResult{Text: "ok", FinishReason: "stop"}, nil
	})
	// Unset: the block's own path is used.
	t.Setenv("TINGLY_EVAL_AUDIO_OVERRIDE", "")
	sr := RunSuite(context.Background(), suite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 1 {
		t.Fatalf("unset audio_env: %+v", sr.Cases)
	}
	eng.mu.Lock()
	got := eng.calls[len(eng.calls)-1].Msgs[0].Blocks[1].Source.Data
	eng.mu.Unlock()
	if got != base64.StdEncoding.EncodeToString([]byte("original-wav")) {
		t.Fatalf("unset audio_env data = %q", got)
	}

	// Set: the repo-relative override replaces the block path.
	t.Setenv("TINGLY_EVAL_AUDIO_OVERRIDE", overrideRel)
	sr = RunSuite(context.Background(), suite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 1 {
		t.Fatalf("audio_env override: %+v", sr.Cases)
	}
	eng.mu.Lock()
	got = eng.calls[len(eng.calls)-1].Msgs[0].Blocks[1].Source.Data
	eng.mu.Unlock()
	if got != base64.StdEncoding.EncodeToString([]byte("override-wav")) {
		t.Fatalf("override data = %q", got)
	}

	// A missing override file fails the case naming the override, not the
	// original block path.
	t.Setenv("TINGLY_EVAL_AUDIO_OVERRIDE", "benchmark/media/missing.wav")
	sr = RunSuite(context.Background(), suite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 0 || !strings.Contains(sr.Cases[0].Error, "missing.wav") || strings.Contains(sr.Cases[0].Error, "original.wav") {
		t.Fatalf("missing override: %+v", sr.Cases[0])
	}
	// An override that escapes the repo is rejected.
	t.Setenv("TINGLY_EVAL_AUDIO_OVERRIDE", filepath.Join(root, original))
	sr = RunSuite(context.Background(), suite, eng, RunOptions{RepoRoot: root})
	if sr.Passed != 0 || !strings.Contains(sr.Cases[0].Error, "relative") {
		t.Fatalf("absolute override: %+v", sr.Cases[0])
	}
}

func TestResolveModelMarksExplicitOverrides(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "install"))
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	model := writeTemp(t, dir, "weights/model.gguf", []byte("weights"))
	missing := filepath.Join(dir, "missing.gguf")
	t.Setenv("TINGLY_OVR_ADAPTER", missing)
	t.Setenv("TINGLY_OVR_PROJECTOR", missing)
	t.Setenv("TINGLY_OVR_UNSET", "")

	overrides := []struct {
		name  string
		input string
		hints []ModelHint
		want  string
	}{
		{"adapter_env", model, []ModelHint{{AdapterEnv: "TINGLY_OVR_ADAPTER", Adapter: "astro"}}, "TINGLY_OVR_ADAPTER"},
		{"projector_env", model, []ModelHint{{ProjectorEnv: "TINGLY_OVR_PROJECTOR"}}, "TINGLY_OVR_PROJECTOR"},
		{"env: unset", "env:TINGLY_OVR_UNSET", nil, "TINGLY_OVR_UNSET"},
		{"env: missing file", "env:TINGLY_OVR_ADAPTER", nil, "TINGLY_OVR_ADAPTER"},
		{"bare env missing file", "TINGLY_OVR_ADAPTER", nil, "TINGLY_OVR_ADAPTER"},
		{"bare env unset", "TINGLY_OVR_UNSET", nil, "TINGLY_OVR_UNSET"},
		{"missing model path", filepath.Join(dir, "typo.gguf"), nil, "typo.gguf"},
		{"missing catalog with broken adapter override", "qwen2.5-0.5b", []ModelHint{{Catalog: "qwen2.5-0.5b", AdapterEnv: "TINGLY_OVR_ADAPTER", Adapter: "astro"}}, "TINGLY_OVR_ADAPTER"},
		{"missing catalog with broken projector override", "qwen2.5-0.5b", []ModelHint{{Catalog: "qwen2.5-0.5b", ProjectorEnv: "TINGLY_OVR_PROJECTOR"}}, "TINGLY_OVR_PROJECTOR"},
	}
	for _, tc := range overrides {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ResolveModel(context.Background(), tc.input, tc.hints)
			if err == nil || !IsModelOverride(err) || !IsModelNotFound(err) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ResolveModel = %v; want override ModelNotFound naming %s", err, tc.want)
			}
		})
	}

	// Missing catalog models and unknown or remote-looking model IDs are plain
	// resolution misses, not explicit overrides: an HTTP worker may still serve
	// them.
	for _, input := range []string{"qwen2.5-0.5b", "nonexistent-model-xyz", "served", "llama3"} {
		if _, err := ResolveModel(context.Background(), input, nil); err == nil || !IsModelNotFound(err) || IsModelOverride(err) {
			t.Fatalf("ResolveModel(%q) = %v; want plain ModelNotFound", input, err)
		}
	}
}
