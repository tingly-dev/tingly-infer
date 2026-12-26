package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/modelfetch/hubtest"
	"github.com/tingly-dev/tingly-infer/sdcpp"
)

// ggufFixture builds the same metadata-only decoder header the model package
// uses in tests. validate parses it exactly like -inspect.
func ggufFixture(t testing.TB, arch, pre, template string, rows uint32) []byte {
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
	for _, kv := range [][2]string{{"general.name", "Qwen / FAKE!"}, {"general.architecture", arch}, {"tokenizer.ggml.model", "gpt2"}, {"tokenizer.ggml.pre", pre}, {"tokenizer.chat_template", template}} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	for _, kv := range []struct {
		key string
		n   uint32
	}{{arch + ".context_length", 1024}, {"general.file_type", 15}, {"split.count", 1}} {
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

// embeddingFixture builds the metadata-only header of an encoder-only
// embedding checkpoint (no decoder tensor, pooling declared). validate reads
// it exactly like a real bge GGUF.
func embeddingFixture(t testing.TB) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
		t.Helper()
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	pool := uint32(2)
	b.WriteString("GGUF")
	write(uint32(3))
	write(uint64(1)) // tensors
	write(uint64(6)) // metadata
	for _, kv := range [][2]string{
		{"general.name", "bge / fake"}, {"general.architecture", "bert"},
		{"tokenizer.ggml.model", "bert"},
	} {
		str(kv[0])
		write(uint32(8))
		str(kv[1])
	}
	str("bert.context_length")
	write(uint32(4))
	write(uint32(512))
	str("bert.embedding_length")
	write(uint32(4))
	write(uint32(384))
	str("bert.pooling_type")
	write(uint32(4))
	write(pool)
	str("token_embd.weight")
	write(uint32(2))
	write(uint64(384))
	write(uint64(30522))
	write(uint32(0))
	write(uint64(0))
	return append(b.Bytes(), make([]byte, 64)...)
}

const testRevision = "9217f5db79a29953eb74d5343926648285ec7e67"

func sha(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func writeFixture(t testing.TB, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func writeService(t testing.TB, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func modelService(models string) string {
	return `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: test}
spec:
  runtime: {library: none, context: 512}
  models:
` + models
}

func sourceBlock(repo, file, digest string, size int64) string {
	return fmt.Sprintf("      source: {repo: %s, revision: %s, file: %s, sha256: %s, size: %d}\n",
		repo, testRevision, file, digest, size)
}

func TestValidateValidConfig(t *testing.T) {
	dir := t.TempDir()
	weights := ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), weights)
	body := modelService("    - id: qwen\n      path: qwen.gguf\n" +
		sourceBlock("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen.gguf", sha(weights), int64(len(weights))))
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err != nil {
		t.Fatalf("validate failed: %v\n%s", err, out.String())
	}
	text := out.String()
	for _, want := range []string{
		"validate: ok",
		"summary: 1 model(s), 0 error(s), 0 warning(s)",
		"gguf qwen2",
		"weights source Qwen/Qwen2.5-0.5B-Instruct-GGUF@" + testRevision[:12],
		"(verified)",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("output missing %q:\n%s", want, text)
		}
	}
	if strings.Contains(text, "WARNING") || strings.Contains(text, "ERROR") {
		t.Errorf("unexpected finding:\n%s", text)
	}
}

func TestValidateMissingFileAndDigestMismatch(t *testing.T) {
	dir := t.TempDir()
	weights := ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), weights)
	bad := strings.Repeat("0", 64)

	for _, tc := range []struct {
		name, entry, want string
	}{
		{"missing", "    - id: qwen\n      path: missing.gguf\n", "is missing and no source is declared"},
		{"missing-with-source", "    - id: qwen\n      path: missing.gguf\n" +
			sourceBlock("org/model", "qwen.gguf", sha(weights), int64(len(weights))), "run pull to fetch it"},
		{"digest-mismatch", "    - id: qwen\n      path: qwen.gguf\n" +
			sourceBlock("org/model", "qwen.gguf", bad, int64(len(weights))), "source.sha256 is"},
		{"size-mismatch", "    - id: qwen\n      path: qwen.gguf\n" +
			sourceBlock("org/model", "qwen.gguf", sha(weights), int64(len(weights)+1)), "source.size is"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(dir, tc.name+".yaml")
			if err := os.WriteFile(path, []byte(modelService(tc.entry)), 0o600); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			err := runValidate([]string{"--config", path}, &out)
			var status exitStatus
			if !errors.As(err, &status) || status != 1 {
				t.Fatalf("want exit 1, got %v\n%s", err, out.String())
			}
			text := out.String()
			if !strings.Contains(text, tc.want) || !strings.Contains(text, "validate: FAILED") {
				t.Errorf("want %q and FAILED:\n%s", tc.want, text)
			}
		})
	}
}

func TestValidateUnknownField(t *testing.T) {
	path := writeService(t, `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: test}
spec:
  models:
    - id: qwen
      path: qwen.gguf
      typo: true
`)
	var out bytes.Buffer
	err := runValidate([]string{"--config", path}, &out)
	var status exitStatus
	if !errors.As(err, &status) || status != 1 {
		t.Fatalf("want exit 1, got %v", err)
	}
	if !strings.Contains(out.String(), "field typo not found") {
		t.Fatalf("unknown field accepted:\n%s", out.String())
	}
}

func TestValidateBadBudget(t *testing.T) {
	dir := t.TempDir()
	weights := ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), weights)
	path := filepath.Join(dir, "service.yaml")
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: test}
spec:
  runtime: {library: none, offloadLayers: -1}
  resources: {deviceMiB: 4096}
  models:
    - id: qwen
      path: qwen.gguf
`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	err := runValidate([]string{"--config", path}, &out)
	var status exitStatus
	if !errors.As(err, &status) || status != 1 {
		t.Fatalf("want exit 1, got %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "device budget requires 0 < context MiB < limit MiB") {
		t.Fatalf("budget not rejected:\n%s", out.String())
	}
}

func TestValidateReplicasWithPlacement(t *testing.T) {
	dir := t.TempDir()
	weights := ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), weights)
	path := filepath.Join(dir, "service.yaml")
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: test}
spec:
  runtime: {offloadLayers: -1, context: 512}
  models:
    - id: qwen
      path: qwen.gguf
      replicas:
        placements:
          - devices: [CUDA0]
          - devices: [CUDA1]
`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err != nil {
		t.Fatalf("validate failed: %v\n%s", err, out.String())
	}
	text := out.String()
	if !strings.Contains(text, "replicas=2") || !strings.Contains(text, "replica 2 CUDA1") {
		t.Fatalf("replicas not reported:\n%s", text)
	}

	// A count that disagrees with placements is rejected while parsing.
	bad := strings.Replace(body, "replicas:\n        placements:", "replicas:\n        count: 3\n        placements:", 1)
	if err := os.WriteFile(path, []byte(bad), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := runValidate([]string{"--config", path}, &out); err == nil {
		t.Fatalf("mismatched replica count accepted:\n%s", out.String())
	}
}

func TestValidateImageComponents(t *testing.T) {
	dir := t.TempDir()
	lib := filepath.Join(dir, "sd")
	writeFixture(t, filepath.Join(lib, sdcpp.LibraryFile()), []byte("fake"))
	diffusion := []byte("GGUF-not-really-a-header")
	vae := []byte("safetensors-not-really")
	writeFixture(t, filepath.Join(dir, "diffusion.gguf"), diffusion)
	writeFixture(t, filepath.Join(dir, "vae.safetensors"), vae)
	path := filepath.Join(dir, "service.yaml")
	body := fmt.Sprintf(`apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: images}
spec:
  models:
    - id: sd
      image:
        diffusion: diffusion.gguf
        vae: vae.safetensors
        library: %s
        defaults: {steps: 4, width: 256, height: 256, maxWidth: 512, maxHeight: 512, maxCount: 2, cfg: 1}
        source:
          diffusion: {repo: org/image, revision: %s, file: diffusion.gguf, sha256: %s, size: %d}
          vae: {repo: org/image, revision: %s, file: vae.safetensors, sha256: %s, size: %d}
`, lib, testRevision, sha(diffusion), len(diffusion), testRevision, sha(vae), len(vae))
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err != nil {
		t.Fatalf("validate failed: %v\n%s", err, out.String())
	}
	text := out.String()
	for _, want := range []string{"model sd (image)", "diffusion", "vae", "digest ", "validate: ok", "0 warning(s)"} {
		if !strings.Contains(text, want) {
			t.Errorf("output missing %q:\n%s", want, text)
		}
	}
}

func TestValidateJSONConfig(t *testing.T) {
	dir := t.TempDir()
	weights := ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), weights)
	path := filepath.Join(dir, "service.json")
	body := fmt.Sprintf(`{"apiVersion":"infer.tingly.dev/v1alpha1","kind":"InferenceService",
		"metadata":{"name":"json"},"spec":{"runtime":{"library":"none","context":512},
		"models":[{"id":"qwen","path":"qwen.gguf"}]}}`)
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err != nil {
		t.Fatalf("JSON config rejected: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), `InferenceService "json"`) {
		t.Fatalf("JSON service not reported:\n%s", out.String())
	}
}

// A mixed catalog gives the chat model KV sessions and offload while the
// embedding model keeps them off; validate resolves both without loading.
func TestValidateMixedModelRuntime(t *testing.T) {
	dir := t.TempDir()
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3))
	writeFixture(t, filepath.Join(dir, "bge.gguf"), embeddingFixture(t))
	path := filepath.Join(dir, "service.yaml")
	valid := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: mixed}
spec:
  runtime: {context: 512, parallel: 1}
  models:
    - id: qwen
      path: qwen.gguf
      runtime: {sessions: 2, prefixSlots: 1, kvOffloadMiB: 64}
    - id: bge
      path: bge.gguf
      runtime: {parallel: 1, batchTokens: 256}
`
	if err := os.WriteFile(path, []byte(valid), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err != nil {
		t.Fatalf("validate failed: %v\n%s", err, out.String())
	}
	text := out.String()
	for _, want := range []string{
		"model qwen (text)", "sessions=2", "prefixSlots=1", "kvOffload host=64MiB",
		"model bge (text)", "sessions=0",
		"gguf bert", "summary: 2 model(s), 0 error(s)",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("output missing %q:\n%s", want, text)
		}
	}

	// An override the model kind cannot honour is a config error, before any
	// cold start: an embedding-only checkpoint has no chat KV state.
	invalid := strings.Replace(valid, "runtime: {parallel: 1, batchTokens: 256}", "runtime: {sessions: 1}", 1)
	if err := os.WriteFile(path, []byte(invalid), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	err := runValidate([]string{"--config", path}, &out)
	var status exitStatus
	if !errors.As(err, &status) || status != 1 {
		t.Fatalf("want exit 1, got %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "no chat KV state") || !strings.Contains(out.String(), "validate: FAILED") {
		t.Fatalf("invalid override not reported:\n%s", out.String())
	}

	// Offload pairing is checked on the layered values: without an inherited
	// host budget a disk-only override is still a config error.
	noHost := strings.Replace(valid, "runtime: {parallel: 1, batchTokens: 256}",
		"runtime: {kvOffloadDiskMiB: 64, kvOffloadDir: /var/tmp/kv}", 1)
	if err := os.WriteFile(path, []byte(noHost), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := runValidate([]string{"--config", path}, &out); !strings.Contains(out.String(), "disk KV offload requires a host offload budget") {
		t.Fatalf("disk override without host not reported: %v\n%s", err, out.String())
	}
}

func TestValidateStrictFailsOnWarning(t *testing.T) {
	dir := t.TempDir()
	// llama arch is generic, so it needs llama.cpp. Omitting runtime.library
	// selects the managed pack, which is not installed for this host profile,
	// so the missing backend is a warning that --strict turns into a failure.
	weights := ggufFixture(t, "llama", "smollm", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "generic.gguf"), weights)
	path := filepath.Join(dir, "service.yaml")
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: test}
spec:
  runtime: {context: 512}
  models:
    - id: generic
      path: generic.gguf
`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err != nil {
		t.Fatalf("warning should not fail without --strict: %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "WARNING generic: needs llama.cpp") {
		t.Fatalf("missing library warning:\n%s", out.String())
	}
	out.Reset()
	if err := runValidate([]string{"--config", path, "--strict"}, &out); err == nil {
		t.Fatalf("--strict accepted a warning:\n%s", out.String())
	}
}

func TestValidateOptionChecks(t *testing.T) {
	dir := t.TempDir()
	weights := ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), weights)
	// library none makes these genuine config errors, not host warnings: a
	// quantized KV cache and sessions need the llama backend, and a TTL
	// without a cache is invalid under either backend.
	for _, tc := range []struct {
		name, runtime, want string
	}{
		{"kv-without-llama", "{library: none, kvType: q8_0}", "KV cache quantization requires the llama backend"},
		{"session-ttl", "{library: none, sessionTTL: 30s}", "session TTL must be positive with caching enabled"},
		{"batch-without-parallel", "{library: none, batch: true}", "batching requires parallel >= 2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(dir, tc.name+".yaml")
			body := fmt.Sprintf(`apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: test}
spec:
  runtime: %s
  models:
    - id: qwen
      path: qwen.gguf
`, tc.runtime)
			if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			err := runValidate([]string{"--config", path}, &out)
			var status exitStatus
			if !errors.As(err, &status) || status != 1 {
				t.Fatalf("want exit 1, got %v\n%s", err, out.String())
			}
			if !strings.Contains(out.String(), tc.want) {
				t.Fatalf("output missing %q:\n%s", tc.want, out.String())
			}
		})
	}
}

func TestValidateDuplicateDerivedID(t *testing.T) {
	dir := t.TempDir()
	weights := ggufFixture(t, "qwen2", "qwen2", "<|im_start|>", 3)
	writeFixture(t, filepath.Join(dir, "qwen.gguf"), weights)
	path := filepath.Join(dir, "service.yaml")
	body := `apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: test}
spec:
  runtime: {library: none, context: 512}
  models:
    - path: qwen.gguf
    - path: qwen.gguf
`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err == nil {
		t.Fatalf("duplicate derived ID accepted:\n%s", out.String())
	}
	if !strings.Contains(out.String(), "duplicate model ID") {
		t.Fatalf("duplicate not reported:\n%s", out.String())
	}
}

func TestValidateUppercaseDigestRejected(t *testing.T) {
	path := writeService(t, modelService("    - id: qwen\n      path: qwen.gguf\n"+
		sourceBlock("org/model", "qwen.gguf", strings.ToUpper(strings.Repeat("a", 64)), 1)))
	var out bytes.Buffer
	if err := runValidate([]string{"--config", path}, &out); err == nil {
		t.Fatalf("uppercase digest accepted:\n%s", out.String())
	}
	if !strings.Contains(out.String(), "source.sha256 must be lowercase") {
		t.Fatalf("uppercase digest not rejected:\n%s", out.String())
	}
}

// pullEnv points hfcache at a local mirror and an isolated cache, so no test
// reads or writes the real HF cache.
func pullEnv(t *testing.T, endpoint, cache string) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, "xdg"))
	t.Setenv("HF_ENDPOINT", endpoint)
	t.Setenv("HF_HUB_CACHE", cache)
	t.Setenv("HF_HOME", "")
	t.Setenv("HF_HUB_OFFLINE", "")
	t.Setenv("HF_TOKEN", "")
}

func TestPullFetchesFromFakeMirror(t *testing.T) {
	const data = "fake checkpoint bytes"
	hub := hubtest.New("org/model", map[string]string{"weights.gguf": data})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	pullEnv(t, srv.URL, t.TempDir())

	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	body := modelService("    - id: qwen\n      path: weights.gguf\n" +
		sourceBlock("org/model", "weights.gguf", sha([]byte(data)), int64(len(data))))
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runPull([]string{"--config", path}, &out); err != nil {
		t.Fatalf("pull failed: %v\n%s", err, out.String())
	}
	got, err := os.ReadFile(filepath.Join(dir, "weights.gguf"))
	if err != nil || string(got) != data {
		t.Fatalf("published file: %q %v", got, err)
	}
	text := out.String()
	for _, want := range []string{"pull: 0 present, 1 fetched", "pull: ok", "downloaded"} {
		if !strings.Contains(text, want) {
			t.Errorf("output missing %q:\n%s", want, text)
		}
	}

	// A second run verifies the present file and makes no network calls.
	before := hub.Hits.Load()
	out.Reset()
	if err := runPull([]string{"--config", path}, &out); err != nil {
		t.Fatalf("second pull failed: %v\n%s", err, out.String())
	}
	if hub.Hits.Load() != before {
		t.Fatalf("present file hit the network: %d -> %d", before, hub.Hits.Load())
	}
	if !strings.Contains(out.String(), "present (verified") {
		t.Fatalf("present file not verified:\n%s", out.String())
	}
}

func TestPullBatchesFilesOfOneRepo(t *testing.T) {
	diffusion := []byte("diffusion bytes")
	vae := []byte("vae bytes")
	hub := hubtest.New("org/image", map[string]string{
		"diffusion.gguf": string(diffusion), "vae.safetensors": string(vae),
	})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	pullEnv(t, srv.URL, t.TempDir())

	dir := t.TempDir()
	lib := filepath.Join(dir, "sd")
	writeFixture(t, filepath.Join(lib, sdcpp.LibraryFile()), []byte("fake"))
	path := filepath.Join(dir, "service.yaml")
	body := fmt.Sprintf(`apiVersion: infer.tingly.dev/v1alpha1
kind: InferenceService
metadata: {name: images}
spec:
  models:
    - id: sd
      image:
        diffusion: diffusion.gguf
        vae: vae.safetensors
        library: %s
        defaults: {steps: 4, width: 256, height: 256, maxWidth: 512, maxHeight: 512, maxCount: 2, cfg: 1}
        source:
          diffusion: {repo: org/image, revision: %s, file: diffusion.gguf, sha256: %s, size: %d}
          vae: {repo: org/image, revision: %s, file: vae.safetensors, sha256: %s, size: %d}
`, lib, testRevision, sha(diffusion), len(diffusion), testRevision, sha(vae), len(vae))
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runPull([]string{"--config", path}, &out); err != nil {
		t.Fatalf("pull failed: %v\n%s", err, out.String())
	}
	for name, want := range map[string][]byte{"diffusion.gguf": diffusion, "vae.safetensors": vae} {
		got, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil || !bytes.Equal(got, want) {
			t.Errorf("%s = %q, %v", name, got, err)
		}
	}
	// One revision lookup and one tree listing for both files (each per-file
	// call would have repeated them); two resolve requests carry the bytes.
	if got := hub.Hits.Load(); got != 4 {
		t.Errorf("mirror requests = %d, want 4 (1 revision + 1 tree + 2 files)", got)
	}
	if text := out.String(); !strings.Contains(text, "pull: 0 present, 2 fetched") {
		t.Errorf("output does not report the batch:\n%s", text)
	}
}

func TestPullOfflinePublishesCachedGroupMembers(t *testing.T) {
	cached := []byte("cached bytes")
	hub := hubtest.New("org/model", map[string]string{
		"one.gguf": string(cached), "two.gguf": "not cached",
	})
	srv := httptest.NewServer(hub)
	defer srv.Close()
	pullEnv(t, srv.URL, t.TempDir())

	dir := t.TempDir()
	body := modelService("    - id: one\n      path: one.gguf\n" +
		sourceBlock("org/model", "one.gguf", sha(cached), int64(len(cached))) +
		"    - id: two\n      path: two.gguf\n" +
		sourceBlock("org/model", "two.gguf", sha([]byte("not cached")), int64(len("not cached"))))
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	// Warm only one.gguf into the cache, then remove its destination so the
	// offline run has to republish it from the cache.
	var out bytes.Buffer
	if err := runPull([]string{"--config", path, "--model", "one"}, &out); err != nil {
		t.Fatalf("warm pull failed: %v\n%s", err, out.String())
	}
	if err := os.Remove(filepath.Join(dir, "one.gguf")); err != nil {
		t.Fatal(err)
	}

	out.Reset()
	// HF_HUB_OFFLINE alone must take the same per-file route as --offline.
	t.Setenv("HF_HUB_OFFLINE", "1")
	err := runPull([]string{"--config", path}, &out)
	var status exitStatus
	if !errors.As(err, &status) || status != 1 {
		t.Fatalf("offline run = %v, want exit 1\n%s", err, out.String())
	}
	got, err := os.ReadFile(filepath.Join(dir, "one.gguf"))
	if err != nil || !bytes.Equal(got, cached) {
		t.Fatalf("cached member was not published offline: %q, %v\n%s", got, err, out.String())
	}
	if text := out.String(); !strings.Contains(text, "pull: 0 present, 1 fetched") {
		t.Errorf("summary does not report the cached member:\n%s", text)
	}
}

func TestPullDryRunPrintsPlan(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "service.yaml")
	body := modelService("    - id: qwen\n      path: weights.gguf\n" +
		sourceBlock("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf", strings.Repeat("a", 64), 675710816))
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	// A dead endpoint proves the dry run makes no requests.
	pullEnv(t, "http://127.0.0.1:1", t.TempDir())
	var out bytes.Buffer
	if err := runPull([]string{"--config", path, "--dry-run"}, &out); err != nil {
		t.Fatalf("dry run failed: %v\n%s", err, out.String())
	}
	text := out.String()
	for _, want := range []string{
		"dry run: no network, no writes",
		"source Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a2",
		"status missing; would download",
		"plan: 1 file(s), 644.4 MiB to download",
		"pull: ok",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("output missing %q:\n%s", want, text)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "weights.gguf")); !os.IsNotExist(err) {
		t.Fatalf("dry run wrote the destination: %v", err)
	}
}

func TestPullModelFilterAndOfflineFailure(t *testing.T) {
	dir := t.TempDir()
	body := modelService("    - id: one\n      path: one.gguf\n" +
		sourceBlock("org/model", "one.gguf", strings.Repeat("a", 64), 3) +
		"    - id: two\n      path: two.gguf\n" +
		sourceBlock("org/model", "two.gguf", strings.Repeat("b", 64), 4))
	path := filepath.Join(dir, "service.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	pullEnv(t, "http://127.0.0.1:1", t.TempDir())
	var out bytes.Buffer
	if err := runPull([]string{"--config", path, "--model", "two", "--dry-run"}, &out); err != nil {
		t.Fatalf("filtered dry run failed: %v\n%s", err, out.String())
	}
	text := out.String()
	if strings.Contains(text, "model one") || !strings.Contains(text, "model two") {
		t.Fatalf("model filter ignored:\n%s", text)
	}

	out.Reset()
	err := runPull([]string{"--config", path, "--model", "two", "--offline"}, &out)
	var status exitStatus
	if !errors.As(err, &status) || status != 1 {
		t.Fatalf("offline miss should fail, got %v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "offline") || !strings.Contains(out.String(), "FAILED") {
		t.Fatalf("offline failure not reported:\n%s", out.String())
	}

	out.Reset()
	if err := runPull([]string{"--config", path, "--model", "nope", "--dry-run"}, &out); err == nil {
		t.Fatalf("unknown model accepted:\n%s", out.String())
	}
}
