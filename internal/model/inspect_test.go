package model

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// Small v3 metadata fixture for inspection only. Never hand this to a decoder.
func fixture(t testing.TB, arch, pre, template string, shards, rows uint32) []byte {
	t.Helper()
	var b bytes.Buffer
	write := func(v any) {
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
	}{{arch + ".context_length", 1024}, {"general.file_type", 15}, {"split.count", shards}} {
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
func TestModelDiscovery(t *testing.T) {
	const tmpl = "<|im_start|>user<|im_end|>"
	dir := t.TempDir()
	path := filepath.Join(dir, "qwen.gguf")
	data := fixture(t, "llama", "smollm", tmpl, 1, 4)
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	m, err := Resolve(path, false)
	if err != nil {
		t.Fatal(err)
	}
	if m.Pinned || m.Adapter != "smollm2" || m.Tools || m.Thinking || !m.Sequences || m.Quantization != "Q4_K_M" || m.ID != "gguf-qwen-fake-"+m.SHA256[:24] || m.CheckBackend("cpu") == nil {
		t.Fatal(m.Info)
	}
	renamed := filepath.Join(dir, "other.gguf")
	if err := os.Rename(path, renamed); err != nil {
		t.Fatal(err)
	}
	live := map[string]*Spec{m.SHA256: &m}
	if _, err := ResolveCached(renamed, true, live); err == nil {
		t.Fatal("strict mode bypass")
	}
	again, err := ResolveCached(renamed, false, live)
	if err != nil || again.Info != m.Info || again.Tokens != m.Tokens {
		t.Fatal(again.Info, err)
	}
	data[len(data)-1]++
	if err := os.WriteFile(renamed, data, 0600); err != nil {
		t.Fatal(err)
	}
	changed, err := ResolveCached(renamed, false, live)
	if err != nil || changed.ID == m.ID || changed.Tokens == m.Tokens {
		t.Fatal(changed.Info, err)
	}
	if id, pinned := identity(QwenSHA256, "", ""); !pinned || id != QwenID {
		t.Fatal(id)
	}
}
func TestAdapterEvidence(t *testing.T) {
	sum := strings.Repeat("a", 64)
	for _, tc := range []struct{ arch, pre, adapter string }{{"qwen2", "qwen2", "qwen2"}, {"llama", "qwen2", "generic"}, {"other", "smollm", "generic"}} {
		m, err := parse(fixture(t, tc.arch, tc.pre, "<|im_start|>", 1, 3), sum)
		if err != nil || m.Adapter != tc.adapter {
			t.Fatal(m.Info, err)
		}
		if m.Adapter == "generic" && (m.Tools || m.Thinking || m.Sequences || !m.LlamaOnly) {
			t.Fatal(m.Info)
		}
	}
	for _, data := range [][]byte{nil, []byte("GGUF"), fixture(t, "llama", "smollm", "unknown", 1, 3), fixture(t, "llama", "smollm", "<|im_start|>", 2, 3), fixture(t, "llama", "smollm", "<|im_start|>", 1, 2), fixture(t, "inkling2_loop", "smollm", "<|im_start|>", 1, 3)} {
		if _, err := parse(data, sum); err == nil {
			t.Fatal("invalid metadata accepted")
		}
	}
}

func TestQwenKVGeometry(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN")
	}
	m, err := Resolve(path, true)
	if err != nil || m.KV.Blocks != 24 || m.KV.DefaultBytesPerToken() != 12288 {
		t.Fatal(m.KV, err)
	}
}

func TestTemplateChanges(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(file, fixture(t, "llama", "smollm", "", 1, 3), 0600); err != nil {
		t.Fatal(err)
	}
	m, err := Resolve(file, false)
	if err != nil || m.TemplateSource != "builtin" || m.Template != "chatml" {
		t.Fatal(m.Info, err)
	}
	live := map[string]*Spec{m.SHA256: &m}
	override := filepath.Join(dir, "chat_template.jinja")
	for _, text := range []string{"A{{messages[0].content}}", "B{{messages[0].content}}"} {
		if err := os.WriteFile(override, []byte(text), 0600); err != nil {
			t.Fatal(err)
		}
		n, err := ResolveCached(file, false, live)
		if err != nil || n.ID != m.ID || n.TemplateSHA == m.TemplateSHA || n.Renderer != "jinja" || n.Tools || n.Thinking {
			t.Fatal(n.Info, err)
		}
		m = n
	}
	if err := os.WriteFile(override, []byte("{{ messages"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveCached(file, false, live); err == nil {
		t.Fatal("silently ignored malformed sidecar")
	}
}

func TestDeclaredLlamaTemplate(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "builtin.gguf")
	if err := os.WriteFile(path, fixture(t, "llama", "smollm", "chatml", 1, 3), 0600); err != nil {
		t.Fatal(err)
	}
	m, err := Resolve(path, false)
	if err != nil {
		t.Fatal(err)
	}
	if m.TemplateSource != "gguf" || m.Renderer != "llama" || m.Template != "chatml" || m.Program == nil || m.Program.Builtin != "chatml" || m.Format != nil {
		t.Fatalf("declared built-in template: %+v", m.Info)
	}
	if m.Adapter != "generic" || m.Tools || m.Thinking {
		t.Fatalf("adapter selection mixed renderers: %+v", m.Info)
	}

	// A name the pinned llama.cpp build does not register must fail clearly
	// during inspection, not fall back to the Go or Jinja renderer.
	bad := filepath.Join(dir, "unknown.gguf")
	if err := os.WriteFile(bad, fixture(t, "llama", "smollm", "chatml2", 1, 3), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Resolve(bad, false); err == nil || !strings.Contains(err.Error(), `unsupported llama.cpp chat template "chatml2"`) {
		t.Fatalf("unsupported built-in template error = %v", err)
	}
}

func TestPinnedBackendLimits(t *testing.T) {
	const q4 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
	m, err := parse(fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3), q4)
	if err != nil || m.ID != Qwen4BitID || !m.Pinned || m.LlamaOnly || m.NativeTokenizer || m.CheckBackend("cpu") != nil {
		t.Fatal(m.Info, err)
	}
	if _, err := Resolve(writeFixture(t, fixture(t, "qwen2", "qwen2", "<|im_start|>", 1, 3)), true); err == nil {
		t.Fatal("strict mode accepted an unknown digest")
	}
	for sum, entry := range checkpoints {
		if !entry.LlamaOnly {
			continue
		}
		m, err := parse(fixture(t, "llama", "smollm", "<|im_start|>", 1, 3), sum)
		if err != nil || !m.Pinned || !m.LlamaOnly || m.CheckBackend("cpu") == nil {
			t.Fatal(m.Info, err)
		}
	}
}

func writeFixture(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path
}
