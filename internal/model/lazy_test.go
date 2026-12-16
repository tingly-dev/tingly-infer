package model

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	tpl "github.com/tingly-dev/tingly-infer/internal/template"
)

// TestNativeTemplateDefersTokenizer proves a llama.cpp built-in renderer is
// resolved without building the Go vocabulary, and that AttachTokens fills it
// in before a backend can use the descriptor.
func TestNativeTemplateDefersTokenizer(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	data := fixture(t, "llama", "smollm", "<|im_start|>", 1, 4)
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	m, err := ResolveWith(path, false, nil, tpl.Options{LlamaBuiltin: "chatml"})
	if err != nil {
		t.Fatal(err)
	}
	if m.Tokens != nil {
		t.Fatal("tokenizer built for a native renderer")
	}
	if m.TemplateSource != "llama" || m.Template != "chatml" || m.Renderer != "llama" {
		t.Fatalf("descriptor: source=%q template=%q renderer=%q", m.TemplateSource, m.Template, m.Renderer)
	}
	if err := AttachTokens(path, &m); err != nil {
		t.Fatal(err)
	}
	if m.Tokens == nil || m.Tokens.Size() != 3 {
		t.Fatalf("attached tokenizer: %v", m.Tokens)
	}
	tok := m.Tokens
	// Attaching again is a no-op; the descriptor keeps the same vocabulary.
	if err := AttachTokens(path, &m); err != nil || m.Tokens != tok {
		t.Fatalf("second attach replaced the tokenizer: %v %v", err, m.Tokens)
	}
}

// TestAttachTokensValidatesVocabulary keeps the vocabulary check that the
// eager path performs even though a native renderer defers the build.
func TestAttachTokensValidatesVocabulary(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	// Rows are 2 while the embedded vocabulary has 3 entries.
	data := fixture(t, "llama", "smollm", "<|im_start|>", 1, 2)
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	m, err := ResolveWith(path, false, nil, tpl.Options{LlamaBuiltin: "chatml"})
	if err != nil {
		t.Fatal(err)
	}
	if err := AttachTokens(path, &m); err == nil || !strings.Contains(err.Error(), "exceeds embedding vocabulary") {
		t.Fatalf("oversized vocabulary: %v", err)
	}
}

// TestGoTemplateBuildsTokenizer keeps the default path eager: a Go-rendered
// template still needs the vocabulary during resolution.
func TestGoTemplateBuildsTokenizer(t *testing.T) {
	m, err := Resolve(writeFixture(t, fixture(t, "llama", "smollm", "<|im_start|>", 1, 4)), false)
	if err != nil {
		t.Fatal(err)
	}
	if m.Tokens == nil || m.Tokens.Size() != 3 {
		t.Fatalf("tokenizer: %v", m.Tokens)
	}
}
