package infer_test

import (
	"os"
	"strings"
	"testing"

	infer "github.com/tingly-dev/tingly-infer"
)

// Optional out-of-catalog checkpoint, see .design/models.md.
func TestUnpinnedSmol(t *testing.T) {
	path := os.Getenv("TINGLY_SMOL_Q4")
	if path == "" {
		t.Skip("set TINGLY_SMOL_Q4")
	}
	m, err := infer.Inspect(path)
	if err != nil {
		t.Fatal(err)
	}
	if m.Pinned || m.ID == infer.SmolID || m.Architecture != "llama" || m.Adapter != "smollm2" || m.Template != "chatml" || !m.LlamaOnly || m.Tools || !m.Sequences || m.Quantization != "Q4_K_M" {
		t.Fatalf("%+v", m)
	}
	lib := os.Getenv("YZMA_LIB")
	opts := infer.CPUOptions{Library: lib, PrefixSlots: 1, Context: 512}
	if r, err := infer.OpenPinned(path, opts); err == nil {
		r.Close()
		t.Fatal("accepted unknown digest")
	} else if !strings.Contains(err.Error(), "unrecognized GGUF SHA-256") {
		t.Fatal(err)
	}
	if lib == "" {
		t.Skip("set YZMA_LIB for generation")
	}
	r, err := infer.Open(path, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	msgs := []infer.Message{{Role: "user", Content: "Please give a short response to this question about geography: what is the capital of France?"}}
	opt := infer.ChatOptions{MaxTokens: 24, Prefix: infer.PrefixKey{Scope: "test"}}
	cold, err := r.Chat(t.Context(), msgs, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	warm, err := r.Chat(t.Context(), msgs, opt, func(s string) error { out.WriteString(s); return nil })
	if err != nil {
		t.Fatal(err)
	}
	if cold.CachedTokens != 0 || warm.CachedTokens <= 0 || cold.Text == "" || out.String() != cold.Text || warm.Text != cold.Text {
		t.Fatal(cold, warm, out.String())
	}
	t.Log(m.ID, warm.CachedTokens, warm.Text)
}
