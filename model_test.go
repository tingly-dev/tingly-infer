package infer_test

import (
	"os"
	"strings"
	"testing"

	infer "github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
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
	lib := testassets.Getenv("YZMA_LIB")
	opts := infer.CPUOptions{Library: lib, PrefixSlots: 1, Context: 512}
	if r, err := infer.OpenPinned(path, opts); err == nil {
		r.Close()
		t.Fatal("accepted unknown digest")
	} else if !strings.Contains(err.Error(), "unrecognized GGUF SHA-256") {
		t.Fatal(err)
	}
	if lib == "" {
		testassets.Skip(t, "set YZMA_LIB for generation")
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
	var sample infer.Sample
	ctx := infer.WithObserver(t.Context(), func(s infer.Sample) { sample = s })
	warm, err := r.Chat(ctx, msgs, opt, func(s string) error { out.WriteString(s); return nil })
	if err != nil {
		t.Fatal(err)
	}
	if cold.CachedTokens != 0 || warm.CachedTokens <= 0 || cold.Text == "" || out.String() != cold.Text || warm.Text != cold.Text {
		t.Fatal(cold, warm, out.String())
	}
	if sample.Model != m.ID || sample.Outcome != "ok" || sample.Prompt != warm.PromptTokens || sample.Output != warm.CompletionTokens || sample.Written != warm.CacheWriteTokens || sample.Cached != warm.CachedTokens || sample.Prefill <= 0 || sample.PrefillRate <= 0 || sample.TTFT < sample.Prefill || sample.Visible < sample.TTFT || sample.Total < sample.Visible {
		t.Fatal(sample)
	}
	totals := r.Metrics()
	if totals.Requests != 2 || totals.FirstTokens != 2 || totals.Cached != uint64(warm.CachedTokens) || totals.Written != uint64(cold.CacheWriteTokens+warm.CacheWriteTokens) {
		t.Fatal(totals)
	}
	t.Log(m.ID, warm.CachedTokens, warm.Text)
}

func TestEmbeddedTranslation(t *testing.T) {
	path, lib := os.Getenv("TINGLY_HY_MT"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_HY_MT and YZMA_LIB")
	}
	r, err := infer.Open(path, infer.CPUOptions{Library: lib, PrefixSlots: 1, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	info := r.ModelInfo()
	if info.TemplateSource != "gguf" || info.Renderer != "jinja" || info.Adapter != "generic" || info.Tools || info.Thinking {
		t.Fatal(info)
	}
	msgs := []infer.Message{{Role: "user", Content: "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nThe weather is nice today."}}
	opt := infer.ChatOptions{MaxTokens: 32, Prefix: infer.PrefixKey{Scope: "translation-test"}}
	cold, err := r.Chat(t.Context(), msgs, opt, nil)
	if err != nil || !strings.Contains(cold.Text, "天气") || cold.CachedTokens != 0 || cold.FinishReason != "stop" {
		t.Fatal(cold, err)
	}
	var out strings.Builder
	warm, err := r.Chat(t.Context(), msgs, opt, func(s string) error { out.WriteString(s); return nil })
	if err != nil || out.String() != cold.Text || warm.Text != cold.Text || warm.CachedTokens != cold.PromptTokens-1 {
		t.Fatal(cold, warm, out.String(), err)
	}
	t.Log(cold.Text, warm.CachedTokens)
}
