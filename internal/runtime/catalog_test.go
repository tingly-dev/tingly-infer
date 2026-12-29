package runtime

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/internal/textmatch"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

func TestRejectMalformedCheckpoint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "Qwen3-0.6B-Q8_0.gguf")
	if err := os.WriteFile(path, []byte("GGUF"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(path, CPUOptions{}); err == nil || !strings.Contains(err.Error(), "invalid GGUF") {
		t.Fatalf("expected invalid header rejection, got %v", err)
	}
}

func TestQwen3Checkpoint(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN3")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN3 to the official Q8_0 checkpoint")
	}
	m := openLlama(t, path, CPUOptions{})
	defer m.Close()
	if m.ID() != model.Qwen3ID {
		t.Fatal(m.ID())
	}
	// An echo prompt keeps the answer deterministic across hosts: the test is
	// about the checkpoint and the thinking toggle, not arithmetic. The old
	// "只回答数字：1+1等于几？" sits on a near-tie on Qwen3-0.6B (after the
	// first "1", "+" leads EOS by only ~0.4 nat on CPU), so Metal answered
	// "1". Here "2" leads the runner-up by ~16 nat on linux-amd64 CPU
	// (go run ./script/evalmargin).
	messages := []contracts.Message{{Role: "user", Content: "只回复数字 2，不要输出其他内容。"}}
	for _, tc := range []struct {
		think bool
		limit int
	}{{false, 16}, {true, 2}, {true, 256}} {
		var text strings.Builder
		r, err := m.Chat(t.Context(), messages, contracts.ChatOptions{MaxTokens: tc.limit, EnableThinking: tc.think}, func(s string) error { text.WriteString(s); return nil })
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("thinking=%v prompt=%d completion=%d reason=%s visible bytes=%d", tc.think, r.PromptTokens, r.CompletionTokens, r.FinishReason, len(r.Text))
		if r.Text != text.String() || strings.Contains(r.Text, "think>") {
			t.Fatal("stream and final output differ or contain control tags")
		}
		if tc.limit == 2 {
			if r.FinishReason != "length" || r.Text != "" {
				t.Fatal("truncated reasoning should not produce visible output")
			}
		} else if !textmatch.Echoes(r.Text, "2") || r.FinishReason != "stop" {
			t.Errorf("expected a complete answer echoing 2, got %q (%s)", r.Text, r.FinishReason)
		}
	}
}

func TestQwen35Checkpoint(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN35")
	if path == "" {
		t.Skip("set TINGLY_QWEN35 to the Unsloth Q8_0 checkpoint")
	}
	m := openLlama(t, path, CPUOptions{})
	defer m.Close()
	if m.ID() != model.Qwen35ID {
		t.Fatal(m.ID())
	}
	for _, msg := range []string{"中国的首都是哪里？请简短回答。", "只回答数字：1+1等于几？", "中国的首都是哪里？请简短回答。"} {
		var text strings.Builder
		r, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: msg}}, contracts.ChatOptions{MaxTokens: 32}, func(s string) error { text.WriteString(s); return nil })
		if err != nil {
			t.Fatal(err)
		}
		expected := "北京"
		if strings.Contains(msg, "1+1") {
			expected = "2"
		}
		if !strings.Contains(r.Text, expected) || r.Text != text.String() || r.FinishReason != "stop" || strings.Contains(r.Text, "think>") {
			t.Errorf("expected %s in final reply, %d tokens, finish %s", expected, r.CompletionTokens, r.FinishReason)
		}
	}
}

func TestInklingCheckpoint(t *testing.T) {
	path := os.Getenv("TINGLY_INKLING")
	if path == "" {
		t.Skip("set TINGLY_INKLING to the Unsloth Inkling 2 Mini UD-IQ2_XXS GGUF")
	}
	m := openLlama(t, path, CPUOptions{})
	defer m.Close()
	if m.ID() != model.InklingID || m.ep.window != 512 {
		t.Fatalf("unexpected Inkling settings %s %d", m.ID(), m.ep.window)
	}
	var stream strings.Builder
	r, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "What is 1+1? Answer with a single digit."}}, contracts.ChatOptions{MaxTokens: 12}, func(s string) error { stream.WriteString(s); return nil })
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prompt=%d completion=%d reason=%s visible=%q", r.PromptTokens, r.CompletionTokens, r.FinishReason, r.Text)
	if strings.TrimSpace(r.Text) != "2" || r.Text != stream.String() || r.FinishReason != "stop" {
		t.Fatal("invalid Inkling answer")
	}
}

// TestQwen3MultiTurnLive checks a real two-turn Qwen3 chat. The second request
// re-renders the first answer as plain assistant history (no empty <think>
// scaffold), so its cached prefix must stop at the first id that changed and
// never extend across the old generation-prompt scaffold.
func TestQwen3MultiTurnLive(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN3"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN3 to the official Q8_0 checkpoint and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Library: lib, PrefixSlots: 2, Context: 1024})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	opt := contracts.ChatOptions{MaxTokens: 48, Prefix: cache.PrefixKey{Scope: "qwen3-multiturn"}}
	question := "请记住这个数字：42。只回复“好的”。"
	first, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: question}}, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if first.Text == "" || strings.Contains(first.Text, "think>") {
		t.Fatalf("first turn %q", first.Text)
	}
	second, err := r.Chat(t.Context(), []contracts.Message{
		{Role: "user", Content: question},
		{Role: "assistant", Content: first.Text},
		{Role: "user", Content: "我刚才让你记住的数字是多少？只回答数字。"},
	}, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	// The first prompt ends with the closed scaffold; plain history replaces
	// it, so reuse must stop exactly there (or earlier).
	scaffold, err := r.ep.spec.Tokens.EncodeSegments([]tokenizer.Segment{
		{Text: "<think>", Special: true},
		{Text: "\n\n"},
		{Text: "</think>", Special: true},
		{Text: "\n\n"},
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	if shared := first.PromptTokens - len(scaffold); second.CachedTokens <= 0 || second.CachedTokens > shared {
		t.Fatalf("second turn reused %d of %d prompt tokens, want 1..%d", second.CachedTokens, second.PromptTokens, shared)
	}
	if second.Text == "" || !strings.Contains(second.Text, "42") || strings.Contains(second.Text, "think>") {
		t.Fatalf("second turn %q", second.Text)
	}
	t.Logf("first: answer %q prompt=%d cached=%d; second: answer %q prompt=%d cached=%d",
		first.Text, first.PromptTokens, first.CachedTokens, second.Text, second.PromptTokens, second.CachedTokens)
}
