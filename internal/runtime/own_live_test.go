package runtime

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// ownFixture opens the same Qwen checkpoint through the self-owned llama
// binding. It uses the production loader, not the parity adapter.
func ownFixture(t *testing.T, o CPUOptions) *Runtime {
	t.Helper()
	o.Backend = "llama"
	o.Library = os.Getenv("YZMA_LIB")
	o.LlamaBinding = "own"
	path := os.Getenv("TINGLY_QWEN")
	if o.Library == "" || path == "" {
		t.Skip("set YZMA_LIB and TINGLY_QWEN")
	}
	r, err := Open(path, o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

// TestOwnBindingChatMatchesYZMA compares the production text paths on one
// prompt: the same 32 greedy tokens and usage through both bindings in one
// process.
func TestOwnBindingChatMatchesYZMA(t *testing.T) {
	own := ownFixture(t, CPUOptions{})
	yzma := llamaFixture(t, CPUOptions{})
	msgs := []contracts.Message{{Role: "user", Content: "Name three primary colors, one per line."}}
	opt := contracts.ChatOptions{MaxTokens: 32, Temperature: 0}

	got, err := own.Chat(t.Context(), msgs, opt, nil)
	if err != nil {
		t.Fatalf("own chat: %v", err)
	}
	want, err := yzma.Chat(t.Context(), msgs, opt, nil)
	if err != nil {
		t.Fatalf("yzma chat: %v", err)
	}
	if got.Text != want.Text {
		t.Fatalf("text differs:\nown  %q\nyzma %q", got.Text, want.Text)
	}
	if got.PromptTokens != want.PromptTokens || got.CompletionTokens != want.CompletionTokens {
		t.Fatalf("usage differs: own %d/%d yzma %d/%d", got.PromptTokens, got.CompletionTokens, want.PromptTokens, want.CompletionTokens)
	}
	t.Logf("identical: %d prompt, %d completion tokens, %q", got.PromptTokens, got.CompletionTokens, got.Text)
}

// TestOwnBindingBatching drives the own binding's shared decode batch: two
// background requests coalesce on one native context and both finish.
func TestOwnBindingBatching(t *testing.T) {
	r := ownFixture(t, CPUOptions{Parallel: 3, Batch: true, Sessions: 1, BatchTokens: 256, Context: 1024})
	reqs := []contracts.BatchRequest{
		{ID: "a", Messages: []contracts.Message{{Role: "user", Content: "Name one color."}}, Options: contracts.ChatOptions{MaxTokens: 8}},
		{ID: "b", Messages: []contracts.Message{{Role: "user", Content: "Name one fruit."}}, Options: contracts.ChatOptions{MaxTokens: 8}},
	}
	out, err := r.BatchChat(t.Context(), reqs, contracts.BatchOptions{Concurrency: 2})
	if err != nil {
		t.Fatalf("batch: %v", err)
	}
	if len(out) != len(reqs) {
		t.Fatalf("got %d results for %d requests", len(out), len(reqs))
	}
	for i, res := range out {
		if res.Err != nil || res.Result.Text == "" {
			t.Fatalf("item %d: err=%v text=%q", i, res.Err, res.Result.Text)
		}
	}
	stats := r.Status().BatchStats
	if stats == nil || stats.Combined == 0 {
		t.Fatalf("no combined batch steps: %+v", stats)
	}
	t.Logf("batch combined %d steps over %d calls", stats.Combined, stats.Calls)
}

// TestOwnBindingIsolated checks that the binding selector crosses the worker
// wire: the child process loads the own binding and returns the same answer as
// the in-process own engine.
func TestOwnBindingIsolated(t *testing.T) {
	lib, path := os.Getenv("YZMA_LIB"), os.Getenv("TINGLY_QWEN")
	if lib == "" || path == "" {
		t.Skip("set YZMA_LIB and TINGLY_QWEN")
	}
	msgs := []contracts.Message{{Role: "user", Content: "Name one primary color."}}
	opt := contracts.ChatOptions{MaxTokens: 8, Temperature: 0}

	inProc, err := Open(path, CPUOptions{Backend: "llama", Library: lib, LlamaBinding: "own", Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer inProc.Close()
	want, err := inProc.Chat(t.Context(), msgs, opt, nil)
	if err != nil {
		t.Fatal(err)
	}

	iso, err := Open(path, CPUOptions{Backend: "llama", Library: lib, LlamaBinding: "own", Context: 512,
		Isolation: &Isolation{HangTimeout: time.Minute, LoadTimeout: 2 * time.Minute}})
	if err != nil {
		t.Fatal(err)
	}
	defer iso.Close()
	got, err := iso.Chat(t.Context(), msgs, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != want.Text || got.PromptTokens != want.PromptTokens || got.CompletionTokens != want.CompletionTokens {
		t.Fatalf("isolated own chat differs: %+v != %+v", got, want)
	}
	t.Logf("isolated own binding identical: %q", got.Text)
}

// TestOwnBindingSessionsAndPrefix exercises the KV sequence operations the own
// binding must provide: an explicit session reuses its retained prefix across
// turns, and an automatic prefix entry is hit by a repeated prompt.
func TestOwnBindingSessionsAndPrefix(t *testing.T) {
	r := ownFixture(t, CPUOptions{Sessions: 1, PrefixSlots: 2, MinPrefixTokens: 8})
	opt := contracts.ChatOptions{MaxTokens: 8}
	msgs := []contracts.Message{{Role: "system", Content: strings.Repeat("Be brief and factual. ", 8)}, {Role: "user", Content: "Name one primary color."}}

	cold, key, err := r.ChatSession(t.Context(), "a", "", msgs, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if cold.CachedTokens != 0 {
		t.Fatalf("cold session reused %d tokens", cold.CachedTokens)
	}
	warm, _, err := r.ChatSession(t.Context(), "a", key, msgs, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if warm.CachedTokens == 0 {
		t.Fatalf("warm session reused no tokens (prompt %d)", warm.PromptTokens)
	}
	if warm.Text != cold.Text {
		t.Fatalf("session text changed: %q != %q", warm.Text, cold.Text)
	}

	prefixed := contracts.ChatOptions{MaxTokens: 8, Prefix: cache.PrefixKey{Scope: "own-live"}}
	if _, err := r.Chat(t.Context(), msgs, prefixed, nil); err != nil {
		t.Fatal(err)
	}
	hit, err := r.Chat(t.Context(), msgs, prefixed, nil)
	if err != nil {
		t.Fatal(err)
	}
	if hit.CachedTokens == 0 {
		t.Fatalf("prefix entry reused no tokens (prompt %d)", hit.PromptTokens)
	}
	t.Logf("warm session reused %d tokens; prefix hit reused %d", warm.CachedTokens, hit.CachedTokens)
}
