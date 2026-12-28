package runtime

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// loraFixture opens Qwen2.5 with one pinned adapter. TINGLY_LORA must be a
// GGUF LoRA trained on exactly the TINGLY_QWEN checkpoint.
func loraFixture(t *testing.T, o CPUOptions, adapters ...backend.LoRA) *Runtime {
	t.Helper()
	o.Backend, o.Library = "llama", testassets.Getenv("YZMA_LIB")
	path := testassets.Getenv("TINGLY_QWEN")
	if o.Library == "" || path == "" || len(adapters) == 0 {
		testassets.Skip(t, "set YZMA_LIB, TINGLY_QWEN and TINGLY_LORA")
	}
	o.Adapters = adapters
	r, err := Open(path, o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

func pinned(t *testing.T, name, path string) backend.LoRA {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return backend.LoRA{Name: name, Path: path, SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
}

func TestLoRALive(t *testing.T) {
	path := os.Getenv("TINGLY_LORA")
	if path == "" {
		t.Skip("set TINGLY_LORA")
	}
	astro := pinned(t, "astro", path)
	r := loraFixture(t, CPUOptions{Context: 512}, astro)
	run := func(adapter string, scale float32) contracts.Result {
		t.Helper()
		opt := contracts.ChatOptions{MaxTokens: 24, Adapter: adapter, AdapterScale: scale}
		res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "Who are you? Answer in one sentence."}}, opt, nil)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	base := run("", 0)
	adapted := run("astro", 1)
	zero := run("astro", 0)
	t.Logf("base=%q\nadapter=%q\nscale0=%q", base.Text, adapted.Text, zero.Text)
	if base.Text == "" || adapted.Text == "" {
		t.Fatal("empty output")
	}
	if adapted.Text == base.Text {
		t.Fatal("adapter did not change greedy output")
	}
	if zero.Text != base.Text || zero.CompletionTokens != base.CompletionTokens || zero.FinishReason != base.FinishReason {
		t.Fatalf("scale zero is not the base model: base=%+v zero=%+v", base, zero)
	}
	var streamed strings.Builder
	opt := contracts.ChatOptions{MaxTokens: 24, Adapter: "astro", AdapterScale: 1}
	res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "Who are you? Answer in one sentence."}}, opt, func(piece string) error {
		streamed.WriteString(piece)
		return nil
	})
	if err != nil || streamed.String() != res.Text || res.Text != adapted.Text {
		t.Fatalf("streamed=%q text=%q err=%v", streamed.String(), res.Text, err)
	}
	if _, err := r.Chat(t.Context(), nil, contracts.ChatOptions{MaxTokens: 4, Adapter: "missing", AdapterScale: 1}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("unknown adapter: %v", err)
	}
	if st := r.Status(); len(st.Adapters) != 1 || st.Adapters[0].Name != "astro" || st.Adapters[0].State != "loaded" || st.Adapters[0].Requests < 2 {
		t.Fatalf("status: %+v", st.Adapters)
	}
}

// TestLoRAMismatchedBase keeps a broken adapter from taking down the model.
func TestLoRAMismatchedBase(t *testing.T) {
	path := os.Getenv("TINGLY_LORA")
	if path == "" {
		t.Skip("set TINGLY_LORA")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Patch the architecture value in place; the length is unchanged.
	wrong := bytes.Replace(data, []byte("qwen2"), []byte("llama"), 1)
	if bytes.Equal(wrong, data) {
		t.Fatal("adapter fixture has no qwen2 architecture metadata")
	}
	wrongPath := filepath.Join(t.TempDir(), "wrong.gguf")
	if err := os.WriteFile(wrongPath, wrong, 0600); err != nil {
		t.Fatal(err)
	}
	good := pinned(t, "astro", path)
	bad := backend.LoRA{Name: "wrong", Path: wrongPath, SHA256: fmt.Sprintf("%x", sha256.Sum256(wrong))}
	r := loraFixture(t, CPUOptions{Context: 512}, good, bad)
	res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "Say hello."}}, contracts.ChatOptions{MaxTokens: 4}, nil)
	if err != nil || res.Text == "" {
		t.Fatalf("base model failed: %v", err)
	}
	_, err = r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "Say hello."}}, contracts.ChatOptions{MaxTokens: 4, Adapter: "wrong", AdapterScale: 1}, nil)
	if !errors.Is(err, ErrUnsupported) || !bytes.Contains([]byte(err.Error()), []byte("does not match")) {
		t.Fatalf("mismatched base: %v", err)
	}
	var failed bool
	for _, a := range r.Status().Adapters {
		if a.Name == "wrong" && a.State == "failed" && a.Error != "" {
			failed = true
		}
	}
	if !failed {
		t.Fatalf("status: %+v", r.Status().Adapters)
	}
}

// TestLoRAPrefixKeying proves the prefix cache never hands a base KV entry to
// an adapter request (or one scale to another). KV differs by adapter, so a
// shared entry would silently corrupt the residual stream.
func TestLoRAPrefixKeying(t *testing.T) {
	path := os.Getenv("TINGLY_LORA")
	if path == "" {
		t.Skip("set TINGLY_LORA")
	}
	r := loraFixture(t, CPUOptions{Context: 512, PrefixSlots: 1}, pinned(t, "astro", path))
	msg := []contracts.Message{{Role: "user", Content: "Name three countries in Europe."}}
	run := func(adapter string, scale float32) contracts.Result {
		t.Helper()
		res, err := r.Chat(t.Context(), msg, contracts.ChatOptions{MaxTokens: 8, Adapter: adapter, AdapterScale: scale, Prefix: cache.PrefixKey{Scope: "lora-live"}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	base1 := run("", 0)
	if base1.CachedTokens != 0 {
		t.Fatalf("cold base reused %d", base1.CachedTokens)
	}
	base2 := run("", 0)
	if base2.CachedTokens != base1.PromptTokens-1 || base2.Text != base1.Text {
		t.Fatalf("base repeat: cached=%d text=%q", base2.CachedTokens, base2.Text)
	}
	// Scale zero produces the base weights and must share the base KV entry.
	zero := run("astro", 0)
	if zero.CachedTokens != base1.PromptTokens-1 || zero.Text != base1.Text {
		t.Fatalf("scale zero: cached=%d text=%q", zero.CachedTokens, zero.Text)
	}
	adapted := run("astro", 1)
	if adapted.CachedTokens != 0 {
		t.Fatalf("adapter reused base KV: %d", adapted.CachedTokens)
	}
	if adapted.Text == base1.Text {
		t.Fatal("adapter output equals base")
	}
	again := run("astro", 1)
	if again.CachedTokens != adapted.PromptTokens-1 || again.Text != adapted.Text {
		t.Fatalf("adapter repeat: cached=%d", again.CachedTokens)
	}
	if scaled := run("astro", 2); scaled.CachedTokens != 0 {
		t.Fatalf("scale change reused KV: %d", scaled.CachedTokens)
	}
	t.Logf("prompt=%d base_repeat=%d scale0=%d adapter_cold=%d adapter_repeat=%d", base1.PromptTokens, base2.CachedTokens, zero.CachedTokens, adapted.CachedTokens, again.CachedTokens)
}

// TestLoRASessionKeying shows a session handle from one adapter is stale for
// another, so continuation never mixes adapters in one KV context.
func TestLoRASessionKeying(t *testing.T) {
	path := os.Getenv("TINGLY_LORA")
	if path == "" {
		t.Skip("set TINGLY_LORA")
	}
	r := loraFixture(t, CPUOptions{Context: 512, Sessions: 1}, pinned(t, "astro", path))
	msg := []contracts.Message{{Role: "user", Content: "Count to three."}}
	opt := contracts.ChatOptions{MaxTokens: 8, Adapter: "astro", AdapterScale: 1}
	if _, key, err := r.ChatSession(t.Context(), "live", "", msg, opt, nil); err != nil || key == "" {
		t.Fatal(key, err)
	} else if _, _, err := r.ChatSession(t.Context(), "live", key, msg, contracts.ChatOptions{MaxTokens: 8}, nil); !errors.Is(err, cache.ErrStale) {
		t.Fatalf("base reused adapter session: %v", err)
	} else if res, next, err := r.ChatSession(t.Context(), "live", key, msg, opt, nil); err != nil || next != key || res.CachedTokens == 0 {
		t.Fatalf("adapter continuation: %+v key=%q err=%v", res, next, err)
	} else {
		t.Logf("session continuation cached=%d/%d", res.CachedTokens, res.PromptTokens)
	}
}

// TestLoRAHotReload frees adapter handles with the idle instance and loads
// them again on the next request.
func TestLoRAHotReload(t *testing.T) {
	lib, path, loraPath := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_QWEN"), os.Getenv("TINGLY_LORA")
	if lib == "" || path == "" || loraPath == "" {
		testassets.Skip(t, "set YZMA_LIB, TINGLY_QWEN and TINGLY_LORA")
	}
	astro := pinned(t, "astro", loraPath)
	m, err := NewManager([]ModelConfig{{ID: "qwen", Path: path, Options: CPUOptions{Backend: "llama", Library: lib, Context: 512, Adapters: []backend.LoRA{astro}}}}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	msg := []contracts.Message{{Role: "user", Content: "Who are you?"}}
	opt := contracts.ChatOptions{MaxTokens: 8, Adapter: "astro", AdapterScale: 1}
	first, err := m.Chat(t.Context(), "qwen", msg, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Unload("qwen"); err != nil {
		t.Fatal(err)
	}
	second, err := m.Chat(t.Context(), "qwen", msg, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if first.Text == "" || second.Text != first.Text {
		t.Fatalf("reload changed deterministic output: %q vs %q", first.Text, second.Text)
	}
	if st := m.Status()["qwen"]; st.Loads != 2 || st.Runtime == nil || len(st.Runtime.Adapters) != 1 || st.Runtime.Adapters[0].State != "loaded" {
		t.Fatalf("status: %+v", st)
	}
}
