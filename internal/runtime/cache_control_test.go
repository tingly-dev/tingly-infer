package runtime

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// These tests drive Anthropic cache_control through the real generation
// layer (byte tokenizer, ChatML template) into the prefix pool. The fake
// backend reuses whatever KV state the pool leased, like llama.cpp does.

func cacheRuntime(t *testing.T, slots int, idle time.Duration) (*Runtime, *fakeDecoder) {
	t.Helper()
	m, f := toolModel(t, "ok")
	m.Decode = func(ctx context.Context, ids []int, limit int, s cache.State, params generation.Sampling, yield func(sampling.Result) error) (int, error) {
		n := 0
		if kv, ok := s.(*byteKV); ok {
			n = kv.Match(ids)
			kv.tokens = slices.Clone(ids)
		}
		_, err := f.decode(ctx, ids, limit, s, params, yield)
		return n, err
	}
	newKV := func() cache.State { return &byteKV{} }
	ep := &endpoint{caps: Capabilities{Streaming: true, Tools: true, PrefixCache: true}, admission: scheduler.NewAdmission(1, 0, 0),
		prefixes: cache.New(slots, 4, idle, newKV), generate: m.Chat}
	ep.close = func() error { ep.prefixes.Close(); return nil }
	r := &Runtime{id: "m", ep: ep}
	t.Cleanup(func() { r.Close() })
	return r, f
}

var ephemeral = &contracts.CacheControl{Type: "ephemeral"}

const longSystem = "You are a careful assistant. Follow the house style guide in every answer."

func systemMarked(cc *contracts.CacheControl) []contracts.Block {
	return []contracts.Block{{Type: "text", Text: longSystem, CacheControl: cc}, {Type: "text", Text: "Today is Monday."}}
}

// boundary is the token count up to and including the end of text in the
// last prompt the backend saw.
func boundary(t *testing.T, f *fakeDecoder, text string) int {
	t.Helper()
	want := scriptBytes(text)
	for i := 0; i+len(want) <= len(f.prompt); i++ {
		if slices.Equal(f.prompt[i:i+len(want)], want) {
			return i + len(want)
		}
	}
	t.Fatalf("%q not in prompt", text)
	return 0
}

func askCached(t *testing.T, r *Runtime, id cache.Identity, opt contracts.ChatOptions, question string) contracts.Usage {
	t.Helper()
	opt.MaxTokens, opt.Prefix, opt.Identity = 8, cache.PrefixKey{Scope: "provider"}, id
	res, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: question}}}}, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	return res.Usage()
}

// A system breakpoint is written once, then read by the same identity
// across requests, never by another identity; tokens after the breakpoint
// are ordinary input.
func TestCacheControlSystemBreakpoint(t *testing.T) {
	r, f := cacheRuntime(t, 4, time.Minute)
	alice := cache.Identity{Tenant: "acme", User: "alice"}
	opt := contracts.ChatOptions{SystemBlocks: systemMarked(ephemeral)}
	u := askCached(t, r, alice, opt, "first question")
	b := boundary(t, f, longSystem)
	prompt := u.InputTokens + u.CacheCreationInputTokens + u.CacheReadInputTokens
	if u.CacheReadInputTokens != 0 || u.CacheCreationInputTokens != b || u.CacheCreation.Ephemeral5mInputTokens != b || u.InputTokens != prompt-b {
		t.Fatalf("cold usage %+v, breakpoint at %d", u, b)
	}
	// The same identity reads at least the breakpoint and writes nothing.
	u = askCached(t, r, alice, opt, "second question")
	if u.CacheReadInputTokens < b || u.CacheCreationInputTokens != 0 {
		t.Fatalf("warm usage %+v, breakpoint at %d", u, b)
	}
	// Bob shares the provider Scope but not the KV.
	bob := cache.Identity{Tenant: "acme", User: "bob"}
	if u = askCached(t, r, bob, opt, "first question"); u.CacheReadInputTokens != 0 || u.CacheCreationInputTokens != b {
		t.Fatalf("bob %+v", u)
	}
	s := r.Status().PrefixCache
	if s.Breakpoints != 3 || s.BreakpointPins != 3 || s.BreakpointHits != 1 || s.PinnedEntries != 2 || s.BreakpointDropped != 0 {
		t.Fatalf("%+v", s)
	}
	// System text keeps its block boundary: the marked block ends exactly
	// at the breakpoint, before the joining newline and the next block.
	if !strings.Contains(promptOf(t, f), longSystem+"\nToday is Monday.") {
		t.Fatal(promptOf(t, f))
	}
}

// A pinned prefix outlives the pool's idle TTL; an automatic entry does not.
func TestCacheControlTTL(t *testing.T) {
	r, _ := cacheRuntime(t, 4, 20*time.Millisecond)
	alice := cache.Identity{Tenant: "acme", User: "alice"}
	askCached(t, r, alice, contracts.ChatOptions{SystemBlocks: systemMarked(ephemeral)}, "q1")
	askCached(t, r, alice, contracts.ChatOptions{System: "unmarked " + longSystem}, "q1")
	time.Sleep(60 * time.Millisecond)
	if u := askCached(t, r, alice, contracts.ChatOptions{SystemBlocks: systemMarked(nil)}, "q2"); u.CacheReadInputTokens == 0 {
		t.Fatal("pinned prefix expired with the idle TTL", u)
	}
	if u := askCached(t, r, alice, contracts.ChatOptions{System: "unmarked " + longSystem}, "q2"); u.CacheReadInputTokens != 0 {
		t.Fatal("automatic entry outlived the idle TTL", u)
	}
}

// With one slot, an automatic request runs uncached rather than evicting a
// breakpoint; a request with its own breakpoint may evict it. Neither fails.
func TestCacheControlBudgetPressure(t *testing.T) {
	r, _ := cacheRuntime(t, 1, time.Minute)
	alice := cache.Identity{Tenant: "acme", User: "alice"}
	bob := cache.Identity{Tenant: "acme", User: "bob"}
	marked := contracts.ChatOptions{SystemBlocks: systemMarked(&contracts.CacheControl{Type: "ephemeral", TTL: "1h"})}
	if u := askCached(t, r, alice, marked, "q"); u.CacheCreation.Ephemeral1hInputTokens == 0 || u.CacheCreation.Ephemeral5mInputTokens != 0 {
		t.Fatal(u)
	}
	if u := askCached(t, r, bob, contracts.ChatOptions{System: longSystem}, "q"); u.CacheReadInputTokens != 0 || u.CacheCreationInputTokens != 0 {
		t.Fatal("bob", u)
	}
	if u := askCached(t, r, alice, marked, "q2"); u.CacheReadInputTokens == 0 {
		t.Fatal("automatic request evicted the breakpoint", u)
	}
	if u := askCached(t, r, bob, marked, "q"); u.CacheCreationInputTokens == 0 {
		t.Fatal("breakpoint request found no slot", u)
	}
	if u := askCached(t, r, alice, marked, "q3"); u.CacheReadInputTokens != 0 {
		t.Fatal(u)
	}
	if s := r.Status().PrefixCache; s.BreakpointEvictions != 2 || s.Entries != 1 {
		t.Fatalf("%+v", s)
	}
}

// Breakpoints on tools, tool_use and tool_result blocks land on their
// boundaries; writes stop at the last one.
func TestCacheControlToolBlocks(t *testing.T) {
	r, f := cacheRuntime(t, 4, time.Minute)
	tools := weatherDefs(t)
	tools[0].CacheControl = ephemeral
	history := []contracts.Message{
		{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "weather in Paris?"}}},
		{Role: "assistant", Blocks: []contracts.Block{{Type: "tool_use", ID: "toolu_1", Name: "get_weather", Input: []byte(`{"city":"Paris"}`), CacheControl: ephemeral}}},
		{Role: "user", Blocks: []contracts.Block{
			{Type: "tool_result", ToolUseID: "toolu_1", Content: []contracts.Block{{Type: "text", Text: "18C and sunny"}}, CacheControl: ephemeral},
			{Type: "text", Text: "thanks, summarize"},
		}},
	}
	opt := contracts.ChatOptions{MaxTokens: 8, Tools: tools, Prefix: cache.PrefixKey{Scope: "provider"}}
	res, err := r.Chat(t.Context(), history, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	if u, b := res.Usage(), boundary(t, f, "18C and sunny"); u.CacheCreationInputTokens != b || u.InputTokens != res.PromptTokens-b {
		t.Fatalf("%+v, tool_result ends at %d of %d", u, b, res.PromptTokens)
	}
	if s := r.Status().PrefixCache; s.BreakpointPins != 3 || s.BreakpointDropped != 0 {
		t.Fatalf("%+v", s)
	}
}

// Markers are validated like Anthropic does; a prompt that already contains
// a sentinel loses its breakpoints instead of failing.
func TestCacheControlValidation(t *testing.T) {
	r, _ := cacheRuntime(t, 4, time.Minute)
	text := func(cc *contracts.CacheControl) contracts.Block {
		return contracts.Block{Type: "text", Text: "hello there", CacheControl: cc}
	}
	hour := &contracts.CacheControl{Type: "ephemeral", TTL: "1h"}
	for name, msgs := range map[string][]contracts.Message{
		"type":        {{Role: "user", Blocks: []contracts.Block{text(&contracts.CacheControl{Type: "persistent"})}}},
		"ttl":         {{Role: "user", Blocks: []contracts.Block{text(&contracts.CacheControl{Type: "ephemeral", TTL: "2h"})}}},
		"five":        {{Role: "user", Blocks: []contracts.Block{text(ephemeral), text(ephemeral), text(ephemeral), text(ephemeral), text(ephemeral)}}},
		"order":       {{Role: "user", Blocks: []contracts.Block{text(ephemeral), text(hour)}}},
		"thinking":    {user("q"), {Role: "assistant", Blocks: []contracts.Block{{Type: "thinking", Thinking: "hm", CacheControl: ephemeral}, {Type: "text", Text: "a"}}}, user("q2")},
		"nested":      {user("q"), {Role: "assistant", Blocks: []contracts.Block{{Type: "tool_use", ID: "t1", Name: "get_weather", Input: []byte(`{"city":"x"}`)}}}, {Role: "user", Blocks: []contracts.Block{{Type: "tool_result", ToolUseID: "t1", Content: []contracts.Block{text(ephemeral)}}}}},
		"system-both": nil,
	} {
		opt := contracts.ChatOptions{MaxTokens: 8, Tools: weatherDefs(t), Prefix: cache.PrefixKey{Scope: "p"}}
		if msgs == nil {
			msgs = []contracts.Message{user("q")}
			opt.System, opt.SystemBlocks = "x", systemMarked(ephemeral)
		}
		if _, err := r.Chat(t.Context(), msgs, opt, nil); err == nil {
			t.Fatal(name, "accepted")
		}
	}
	// 1h before 5m is valid.
	if _, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{text(hour), text(ephemeral)}}}, contracts.ChatOptions{MaxTokens: 8, Prefix: cache.PrefixKey{Scope: "p"}}, nil); err != nil {
		t.Fatal(err)
	}
	before := r.Status().PrefixCache.BreakpointDropped
	msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "odd \ufdd0 input text", CacheControl: ephemeral}}}}
	res, err := r.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 8, Prefix: cache.PrefixKey{Scope: "p"}}, nil)
	if err != nil || res.CacheWriteTokens != 0 || r.Status().PrefixCache.BreakpointDropped != before+1 {
		t.Fatal(res, err, r.Status().PrefixCache)
	}
	// Without a scope or identity there is no pool: markers are ignored.
	if _, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{text(ephemeral)}}}, contracts.ChatOptions{MaxTokens: 8}, nil); err != nil {
		t.Fatal(err)
	}
}
