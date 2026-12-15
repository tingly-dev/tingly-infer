package runtime

import (
	"os"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestThinkingBudgetLive checks Anthropic thinking.budget_tokens on real
// reasoning weights: the thinking block stays within the budget and the
// model still answers after the forced end of reasoning. Set TINGLY_QWEN3
// or TINGLY_QWEN35 (or TINGLY_QWEN pointing at a thinking model):
//
//	TINGLY_QWEN3=/path/Qwen3-0.6B-Q8_0.gguf go test -count=1 -v -run TestThinkingBudgetLive ./internal/runtime
func TestThinkingBudgetLive(t *testing.T) {
	for _, key := range []string{"TINGLY_QWEN", "TINGLY_QWEN3", "TINGLY_QWEN35"} {
		t.Run(key, func(t *testing.T) {
			path := os.Getenv(key)
			if path == "" {
				t.Skip("set " + key)
			}
			m, err := OpenCPU(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if !m.Capabilities().Thinking {
				t.Skip(m.ID() + " has no thinking mode")
			}
			msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "A train leaves at 9:40 and arrives at 11:05. How many minutes is the trip? Answer with the number."}}}}
			const budget = 24
			opt := contracts.ChatOptions{MaxTokens: 160, EnableThinking: true, ThinkingBudget: budget}
			res, err := m.Chat(t.Context(), msgs, opt, nil)
			if err != nil {
				t.Fatal(err)
			}
			var thinking string
			for _, b := range res.Blocks {
				if b.Type == contracts.BlockThinking {
					thinking += b.Thinking
				}
			}
			ids, err := m.engine.Chat.Tokens.EncodeSegments([]tokenizer.Segment{{Text: thinking}}, false)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("budget %d: thinking %d tokens, completion %d, stop %s, answer %q", budget, len(ids), res.CompletionTokens, res.StopReason, res.Text)
			// Re-encoding the decoded text may differ by a token at the edges.
			if thinking == "" || len(ids) > budget+2 {
				t.Fatalf("thinking %d tokens over budget %d: %q", len(ids), budget, thinking)
			}
			if len(res.Blocks) < 2 || res.Blocks[0].Type != contracts.BlockThinking || res.Text == "" {
				t.Fatalf("no answer after the forced end of reasoning: %+v", res.Blocks)
			}
			// Without a budget the same prompt reasons for longer.
			opt.ThinkingBudget = 0
			free, err := m.Chat(t.Context(), msgs, opt, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(free.Blocks) == 0 || free.Blocks[0].Type != contracts.BlockThinking || len(free.Blocks[0].Thinking) <= len(thinking) {
				t.Logf("unbudgeted reasoning was not longer: %+v", free.Blocks)
			}
		})
	}
}

// TestCacheControlLive maps a system breakpoint on a real BPE tokenizer and
// reuses it through the backend's prefix cache. Set TINGLY_QWEN, and YZMA_LIB
// to also run llama.cpp:
//
//	TINGLY_QWEN=/path/Qwen2.5-0.5B-Q8_0.gguf YZMA_LIB=$PWD/lib/b13171/linux-amd64-cpu \
//	go test -count=1 -v -run TestCacheControlLive ./internal/runtime
func TestCacheControlLive(t *testing.T) {
	path := os.Getenv("TINGLY_QWEN")
	if path == "" {
		t.Skip("set TINGLY_QWEN")
	}
	backends := map[string]CPUOptions{
		"goinfer": {PrefixSlots: 2},
		"llama":   {PrefixSlots: 2, Backend: "llama", Library: os.Getenv("YZMA_LIB")},
	}
	for name, o := range backends {
		t.Run(name, func(t *testing.T) {
			if o.Backend == "llama" && o.Library == "" {
				t.Skip("set YZMA_LIB to also run the llama.cpp backend")
			}
			cacheControlLive(t, path, o)
		})
	}
}

// openLive opens a real backend and returns its prefix pool. The CPU
// constructor only builds the GoInfer engine; llama.cpp needs Open.
func openLive(path string, o CPUOptions) (Backend, *cache.Pool, error) {
	if o.backendName() == "llama" {
		r, err := Open(path, o)
		if err != nil {
			return nil, nil, err
		}
		return r, r.ep.prefixes, nil
	}
	m, err := OpenCPUWithOptions(path, o)
	if err != nil {
		return nil, nil, err
	}
	return m, m.endpoint.prefixes, nil
}

func cacheControlLive(t *testing.T, path string, o CPUOptions) {
	m, prefixes, err := openLive(path, o)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if prefixes == nil {
		t.Fatal("backend has no prefix pool")
	}
	system := []contracts.Block{
		{Type: "text", Text: "You are a terse assistant for a railway company. Answer timetable questions with one number and no explanation. Use minutes for durations.", CacheControl: &contracts.CacheControl{Type: "ephemeral", TTL: "1h"}},
		{Type: "text", Text: "Today is Monday."},
	}
	ask := func(q string) contracts.Usage {
		t.Helper()
		res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: q}}}},
			contracts.ChatOptions{MaxTokens: 8, SystemBlocks: system, Prefix: cachePrefix, Identity: cacheUser}, nil)
		if err != nil {
			t.Fatal(err)
		}
		u := res.Usage()
		t.Logf("%q: %+v", q, u)
		return u
	}
	cold := ask("A train leaves at 9:40 and arrives at 11:05. How long is the trip?")
	if cold.CacheReadInputTokens != 0 || cold.CacheCreationInputTokens < 20 || cold.CacheCreation.Ephemeral1hInputTokens != cold.CacheCreationInputTokens || cold.InputTokens == 0 {
		t.Fatalf("cold %+v", cold)
	}
	warm := ask("A bus leaves at 8:15 and arrives at 8:50. How long is the trip?")
	if warm.CacheReadInputTokens < cold.CacheCreationInputTokens || warm.CacheCreationInputTokens != 0 {
		t.Fatalf("warm %+v after cold %+v", warm, cold)
	}
	if s := prefixes.PrefixStats(); s.BreakpointHits != 1 || s.BreakpointDropped != 0 {
		t.Fatalf("%+v", s)
	}
}

var (
	cachePrefix = cache.PrefixKey{Scope: "live"}
	cacheUser   = cache.Identity{Tenant: "t", User: "u"}
)
