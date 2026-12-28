package runtime

import (
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// closingPhraseTokens is the token length of the longer default budget
// closing phrase plus the UTF-8 wait, the most a thinking block may run past
// its budget.
func closingPhraseTokens(t *testing.T, m *Runtime) int {
	t.Helper()
	n := 0
	for _, phrase := range []string{chat.ThinkBudgetClose().Default, chat.ThinkBudgetClose().Chinese} {
		ids, err := m.ep.spec.Tokens.EncodeSegments([]tokenizer.Segment{{Text: phrase}}, false)
		if err != nil {
			t.Fatal(err)
		}
		n = max(n, len(ids))
	}
	return n + 3
}

// TestThinkingBudgetLive checks Anthropic thinking.budget_tokens on real
// reasoning weights: the thinking block stays within the budget and the run
// ends with an answer or, if the model spends the whole output budget on
// reasoning, with max_tokens and no visible text. Set TINGLY_QWEN3 or
// TINGLY_QWEN35 (or TINGLY_QWEN pointing at a thinking model):
//
//	TINGLY_QWEN3=/path/Qwen3-0.6B-Q8_0.gguf go test -count=1 -v -run TestThinkingBudgetLive ./internal/runtime
func TestThinkingBudgetLive(t *testing.T) {
	for _, key := range []string{"TINGLY_QWEN", "TINGLY_QWEN3", "TINGLY_QWEN35"} {
		t.Run(key, func(t *testing.T) {
			path := testassets.Getenv(key)
			if path == "" {
				testassets.Skip(t, "set "+key)
			}
			m := openLlama(t, path, CPUOptions{})
			defer m.Close()
			if !m.Capabilities().Thinking {
				t.Skip(m.ID() + " has no thinking mode")
			}
			msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "只回答数字：1+1等于几？"}}}}
			const budget = 8
			res, err := m.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 200, EnableThinking: true, ThinkingBudget: budget}, nil)
			if err != nil {
				t.Fatal(err)
			}
			var thinking string
			for _, b := range res.Blocks {
				if b.Type == contracts.BlockThinking {
					thinking += b.Thinking
				}
			}
			ids, err := m.ep.spec.Tokens.EncodeSegments([]tokenizer.Segment{{Text: thinking}}, false)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("budget %d: thinking %d tokens, completion %d, stop %s, answer %q", budget, len(ids), res.CompletionTokens, res.StopReason, res.Text)
			// Re-encoding the decoded text may differ by a token at the edges;
			// the forced closing phrase follows the budget.
			if len(res.Blocks) == 0 || res.Blocks[0].Type != contracts.BlockThinking || thinking == "" || len(ids) > budget+closingPhraseTokens(t, m)+2 {
				t.Fatalf("thinking block for budget %d: %+v (%d tokens)", budget, res.Blocks, len(ids))
			}
			switch res.StopReason {
			case contracts.StopEndTurn:
				if res.Text == "" || strings.Contains(res.Text, "think>") {
					t.Fatalf("end_turn without a visible answer: %+v", res)
				}
			case contracts.StopMaxTokens:
				// The output budget was exhausted. If it ran out inside
				// reasoning there is no visible text (the empty-answer case,
				// pinned by TestThinkingBlocksLive's MaxTokens=2 run); if it
				// ran out while answering, a partial answer is valid.
				if len(res.Blocks) == 0 || res.Blocks[0].Type != contracts.BlockThinking {
					t.Fatalf("max_tokens without a reasoning block: %+v", res.Blocks)
				}
			default:
				t.Fatalf("unexpected stop reason %q", res.StopReason)
			}
			// Without a budget the same prompt reasons for longer.
			free, err := m.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 200, EnableThinking: true}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(free.Blocks) == 0 || free.Blocks[0].Type != contracts.BlockThinking {
				t.Fatalf("unbudgeted run lost reasoning: %+v", free.Blocks)
			}
			if len([]rune(free.Blocks[0].Thinking)) <= len([]rune(thinking)) {
				t.Fatalf("unbudgeted reasoning was not longer than budget %d: %q vs %q", budget, free.Blocks[0].Thinking, thinking)
			}
		})
	}
}

// TestThinkingBlocksLive pins the Anthropic block view of a real thinking
// checkpoint: the thinking/text block structure, the block event order that a
// gateway wraps in message_start/message_delta/message_stop, ThinkingBudget,
// stop sequences that must ignore hidden reasoning, and the documented
// rejection of forced tool calls (or a grammar) combined with thinking. Set
// TINGLY_QWEN3 to the official Qwen3-0.6B Q8_0 file:
//
//	TINGLY_QWEN3=/path/Qwen3-0.6B-Q8_0.gguf go test -count=1 -v -run TestThinkingBlocksLive ./internal/runtime
func TestThinkingBlocksLive(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN3")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN3 to the official Qwen3-0.6B Q8_0 checkpoint")
	}
	m := openLlama(t, path, CPUOptions{})
	defer m.Close()
	if m.ID() != model.Qwen3ID {
		t.Skip(m.ID() + " is not the pinned Qwen3-0.6B checkpoint")
	}
	if !m.Capabilities().Thinking {
		t.Skip(m.ID() + " has no thinking mode")
	}

	const (
		prompt    = "只回答数字：1+1等于几？"
		budget    = 8
		maxTokens = 200
	)
	messages := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: prompt}}}}
	ask := func(t *testing.T, msgs []contracts.Message, opt contracts.ChatOptions) (contracts.Result, []contracts.BlockEvent) {
		t.Helper()
		var events []contracts.BlockEvent
		opt.OnBlock = func(e contracts.BlockEvent) error { events = append(events, e); return nil }
		res, err := m.Chat(t.Context(), msgs, opt, nil)
		if err != nil {
			t.Fatal(err)
		}
		checkBlockStream(t, res, events)
		return res, events
	}

	// A budgeted reply must close reasoning at the budget and answer.
	base, events := ask(t, messages, contracts.ChatOptions{MaxTokens: maxTokens, EnableThinking: true, ThinkingBudget: budget})
	if len(base.Blocks) != 2 || base.Blocks[0].Type != contracts.BlockThinking || base.Blocks[1].Type != contracts.BlockText {
		t.Fatalf("blocks %+v", base.Blocks)
	}
	thinking, answer := base.Blocks[0].Thinking, base.Blocks[1].Text
	if thinking == "" || answer == "" || base.Text != answer {
		t.Fatalf("thinking %q answer %q text %q", thinking, answer, base.Text)
	}
	if strings.Contains(thinking, "think>") || strings.Contains(answer, "think>") {
		t.Fatalf("control tags leaked: thinking %q answer %q", thinking, answer)
	}
	ids, err := m.ep.spec.Tokens.EncodeSegments([]tokenizer.Segment{{Text: thinking}}, false)
	if err != nil {
		t.Fatal(err)
	}
	// The forced closing phrase follows the budget.
	if len(ids) > budget+closingPhraseTokens(t, m)+2 {
		t.Fatalf("thinking %d tokens over budget %d plus the closing phrase: %q", len(ids), budget, thinking)
	}
	if base.StopReason != contracts.StopEndTurn || base.FinishReason != "stop" {
		t.Fatalf("stop %q/%q", base.StopReason, base.FinishReason)
	}
	// The first request has no cached input, so Usage reports the whole
	// prompt as input.
	if u := base.Usage(); u.OutputTokens != base.CompletionTokens || u.InputTokens != base.PromptTokens || u.CacheReadInputTokens != 0 || u.CacheCreationInputTokens != 0 {
		t.Fatalf("usage %+v for %+v", u, base)
	}
	t.Logf("budget %d: prompt=%d thinking=%d completion=%d stop=%s thinking=%q answer=%q", budget, base.PromptTokens, len(ids), base.CompletionTokens, base.StopReason, thinking, answer)

	// Blocks arrive as start/deltas/stop per index, in order, with the
	// message-level events an Anthropic gateway adds around them.
	var envelope []string
	envelope = append(envelope, "message_start")
	for _, e := range events {
		envelope = append(envelope, fmt.Sprintf("content_block_%s/%d/%s", e.Kind, e.Index, e.Block.Type))
	}
	envelope = append(envelope, "message_delta/"+base.StopReason, "message_stop")
	want := []string{"message_start", "content_block_start/0/thinking", "content_block_delta/0/thinking", "content_block_stop/0/thinking", "content_block_start/1/text", "content_block_delta/1/text", "content_block_stop/1/text", "message_delta/end_turn", "message_stop"}
	if got := compactEnvelope(envelope); !equalStrings(got, want) {
		t.Fatalf("envelope %q, want %q", got, want)
	}

	// A stop sequence in the visible answer ends at the match and is echoed.
	// With the budget's closing phrase the 1+1 answer is a single digit, so
	// the stop checks use a prompt whose answer is a sentence.
	messages = []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "用一句话介绍巴黎。"}}}}
	sentence, _ := ask(t, messages, contracts.ChatOptions{MaxTokens: maxTokens, EnableThinking: true, ThinkingBudget: budget})
	if len(sentence.Blocks) != 2 || sentence.StopReason != contracts.StopEndTurn {
		t.Fatalf("sentence reply %+v", sentence)
	}
	thinking, answer = sentence.Blocks[0].Thinking, sentence.Blocks[1].Text
	stop := windowNotIn(answer, thinking, 8, 4)
	if stop == "" {
		t.Fatal("no visible stop window outside reasoning")
	}
	stopped, _ := ask(t, messages, contracts.ChatOptions{MaxTokens: maxTokens, EnableThinking: true, ThinkingBudget: budget, Stop: []string{stop}})
	if stopped.StopReason != contracts.StopSequence || stopped.StopSequence != stop || stopped.FinishReason != "stop" {
		t.Fatalf("stop %q/%q/%q", stopped.StopReason, stopped.StopSequence, stopped.FinishReason)
	}
	if stopped.Text == "" || strings.Contains(stopped.Text, stop) || !strings.HasPrefix(answer, stopped.Text) || stopped.Text == answer {
		t.Fatalf("stop %q left text %q of %q", stop, stopped.Text, answer)
	}
	if len(stopped.Blocks) == 0 || stopped.Blocks[0].Type != contracts.BlockThinking || stopped.Blocks[0].Thinking != thinking {
		t.Fatalf("stop changed reasoning: %+v", stopped.Blocks)
	}
	t.Logf("visible stop %q: completion=%d text=%q", stop, stopped.CompletionTokens, stopped.Text)

	// A stop sequence that only appears in hidden reasoning must not fire.
	thinkStop := windowNotIn(thinking, answer, 8, 0)
	if thinkStop == "" {
		t.Fatal("no reasoning stop window outside the answer")
	}
	unstopped, _ := ask(t, messages, contracts.ChatOptions{MaxTokens: maxTokens, EnableThinking: true, ThinkingBudget: budget, Stop: []string{thinkStop}})
	if unstopped.StopReason == contracts.StopSequence || unstopped.StopSequence != "" || unstopped.Text != answer {
		t.Fatalf("reasoning stop %q fired: %+v", thinkStop, unstopped)
	}
	if len(unstopped.Blocks) == 0 || unstopped.Blocks[0].Type != contracts.BlockThinking || unstopped.Blocks[0].Thinking != thinking {
		t.Fatalf("reasoning stop changed blocks: %+v", unstopped.Blocks)
	}
	t.Logf("reasoning stop %q: completion=%d text unchanged", thinkStop, unstopped.CompletionTokens)

	// With an output limit smaller than the reasoning needs, the visible
	// answer stays empty and the message ends with max_tokens.
	tiny, err := m.Chat(t.Context(), messages, contracts.ChatOptions{MaxTokens: 2, EnableThinking: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if tiny.FinishReason != "length" || tiny.StopReason != contracts.StopMaxTokens || tiny.Text != "" || tiny.CompletionTokens != 2 {
		t.Fatalf("tiny: %+v", tiny)
	}
	for _, b := range tiny.Blocks {
		if b.Type == contracts.BlockText && b.Text != "" {
			t.Fatalf("visible text at the token limit: %+v", tiny.Blocks)
		}
	}
	t.Logf("max_tokens 2: completion=%d blocks=%d text=%q", tiny.CompletionTokens, len(tiny.Blocks), tiny.Text)

	// Invalid budgets are rejected before decoding.
	for _, opt := range []contracts.ChatOptions{
		{MaxTokens: maxTokens, EnableThinking: true, ThinkingBudget: maxTokens},
		{MaxTokens: maxTokens, ThinkingBudget: budget},
	} {
		if _, err := m.Chat(t.Context(), messages, opt, nil); err == nil {
			t.Fatalf("accepted budget %+v", opt)
		}
	}

	// Thinking and a tool call form thinking -> tool_use blocks.
	var calls []contracts.ToolCall
	toolOpt := contracts.ChatOptions{MaxTokens: maxTokens, EnableThinking: true, Tools: weatherDefs(t), ToolChoice: json.RawMessage(`"auto"`)}
	toolOpt.OnToolCall = func(_ int, c contracts.ToolCall) error { calls = append(calls, c); return nil }
	tool, toolEvents := ask(t, []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "Call get_weather with city Paris. Use the tool."}}}}, toolOpt)
	if tool.StopReason != contracts.StopToolUse || tool.FinishReason != "tool_calls" || len(tool.ToolCalls) != 1 || len(calls) != 1 || calls[0] != tool.ToolCalls[0] {
		t.Fatalf("tool: %+v calls %+v", tool, calls)
	}
	if len(tool.Blocks) != 2 || tool.Blocks[0].Type != contracts.BlockThinking || tool.Blocks[1].Type != contracts.BlockToolUse {
		t.Fatalf("tool blocks %+v", tool.Blocks)
	}
	var args map[string]any
	if tool.Blocks[1].ID != calls[0].ID || tool.Blocks[1].Name != "get_weather" || json.Unmarshal(tool.Blocks[1].Input, &args) != nil || args["city"] != "Paris" {
		t.Fatalf("tool block %+v", tool.Blocks[1])
	}
	var sawToolStart bool
	for _, e := range toolEvents {
		if e.Kind == contracts.BlockStart && e.Block.Type == contracts.BlockToolUse {
			sawToolStart = e.Block.ID == calls[0].ID && e.Block.Name == "get_weather"
		}
	}
	if !sawToolStart {
		t.Fatal("tool_use start without ID and name")
	}
	t.Logf("auto tool: prompt=%d thinking=%d chars completion=%d call=%s %s", tool.PromptTokens, len([]rune(tool.Blocks[0].Thinking)), tool.CompletionTokens, calls[0].Function.Name, calls[0].Function.Arguments)

	// Thinking replayed in Message.Blocks reaches the prompt and the model
	// keeps answering.
	history := []contracts.Message{
		{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: prompt}}},
		{Role: "assistant", Blocks: base.Blocks},
		{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "请再确认一次，只回答数字。"}}},
	}
	replay, _ := ask(t, history, contracts.ChatOptions{MaxTokens: maxTokens, EnableThinking: true, ThinkingBudget: budget})
	if len(replay.Blocks) == 0 || replay.Blocks[0].Type != contracts.BlockThinking || replay.Blocks[0].Thinking == "" {
		t.Fatalf("replay lost reasoning: %+v", replay.Blocks)
	}
	if replay.Text == "" || strings.Contains(replay.Text, "think>") {
		t.Fatalf("replay answer %q", replay.Text)
	}
	t.Logf("replay: prompt=%d thinking=%d chars completion=%d stop=%s answer=%q", replay.PromptTokens, len([]rune(replay.Blocks[0].Thinking)), replay.CompletionTokens, replay.StopReason, replay.Text)

	// Forced calls use a grammar and are documented as rejected with
	// thinking; the standalone OpenAI surface reports 400 for both.
	if _, err := m.Chat(t.Context(), messages, contracts.ChatOptions{MaxTokens: 64, EnableThinking: true, Tools: weatherDefs(t), ToolChoice: json.RawMessage(`"required"`)}, nil); err == nil || !strings.Contains(err.Error(), "forced tool calls require tools and thinking disabled") {
		t.Fatalf("forced tool with thinking: %v", err)
	}
	h := m.Handler()
	post := func(body map[string]any) (int, string) {
		data, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(string(data))))
		return w.Code, w.Body.String()
	}
	body := map[string]any{
		"model": m.ID(), "messages": []any{map[string]string{"role": "user", "content": prompt}},
		"max_tokens": 64, "enable_thinking": true,
		"tools": json.RawMessage(weatherTools), "tool_choice": "required",
	}
	if code, out := post(body); code != 400 || !strings.Contains(out, "forced tool calls require tools and thinking disabled") {
		t.Fatalf("HTTP forced tool with thinking: %d %s", code, out)
	}
	delete(body, "tools")
	delete(body, "tool_choice")
	body["response_format"] = map[string]any{"type": "json_object"}
	if code, out := post(body); code != 400 || !strings.Contains(out, "response_format cannot be combined") {
		t.Fatalf("HTTP grammar with thinking: %d %s", code, out)
	}
}

// checkBlockStream verifies that OnBlock events form start, deltas, stop per
// block with increasing indices and no interleaving, and that their payloads
// add up to Result.Blocks.
func checkBlockStream(t *testing.T, res contracts.Result, events []contracts.BlockEvent) {
	t.Helper()
	if len(events) == 0 {
		t.Fatal("no block events")
	}
	text := make([]strings.Builder, len(res.Blocks))
	thinking := make([]strings.Builder, len(res.Blocks))
	tool := make([]strings.Builder, len(res.Blocks))
	open, done := -1, 0
	for _, e := range events {
		if e.Index < 0 || e.Index >= len(res.Blocks) {
			t.Fatalf("event index %d for %d blocks: %+v", e.Index, len(res.Blocks), e)
		}
		if e.Block.Type != res.Blocks[e.Index].Type {
			t.Fatalf("event type %q for block %q", e.Block.Type, res.Blocks[e.Index].Type)
		}
		switch e.Kind {
		case contracts.BlockStart:
			if open != -1 || e.Index != done {
				t.Fatalf("block %d starts while %d is open (%d done)", e.Index, open, done)
			}
			open = e.Index
			if e.Block.Type == contracts.BlockToolUse && (e.Block.ID == "" || e.Block.Name == "") {
				t.Fatalf("tool_use start without ID and name: %+v", e.Block)
			}
		case contracts.BlockDelta:
			if open != e.Index {
				t.Fatalf("delta for block %d while %d is open", e.Index, open)
			}
			text[e.Index].WriteString(e.Block.Text)
			thinking[e.Index].WriteString(e.Block.Thinking)
			tool[e.Index].Write(e.Block.Input)
		case contracts.BlockStop:
			if open != e.Index {
				t.Fatalf("stop for block %d while %d is open", e.Index, open)
			}
			open = -1
			done++
		default:
			t.Fatalf("unknown event kind %q", e.Kind)
		}
	}
	if open != -1 || done != len(res.Blocks) {
		t.Fatalf("stream ended with block %d open after %d/%d blocks", open, done, len(res.Blocks))
	}
	for i, b := range res.Blocks {
		if text[i].String() != b.Text || thinking[i].String() != b.Thinking || tool[i].String() != string(b.Input) {
			t.Fatalf("block %d events do not add up: text %q/%q thinking %q/%q input %q/%q", i, text[i].String(), b.Text, thinking[i].String(), b.Thinking, tool[i].String(), b.Input)
		}
	}
}

// compactEnvelope drops the repeated content_block_delta entries so the test
// asserts the boundary order instead of the tokenization.
func compactEnvelope(in []string) []string {
	out := make([]string, 0, len(in))
	for _, e := range in {
		if strings.Contains(e, "content_block_delta") && len(out) > 0 && strings.Contains(out[len(out)-1], "content_block_delta") {
			continue
		}
		out = append(out, e)
	}
	return out
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// windowNotIn returns a rune window of s at or after rune index from that does
// not occur in avoid, for a stop sequence that only matches the intended text.
// Windows with a leading or trailing space or a newline are skipped so logs
// stay readable.
func windowNotIn(s, avoid string, n, from int) string {
	r := []rune(s)
	for i := from; i+n <= len(r); i++ {
		cand := string(r[i : i+n])
		if strings.TrimSpace(cand) == cand && !strings.ContainsAny(cand, "\r\n") && !strings.Contains(avoid, cand) {
			return cand
		}
	}
	return ""
}

// TestCacheControlLive maps a system breakpoint on a real BPE tokenizer and
// reuses it through the llama.cpp prefix cache. Set TINGLY_QWEN and YZMA_LIB:
//
//	TINGLY_QWEN=/path/Qwen2.5-0.5B-Q8_0.gguf YZMA_LIB=$PWD/lib/b13368/linux-amd64-cpu \
//	go test -count=1 -v -run TestCacheControlLive ./internal/runtime
func TestCacheControlLive(t *testing.T) {
	path := testassets.Getenv("TINGLY_QWEN")
	if path == "" {
		testassets.Skip(t, "set TINGLY_QWEN")
	}
	cacheControlLive(t, path, CPUOptions{PrefixSlots: 2})
}

func cacheControlLive(t *testing.T, path string, o CPUOptions) {
	m := openLlama(t, path, o)
	defer m.Close()
	prefixes := m.ep.prefixes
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
