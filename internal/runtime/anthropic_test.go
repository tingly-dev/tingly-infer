package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// These tests pin the native API to Anthropic Messages semantics with the
// scripted byte-level backend: content blocks in and out, block stream order,
// stop reasons, thinking and the usage split.

const weatherTools = `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`

const parisCall = `<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>`

func toolModel(t *testing.T, script string) (*generation.Model, *fakeDecoder) {
	m, f := fakeModel(t, script)
	m.Tools = true
	return m, f
}

func weatherDefs(t *testing.T) []contracts.Tool {
	var tools []contracts.Tool
	if err := json.Unmarshal([]byte(weatherTools), &tools); err != nil {
		t.Fatal(err)
	}
	return tools
}

// recorder renders block events as "kind:type" with the payload of deltas.
type recorder struct{ events []string }

func (r *recorder) on(e contracts.BlockEvent) error {
	s := fmt.Sprintf("%d:%s:%s", e.Index, e.Kind, e.Block.Type)
	switch {
	case e.Kind == contracts.BlockStart && e.Block.Type == contracts.BlockToolUse:
		s += "(" + e.Block.Name + ")"
		if e.Block.ID == "" {
			s += "missing-id"
		}
	case e.Kind == contracts.BlockDelta:
		s += "=" + e.Block.Text + e.Block.Thinking + string(e.Block.Input)
	}
	r.events = append(r.events, s)
	return nil
}

// Collapse consecutive deltas of one block so assertions do not depend on
// how many tokens a piece took.
func (r *recorder) compact() []string {
	var out []string
	for _, e := range r.events {
		if n := len(out); n > 0 && strings.Contains(e, ":delta:") && strings.Contains(out[n-1], ":delta:") {
			prev, _, _ := strings.Cut(out[n-1], "=")
			head, payload, _ := strings.Cut(e, "=")
			if prev == head {
				out[n-1] += payload
				continue
			}
		}
		out = append(out, e)
	}
	return out
}

func user(text string) contracts.Message { return contracts.Message{Role: "user", Content: text} }

func TestBlockStreamText(t *testing.T) {
	m, _ := fakeModel(t, "hello")
	var rec recorder
	var emitted strings.Builder
	res, err := m.Chat(t.Context(), []contracts.Message{user("hi")}, contracts.ChatOptions{MaxTokens: 16, OnBlock: rec.on}, func(s string) error { emitted.WriteString(s); return nil })
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"0:start:text", "0:delta:text=hello", "0:stop:text"}
	if got := rec.compact(); !slices.Equal(got, want) {
		t.Fatalf("events %q, want %q", got, want)
	}
	if emitted.String() != "hello" || res.Text != "hello" {
		t.Fatalf("emit %q text %q", emitted.String(), res.Text)
	}
	if len(res.Blocks) != 1 || res.Blocks[0].Type != "text" || res.Blocks[0].Text != "hello" {
		t.Fatalf("blocks %+v", res.Blocks)
	}
	if res.StopReason != contracts.StopEndTurn || res.FinishReason != "stop" || res.StopSequence != "" {
		t.Fatalf("reason %q/%q/%q", res.StopReason, res.FinishReason, res.StopSequence)
	}
}

func TestStopReasons(t *testing.T) {
	m, _ := fakeModel(t, "hello world")
	for _, tc := range []struct {
		name          string
		opt           contracts.ChatOptions
		text, reason  string
		finish, match string
	}{
		{name: "end_turn", opt: contracts.ChatOptions{MaxTokens: 32}, text: "hello world", reason: "end_turn", finish: "stop"},
		{name: "max_tokens", opt: contracts.ChatOptions{MaxTokens: 4}, text: "hell", reason: "max_tokens", finish: "length"},
		// The earliest match wins and is echoed, even past four sequences.
		{name: "stop_sequence", opt: contracts.ChatOptions{MaxTokens: 32, Stop: []string{"a", "b", "c", "d", "wor", "lo w"}}, text: "hel", reason: "stop_sequence", finish: "stop", match: "lo w"},
		// A stop on the last allowed token is still stop_sequence.
		{name: "stop at limit", opt: contracts.ChatOptions{MaxTokens: 5, Stop: []string{"o"}}, text: "hell", reason: "stop_sequence", finish: "stop", match: "o"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var rec recorder
			tc.opt.OnBlock = rec.on
			res, err := m.Chat(t.Context(), []contracts.Message{user("hi")}, tc.opt, nil)
			if err != nil {
				t.Fatal(err)
			}
			if res.Text != tc.text || res.StopReason != tc.reason || res.FinishReason != tc.finish || res.StopSequence != tc.match {
				t.Fatalf("got %q %q %q %q", res.Text, res.StopReason, res.FinishReason, res.StopSequence)
			}
			if got := rec.compact(); !slices.Equal(got, []string{"0:start:text", "0:delta:text=" + tc.text, "0:stop:text"}) {
				t.Fatalf("events %q", got)
			}
		})
	}
}

// The OpenAI surface keeps its own limit of four stop sequences.
func TestOpenAIStopLimitUnchanged(t *testing.T) {
	m, _ := fakeModel(t, "ok")
	w := post(chatHandler("fake", 1, m.Chat), request(`"stop":["a","b","c","d","e"]`))
	if w.Code != 400 || !strings.Contains(w.Body.String(), `"param":"stop"`) {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	// Content blocks are a native field, not an OpenAI one.
	w = post(chatHandler("fake", 1, m.Chat), `{"model":"fake","messages":[{"role":"user","content":"hi","blocks":[{"type":"text","text":"x"}]}]}`)
	if w.Code != 400 {
		t.Fatalf("blocks accepted over HTTP: %d %s", w.Code, w.Body)
	}
}

func TestToolUseBlocks(t *testing.T) {
	m, _ := toolModel(t, "Checking. "+parisCall)
	var rec recorder
	var calls []contracts.ToolCall
	opt := contracts.ChatOptions{MaxTokens: 128, Tools: weatherDefs(t), OnBlock: rec.on, OnToolCall: func(_ int, c contracts.ToolCall) error { calls = append(calls, c); return nil }}
	res, err := m.Chat(t.Context(), []contracts.Message{user("weather in Paris?")}, opt, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"0:start:text", "0:delta:text=Checking.", "0:stop:text", "1:start:tool_use(get_weather)", `1:delta:tool_use={"city":"Paris"}`, "1:stop:tool_use"}
	if got := rec.compact(); !slices.Equal(got, want) {
		t.Fatalf("events %q, want %q", got, want)
	}
	if res.StopReason != contracts.StopToolUse || res.FinishReason != "tool_calls" || len(calls) != 1 || len(res.ToolCalls) != 1 {
		t.Fatalf("%+v", res)
	}
	if len(res.Blocks) != 2 || res.Blocks[1].ID != res.ToolCalls[0].ID || res.Blocks[1].ID != calls[0].ID || string(res.Blocks[1].Input) != `{"city":"Paris"}` {
		t.Fatalf("blocks %+v", res.Blocks)
	}
}

// A stop sequence in the prose before a call ends the answer cleanly; the
// cut-off call is discarded instead of failing the request.
func TestStopSequenceWithTools(t *testing.T) {
	m, _ := toolModel(t, "Checking. "+parisCall)
	res, err := m.Chat(t.Context(), []contracts.Message{user("q")}, contracts.ChatOptions{MaxTokens: 128, Tools: weatherDefs(t), Stop: []string{"ing"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "Check" || res.StopReason != contracts.StopSequence || res.StopSequence != "ing" || len(res.ToolCalls) != 0 || res.FinishReason != "stop" {
		t.Fatalf("%+v", res)
	}
}

// promptOf renders the prompt the backend received, special tokens included.
func promptOf(t *testing.T, f *fakeDecoder) string {
	t.Helper()
	var b strings.Builder
	for _, id := range f.prompt {
		switch {
		case id == 256:
			b.WriteString("<|im_start|>")
		case id == 257:
			b.WriteString("<|im_end|>")
		case id < 256:
			b.WriteByte(byte(id))
		default:
			b.WriteString(fmt.Sprintf("<%d>", id))
		}
	}
	return b.String()
}

// A tool_use / tool_result round trip in blocks renders the same prompt as
// the OpenAI form, so neither protocol loses anything on the way in.
func TestToolRoundTripBlocks(t *testing.T) {
	call := contracts.ToolCall{ID: "toolu_1", Type: "function"}
	call.Function.Name, call.Function.Arguments = "get_weather", `{"city":"Paris"}`
	legacy := []contracts.Message{
		{Role: "system", Content: "be brief"},
		user("weather in Paris?"),
		{Role: "assistant", Content: "Checking.", ToolCalls: []contracts.ToolCall{call}},
		{Role: "tool", ToolCallID: "toolu_1", Content: "18C"},
	}
	blocks := []contracts.Message{
		{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "weather in Paris?"}}},
		{Role: "assistant", Blocks: []contracts.Block{{Type: "text", Text: "Checking."}, {Type: "tool_use", ID: "toolu_1", Name: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)}}},
		{Role: "user", Blocks: []contracts.Block{{Type: "tool_result", ToolUseID: "toolu_1", Content: []contracts.Block{{Type: "text", Text: "18C"}}}}},
	}
	m, f := toolModel(t, "Sunny.")
	ask := func(msgs []contracts.Message, system string) (contracts.Result, string) {
		t.Helper()
		res, err := m.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 32, Tools: weatherDefs(t), System: system}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return res, promptOf(t, f)
	}
	res, want := ask(legacy, "")
	_, got := ask(blocks, "be brief")
	if got != want {
		t.Fatalf("block prompt differs\n got %q\nwant %q", got, want)
	}
	if res.Text != "Sunny." || res.StopReason != contracts.StopEndTurn {
		t.Fatalf("%+v", res)
	}
	if !strings.Contains(want, "be brief") || !strings.Contains(want, "18C") || !strings.Contains(want, `"city": "Paris"`) && !strings.Contains(want, `"city":"Paris"`) {
		t.Fatalf("prompt lost content: %q", want)
	}

	// is_error and text sent with the results reach the model.
	withError := slices.Clone(blocks)
	withError[2] = contracts.Message{Role: "user", Blocks: []contracts.Block{
		{Type: "tool_result", ToolUseID: "toolu_1", IsError: true, Content: []contracts.Block{{Type: "text", Text: "city not found"}}},
		{Type: "text", Text: "try again"},
	}}
	_, prompt := ask(withError, "")
	if !strings.Contains(prompt, "Error: city not found") || !strings.Contains(prompt, "try again") {
		t.Fatalf("error result lost: %q", prompt)
	}
	if strings.Index(prompt, "city not found") > strings.Index(prompt, "try again") {
		t.Fatalf("text before tool result: %q", prompt)
	}
}

func TestBlockValidation(t *testing.T) {
	m, f := toolModel(t, "ok")
	use := contracts.Message{Role: "assistant", Blocks: []contracts.Block{{Type: "tool_use", ID: "toolu_1", Name: "get_weather", Input: json.RawMessage(`{"city":"Paris"}`)}}}
	result := func(blocks ...contracts.Block) contracts.Message {
		return contracts.Message{Role: "user", Blocks: blocks}
	}
	ok := contracts.Block{Type: "tool_result", ToolUseID: "toolu_1"}
	for _, tc := range []struct {
		name   string
		msgs   []contracts.Message
		system string
	}{
		{name: "unknown tool_use_id", msgs: []contracts.Message{user("q"), use, result(contracts.Block{Type: "tool_result", ToolUseID: "other"})}},
		{name: "missing result", msgs: []contracts.Message{user("q"), use, result(contracts.Block{Type: "text", Text: "go on"})}},
		{name: "text before result", msgs: []contracts.Message{user("q"), use, result(contracts.Block{Type: "text", Text: "x"}, ok)}},
		{name: "image", msgs: []contracts.Message{result(contracts.Block{Type: "image"})}},
		{name: "image in result", msgs: []contracts.Message{user("q"), use, result(contracts.Block{Type: "tool_result", ToolUseID: "toolu_1", Content: []contracts.Block{{Type: "image"}}})}},
		{name: "mixed fields", msgs: []contracts.Message{{Role: "user", Content: "x", Blocks: []contracts.Block{{Type: "text", Text: "y"}}}}},
		{name: "system blocks", msgs: []contracts.Message{{Role: "system", Blocks: []contracts.Block{{Type: "text", Text: "s"}}}, user("q")}},
		{name: "two system prompts", msgs: []contracts.Message{{Role: "system", Content: "a"}, user("q")}, system: "b"},
		{name: "tool_use input not object", msgs: []contracts.Message{user("q"), {Role: "assistant", Blocks: []contracts.Block{{Type: "tool_use", ID: "t", Name: "get_weather", Input: json.RawMessage(`[1]`)}}}, result(contracts.Block{Type: "tool_result", ToolUseID: "t"})}},
		{name: "assistant prefill", msgs: []contracts.Message{user("q"), {Role: "assistant", Blocks: []contracts.Block{{Type: "text", Text: "The answer is"}}}}},
		{name: "thinking only", msgs: []contracts.Message{user("q"), {Role: "assistant", Blocks: []contracts.Block{{Type: "thinking", Thinking: "hmm"}}}, user("again")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f.yields = 0
			if _, err := m.Chat(t.Context(), tc.msgs, contracts.ChatOptions{MaxTokens: 8, Tools: weatherDefs(t), System: tc.system}, nil); err == nil {
				t.Fatal("accepted")
			}
			if f.yields != 0 {
				t.Fatal("rejected request reached the decoder")
			}
		})
	}
	// Consecutive user block messages merge as in Anthropic, and redacted
	// thinking from another provider is dropped.
	msgs := []contracts.Message{
		{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "a"}}},
		{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "b"}}},
		{Role: "assistant", Blocks: []contracts.Block{{Type: "redacted_thinking", Data: "xyz"}, {Type: "text", Text: "c"}}},
		user("d"),
	}
	if _, err := m.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 8}, nil); err != nil {
		t.Fatal(err)
	}
	if p := promptOf(t, f); !strings.Contains(p, "a\nb") || strings.Contains(p, "xyz") {
		t.Fatalf("%q", p)
	}
}

// ChatOptions.System renders exactly like a leading system message.
func TestSystemField(t *testing.T) {
	m, f := fakeModel(t, "ok")
	if _, err := m.Chat(t.Context(), []contracts.Message{{Role: "system", Content: "rules"}, user("hi")}, contracts.ChatOptions{MaxTokens: 4}, nil); err != nil {
		t.Fatal(err)
	}
	want := promptOf(t, f)
	if _, err := m.Chat(t.Context(), []contracts.Message{user("hi")}, contracts.ChatOptions{MaxTokens: 4, System: "rules"}, nil); err != nil {
		t.Fatal(err)
	}
	if got := promptOf(t, f); got != want || !strings.Contains(got, "rules") {
		t.Fatalf("got %q want %q", got, want)
	}
}

func TestTopKPassThrough(t *testing.T) {
	m, f := fakeModel(t, "ok")
	if _, err := m.Chat(t.Context(), []contracts.Message{user("hi")}, contracts.ChatOptions{MaxTokens: 4, TopK: 40, Temperature: 0.5}, nil); err != nil {
		t.Fatal(err)
	}
	if f.params.TopK != 40 {
		t.Fatalf("top_k %d", f.params.TopK)
	}
	if _, err := m.Chat(t.Context(), []contracts.Message{user("hi")}, contracts.ChatOptions{MaxTokens: 4, TopK: -1}, nil); err == nil {
		t.Fatal("negative top_k accepted")
	}
}

// Qwen3-style generation prompt: thinking is on by default and the model
// opens <think> itself.
// The comment carries Qwen3's history rule markers, which keep reasoning for
// the turns of the tool loop in progress.
const thinkingTemplate = `{#- loop.index0 > ns.last_query_index; loop.last or (not loop.last and reasoning_content); '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') -#}` +
	`{%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}{%- endfor %}` +
	`{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}`

const (
	thinkOpen  = 258 + iota + 1 // 259
	thinkClose                  // 260
)

// tokenDecoder replays token IDs. A logit processor may force another token;
// a forced end of reasoning skips the rest of the scripted reasoning.
type tokenDecoder struct {
	script []int
	prompt []int
}

func (d *tokenDecoder) decode(ctx context.Context, ids []int, limit int, _ cache.State, params generation.Sampling, yield func(sampling.Result) error) (int, error) {
	d.prompt = slices.Clone(ids)
	var generated []int
	for i := 0; len(generated) < limit && i < len(d.script); i++ {
		next := d.script[i]
		if params.LogitProcessor != nil && (params.LogitProcessorGate == nil || params.LogitProcessorGate(generated)) {
			logits := make([]float32, thinkClose+1)
			logits[next] = 1
			params.LogitProcessor(generated, logits)
			best := 0
			for j, v := range logits {
				if v > logits[best] {
					best = j
				}
			}
			if best == thinkClose && next != thinkClose {
				i = slices.Index(d.script, thinkClose)
			}
			next = best
		}
		if slices.Contains(params.StopIDs, next) {
			break
		}
		if err := yield(sampling.Result{ID: next}); err != nil {
			if errors.Is(err, contracts.ErrHalt) {
				break
			}
			return 0, err
		}
		generated = append(generated, next)
	}
	return 0, ctx.Err()
}

func thinkingModel(t *testing.T, script []int) (*generation.Model, *tokenDecoder) {
	t.Helper()
	vocab := map[string]int{}
	n := 0
	for b := range 256 {
		r := rune(b)
		if !(b >= '!' && b <= '~' || b >= 0xA1 && b <= 0xAC || b >= 0xAE) {
			r = rune(256 + n)
			n++
		}
		vocab[string(r)] = b
	}
	vocab["Āā"] = 258
	doc := map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"Ā ā"}},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
		"added_tokens": []map[string]any{
			{"id": 256, "content": "<|im_start|>", "special": true},
			{"id": 257, "content": "<|im_end|>", "special": true},
			{"id": thinkOpen, "content": "<think>", "special": true},
			{"id": thinkClose, "content": "</think>", "special": true},
		},
	}
	raw, _ := json.Marshal(doc)
	tok, err := tokenizer.LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	format, err := chat.Detect(chat.Meta{ChatTemplate: thinkingTemplate, HasToken: tok.Has})
	if err != nil || format.Reasoning() == nil {
		t.Fatalf("template without reasoning: %v", err)
	}
	spec := model.Spec{Info: model.Info{ID: "think", Thinking: true, Tools: true}, Tokens: tok, Format: format}
	m := generation.Prepare(spec, 1024, nil)
	d := &tokenDecoder{script: script}
	m.Decode, m.VocabSize = d.decode, thinkClose+1
	return m, d
}

func scriptBytes(s string) []int {
	ids := make([]int, len(s))
	for i := range len(s) {
		ids[i] = int(s[i])
	}
	return ids
}

func script(parts ...any) []int {
	var ids []int
	for _, p := range parts {
		switch v := p.(type) {
		case int:
			ids = append(ids, v)
		case string:
			ids = append(ids, scriptBytes(v)...)
		}
	}
	return ids
}

func TestThinkingBlocks(t *testing.T) {
	m, _ := thinkingModel(t, script(thinkOpen, "plan it", thinkClose, "answer"))
	var rec recorder
	var emitted strings.Builder
	res, err := m.Chat(t.Context(), []contracts.Message{user("q")}, contracts.ChatOptions{MaxTokens: 64, EnableThinking: true, OnBlock: rec.on}, func(s string) error { emitted.WriteString(s); return nil })
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"0:start:thinking", "0:delta:thinking=plan it", "0:stop:thinking", "1:start:text", "1:delta:text=answer", "1:stop:text"}
	if got := rec.compact(); !slices.Equal(got, want) {
		t.Fatalf("events %q, want %q", got, want)
	}
	// The OpenAI-facing outputs still hide the reasoning.
	if res.Text != "answer" || emitted.String() != "answer" {
		t.Fatalf("text %q emitted %q", res.Text, emitted.String())
	}
	if len(res.Blocks) != 2 || res.Blocks[0].Thinking != "plan it" || res.Blocks[1].Text != "answer" || res.CompletionTokens != len(script(thinkOpen, "plan it", thinkClose, "answer")) {
		t.Fatalf("%+v", res)
	}
}

func TestThinkingBudget(t *testing.T) {
	m, _ := thinkingModel(t, script(thinkOpen, "aaaaaaaaaa", thinkClose, "ok"))
	res, err := m.Chat(t.Context(), []contracts.Message{user("q")}, contracts.ChatOptions{MaxTokens: 64, EnableThinking: true, ThinkingBudget: 3}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Blocks) != 2 || res.Blocks[0].Thinking != "aaa" || res.Text != "ok" || res.CompletionTokens != 1+3+1+2 {
		t.Fatalf("%+v", res)
	}
	for _, opt := range []contracts.ChatOptions{
		{MaxTokens: 64, ThinkingBudget: 3},                       // thinking disabled
		{MaxTokens: 8, EnableThinking: true, ThinkingBudget: 8},  // not below max_tokens
		{MaxTokens: 8, EnableThinking: true, ThinkingBudget: -1}, // negative
	} {
		if _, err := m.Chat(t.Context(), []contracts.Message{user("q")}, opt, nil); err == nil {
			t.Fatalf("accepted %+v", opt)
		}
	}
	// A template without reasoning markers cannot honour a budget.
	plain, _ := fakeModel(t, "ok")
	plain.Thinking = true
	if _, err := plain.Chat(t.Context(), []contracts.Message{user("q")}, contracts.ChatOptions{MaxTokens: 8, EnableThinking: true, ThinkingBudget: 2}, nil); err == nil {
		t.Fatal("budget accepted without reasoning markers")
	}
}

// Thinking replayed in a tool loop reaches the prompt; the result of a call
// made after reasoning is a tool_use block after the thinking block.
func TestThinkingToolLoop(t *testing.T) {
	m, d := thinkingModel(t, script(thinkOpen, "need weather", thinkClose, parisCall))
	var rec recorder
	res, err := m.Chat(t.Context(), []contracts.Message{user("weather?")}, contracts.ChatOptions{MaxTokens: 128, EnableThinking: true, Tools: weatherDefs(t), OnBlock: rec.on}, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"0:start:thinking", "0:delta:thinking=need weather", "0:stop:thinking", "1:start:tool_use(get_weather)", `1:delta:tool_use={"city":"Paris"}`, "1:stop:tool_use"}
	if got := rec.compact(); !slices.Equal(got, want) {
		t.Fatalf("events %q, want %q", got, want)
	}
	if res.StopReason != contracts.StopToolUse {
		t.Fatal(res.StopReason)
	}
	// Replay the turn exactly as an Anthropic client would.
	history := []contracts.Message{
		{Role: "user", Blocks: []contracts.Block{{Type: "text", Text: "weather?"}}},
		{Role: "assistant", Blocks: res.Blocks},
		{Role: "user", Blocks: []contracts.Block{{Type: "tool_result", ToolUseID: res.Blocks[1].ID, Content: []contracts.Block{{Type: "text", Text: "18C"}}}}},
	}
	d.script = script(thinkOpen, "done", thinkClose, "18C")
	if _, err := m.Chat(t.Context(), history, contracts.ChatOptions{MaxTokens: 64, EnableThinking: true, Tools: weatherDefs(t)}, nil); err != nil {
		t.Fatal(err)
	}
	var prompt strings.Builder
	for _, id := range d.prompt {
		if id < 256 {
			prompt.WriteByte(byte(id))
		}
	}
	if !strings.Contains(prompt.String(), "need weather") || !strings.Contains(prompt.String(), "18C") {
		t.Fatalf("reasoning or result missing from replay: %q", prompt.String())
	}
}

func TestUsageSplit(t *testing.T) {
	for _, tc := range []struct {
		r    contracts.Result
		want contracts.Usage
	}{
		// A repeated 62-token prompt reads 61 and rewrites the last position.
		{contracts.Result{PromptTokens: 62, CachedTokens: 61, CacheWriteTokens: 1, CompletionTokens: 5}, contracts.Usage{InputTokens: 0, CacheReadInputTokens: 61, CacheCreationInputTokens: 1, CacheCreation: contracts.CacheCreation{Ephemeral5mInputTokens: 1}, OutputTokens: 5}},
		{contracts.Result{PromptTokens: 100, CachedTokens: 40, CacheWriteTokens: 30, CompletionTokens: 2}, contracts.Usage{InputTokens: 30, CacheReadInputTokens: 40, CacheCreationInputTokens: 30, CacheCreation: contracts.CacheCreation{Ephemeral5mInputTokens: 30}, OutputTokens: 2}},
		// Writes under a 1h breakpoint come first in the prompt.
		{contracts.Result{PromptTokens: 100, CachedTokens: 10, CacheWriteTokens: 50, CacheWrite1hTokens: 20}, contracts.Usage{InputTokens: 40, CacheReadInputTokens: 10, CacheCreationInputTokens: 50, CacheCreation: contracts.CacheCreation{Ephemeral5mInputTokens: 30, Ephemeral1hInputTokens: 20}}},
		{contracts.Result{PromptTokens: 10, CompletionTokens: 1}, contracts.Usage{InputTokens: 10, OutputTokens: 1}},
		// Inconsistent counters never yield negative input.
		{contracts.Result{PromptTokens: 10, CachedTokens: 8, CacheWriteTokens: 8, CacheWrite1hTokens: 9}, contracts.Usage{InputTokens: 0, CacheReadInputTokens: 8, CacheCreationInputTokens: 2, CacheCreation: contracts.CacheCreation{Ephemeral1hInputTokens: 2}}},
	} {
		if got := tc.r.Usage(); got != tc.want {
			t.Fatalf("%+v: got %+v want %+v", tc.r, got, tc.want)
		}
	}
}

// Block callbacks count as streaming for admission, and tool blocks in the
// history are subject to the tools policy.
func TestBlockAdmission(t *testing.T) {
	ep := &endpoint{backend: "llama", caps: Capabilities{Tools: true}, admission: scheduler.NewAdmission(1, 0, 0), policy: Policy{DisableTools: true}}
	r := &Runtime{id: "m", ep: ep}
	opt := contracts.ChatOptions{MaxTokens: 1, OnBlock: func(contracts.BlockEvent) error { return nil }}
	if _, err := r.Chat(t.Context(), nil, opt, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("streaming without capability: %v", err)
	}
	msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: "tool_result", ToolUseID: "x"}}}}
	if _, err := r.Chat(t.Context(), msgs, contracts.ChatOptions{MaxTokens: 1}, nil); !errors.Is(err, ErrPolicy) {
		t.Fatalf("tool blocks bypassed policy: %v", err)
	}
}
