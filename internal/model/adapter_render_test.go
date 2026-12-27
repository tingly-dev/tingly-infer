package model

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// qwen3TestTemplate carries the fingerprints internal/chat's detectors use for the
// Qwen3 family: the assistant history rule, the generation-prompt thinking
// switch and the closed off scaffold. The tests only exercise prompt layout,
// which needs no real weights.
const qwen3TestTemplate = `{%- for message in messages %}
{%- if message.role == 'assistant' %}
{%- if loop.index0 > ns.last_query_index %}
{%- if loop.last or (not loop.last and reasoning_content) %}
{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
{%- else %}
{{- '<|im_start|>' + message.role + '\n' + content }}
{%- endif %}
{%- else %}
{{- '<|im_start|>' + message.role + '\n' + content }}
{%- endif %}
{%- else %}
{{- '<|im_start|>' + message.role + '\n' + message.content }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- endif %}
{%- endif %}`

func joinSegments(segments []tokenizer.Segment) string {
	var b strings.Builder
	for _, segment := range segments {
		b.WriteString(segment.Text)
	}
	return b.String()
}

func qwen3Spec(t *testing.T) Spec {
	t.Helper()
	spec, err := parse(fixture(t, "qwen3", "qwen2", qwen3TestTemplate, 1, 4), strings.Repeat("0", 64))
	if err != nil {
		t.Fatal(err)
	}
	if spec.Adapter != "qwen3" || !spec.Thinking {
		t.Fatalf("adapter=%s thinking=%v, want the structured Qwen3 template", spec.Adapter, spec.Thinking)
	}
	return spec
}

// With thinking off, assistant history turns must render plain the way Qwen3's
// own template does; the closed <think> block belongs to the generation prompt
// only. The upstream (GoInfer) HistQwen3 rule scaffolded every assistant turn.
func TestQwen3ThinkOffHistoryRendersPlain(t *testing.T) {
	spec := qwen3Spec(t)
	template, _, err := spec.Prompt(false, false, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	turns := []chat.Turn{
		{Role: "user", Content: "Hello"},
		{Role: "assistant", Content: "Hi! How can I help?"},
		{Role: "user", Content: "Name a primary color."},
		{Role: "assistant", Content: "Blue."},
		{Role: "user", Content: "Why is the sky blue?"},
	}
	got := joinSegments(spec.RenderPrompt(template, "", turns, nil))
	want := "<|im_start|>user\nHello<|im_end|>\n" +
		"<|im_start|>assistant\nHi! How can I help?<|im_end|>\n" +
		"<|im_start|>user\nName a primary color.<|im_end|>\n" +
		"<|im_start|>assistant\nBlue.<|im_end|>\n" +
		"<|im_start|>user\nWhy is the sky blue?<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n\n</think>\n\n"
	if got != want {
		t.Fatalf("rendered prompt\n got %q\nwant %q", got, want)
	}
	if n := strings.Count(got, "<think>"); n != 1 {
		t.Fatalf("%d thinking scaffolds, want the generation prompt only: %q", n, got)
	}
}

// With thinking on the checkpoint's template leaves the thinking block to the
// model, so history and the generation prompt stay plain.
func TestQwen3ThinkOnRendersNoScaffold(t *testing.T) {
	spec := qwen3Spec(t)
	template, _, err := spec.Prompt(true, false, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	turns := []chat.Turn{
		{Role: "user", Content: "Hello"},
		{Role: "assistant", Content: "Hi!"},
		{Role: "user", Content: "Again"},
	}
	got := joinSegments(spec.RenderPrompt(template, "", turns, nil))
	if strings.Contains(got, "<think>") {
		t.Fatalf("thinking-on prompt gained a scaffold: %q", got)
	}
	if !strings.HasSuffix(got, "<|im_start|>assistant\n") {
		t.Fatalf("thinking-on generation prompt: %q", got)
	}
}

// Tool rendering takes the same history rule: the tool preamble is preserved,
// history stays plain and the scaffold is written once, after the tools.
func TestQwen3ThinkOffToolsKeepPlainHistory(t *testing.T) {
	spec := qwen3Spec(t)
	template, _, err := spec.Prompt(false, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	tools := []chat.Tool{{Name: "get_weather", Description: "Weather.", Parameters: json.RawMessage(`{"type":"object"}`)}}
	turns := []chat.Turn{
		{Role: "user", Content: "Hello"},
		{Role: "assistant", Content: "Hi!"},
		{Role: "user", Content: "Weather in Paris?"},
	}
	got := joinSegments(spec.RenderPrompt(template, "", turns, tools))
	if !strings.Contains(got, "# Tools") || !strings.Contains(got, "get_weather") {
		t.Fatalf("tool preamble missing: %q", got)
	}
	if n := strings.Count(got, "<think>"); n != 1 || !strings.HasSuffix(got, "</think>\n\n") {
		t.Fatalf("thinking scaffolds: %d, tail %q", n, got[len(got)-32:])
	}
}

// The checkpoint's own template (Qwen2.5) writes the newline before a
// replayed <tool_call> only when the turn has content; the upstream (GoInfer)
// ChatML tool renderer doubled it for an empty-content turn.
func TestChatMLReplayedToolCallSpacing(t *testing.T) {
	tools := []chat.Tool{{Name: "get_weather", Description: "Weather.", Parameters: json.RawMessage(`{"type":"object"}`)}}
	cases := []struct{ content, want string }{
		{"", "assistant\n<tool_call>"},
		{"Checking.", "assistant\nChecking.\n<tool_call>"},
	}
	for _, testCase := range cases {
		template := chat.ChatML()
		turns := []chat.Turn{
			{Role: "user", Content: "Weather?"},
			{Role: "assistant", Content: testCase.content, ToolCalls: []chat.ToolCall{{ID: "t1", Name: "get_weather", Arguments: json.RawMessage(`{"city":"Paris"}`)}}},
			{Role: "tool", ToolCallID: "t1", ToolName: "get_weather", Content: "25 C"},
		}
		got := joinSegments(Spec{Format: template}.RenderPrompt(template, "", turns, tools))
		if !strings.Contains(got, testCase.want) {
			t.Fatalf("content %q: replay shape missing, got %q", testCase.content, got)
		}
		if strings.Contains(got, "assistant\n\n<tool_call>") {
			t.Fatalf("content %q: blank line before replayed tool call: %q", testCase.content, got)
		}
	}
}

// Replayed tool-call arguments are carried verbatim. The client returns the
// model's own call text, and reformatting it would move the replayed history
// away from what the model generated, stopping KV reuse at the tool call. The
// HF Qwen2.5 template re-serializes arguments through tojson, so the committed
// references use that canonical spacing; this pins that other spacing is not
// rewritten.
func TestReplayedToolCallArgumentsVerbatim(t *testing.T) {
	template := chat.ChatML()
	tools := []chat.Tool{{Name: "get_weather", Description: "Weather.", Parameters: json.RawMessage(`{"type":"object"}`)}}
	turns := []chat.Turn{
		{Role: "user", Content: "Weather?"},
		{Role: "assistant", ToolCalls: []chat.ToolCall{{ID: "t1", Name: "get_weather", Arguments: json.RawMessage(`{"city":"Paris"}`)}}},
		{Role: "tool", ToolCallID: "t1", ToolName: "get_weather", Content: "25 C"},
	}
	got := joinSegments(Spec{Format: template}.RenderPrompt(template, "", turns, tools))
	if !strings.Contains(got, `{"name": "get_weather", "arguments": {"city":"Paris"}}`) {
		t.Fatalf("arguments were rewritten instead of replayed verbatim: %q", got)
	}
}

// A trailing assistant message is the HF loop.last prefill case, where the
// checkpoint's template writes the scaffold inside that turn in both thinking
// modes.
func TestQwen3TrailingAssistantKeepsScaffold(t *testing.T) {
	spec := qwen3Spec(t)
	template, _, err := spec.Prompt(false, false, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	turns := []chat.Turn{{Role: "user", Content: "Write a haiku."}, {Role: "assistant", Content: "Rivers run."}}
	got := joinSegments(spec.RenderPrompt(template, "", turns, nil))
	if n := strings.Count(got, "<think>"); n != 2 {
		t.Fatalf("%d scaffolds, want the trailing turn and the generation prompt: %q", n, got)
	}
}

// A replayed tool call must keep the checkpoint template's conditional
// newline: an assistant turn with empty content writes none before
// <tool_call>.
func TestQwen3ThinkOffReplayedToolCall(t *testing.T) {
	spec := qwen3Spec(t)
	template, _, err := spec.Prompt(false, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	tools := []chat.Tool{{Name: "get_weather", Description: "Weather.", Parameters: json.RawMessage(`{"type":"object"}`)}}
	turns := []chat.Turn{
		{Role: "user", Content: "Weather in Paris?"},
		{Role: "assistant", ToolCalls: []chat.ToolCall{{ID: "t1", Name: "get_weather", Arguments: json.RawMessage(`{"city":"Paris"}`)}}},
		{Role: "tool", ToolCallID: "t1", ToolName: "get_weather", Content: "25 C"},
		{Role: "user", Content: "Thanks"},
	}
	got := joinSegments(spec.RenderPrompt(template, "", turns, tools))
	if strings.Contains(got, "assistant\n\n<tool_call>") {
		t.Fatalf("blank line before replayed tool call: %q", got)
	}
	if !strings.Contains(got, "assistant\n<tool_call>\n") {
		t.Fatalf("replayed tool call missing: %q", got)
	}
	// The generation prompt still carries exactly one empty closed scaffold.
	if n := strings.Count(got, "<think>"); n != 1 || !strings.HasSuffix(got, "</think>\n\n") {
		t.Fatalf("scaffolds: %d, tail %q", n, got[len(got)-32:])
	}
}

// Reasoning on an assistant tool-call turn after the last user query (the tool
// loop shape) is replayed the way the checkpoint template does it: inside a
// scaffold, not dropped.
func TestQwen3ThinkOffToolLoopKeepsReasoning(t *testing.T) {
	spec := qwen3Spec(t)
	template, _, err := spec.Prompt(false, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	tools := []chat.Tool{{Name: "get_weather", Description: "Weather.", Parameters: json.RawMessage(`{"type":"object"}`)}}
	turns := []chat.Turn{
		{Role: "user", Content: "Weather in Paris?"},
		{Role: "assistant", Reasoning: "Need the weather.", Content: "Checking.", ToolCalls: []chat.ToolCall{{ID: "t1", Name: "get_weather", Arguments: json.RawMessage(`{"city":"Paris"}`)}}},
		{Role: "tool", ToolCallID: "t1", ToolName: "get_weather", Content: "25 C"},
	}
	got := joinSegments(spec.RenderPrompt(template, "", turns, tools))
	if !strings.Contains(got, "<think>\nNeed the weather.\n</think>\n\nChecking.") {
		t.Fatalf("replayed reasoning lost: %q", got)
	}
	if n := strings.Count(got, "<think>"); n != 2 {
		t.Fatalf("%d scaffolds, want the replayed turn and the generation prompt: %q", n, got)
	}
}

// The prefill scaffold does not depend on enable_thinking.
func TestQwen3ThinkOnTrailingAssistantKeepsScaffold(t *testing.T) {
	spec := qwen3Spec(t)
	template, _, err := spec.Prompt(true, false, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	turns := []chat.Turn{{Role: "user", Content: "Write a haiku."}, {Role: "assistant", Content: "Rivers run."}}
	got := joinSegments(spec.RenderPrompt(template, "", turns, nil))
	if !strings.Contains(got, "<|im_start|>assistant\n<think>\n\n</think>\n\nRivers run.<|im_end|>") {
		t.Fatalf("trailing assistant turn lost its scaffold: %q", got)
	}
}
