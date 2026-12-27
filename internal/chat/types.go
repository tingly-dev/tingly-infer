package chat

import (
	"encoding/json"
	"strings"

	"github.com/tingly-dev/tingly-infer/tokenizer"
)

// Segment is one span of a rendered prompt. Special spans are a family's
// control markers; plain spans are tokenized without the added-token trie.
type Segment = tokenizer.Segment

// Turn is one conversation message. Role is "user", "assistant" or "tool";
// the system prompt is passed separately to the renderers.
type Turn struct {
	Role    string
	Content string
	// ToolCalls are the calls an assistant turn made.
	ToolCalls []ToolCall
	// ToolName and ToolCallID identify the call a tool turn answers.
	ToolName   string
	ToolCallID string
	// Reasoning is an assistant turn's replayed reasoning. A family with a
	// history rule renders it the way the model's own template does.
	Reasoning string
	// ToolLoop marks a user turn that only accompanies tool results, so the
	// history rule does not read it as a new query.
	ToolLoop bool
}

// Tool is a function the model may call.
type Tool struct {
	Name        string
	Description string
	Parameters  json.RawMessage
}

// ToolCall is one call the model emitted or that is replayed into history.
type ToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage
}

// ToolFormat selects how tools are rendered when a family declares a native
// template form besides the Hermes JSON one.
type ToolFormat uint8

const (
	ToolFormatAuto ToolFormat = iota
	ToolFormatHermes
	ToolFormatTemplate
)

func (f ToolFormat) String() string {
	switch f {
	case ToolFormatHermes:
		return "hermes"
	case ToolFormatTemplate:
		return "template"
	}
	return "auto"
}

// ThinkMode controls the thinking scaffold a request renders.
type ThinkMode uint8

const (
	// ThinkAsIs renders the family's generic generation prompt.
	ThinkAsIs ThinkMode = iota
	// ThinkTemplate renders what the checkpoint's template renders with
	// enable_thinking unset.
	ThinkTemplate
	// ThinkOn renders enable_thinking=true.
	ThinkOn
	// ThinkOff renders enable_thinking=false.
	ThinkOff
)

func (m ThinkMode) String() string {
	switch m {
	case ThinkTemplate:
		return "template"
	case ThinkOn:
		return "on"
	case ThinkOff:
		return "off"
	}
	return "asis"
}

// Stops are the strings that end a model turn for a family.
type Stops struct {
	Strings []string
}

// Meta is what Detect inspects: the checkpoint's chat-template string,
// possibly empty, and a vocabulary probe.
type Meta struct {
	ChatTemplate string
	HasToken     func(string) bool
}

// NormalizeReasoningEffort reports whether s is a gpt-oss reasoning effort
// (low, medium or high, any case) and returns it in the template's spelling.
func NormalizeReasoningEffort(s string) (string, bool) {
	switch e := strings.ToLower(strings.TrimSpace(s)); e {
	case "low", "medium", "high":
		return e, true
	}
	return "", false
}
