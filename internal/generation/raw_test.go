package generation

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

// TestRawRejectsTemplateFeatures guards the raw prompt guard. Raw mode skips
// the chat template, so anything that needs template structure (tools,
// thinking, structured output, media, history) must be rejected before a nil
// *chat.Template can be dereferenced. The model has no tokenizer: every case
// returns from validation before encoding.
func TestRawRejectsTemplateFeatures(t *testing.T) {
	m := &Model{Window: 128, Spec: model.Spec{Info: model.Info{Tools: true}}}
	user := []contracts.Message{{Role: "user", Content: "hi"}}
	base := contracts.ChatOptions{Raw: true, MaxTokens: 4}
	cases := []struct {
		name string
		msgs []contracts.Message
		opt  contracts.ChatOptions
		want string
	}{
		{"tools", user, func() contracts.ChatOptions {
			o := base
			o.Tools = []contracts.Tool{{Type: "function"}}
			return o
		}(), "plain text decoding only"},
		{"tool_choice", user, func() contracts.ChatOptions {
			o := base
			o.ToolChoice = json.RawMessage(`"auto"`)
			return o
		}(), "plain text decoding only"},
		{"thinking", user, func() contracts.ChatOptions {
			o := base
			o.EnableThinking = true
			return o
		}(), "plain text decoding only"},
		{"thinking_budget", user, func() contracts.ChatOptions {
			o := base
			o.EnableThinking, o.ThinkingBudget = true, 1
			return o
		}(), "plain text decoding only"},
		{"response_format", user, func() contracts.ChatOptions {
			o := base
			o.ResponseFormat = &contracts.ResponseFormat{Type: "json_object"}
			return o
		}(), "plain text decoding only"},
		{"system", []contracts.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "hi"}}, base, "exactly one user message"},
		{"history", []contracts.Message{
			{Role: "user", Content: "a"}, {Role: "assistant", Content: "b"}, {Role: "user", Content: "c"},
		}, base, "exactly one user message"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := m.Chat(context.Background(), tc.msgs, tc.opt, nil)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want %q", err, tc.want)
			}
		})
	}
}
