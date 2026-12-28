package model

import (
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/chat"
)

// The lazy grammar keys on the literal that opens the template's tool call;
// a template whose call has no marker has nothing to key on.
func TestToolCallTrigger(t *testing.T) {
	for _, tc := range []struct {
		name    string
		adapter string
		format  *chat.Template
		want    string
	}{
		{"chatml", "", chat.ChatML(), "<tool_call>"},
		{"mistral", "", chat.Mistral(), "[TOOL_CALLS]"},
		{"llama3 bare object", "llama3", chat.Llama3(), ""},
		{"gemma4 no wrapper", "", chat.Gemma4(), ""},
		{"inkling2 channel", "inkling2", chat.ChatML(), ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spec := Spec{Info: Info{Adapter: tc.adapter}}
			if got := spec.ToolCallTrigger(tc.format); got != tc.want {
				t.Fatalf("trigger %q, want %q", got, tc.want)
			}
		})
	}
}
