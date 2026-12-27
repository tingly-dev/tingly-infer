package chat

import (
	"encoding/json"
	"os"
	"testing"
)

type inklingGolden struct {
	Name   string `json:"name"`
	System string `json:"system"`
	Effort string `json:"effort"`
	Tools  []struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"tools"`
	Turns []struct {
		Role      string `json:"role"`
		Content   string `json:"content"`
		Reasoning string `json:"reasoning"`
		ToolName  string `json:"tool_name"`
		ToolCalls []struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"tool_calls"`
	} `json:"turns"`
	Want string `json:"want"`
}

// TestInkling2Goldens replays renders recorded from transformers'
// apply_chat_template over the checkpoint's template.
func TestInkling2Goldens(t *testing.T) {
	raw, err := os.ReadFile("testdata/inkling2_chat_goldens.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []inklingGolden
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases) == 0 {
		t.Fatal("no golden cases")
	}
	tmpl, err := Detect(Meta{ChatTemplate: "{{- \"<|message_model|>\" ~ \"<|content_text|>\" ~ \"<|end_message|>\" -}}"})
	if err != nil || tmpl.Name() != "inkling2" {
		t.Fatalf("Detect = %v, %v; want inkling2", tmpl, err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			tp := tmpl
			if c.Effort == "none" {
				tp = tp.WithThinking(ThinkOff)
			} else if c.Effort != "" {
				tp = tp.WithReasoningEffort(c.Effort)
			}
			var turns []Turn
			for _, tr := range c.Turns {
				turn := Turn{Role: tr.Role, Content: tr.Content, Reasoning: tr.Reasoning, ToolName: tr.ToolName}
				for _, tc := range tr.ToolCalls {
					turn.ToolCalls = append(turn.ToolCalls, ToolCall{Name: tc.Name, Arguments: tc.Arguments})
				}
				turns = append(turns, turn)
			}
			var tools []Tool
			for _, tl := range c.Tools {
				tools = append(tools, Tool{Name: tl.Name, Description: tl.Description, Parameters: tl.Parameters})
			}
			if got := tp.RenderTools(c.System, turns, tools); got != c.Want {
				t.Errorf("render:\n got  %q\n want %q", got, c.Want)
			}
		})
	}
}

const inklingReply = "<|message_model|><|content_thinking|>The user wants a function.<|end_message|>" +
	"<|message_model|><|content_text|>def rev(s):\n    return s[::-1]<|end_message|>"

func TestInkling2SplitterChunks(t *testing.T) {
	tp := Inkling2()
	for _, chunk := range []int{1, 3, 7, 1000} {
		sp := tp.NewReplySplitter(nil)
		var r, a string
		for i := 0; i < len(inklingReply); i += chunk {
			pr, pa := sp.Push(inklingReply[i:min(i+chunk, len(inklingReply))])
			r, a = r+pr, a+pa
		}
		fr, fa, trunc := sp.Finish()
		r, a = r+fr, a+fa
		if r != "The user wants a function." || a != "def rev(s):\n    return s[::-1]" || trunc {
			t.Fatalf("chunk %d: reasoning %q, answer %q, truncated %v", chunk, r, a, trunc)
		}
	}
}

func TestInkling2ToolCalls(t *testing.T) {
	reply := "<|message_model|><|content_text|>Checking.<|end_message|>" +
		"<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\": {\"location\": \"Paris\"}}<|end_message|><|content_model_end_sampling|>"
	calls, lead := parseInklingTools(reply)
	if len(calls) != 1 || calls[0].Name != "get_weather" || string(calls[0].Arguments) != `{"location":"Paris"}` || lead != "Checking." {
		t.Fatalf("calls %+v lead %q", calls, lead)
	}
	sp := Inkling2().NewReplySplitter(nil)
	sp.Push(reply)
	sp.Finish()
	if got := sp.ToolCalls(); len(got) != 1 || got[0].Name != "get_weather" {
		t.Fatalf("splitter calls %+v", got)
	}
}
