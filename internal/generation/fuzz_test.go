package generation

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

var fuzzTemplates = []func() *chat.Template{chat.ChatML, chat.Llama3, chat.Mistral, chat.Gemma3, chat.Inkling2, chat.Harmony}

// FuzzToolOutput streams arbitrary model output through the reply splitter
// and the tool-call parser in the chunks a tokenizer could produce. Model
// output is untrusted: it must never panic, never leak a tool envelope into
// visible text and only publish declared calls with JSON object arguments.
func FuzzToolOutput(f *testing.F) {
	xml := "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
	for _, seed := range []string{
		paris, xml, "查询中 " + paris, paris + paris, "plain answer",
		`{"name":"get_weather","arguments":{"city":"Paris"}}`,
		"<tool_call>bad</tool_call>", "<tool_call>{\"name\":", "<think>x</think>" + paris,
		"<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
	} {
		f.Add(uint8(0), seed, []byte{3, 7, 11}, false)
	}
	f.Add(uint8(4), "<|message_model|><|content_thinking|>hidden<|end_message|>", []byte{1}, true)
	f.Add(uint8(1), "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"x\"}}", []byte{}, false)
	f.Add(uint8(2), "[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{}}]", []byte{5}, false)
	var defs []contracts.Tool
	if err := json.Unmarshal([]byte(weather), &defs); err != nil {
		f.Fatal(err)
	}
	f.Fuzz(func(t *testing.T, which uint8, data string, cuts []byte, truncated bool) {
		if len(data) > 1<<14 {
			return
		}
		tmpl := fuzzTemplates[int(which)%len(fuzzTemplates)]()
		plan, err := planTools(contracts.ChatOptions{Tools: defs})
		if err != nil {
			t.Fatal(err)
		}
		var out strings.Builder
		reply := toolReply{template: tmpl, plan: plan, text: func(s string) error { out.WriteString(s); return nil }}
		opener, hasOpener := tmpl.ToolCallOpener()
		if hasOpener {
			reply.prose = chat.NewBareAwareProseStreamer(opener)
		}
		splitter := tmpl.NewReplySplitter(nil)
		// Mirror Model.Chat: the splitter is optional per template.
		push := func(piece string) error {
			if splitter != nil {
				_, piece = splitter.Push(piece)
			}
			return reply.push(piece)
		}
		run := func() error {
			rest := data
			for _, c := range cuts {
				n := min(int(c), len(rest))
				if err := push(rest[:n]); err != nil {
					return err
				}
				rest = rest[n:]
			}
			if err := push(rest); err != nil {
				return err
			}
			if splitter != nil {
				_, tail, _ := splitter.Finish()
				if err := reply.push(tail); err != nil {
					return err
				}
			}
			return reply.finish(truncated, splitter.ToolCalls())
		}
		if run() != nil {
			return
		}
		if hasOpener && opener != "" && strings.Contains(out.String(), opener) {
			t.Fatalf("tool envelope leaked into text: %q", out.String())
		}
		for _, c := range reply.calls {
			if !plan.allowed[c.Function.Name] || !object([]byte(c.Function.Arguments)) {
				t.Fatalf("published invalid call %+v", c)
			}
		}
	})
}

// FuzzConversation decodes untrusted chat history as the HTTP layer does and
// checks the turn-order and tool-call validation.
func FuzzConversation(f *testing.F) {
	for _, seed := range []string{
		`[{"role":"user","content":"hi"}]`,
		`[{"role":"system","content":"s"},{"role":"user","content":"hi"}]`,
		`[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"id":"x","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},{"role":"tool","tool_call_id":"x","content":"sunny"}]`,
		`[{"role":"user","content":"hi"},{"role":"tool","tool_call_id":"x","content":"sunny"}]`,
		`[{"role":"assistant","content":"x","refusal":"no"}]`,
	} {
		f.Add([]byte(seed), "")
	}
	f.Add([]byte(`[{"role":"user","content":"hi"}]`), "system")
	f.Add([]byte(`[{"role":"system","content":"s"},{"role":"user","content":"hi"}]`), "system")
	f.Fuzz(func(t *testing.T, data []byte, system string) {
		var msgs []contracts.Message
		if json.Unmarshal(data, &msgs) != nil {
			return
		}
		// Fuzz inputs must not trigger network fetches. Keep image blocks but
		// replace remote sources with an invalid local one.
		for i := range msgs {
			for j := range msgs[i].Blocks {
				b := &msgs[i].Blocks[j]
				if b.Type == contracts.BlockImage && b.Source != nil && b.Source.Type == "url" {
					b.Source = &contracts.ImageSource{Type: "base64", MediaType: "image/png"}
				}
			}
		}
		_, turns, _, _, err := conversation(msgs, system)
		if err != nil {
			return
		}
		if len(turns) == 0 || turns[len(turns)-1].Role == "assistant" && len(turns[len(turns)-1].ToolCalls) == 0 {
			t.Fatalf("accepted history that does not end with a user or tool turn: %+v", turns)
		}
	})
}

// FuzzPlanTools validates untrusted tool declarations and tool_choice.
func FuzzPlanTools(f *testing.F) {
	f.Add([]byte(weather), []byte(`"auto"`), true)
	f.Add([]byte(weather), []byte(`{"type":"function","function":{"name":"get_weather"}}`), false)
	f.Add([]byte(`[{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"array","items":{"type":"integer"}}},"required":["a"]}}}]`), []byte(`"required"`), false)
	f.Add([]byte(`[{"type":"function","function":{"name":"f","parameters":{"type":"string"}}}]`), []byte(`null`), true)
	f.Fuzz(func(t *testing.T, tools, choice []byte, parallel bool) {
		var defs []contracts.Tool
		if json.Unmarshal(tools, &defs) != nil {
			return
		}
		p, err := planTools(contracts.ChatOptions{Tools: defs, ToolChoice: choice, ParallelToolCalls: &parallel})
		if err != nil {
			return
		}
		if len(p.tools) > 64 {
			t.Fatal("too many tools accepted")
		}
		for name := range p.allowed {
			if !functionName.MatchString(name) {
				t.Fatalf("accepted tool name %q", name)
			}
		}
	})
}
