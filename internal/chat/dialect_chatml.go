package chat

import "strings"

var chatMLMarks = []string{"<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"}

// renderChatMLTools renders the conversation with Hermes-style JSON tool
// declarations. group folds consecutive tool results into one user turn.
func renderChatMLTools(has func(string) bool, system string, turns []Turn, tools []Tool, hist histKind, group bool) []Segment {
	b := newMarkBuf(has, chatMLMarks...)
	b.lit("<|im_start|>system\n")
	if s := strings.TrimSpace(system); s != "" {
		b.txt(s + "\n\n")
	}
	b.lit("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n")
	b.lit("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
	for _, tl := range tools {
		b.txt(funcDefJSON(tl) + "\n")
	}
	b.lit("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
	lq := lastQueryIndex(turns)
	for i, m := range turns {
		switch m.Role {
		case "assistant":
			b.lit("<|im_start|>assistant\n")
			content := m.Content
			if hist != histNone {
				var block bool
				var reasoning string
				block, reasoning, content = qwenAssistant(hist, m, i, lq, i == len(turns)-1)
				if block {
					b.lit("<think>")
					b.txt("\n" + reasoning + "\n")
					b.lit("</think>\n\n")
				}
			}
			b.txt(content)
			// The role line already ends in a newline: as in the HF templates
			// (Qwen2.5, Qwen3), only content or a previous call is followed
			// by one before <tool_call>.
			for ci, c := range m.ToolCalls {
				if ci > 0 || content != "" {
					b.txt("\n")
				}
				b.lit("<tool_call>\n")
				b.txt(callObjectJSON(c, "arguments"))
				b.lit("\n</tool_call>")
			}
			b.lit("<|im_end|>\n")
		case "tool":
			if group {
				chatMLToolResult(b, turns, i, m.Content)
				continue
			}
			b.lit("<|im_start|>user\n<tool_response>\n")
			b.txt(m.Content)
			b.lit("\n</tool_response><|im_end|>\n")
		default:
			b.lit("<|im_start|>user\n")
			b.txt(m.Content)
			b.lit("<|im_end|>\n")
		}
	}
	b.lit("<|im_start|>assistant\n")
	return b.out()
}

// chatMLToolResult writes turn i's tool result, opening and closing the shared
// user turn at the edges of a run of tool turns.
func chatMLToolResult(b *markBuf, turns []Turn, i int, content string) {
	if i == 0 || turns[i-1].Role != "tool" {
		b.lit("<|im_start|>user")
	}
	b.lit("\n<tool_response>\n")
	b.txt(content)
	b.lit("\n</tool_response>")
	if i == len(turns)-1 || turns[i+1].Role != "tool" {
		b.lit("<|im_end|>\n")
	}
}

// parseChatML reads Hermes JSON or Qwen 3.5 XML <tool_call> blocks and the
// prose before the first one.
func parseChatML(out string, tools []Tool) ([]ToolCall, string) {
	lead, _, _ := strings.Cut(out, "<tool_call>")
	var calls []ToolCall
	for rest := out; ; {
		_, after, ok := strings.Cut(rest, "<tool_call>")
		if !ok {
			break
		}
		body, next, closed := strings.Cut(after, "</tool_call>")
		rest = next
		if c, ok := callFromJSON(strings.TrimSpace(body), "arguments"); ok {
			calls = append(calls, c)
		} else if strings.Contains(body, "<function=") {
			if c, ok := parseQwenXMLCall(body, tools); ok {
				calls = append(calls, c)
			}
		}
		if !closed {
			break
		}
	}
	return calls, strings.TrimSpace(lead)
}
