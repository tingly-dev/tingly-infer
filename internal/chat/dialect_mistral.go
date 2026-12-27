package chat

import "strings"

// renderMistralTools renders the conversation in Mistral's [AVAILABLE_TOOLS]
// format. The system prompt joins the last user turn.
func renderMistralTools(has func(string) bool, system string, turns []Turn, tools []Tool) []Segment {
	b := newMarkBuf(has, mistralMarks...)
	b.lit("<s>[AVAILABLE_TOOLS] [")
	for i, tl := range tools {
		if i > 0 {
			b.txt(", ")
		}
		b.txt(funcDefJSON(tl))
	}
	b.lit("][/AVAILABLE_TOOLS]")
	lastUser := -1
	for i, m := range turns {
		if m.Role == "user" {
			lastUser = i
		}
	}
	for i, m := range turns {
		switch m.Role {
		case "assistant":
			if len(m.ToolCalls) > 0 {
				b.lit("[TOOL_CALLS] [")
				for k, c := range m.ToolCalls {
					if k > 0 {
						b.txt(", ")
					}
					b.txt(callObjectJSON(c, "arguments"))
				}
				b.lit("]</s>")
			} else {
				b.txt(" " + m.Content)
				b.lit("</s>")
			}
		case "tool":
			b.lit("[TOOL_RESULTS] {\"content\": ")
			b.txt(jsonStr(m.Content))
			b.lit("}[/TOOL_RESULTS]")
		default:
			content := m.Content
			if i == lastUser && strings.TrimSpace(system) != "" {
				content = strings.TrimSpace(system) + "\n\n" + content
			}
			b.lit("[INST] ")
			b.txt(content)
			b.lit("[/INST]")
		}
	}
	return b.out()
}

// parseMistral reads the [TOOL_CALLS] JSON array and the prose before it.
func parseMistral(out string) ([]ToolCall, string) {
	before, after, ok := strings.Cut(out, "[TOOL_CALLS]")
	if !ok {
		return nil, strings.TrimSpace(out)
	}
	if lb := strings.IndexByte(after, '['); lb >= 0 {
		after = after[lb:]
	}
	return callsFromArray(after, "arguments"), strings.TrimSpace(before)
}
