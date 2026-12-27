package chat

import "strings"

var llama3Marks = []string{"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"}

const llama3ToolInstruction = "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n"

// renderLlama3Tools renders the conversation in Llama 3's ipython JSON format;
// the tool instructions prefix the first user turn.
func renderLlama3Tools(has func(string) bool, system string, turns []Turn, tools []Tool) []Segment {
	b := newMarkBuf(has, llama3Marks...)
	b.lit("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n")
	b.lit("Environment: ipython\n" + llama3Preamble())
	if s := strings.TrimSpace(system); s != "" {
		b.txt(s)
	}
	b.lit("<|eot_id|>")
	defs := make([]string, len(tools))
	for i, tl := range tools {
		defs[i] = funcDefJSON(tl)
	}
	instr := llama3ToolInstruction + strings.Join(defs, "\n")
	first := true
	for _, m := range turns {
		switch m.Role {
		case "assistant":
			b.lit("<|start_header_id|>assistant<|end_header_id|>\n\n")
			b.txt(m.Content)
			for _, c := range m.ToolCalls {
				b.txt(callObjectJSON(c, "parameters"))
			}
			b.lit("<|eot_id|>")
		case "tool":
			b.lit("<|start_header_id|>ipython<|end_header_id|>\n\n")
			b.txt(jsonStr(m.Content))
			b.lit("<|eot_id|>")
		default:
			content := m.Content
			if first {
				content = instr + "\n\n" + content
				first = false
			}
			b.lit("<|start_header_id|>user<|end_header_id|>\n\n")
			b.txt(content)
			b.lit("<|eot_id|>")
		}
	}
	b.lit("<|start_header_id|>assistant<|end_header_id|>\n\n")
	return b.out()
}

// parseLlama3 reads a {name, parameters} JSON call, optionally after
// <|python_tag|>, and the prose before it.
func parseLlama3(out string) ([]ToolCall, string) {
	s := strings.TrimPrefix(strings.TrimSpace(out), "<|python_tag|>")
	// Prose before the call may itself contain braces, so each '{' is tried
	// until one starts a named call object.
	for lb := 0; ; lb++ {
		i := strings.IndexByte(s[lb:], '{')
		if i < 0 {
			return nil, strings.TrimSpace(out)
		}
		lb += i
		if c, ok := callFromJSON(s[lb:], "parameters"); ok {
			return []ToolCall{c}, strings.TrimSpace(s[:lb])
		}
	}
}
