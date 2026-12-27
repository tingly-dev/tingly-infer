package chat

import (
	"bytes"
	"encoding/json"
	"strings"
)

var flintMarks = []string{
	"<|begin_of_text|>", "<|end_of_text|>",
	"<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|observation|>",
	"<think>", "</think>",
	"<tools>", "</tools>",
	"<tool_call>", "</tool_call>",
	"<arg_key>", "</arg_key>",
	"<arg_value>", "</arg_value>",
	"<tool_response>", "</tool_response>",
}

// flintSanitizer defuses control markers inside message text.
var flintSanitizer = strings.NewReplacer(
	"\x00", "",
	"<think>", "",
	"</think>", "",
	"<|begin_of_text|>", "&lt;|begin_of_text|&gt;",
	"<|end_of_text|>", "&lt;|end_of_text|&gt;",
	"<|system|>", "&lt;|system|&gt;",
	"<|developer|>", "&lt;|developer|&gt;",
	"<|user|>", "&lt;|user|&gt;",
	"<|assistant|>", "&lt;|assistant|&gt;",
	"<|observation|>", "&lt;|observation|&gt;",
)

func flintText(s string) string { return flintSanitizer.Replace(s) }

// renderFlint renders the conversation in Flint's XML format. The tool block
// is emitted as a system span before the first non-system turn.
func renderFlint(has func(string) bool, system string, turns []Turn, tools []Tool) []Segment {
	b := newMarkBuf(has, flintMarks...)
	if system != "" {
		b.lit("<|system|>")
		b.txt(flintText(system))
	}
	pending := len(tools) > 0
	emitTools := func() {
		if !pending {
			return
		}
		pending = false
		b.lit("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>")
		for _, tl := range tools {
			b.txt("\n" + declaredToolJSON(tl, false))
		}
		b.lit("\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n")
	}
	for _, m := range turns {
		if m.Role != "system" {
			emitTools()
		}
		switch m.Role {
		case "system":
			b.lit("<|system|>")
			b.txt(flintText(m.Content))
		case "developer":
			b.lit("<|developer|>")
			b.txt(flintText(m.Content))
		case "assistant":
			b.lit("<|assistant|>")
			reasoning, content := m.Reasoning, m.Content
			if reasoning == "" && strings.HasPrefix(content, "<think>") {
				if r, rest, ok := strings.Cut(content[len("<think>"):], "</think>"); ok {
					reasoning, content = r, rest
				}
			}
			if reasoning != "" {
				b.lit("<think>")
				b.txt(reasoning)
				b.lit("</think>")
			}
			b.txt(content)
			for _, c := range m.ToolCalls {
				flintCall(b, c)
			}
		case "tool":
			b.lit("<|observation|><tool_response>")
			b.txt(flintText(m.Content))
			b.lit("</tool_response>")
		default:
			b.lit("<|user|>")
			b.txt(flintText(m.Content))
		}
	}
	emitTools()
	b.lit("<|assistant|>")
	return b.out()
}

// flintCall writes a replayed call as <tool_call>NAME<arg_key>..</arg_key><arg_value>..</arg_value></tool_call>.
func flintCall(b *markBuf, c ToolCall) {
	b.lit("<tool_call>")
	b.txt(c.Name)
	if args, err := parseJV(c.Arguments); err == nil && args.kind == jObj {
		for _, k := range args.keys {
			b.lit("<arg_key>")
			b.txt(k)
			b.lit("</arg_key><arg_value>")
			if v := args.vals[k]; v.kind == jStr {
				b.txt(v.s)
			} else {
				b.txt(pyDumps(v))
			}
			b.lit("</arg_value>")
		}
	}
	b.lit("</tool_call>")
}

// parseFlint reads <tool_call>NAME<arg_key>..</arg_value></tool_call> blocks
// and the prose before the first one.
func parseFlint(out string, tools []Tool) ([]ToolCall, string) {
	lead, _, _ := strings.Cut(out, "<tool_call>")
	var calls []ToolCall
	for rest := out; ; {
		_, after, ok := strings.Cut(rest, "<tool_call>")
		if !ok {
			break
		}
		body, next, ok := strings.Cut(after, "</tool_call>")
		if !ok {
			break
		}
		rest = next
		if c, ok := parseFlintCall(body, tools); ok {
			calls = append(calls, c)
		}
	}
	return calls, strings.TrimSpace(lead)
}

func parseFlintCall(body string, tools []Tool) (ToolCall, bool) {
	name, rest := body, ""
	if ak := strings.Index(body, "<arg_key>"); ak >= 0 {
		name, rest = body[:ak], body[ak:]
	}
	name = strings.TrimSpace(name)
	if name == "" || strings.ContainsAny(name, " \t\r\n<>\"'{}") {
		return ToolCall{}, false
	}
	types := paramTypes(name, tools)
	var buf bytes.Buffer
	buf.WriteByte('{')
	n := 0
	for rest = strings.TrimSpace(rest); rest != ""; rest = strings.TrimSpace(rest) {
		afterKey, ok := strings.CutPrefix(rest, "<arg_key>")
		if !ok {
			return ToolCall{}, false
		}
		key, afterClose, ok := strings.Cut(afterKey, "</arg_key>")
		if !ok || key == "" {
			return ToolCall{}, false
		}
		rest, ok = strings.CutPrefix(strings.TrimSpace(afterClose), "<arg_value>")
		if !ok {
			return ToolCall{}, false
		}
		end := closeDelimited(rest, "</arg_value>", func(next string) bool {
			return next == "" || strings.HasPrefix(next, "<arg_key>")
		}, " \t\r\n\v\f")
		if end < 0 {
			return ToolCall{}, false
		}
		appendParam(&buf, n, key, rest[:end], types)
		n++
		rest = rest[end+len("</arg_value>"):]
	}
	buf.WriteByte('}')
	return ToolCall{Name: name, Arguments: json.RawMessage(buf.Bytes())}, true
}

// Flint is RecursiveSI/flint's chat template.
func Flint() *Template {
	t := newTemplate("flint", []string{"<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>"}, func(t *Template, system string, turns []Turn) []Segment {
		return renderFlint(t.has, system, turns, nil)
	})
	t.reason = flintReasoning()
	return t
}
