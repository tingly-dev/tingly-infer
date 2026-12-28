package chat

import (
	"bytes"
	"encoding/json"
	"strings"
)

const (
	qwenXMLToolsPrologue = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
	qwenXMLToolsEpilogue = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"
)

// declaredToolJSON is a tool as Python's json.dumps prints it, omitting an
// empty description and absent parameters. wrap adds the OpenAI function envelope.
func declaredToolJSON(t Tool, wrap bool) string {
	var b strings.Builder
	if wrap {
		b.WriteString(`{"type": "function", "function": `)
	}
	b.WriteString(`{"name": ` + pyQuote(t.Name))
	if t.Description != "" {
		b.WriteString(`, "description": ` + pyQuote(t.Description))
	}
	if len(bytes.TrimSpace(t.Parameters)) > 0 {
		b.WriteString(`, "parameters": ` + pyArgs(t.Parameters))
	}
	b.WriteString("}")
	if wrap {
		b.WriteString("}")
	}
	return b.String()
}

// renderQwen35XML renders the conversation in Qwen 3.5's native XML tool format.
func renderQwen35XML(has func(string) bool, system string, turns []Turn, tools []Tool, hist histKind) []Segment {
	b := newMarkBuf(has, chatMLMarks...)
	b.lit("<|im_start|>system\n" + qwenXMLToolsPrologue)
	for _, tl := range tools {
		b.txt("\n" + declaredToolJSON(tl, true))
	}
	b.lit("\n</tools>" + qwenXMLToolsEpilogue)
	if sys := strings.TrimSpace(system); sys != "" {
		b.lit("\n\n")
		b.txt(sys)
	}
	b.lit("<|im_end|>\n")

	lq := lastQueryIndex(turns)
	for i, m := range turns {
		switch m.Role {
		case "assistant":
			block, reasoning, content := qwenAssistant(hist, m, i, lq, i == len(turns)-1)
			content = strings.TrimSpace(content)
			b.lit("<|im_start|>assistant\n")
			if block {
				b.lit("<think>")
				b.txt("\n" + reasoning + "\n")
				b.lit("</think>\n\n")
			}
			b.txt(content)
			for ci, c := range m.ToolCalls {
				switch {
				case ci == 0 && content != "":
					b.txt("\n\n")
				case ci > 0:
					b.txt("\n")
				}
				b.lit("<tool_call>\n<function=")
				b.txt(c.Name)
				b.lit(">\n")
				if args, err := parseJV(c.Arguments); err == nil && args.kind == jObj {
					for _, k := range args.keys {
						b.lit("<parameter=")
						b.txt(k)
						b.lit(">\n")
						b.txt(pyStr(args.vals[k]))
						b.lit("\n</parameter>\n")
					}
				}
				b.lit("</function>\n</tool_call>")
			}
			b.lit("<|im_end|>\n")
		case "tool":
			chatMLToolResult(b, turns, i, strings.TrimSpace(m.Content))
		default:
			b.lit("<|im_start|>user\n")
			b.txt(strings.TrimSpace(m.Content))
			b.lit("<|im_end|>\n")
		}
	}
	b.lit("<|im_start|>assistant\n")
	return b.out()
}

// parseQwenXMLCall reads one <function=NAME><parameter=KEY>...</parameter></function>
// body, typing values by the declared schema.
func parseQwenXMLCall(body string, tools []Tool) (ToolCall, bool) {
	_, after, ok := strings.Cut(body, "<function=")
	if !ok {
		return ToolCall{}, false
	}
	namePart, rest, ok := strings.Cut(after, ">")
	if !ok || namePart == "" {
		return ToolCall{}, false
	}
	name := strings.TrimSpace(namePart)
	end := strings.LastIndex(rest, "</function>")
	if end < 0 {
		return ToolCall{}, false
	}
	fn := rest[:end]
	types := paramTypes(name, tools)

	var buf bytes.Buffer
	buf.WriteByte('{')
	n := 0
	for {
		_, afterParam, ok := strings.Cut(fn, "<parameter=")
		if !ok {
			break
		}
		keyPart, afterKey, ok := strings.Cut(afterParam, ">")
		if !ok || keyPart == "" {
			return ToolCall{}, false
		}
		key := strings.TrimSpace(keyPart)
		c := closeDelimited(afterKey, "</parameter>", func(next string) bool {
			return next == "" || strings.HasPrefix(next, "<parameter=") || strings.HasPrefix(next, "</function>")
		}, " \t\r\n")
		if c < 0 {
			return ToolCall{}, false
		}
		val := afterKey[:c]
		fn = afterKey[c+len("</parameter>"):]
		val = strings.TrimSuffix(strings.TrimPrefix(val, "\n"), "\n")
		appendParam(&buf, n, key, val, types)
		n++
	}
	buf.WriteByte('}')
	return ToolCall{Name: name, Arguments: json.RawMessage(buf.Bytes())}, true
}

// appendParam writes one "key":value member, preceded by a comma after the first.
func appendParam(buf *bytes.Buffer, n int, key, val string, types map[string]string) {
	if n > 0 {
		buf.WriteByte(',')
	}
	kb, _ := json.Marshal(key)
	buf.Write(kb)
	buf.WriteByte(':')
	buf.Write(typedParam(val, types[key]))
}

// closeDelimited finds the first occurrence of tag in s that is followed
// (after trimming cutset from the left) by text accepted by ok, so a tag that
// appears inside a value is skipped. It returns -1 when none qualifies.
func closeDelimited(s, tag string, ok func(next string) bool, cutset string) int {
	for from := 0; ; {
		i := strings.Index(s[from:], tag)
		if i < 0 {
			return -1
		}
		i += from
		if ok(strings.TrimLeft(s[i+len(tag):], cutset)) {
			return i
		}
		from = i + len(tag)
	}
}
