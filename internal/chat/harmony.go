package chat

import (
	"strings"
	"time"
	"unicode/utf8"
)

// Harmony is gpt-oss's template with the default reasoning effort, medium.
func Harmony() *Template {
	t := newTemplate("harmony", []string{"<|return|>", "<|call|>", "<|endoftext|>"}, func(t *Template, system string, turns []Turn) []Segment {
		return harmonySegments(timeNow(), t.effort, system, turns, nil)
	})
	t.effort = "medium"
	return t
}

// hmType renders a JSON schema as the TypeScript type Harmony declares.
func hmType(p jv) string {
	typ, hasType := p.get("type")
	isStr := func(v jv, s string) bool { return v.kind == jStr && v.s == s }
	if hasType && isStr(typ, "array") {
		var out string
		if items, ok := p.get("items"); ok && items.truthy() {
			it, _ := items.get("type")
			switch {
			case isStr(it, "string"):
				out = "string[]"
			case isStr(it, "number"), isStr(it, "integer"):
				out = "number[]"
			case isStr(it, "boolean"):
				out = "boolean[]"
			default:
				inner := hmType(items)
				if inner == "object | object" || utf8.RuneCountInString(inner) > 50 {
					out = "any[]"
				} else {
					out = inner + "[]"
				}
			}
		} else {
			out = "any[]"
		}
		if n, _ := p.get("nullable"); n.truthy() {
			out += " | null"
		}
		return out
	}
	if hasType && typ.kind == jArr && len(typ.arr) > 0 {
		if len(typ.arr) > 1 {
			parts := make([]string, len(typ.arr))
			for i, t := range typ.arr {
				parts[i] = t.text()
			}
			return strings.Join(parts, " | ")
		}
		return typ.arr[0].text()
	}
	if one, ok := p.get("oneOf"); ok && one.truthy() {
		hasObject := false
		for _, v := range one.arr {
			if t, _ := v.get("type"); isStr(t, "object") {
				hasObject = true
			}
		}
		if hasObject && len(one.arr) > 1 {
			return "any"
		}
		var b strings.Builder
		for i, v := range one.arr {
			b.WriteString(hmType(v))
			if d, _ := v.get("description"); d.truthy() {
				b.WriteString("// " + d.text())
			}
			if d, ok := v.get("default"); ok {
				b.WriteString(strings.Repeat(" ", 20) + "// default: " + pyDumps(d))
			}
			if i < len(one.arr)-1 {
				b.WriteString(" | \n")
			}
		}
		return b.String()
	}
	switch {
	case hasType && isStr(typ, "string"):
		if e, ok := p.get("enum"); ok && e.truthy() {
			parts := make([]string, len(e.arr))
			for i, v := range e.arr {
				parts[i] = v.text()
			}
			return `"` + strings.Join(parts, `" | "`) + `"`
		}
		if n, _ := p.get("nullable"); n.truthy() {
			return "string | null"
		}
		return "string"
	case hasType && (isStr(typ, "number") || isStr(typ, "integer")):
		return "number"
	case hasType && isStr(typ, "boolean"):
		return "boolean"
	case hasType && isStr(typ, "object"):
		props, ok := p.get("properties")
		if !ok || !props.truthy() {
			return "object"
		}
		required := hmRequired(p)
		var b strings.Builder
		b.WriteString("{\n")
		for i, name := range props.keys {
			b.WriteString(name)
			if !required[name] {
				b.WriteString("?")
			}
			b.WriteString(": \n" + strings.Repeat(" ", 16) + hmType(props.vals[name]))
			if i < len(props.keys)-1 {
				b.WriteString(", ")
			}
		}
		b.WriteString("}")
		return b.String()
	}
	return "any"
}

func hmRequired(schema jv) map[string]bool {
	set := map[string]bool{}
	if r, ok := schema.get("required"); ok && r.kind == jArr {
		for _, v := range r.arr {
			set[v.text()] = true
		}
	}
	return set
}

// hmNamespace formats tool declarations as the `namespace functions` block.
func hmNamespace(tools []Tool) string {
	var b strings.Builder
	b.WriteString("## functions\n\nnamespace functions {\n\n")
	for _, t := range tools {
		if t.Description != "" {
			b.WriteString("// " + t.Description + "\n")
		}
		b.WriteString("type " + t.Name + " = ")
		schema, err := parseJV(t.Parameters)
		props, _ := schema.get("properties")
		if err != nil || !props.truthy() {
			b.WriteString("() => any;\n\n")
			continue
		}
		required := hmRequired(schema)
		b.WriteString("(_: {\n")
		for _, name := range props.keys {
			spec := props.vals[name]
			if d, _ := spec.get("description"); d.truthy() {
				b.WriteString("// " + d.text() + "\n")
			}
			b.WriteString(name)
			if !required[name] {
				b.WriteString("?")
			}
			b.WriteString(": " + hmType(spec))
			if def, ok := spec.get("default"); ok {
				enum, _ := spec.get("enum")
				oneOf, _ := spec.get("oneOf")
				switch {
				case enum.truthy():
					b.WriteString(", // default: " + def.text())
				case oneOf.truthy():
					b.WriteString("// default: " + def.text())
				default:
					b.WriteString(", // default: " + pyDumps(def))
				}
			}
			b.WriteString(",\n")
		}
		b.WriteString("}) => any;\n\n")
	}
	b.WriteString("} // namespace functions")
	return b.String()
}

// hmMsg appends one `<|start|>role[<|channel|>ch]<|message|>body<end>` message.
func hmMsg(b *segBuf, role, channel, body, end string) {
	b.sp("<|start|>")
	b.ct(role)
	if channel != "" {
		b.sp("<|channel|>")
		b.ct(channel)
	}
	b.sp("<|message|>")
	b.ct(body)
	b.sp(end)
}

// harmonySegments renders system, turns and optional tools in Harmony format,
// ending with the generation prompt.
func harmonySegments(now time.Time, effort, system string, turns []Turn, tools []Tool) []Segment {
	var b segBuf
	preamble := "You are ChatGPT, a large language model trained by OpenAI.\n" +
		"Knowledge cutoff: 2024-06\n" +
		"Current date: " + now.Format("2006-01-02") + "\n\n" +
		"Reasoning: " + effort + "\n\n" +
		"# Valid channels: analysis, commentary, final. Channel must be included for every message."
	if len(tools) > 0 {
		preamble += "\nCalls to these tools must go to the commentary channel: 'functions'."
	}
	hmMsg(&b, "system", "", preamble, "<|end|>")
	if system != "" || len(tools) > 0 {
		var dev strings.Builder
		if system != "" {
			dev.WriteString("# Instructions\n\n" + system + "\n\n")
		}
		if len(tools) > 0 {
			dev.WriteString("# Tools\n\n" + hmNamespace(tools))
		}
		hmMsg(&b, "developer", "", dev.String(), "<|end|>")
	}

	callNames := map[string]string{}
	lastCall := ""
	for i, t := range turns {
		switch {
		case t.Role == "assistant" && len(t.ToolCalls) > 0:
			answered := false
			for _, later := range turns[i+1:] {
				if later.Role == "assistant" && len(later.ToolCalls) == 0 {
					answered = true
				}
			}
			if !answered {
				text := t.Content
				if t.Reasoning != "" {
					text = t.Reasoning
				}
				if text != "" {
					hmMsg(&b, "assistant", "analysis", text, "<|end|>")
				}
				if t.Reasoning != "" && t.Content != "" {
					hmMsg(&b, "assistant", "commentary", t.Content, "<|end|>")
				}
			}
			for _, c := range t.ToolCalls {
				hmMsg(&b, "assistant to=functions."+c.Name, "commentary json", pyArgs(c.Arguments), "<|call|>")
				lastCall = c.Name
				if c.ID != "" {
					callNames[c.ID] = c.Name
				}
			}
		case t.Role == "assistant":
			hmMsg(&b, "assistant", "final", t.Content, "<|end|>")
			lastCall = ""
		case t.Role == "tool":
			name := lastCall
			if n, ok := callNames[t.ToolCallID]; ok {
				name = n
			}
			if name == "" {
				name = t.ToolName
			}
			hmMsg(&b, "functions."+name+" to=assistant", "commentary", pyQuote(t.Content), "<|end|>")
		default:
			hmMsg(&b, "user", "", t.Content, "<|end|>")
		}
	}
	b.sp("<|start|>")
	b.ct("assistant")
	return b.segs
}
