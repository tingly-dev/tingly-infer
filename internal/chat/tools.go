package chat

// RenderToolsSegments renders the conversation with tool declarations. With
// no tools it is RenderSegments.
func (t *Template) RenderToolsSegments(system string, turns []Turn, tools []Tool) []Segment {
	if len(tools) == 0 {
		return t.RenderSegments(system, turns)
	}
	system = t.systemOr(system)
	switch t.name {
	case "chatml", "mellum2":
		var segs []Segment
		if t.bos != "" {
			segs = append(segs, Segment{Text: t.bos, Special: true})
		}
		if t.usesNativeTools() {
			segs = append(segs, renderQwen35XML(t.has, system, turns, tools, t.historyKind())...)
		} else {
			segs = append(segs, renderChatMLTools(t.has, system, turns, tools, t.historyKind(), t.groupsToolResults)...)
		}
		return append(segs, t.thinkSuffix()...)
	case "mistral":
		return renderMistralTools(t.has, system, turns, tools)
	case "llama3":
		return renderLlama3Tools(t.has, system, turns, tools)
	case "gemma4":
		if t.usesNativeTools() {
			return t.renderGemma4NativeTools(system, turns, tools)
		}
		return t.renderGemma4Tools(system, turns, tools)
	case "harmony":
		return harmonySegments(timeNow(), t.effort, system, turns, tools)
	case "flint":
		return renderFlint(t.has, system, turns, tools)
	case "inkling2":
		return inkling2Segments(t.inklingEffort(), system, turns, tools)
	}
	return t.RenderSegments(system, turns)
}

// RenderTools is the concatenation of RenderToolsSegments.
func (t *Template) RenderTools(system string, turns []Turn, tools []Tool) string {
	return joinSegments(t.RenderToolsSegments(system, turns, tools))
}

// SupportsTools reports whether the family has a tool-calling template.
func (t *Template) SupportsTools() bool {
	switch t.name {
	case "chatml", "mellum2", "mistral", "llama3", "gemma4", "harmony", "flint", "inkling2":
		return true
	}
	return false
}

// ToolCallWrapper is how one JSON call is framed for constrained decoding:
// the text around it, the arguments key, whether calls form a JSON array,
// and ok=false for a family whose calls are not a JSON object.
func (t *Template) ToolCallWrapper() (prefix, suffix, argsKey string, array, ok bool) {
	switch t.name {
	case "chatml", "mellum2":
		if t.usesNativeTools() {
			return "", "", "", false, false
		}
		return "<tool_call>\n", "\n</tool_call>", "arguments", false, true
	case "llama3":
		return "", "", "parameters", false, true
	case "mistral":
		return "[TOOL_CALLS] ", "", "arguments", true, true
	}
	return "", "", "", false, false
}

// ToolCallOpener is the literal that opens a call in the answer text and
// whether prose before it may be streamed.
func (t *Template) ToolCallOpener() (string, bool) {
	switch t.name {
	case "chatml", "mellum2", "flint":
		return "<tool_call>", true
	case "gemma4":
		return "<|tool_call>", true
	}
	return "", false
}

// acceptsBareToolCall reports a family that also reads an unwrapped JSON call.
func (t *Template) acceptsBareToolCall() bool { return t.name == "chatml" || t.name == "mellum2" }

// ParseToolCallsFor extracts tool calls and the prose before them from a
// complete reply. tools types XML parameters and validates bare calls.
func (t *Template) ParseToolCallsFor(out string, tools []Tool) ([]ToolCall, string) {
	if t == nil {
		return nil, out
	}
	var calls []ToolCall
	var lead string
	switch t.name {
	case "chatml", "mellum2":
		calls, lead = parseChatML(out, tools)
	case "mistral":
		calls, lead = parseMistral(out)
	case "llama3":
		calls, lead = parseLlama3(out)
	case "gemma4":
		calls, lead = parseGemma4Tools(out)
	case "harmony":
		calls, lead = parseHarmonyTools(out)
	case "flint":
		calls, lead = parseFlint(out, tools)
	case "inkling2":
		calls, lead = parseInklingTools(out)
	default:
		return nil, out
	}
	if len(calls) == 0 && t.acceptsBareToolCall() {
		if c, ok := bareToolCall(out, tools); ok {
			return []ToolCall{c}, ""
		}
	}
	return calls, lead
}
