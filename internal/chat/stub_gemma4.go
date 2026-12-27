package chat

// Placeholder until the Gemma 4 tool dialect lands.

func (t *Template) renderGemma4Tools(system string, turns []Turn, tools []Tool) []Segment {
	return nil
}

func (t *Template) renderGemma4NativeTools(system string, turns []Turn, tools []Tool) []Segment {
	return nil
}

func parseGemma4Tools(out string) ([]ToolCall, string) { return nil, out }

func gemma4ContentBeforeCalls(tmpl string) bool { return false }
