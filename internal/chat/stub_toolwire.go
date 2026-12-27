package chat

// Placeholder until the ChatML/Qwen3.5/Mistral/Llama 3/Flint tool dialects land.

func renderChatMLTools(has func(string) bool, system string, turns []Turn, tools []Tool, hist histKind, group bool) []Segment {
	return nil
}

func renderQwen35XML(has func(string) bool, system string, turns []Turn, tools []Tool, hist histKind) []Segment {
	return nil
}

func renderMistralTools(has func(string) bool, system string, turns []Turn, tools []Tool) []Segment {
	return nil
}

func renderLlama3Tools(has func(string) bool, system string, turns []Turn, tools []Tool) []Segment {
	return nil
}

func renderFlint(has func(string) bool, system string, turns []Turn, tools []Tool) []Segment {
	return nil
}

func parseChatML(out string, tools []Tool) ([]ToolCall, string) { return nil, out }
func parseMistral(out string) ([]ToolCall, string)              { return nil, out }
func parseLlama3(out string) ([]ToolCall, string)               { return nil, out }
func parseFlint(out string, tools []Tool) ([]ToolCall, string)  { return nil, out }

// Flint is RecursiveSI/flint's chat template.
func Flint() *Template {
	t := newTemplate("flint", []string{"<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>"}, func(t *Template, system string, turns []Turn) []Segment {
		return renderFlint(t.has, system, turns, nil)
	})
	t.reason = flintReasoning()
	return t
}
