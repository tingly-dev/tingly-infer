package chat

import (
	"regexp"
	"slices"
	"strings"
)

// histKind names how a template re-renders assistant reasoning in history.
type histKind uint8

const (
	histNone histKind = iota
	histQwen3
	histQwen35
	histGemma4
	histMellum21
)

// detectHistory classifies a ChatML template's assistant reasoning replay rule.
func detectHistory(tmpl string) histKind {
	const afterQuery = "loop.index0 > ns.last_query_index"
	switch {
	case strings.Contains(tmpl, afterQuery) &&
		strings.Contains(tmpl, `loop.last or (not loop.last and reasoning_content)`) &&
		strings.Contains(tmpl, `'\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n')`):
		return histQwen3
	case strings.Contains(tmpl, afterQuery) &&
		strings.Contains(tmpl, `reasoning_content|trim`) &&
		strings.Contains(tmpl, `'\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}`):
		return histQwen35
	case strings.Contains(tmpl, afterQuery) && strings.Contains(tmpl, "{%- if reasoning_content %}") &&
		strings.Contains(tmpl, `'\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n')`) &&
		!strings.Contains(tmpl, `loop.last or (not loop.last and reasoning_content)`):
		return histMellum21
	}
	return histNone
}

// detectGemma4History reports histGemma4 for Gemma 4's thinking_gate template.
func detectGemma4History(tmpl string) histKind {
	if strings.Contains(tmpl, "thinking_gate") && strings.Contains(tmpl, "last_user_idx") &&
		strings.Contains(tmpl, `'<|channel>thought\n' + thinking_text + '\n<channel|>'`) &&
		strings.Contains(tmpl, "strip_thinking") {
		return histGemma4
	}
	return histNone
}

// lastUserIndex is the index of the last user turn that is a real query
// (not a tool-loop accompaniment), or -1.
func lastUserIndex(turns []Turn) int {
	for i, t := range slices.Backward(turns) {
		if t.Role == "user" && !t.ToolLoop {
			return i
		}
	}
	return -1
}

// lastQueryIndex is lastUserIndex, or len(turns)-1 when there is none.
func lastQueryIndex(turns []Turn) int {
	if i := lastUserIndex(turns); i >= 0 {
		return i
	}
	return len(turns) - 1
}

// splitTagged extracts a <think>...</think> block written inside content.
func splitTagged(content string) (reasoning, rest string, ok bool) {
	const openTag, closeTag = "<think>", "</think>"
	before, _, ok := strings.Cut(content, closeTag)
	if !ok {
		return "", content, false
	}
	head := strings.TrimRight(before, "\n")
	if i := strings.LastIndex(head, openTag); i >= 0 {
		head = head[i+len(openTag):]
	}
	reasoning = strings.TrimLeft(head, "\n")
	rest = strings.TrimLeft(content[strings.LastIndex(content, closeTag)+len(closeTag):], "\n")
	return reasoning, rest, true
}

// qwenAssistant applies the Qwen/Mellum history rule to the assistant turn at
// idx (lq is lastQueryIndex; last marks the final turn). Qwen3 and Qwen3.5
// replay a turn's reasoning wherever the last query is, so a request extends
// the previous prompt and reply; the upstream templates drop it before the
// last query. Qwen3.5 writes the block on every turn, as its template does.
// Qwen3 writes it only on a turn that has reasoning, or on a trailing
// assistant turn after the last query (a prefill), as its template does in
// both thinking modes: enable_thinking=false changes the generation prompt
// (the closed block), not the history. A thinking-off Qwen3 reply therefore
// loses KV reuse at the closed block its prompt ended with, as with the
// checkpoint's own template. Mellum2.1 keeps its template's rule.
func qwenAssistant(kind histKind, t Turn, idx, lq int, last bool) (block bool, reasoning, content string) {
	content, reasoning = t.Content, t.Reasoning
	if kind == histQwen35 {
		content = strings.TrimSpace(content)
	}
	if reasoning == "" {
		if r, rest, ok := splitTagged(content); ok {
			reasoning, content = r, rest
		}
	}
	switch kind {
	case histQwen35:
		return true, strings.TrimSpace(reasoning), content
	case histQwen3:
		if r := strings.Trim(reasoning, "\n"); r != "" || last && idx > lq {
			return true, r, strings.TrimLeft(content, "\n")
		}
		return false, "", strings.TrimLeft(content, "\n")
	case histMellum21:
		if reasoning != "" && idx > lq {
			return true, strings.Trim(reasoning, "\n"), strings.TrimLeft(content, "\n")
		}
	}
	return false, "", content
}

// stripChannels removes every <|channel>...<channel|> span and trims the rest.
func stripChannels(text string) string {
	var out strings.Builder
	for part := range strings.SplitSeq(text, "<channel|>") {
		before, _, _ := strings.Cut(part, "<|channel>")
		out.WriteString(before)
	}
	return strings.TrimSpace(out.String())
}

// groupsToolResults reports whether a ChatML template folds consecutive tool
// results into one user turn.
func groupsToolResults(tmpl string) bool {
	return strings.Contains(tmpl, "<tool_response>") && strings.Contains(tmpl, `role != "tool"`)
}

var chatMLDefaultSystemRe = regexp.MustCompile(`<\|im_start\|>system(?:\\n|\n)([^<>{}'"+\\]+?)<\|im_end\|>`)

// chatMLDefaultSystem is the literal default system message a ChatML template
// declares (Qwen 2.5's), or "".
func chatMLDefaultSystem(tmpl string) string {
	if m := chatMLDefaultSystemRe.FindStringSubmatch(tmpl); m != nil {
		return m[1]
	}
	return ""
}
