package chat

import (
	"strings"
	"testing"
)

// fuzzTemplates covers every family with a parser or a reply splitter.
func fuzzTemplates() []*Template {
	qwen35 := chatMLFamily(ChatML(), "", nil)
	qwen35.reason = thinkTags()
	qwen35.reason.defaultOn, qwen35.reason.onOpens, qwen35.reason.hist = true, true, histQwen35
	qwen35.nativeTools = true
	g4 := Gemma4()
	g4.reason = gemma4Channel()
	return []*Template{ChatML(), qwen35.WithThinking(ThinkOn).WithToolFormat(ToolFormatTemplate), Mistral(), Llama3(), g4.WithThinking(ThinkOn),
		Harmony(), Flint(), Inkling2()}
}

// FuzzReplies feeds arbitrary model output to every parser and splitter: none
// may panic, and a splitter must give the same result however the reply is
// chunked.
func FuzzReplies(f *testing.F) {
	for _, s := range censusReplies {
		f.Add(s, 3)
	}
	f.Add(`<tool_call>{"name":"get_weather","arguments":{"location":"Paris"}}</tool_call>`, 1)
	f.Add("<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>", 2)
	f.Add("[TOOL_CALLS] [{\"name\": \"f\", \"arguments\": {}}]", 5)
	f.Add("<|message_model|><|content_thinking|>x<|end_message|>", 4)
	f.Fuzz(func(t *testing.T, out string, n int) {
		if n < 1 || n > 64 || len(out) > 4096 {
			t.Skip()
		}
		for _, tm := range fuzzTemplates() {
			tm.ParseToolCallsFor(out, censusTools)
			whole := splitAll(tm, []string{out})
			if whole == "" {
				continue
			}
			if chunked := splitAll(tm, splitEvery(out, n)); chunked != whole {
				t.Fatalf("%s: chunking by %d changed the split:\n whole: %s\nchunks: %s", tm.Name(), n, whole, chunked)
			}
		}
	})
}

func splitAll(tm *Template, pieces []string) string {
	rs := tm.NewReplySplitter(nil)
	if rs == nil {
		return ""
	}
	var r, a strings.Builder
	for _, p := range pieces {
		x, y := rs.Push(p)
		r.WriteString(x)
		a.WriteString(y)
	}
	x, y, trunc := rs.Finish()
	r.WriteString(x)
	a.WriteString(y)
	var calls strings.Builder
	for _, c := range rs.ToolCalls() {
		calls.WriteString(c.Name + string(c.Arguments) + ";")
	}
	if trunc {
		calls.WriteString("truncated")
	}
	return "r=" + r.String() + " a=" + a.String() + " c=" + calls.String()
}
