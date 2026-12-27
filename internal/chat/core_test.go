package chat

import (
	"math"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestStreamableLen(t *testing.T) {
	const opener = "<tool_call>"
	for _, c := range []struct {
		pending string
		want    int
	}{
		{"hello", 5},
		{"hello<", 5},
		{"hello<tool_", 5},
		{"hello<tool_call", 5},
		{"hello<tool_call>", 5},
		{`hello<tool_call>{"n":1}`, 5},
		{"<tool_call>", 0},
		{"", 0},
		{"a<b", 3},
		{"<<tool_call>", 1},
	} {
		if got := StreamableLen(c.pending, opener); got != c.want {
			t.Errorf("StreamableLen(%q) = %d, want %d", c.pending, got, c.want)
		}
	}
	if got := StreamableLen("anything", ""); got != len("anything") {
		t.Errorf("empty opener held back: %d", got)
	}
}

// TestProseStreamer_bytewise feeds replies one byte at a time: the streamer
// must release exactly the prose before the opener, trimmed.
func TestProseStreamer_bytewise(t *testing.T) {
	for _, c := range []struct{ out, opener, want string }{
		{`some prose <tool_call>{"name":"f"}</tool_call>`, "<tool_call>", "some prose"},
		{"  tricky < <t <tool_call not yet\n<tool_call>x", "<tool_call>", "tricky < <t <tool_call not yet"},
		{"gemma<|tool_call>call:f{}", "<|tool_call>", "gemma"},
		{"no calls here", "<tool_call>", "no calls here"},
		{`{"name":"f","arguments":{}}`, "<tool_call>", ""},
	} {
		p := NewBareAwareProseStreamer(c.opener)
		var got strings.Builder
		for i := range len(c.out) {
			got.WriteString(p.Push(c.out[i : i+1]))
		}
		if got.String() != c.want {
			t.Errorf("%q: released %q, want %q", c.out, got.String(), c.want)
		}
	}
}

func qwen3Template(t *testing.T) *Template {
	t.Helper()
	for _, r := range censusRecords(t) {
		if r.Name == "tmpl--think_history--qwen3-4b" {
			tm, err := Detect(Meta{ChatTemplate: r.Template})
			if err != nil {
				t.Fatal(err)
			}
			return tm
		}
	}
	t.Fatal("no qwen3-4b census record")
	return nil
}

func TestReplySplitter_runeBoundaries(t *testing.T) {
	tm := qwen3Template(t).WithThinking(ThinkTemplate)
	rs := tm.NewReplySplitter(nil)
	reply := "<think>\ncafé été\n</think>\n\nOK é"
	var reasoning, answer string
	for i := range len(reply) {
		r, a := rs.Push(reply[i : i+1])
		if !utf8.ValidString(r) {
			t.Fatalf("reasoning fragment %q splits a rune", r)
		}
		reasoning += r
		answer += a
	}
	r, a, truncated := rs.Finish()
	if reasoning+r != "café été" || answer+a != "OK é" || truncated {
		t.Fatalf("reasoning=%q answer=%q truncated=%v", reasoning+r, answer+a, truncated)
	}
	rs = tm.NewReplySplitter(nil)
	rs.Push("<think>\nab\xc3")
	if r, a, truncated := rs.Finish(); !truncated || a != "" || r == "" {
		t.Fatalf("truncated mid-rune: reasoning=%q answer=%q truncated=%v", r, a, truncated)
	}
	if ChatML().NewReplySplitter(nil) != nil {
		t.Fatal("a template without a thinking control must not split")
	}
}

type mapLookup map[string]int

func (m mapLookup) TokenID(s string) (int, bool) { v, ok := m[s]; return v, ok }

func forced(logits []float32) int {
	at := -1
	for i, l := range logits {
		if l == 0 {
			at = i
		} else if !math.IsInf(float64(l), -1) {
			return -1
		}
	}
	return at
}

func TestReasoningBudget_delimiters(t *testing.T) {
	tm := qwen3Template(t).WithThinking(ThinkOn)
	ids := mapLookup{"<think>": 10, "</think>": 11}
	b := tm.NewReasoningBudgetFor(ids, nil, 3)
	if b == nil {
		t.Fatal("no budget")
	}
	logits := make([]float32, 16)
	gen := []int{10, 1, 2}
	if b.Gate(gen) {
		t.Fatal("budget due before the limit")
	}
	gen = append(gen, 3)
	if !b.Gate(gen) {
		t.Fatal("budget not due at the limit")
	}
	b.Process(gen, logits)
	if got := forced(logits); got != 11 {
		t.Fatalf("forced token %d, want </think>", got)
	}
	if b.Gate(append(gen, 11, 4, 5, 6)) {
		t.Fatal("budget due after the block closed")
	}
	if tm.WithThinking(ThinkOff).NewReasoningBudgetFor(ids, nil, 3) != nil {
		t.Fatal("thinking off must not build a budget")
	}
	if tm.NewReasoningBudgetFor(mapLookup{"<think>": 10}, nil, 3) != nil {
		t.Fatal("a vocabulary without </think> must not build a budget")
	}
}

func TestReasoningBudget_harmony(t *testing.T) {
	ids := mapLookup{"<|channel|>": 5, "analysis": 35, "<|message|>": 8, "<|end|>": 7, "<|start|>": 6, "assistant": 73, "final": 17}
	for _, mode := range []ThinkMode{ThinkAsIs, ThinkTemplate, ThinkOn, ThinkOff} {
		tm := Harmony().WithThinking(mode)
		b := tm.NewReasoningBudgetFor(ids, nil, 40)
		if b == nil {
			t.Fatalf("mode %v: no budget", mode)
		}
		g := []int{5, 35, 8}
		for len(g) < 34 {
			g = append(g, 200)
		}
		if got := b.forcedHarmony(g); got != 7 {
			t.Errorf("mode %v: first forced token %d, want <|end|>", mode, got)
		}
		if got := b.forcedHarmony(append(slices.Clone(g), 7, 6, 73, 5)); got != 17 {
			t.Errorf("mode %v: fifth forced token %d, want final", mode, got)
		}
	}
	for missing := range ids {
		partial := mapLookup{}
		for k, v := range ids {
			if k != missing {
				partial[k] = v
			}
		}
		if Harmony().NewReasoningBudgetFor(partial, nil, 40) != nil {
			t.Errorf("a vocabulary without %q got a budget", missing)
		}
	}
	if Harmony().NewReasoningBudgetFor(ids, nil, 8) != nil {
		t.Error("limit 8 cannot hold the header and the forced sequence")
	}
}

func TestDetect_unknownAndBare(t *testing.T) {
	if _, err := Detect(Meta{ChatTemplate: "{{ messages }}"}); err != ErrUnknownTemplate {
		t.Fatalf("unknown template: %v", err)
	}
	if _, err := Detect(Meta{}); err != ErrUnknownTemplate {
		t.Fatalf("no template and no vocabulary: %v", err)
	}
	has := func(s string) bool { return s == "<|im_start|>" }
	if tm, err := Detect(Meta{HasToken: has}); err != nil || tm.Name() != "chatml" {
		t.Fatalf("bare ChatML vocabulary: %v %v", tm, err)
	}
	for _, declined := range []string{"<|im_start|>## Metadata", "<|im_start|><function_calls>", "<SPECIAL_10>System<SPECIAL_12>"} {
		if _, err := Detect(Meta{ChatTemplate: declined}); err != ErrUnknownTemplate {
			t.Errorf("%q should be declined, got %v", declined, err)
		}
	}
}

func TestTemplate_immutable(t *testing.T) {
	base := qwen3Template(t)
	on := base.WithThinking(ThinkOn)
	if base.ThinkMode() != ThinkAsIs || on.ThinkMode() != ThinkOn || on == base {
		t.Fatal("WithThinking must return a modified copy")
	}
	if ChatML().WithThinking(ThinkOn).ThinkMode() != ThinkAsIs {
		t.Fatal("an unmanaged template ignores the thinking mode")
	}
	if Llama3().WithReasoningEffort("high") == nil || Harmony().WithReasoningEffort("bogus").effort != "medium" {
		t.Fatal("unrecognised efforts must leave the template unchanged")
	}
}
