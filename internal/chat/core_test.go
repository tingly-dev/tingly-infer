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

// encLookup is a mapLookup that also encodes plain text: each rune becomes
// one token 1000+rune.
type encLookup map[string]int

func (m encLookup) TokenID(s string) (int, bool) { v, ok := m[s]; return v, ok }

func (m encLookup) EncodeText(s string) ([]int, bool) {
	var ids []int
	for _, r := range s {
		ids = append(ids, 1000+int(r))
	}
	return ids, len(ids) > 0
}

func TestReasoningBudget_closingPhrase(t *testing.T) {
	tm := qwen3Template(t).WithThinking(ThinkOn).WithBudgetClose(BudgetClose{Default: "ok", Chinese: "好"})
	ids := encLookup{"<think>": 10, "</think>": 11}
	logits := make([]float32, 32000)
	step := func(b *ReasoningBudget, gen []int) int {
		clear(logits)
		if !b.Gate(gen) {
			return -1
		}
		b.Process(gen, logits)
		return forced(logits)
	}
	// limit 4, phrase "ok": 4 free reasoning tokens, then o, k, </think>.
	b := tm.NewReasoningBudgetFor(ids, []Turn{{Role: "user", Content: "hi"}}, 4)
	gen := []int{10, 1, 2, 3}
	if got := step(b, gen); got != -1 {
		t.Fatalf("forced %d before the limit", got)
	}
	gen = append(gen, 4)
	for _, want := range []int{1000 + 'o', 1000 + 'k', 11} {
		got := step(b, gen)
		if got != want {
			t.Fatalf("forced %d, want %d (generated %v)", got, want, gen)
		}
		gen = append(gen, got)
	}
	if step(b, append(gen, 5)) != -1 {
		t.Fatalf("forced after the close: %v", gen)
	}
	// A natural close before the limit disarms the budget.
	if got := step(b, []int{10, 1, 11, 2, 3, 4}); got != -1 {
		t.Fatalf("forced %d after a natural close", got)
	}
	// A Chinese user turn picks the Chinese phrase.
	zh := tm.NewReasoningBudgetFor(ids, []Turn{{Role: "user", Content: "你好"}}, 4)
	if got := step(zh, []int{10, 1, 2, 3, 4}); got != 1000+'好' {
		t.Fatalf("zh forced %d, want 好", got)
	}
	// Japanese (kanji with kana) keeps the default phrase.
	ja := tm.NewReasoningBudgetFor(ids, []Turn{{Role: "user", Content: "東京の天気は？"}}, 4)
	if got := step(ja, []int{10, 1, 2, 3, 4}); got != 1000+'o' {
		t.Fatalf("ja forced %d, want o", got)
	}
	// Without a Chinese phrase, a Chinese turn gets the default.
	def := qwen3Template(t).WithThinking(ThinkOn).WithBudgetClose(BudgetClose{Default: "ok"}).NewReasoningBudgetFor(ids, []Turn{{Role: "user", Content: "你好"}}, 4)
	if got := step(def, []int{10, 1, 2, 3, 4}); got != 1000+'o' {
		t.Fatalf("zh without a Chinese phrase forced %d, want o", got)
	}
	// FitOutput keeps the phrase only with room for a short answer after it.
	if got := step(tm.NewReasoningBudgetFor(ids, nil, 4).FitOutput(4+3+minAnswerTokens), []int{10, 1, 2, 3, 4}); got != 1000+'o' {
		t.Fatalf("roomy cap forced %d, want o", got)
	}
	if got := step(tm.NewReasoningBudgetFor(ids, nil, 4).FitOutput(4+2+minAnswerTokens), []int{10, 1, 2, 3, 4}); got != 11 {
		t.Fatalf("tight cap forced %d, want </think>", got)
	}
	// A lookup that cannot encode text forces the bare close.
	bare := tm.NewReasoningBudgetFor(mapLookup{"<think>": 10, "</think>": 11}, nil, 6)
	if got := step(bare, []int{10, 1, 2, 3, 4, 5, 6}); got != 11 {
		t.Fatalf("no encoder forced %d, want </think>", got)
	}
	// The zero override disables the phrase; the family default is Qwen's.
	if got := qwen3Template(t).WithBudgetClose(BudgetClose{}).BudgetClose(); got != (BudgetClose{}) {
		t.Fatalf("zero override: %+v", got)
	}
	if got := qwen3Template(t).BudgetClose(); got != thinkBudgetClose {
		t.Fatalf("qwen3 default: %+v", got)
	}
	if got := Harmony().BudgetClose(); got != (BudgetClose{}) {
		t.Fatalf("harmony has no phrase: %+v", got)
	}
}

// byteLookup is an encLookup whose tokens also report their bytes; ids
// missing from bytes decode to "x".
type byteLookup struct {
	encLookup
	bytes map[int][]byte
}

func (l byteLookup) TokenBytes(id int) []byte {
	if b, ok := l.bytes[id]; ok {
		return b
	}
	return []byte("x")
}

func TestReasoningBudget_waitsForSplitCharacter(t *testing.T) {
	tm := qwen3Template(t).WithThinking(ThinkOn).WithBudgetClose(BudgetClose{Default: "ok", Chinese: "好"})
	hao := []byte("好") // e5 a5 bd
	ids := byteLookup{encLookup{"<think>": 10, "</think>": 11}, map[int][]byte{
		20: hao, 21: hao[:2], 22: hao[2:], 24: {0xf0},
	}}
	turns := []Turn{{Role: "user", Content: "你好"}}
	logits := make([]float32, 32000)
	step := func(b *ReasoningBudget, gen []int) int {
		clear(logits)
		if !b.Gate(gen) {
			return -1
		}
		b.Process(gen, logits)
		return forced(logits)
	}
	b := tm.NewReasoningBudgetFor(ids, turns, 2)
	// "好" then the first two bytes of another "好": the limit falls inside a
	// character, so nothing is forced until its last byte arrives.
	if got := step(b, []int{10, 20, 21}); got != -1 {
		t.Fatalf("forced %d in the middle of a character", got)
	}
	gen := []int{10, 20, 21, 22}
	for _, want := range []int{1000 + '好', 11} {
		got := step(b, gen)
		if got != want {
			t.Fatalf("forced %d, want %d (generated %v)", got, want, gen)
		}
		gen = append(gen, got)
	}
	// On a boundary the phrase starts at the limit.
	if got := step(b, []int{10, 20, 20}); got != 1000+'好' {
		t.Fatalf("boundary forced %d, want 好", got)
	}
	// A natural close while waiting disarms the budget.
	if got := step(b, []int{10, 20, 21, 11}); got != -1 {
		t.Fatalf("forced %d after a natural close", got)
	}
	// Malformed bytes that never complete stop the wait after utf8.UTFMax tokens.
	stuck := []int{10, 20, 24, 24, 24, 24, 24}
	if got := step(b, stuck[:6]); got != -1 {
		t.Fatalf("forced %d before the wait cap", got)
	}
	if got := step(b, stuck); got != 1000+'好' {
		t.Fatalf("capped wait forced %d, want 好", got)
	}
	// Without TokenBytes the budget forces at the limit.
	if got := step(tm.NewReasoningBudgetFor(ids.encLookup, turns, 2), []int{10, 20, 21}); got != 1000+'好' {
		t.Fatalf("no byte lookup forced %d, want 好", got)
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
