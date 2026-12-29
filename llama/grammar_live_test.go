package llama_test

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/gbnf"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/llama"
)

// lazyToolSchema is the get_weather schema of
// internal/runtime TestLlamaAutoLazyGrammarReliability.
const lazyToolSchema = `{"type":"object","$defs":{"note":{"type":["string","null"],"pattern":"^[A-Za-z0-9 .']{0,40}$"}},` +
	`"properties":{"city":{"type":"string","pattern":"^[A-Za-z .'-]{1,40}$"},` +
	`"days":{"type":"integer","minimum":1,"maximum":14},` +
	`"units":{"type":["string","null"],"enum":["celsius","fahrenheit",null]},` +
	`"alerts":{"anyOf":[{"type":"boolean"},{"type":"null"}]},` +
	`"note":{"$ref":"#/$defs/note"}},` +
	`"required":["city","days","units"],"additionalProperties":false}`

// TestLazyToolGrammarLive drives llama.cpp's lazy grammar sampler token by
// token with fixed text, so the result does not depend on what a model would
// generate or on device numerics. It checks the three things tool_choice auto
// relies on: the generated grammar installs, nothing is constrained before
// the <tool_call> trigger, and after it the schema's enum and integer range
// are enforced. Set TINGLY_QWEN (Qwen2.5 Hermes template) and YZMA_LIB.
func TestLazyToolGrammarLive(t *testing.T) {
	modelPath := testassets.Getenv("TINGLY_QWEN")
	if modelPath == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}
	lib, err := llama.New(llama.Options{LibraryPath: liveLibraryPath(t), Logger: &testLogger{}})
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Close()
	params, err := lib.DefaultModelParams()
	if err != nil {
		t.Fatal(err)
	}
	params.NGpuLayers = 0
	params.VocabOnly = true
	m, err := lib.LoadModel(modelPath, params)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Free()

	grammar, err := gbnf.ToolCalls("<tool_call>\n", "\n</tool_call>", "arguments", false, false,
		[]gbnf.Tool{{Name: "get_weather", Parameters: json.RawMessage(lazyToolSchema)}})
	if err != nil {
		t.Fatal(err)
	}
	if s, err := m.NewGrammarSampler(grammar, "root"); err != nil {
		t.Fatalf("eager grammar does not install: %v\n%s", err, grammar)
	} else {
		s.Free()
	}
	lazy := func() *llama.Sampler {
		t.Helper()
		s, err := m.NewGrammarSamplerLazy(grammar, "root", []string{"<tool_call>"})
		if err != nil {
			t.Fatalf("lazy grammar does not install: %v\n%s", err, grammar)
		}
		t.Cleanup(func() { s.Free() })
		return s
	}
	tokens := func(text string) []int32 {
		t.Helper()
		ids, err := m.Tokenize(text, false, true)
		if err != nil || len(ids) == 0 {
			t.Fatalf("tokenize %q: %v", text, err)
		}
		return ids
	}
	// allowed reports, for each text, whether the grammar admits its first
	// token next.
	allowed := func(s *llama.Sampler, texts ...string) []bool {
		t.Helper()
		data := make([]llama.TokenData, len(texts))
		for i, text := range texts {
			data[i] = llama.TokenData{ID: tokens(text)[0], Logit: 1}
		}
		if err := s.Apply(data); err != nil {
			t.Fatal(err)
		}
		out := make([]bool, len(texts))
		for i, d := range data {
			out[i] = !math.IsInf(float64(d.Logit), -1)
		}
		return out
	}
	// accept feeds text token by token, failing if the grammar rejects one.
	accept := func(s *llama.Sampler, text string) {
		t.Helper()
		for _, id := range tokens(text) {
			piece, _ := m.TokenToPiece(id, true)
			if !allowed(s, piece)[0] {
				t.Fatalf("grammar rejects %q inside %q", piece, text)
			}
			if err := s.Accept(id); err != nil {
				t.Fatal(err)
			}
		}
	}
	const head = "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\",\"days\":"

	// Before the trigger the sampler must leave every token alone.
	s := lazy()
	accept(s, "Sure, let me check.\n")
	if got := allowed(s, "kilo", "Hello", "{"); !got[0] || !got[1] || !got[2] {
		t.Fatalf("grammar constrained text before the trigger: %v", got)
	}
	// The special <tool_call> token triggers it; from here the call must be
	// compact JSON that satisfies the schema.
	accept(s, "<tool_call>")
	if got := allowed(s, "\n", "Hello"); !got[0] || got[1] {
		t.Fatalf("after the trigger: newline %v, prose %v; the lazy grammar did not activate", got[0], got[1])
	}
	accept(s, head[len("<tool_call>"):])
	if got := allowed(s, "0", "1", "9", "-"); got[0] || !got[1] || !got[2] || got[3] {
		t.Fatalf("days 1..14 first digit: 0 %v, 1 %v, 9 %v, - %v", got[0], got[1], got[2], got[3])
	}
	accept(s, "1")
	if got := allowed(s, "4", "5", ","); !got[0] || got[1] || !got[2] {
		t.Fatalf("days after 1: 4 allowed %v, 5 allowed %v (15 > 14), comma allowed %v", got[0], got[1], got[2])
	}
	accept(s, ",\"units\":\"")
	if got := allowed(s, "kilo", "c", "f"); got[0] || !got[1] || !got[2] {
		t.Fatalf("units enum: kilo allowed %v, c allowed %v, f allowed %v", got[0], got[1], got[2])
	}
	// units is the last member (the grammar orders members by name), so the
	// call closes after it, through the end of the envelope.
	accept(s, "celsius\"}}\n</tool_call>")

	// Single-digit days other than 1 end the number: 25 and 99 are out.
	for _, first := range []string{"2", "9"} {
		s := lazy()
		accept(s, head+first)
		if got := allowed(s, "5", "9", ","); got[0] || got[1] || !got[2] {
			t.Fatalf("days after %s: 5 %v, 9 %v, comma %v", first, got[0], got[1], got[2])
		}
	}
	// A whole call with the optional anyOf and $ref members is admitted;
	// alerts admits a boolean or null, nothing else.
	const args = "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{"
	s = lazy()
	accept(s, args+"\"alerts\":")
	if got := allowed(s, "true", "null", "\"", "1"); !got[0] || !got[1] || got[2] || got[3] {
		t.Fatalf("alerts anyOf boolean|null: true %v, null %v, string %v, number %v", got[0], got[1], got[2], got[3])
	}
	accept(s, "false,\"city\":\"Oslo\",\"days\":14,\"note\":\"Bring a coat.\",\"units\":null}}\n</tool_call>")
	s = lazy()
	accept(s, "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"")
	if got := allowed(s, "Berlin", "7"); !got[0] || got[1] {
		t.Fatalf("city pattern: Berlin %v, digit %v", got[0], got[1])
	}
}
