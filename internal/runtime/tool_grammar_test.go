package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/townsendmerino/goinfer/decoder"
)

const weatherDays = `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"units":{"enum":["celsius","fahrenheit"]}}},"required":["city","days"]}},
{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`

const parisDays = `<tool_call>
{"name":"get_weather","arguments":{"city":"Paris","days":3}}
</tool_call>`

func toolDefs(t *testing.T, raw string) []contracts.Tool {
	t.Helper()
	var tools []contracts.Tool
	if err := json.Unmarshal([]byte(raw), &tools); err != nil {
		t.Fatal(err)
	}
	return tools
}

// A forced call asks the llama backend for a GBNF document instead of the
// goinfer masker.
func TestForcedToolSetsNativeGrammar(t *testing.T) {
	m, f := toolModel(t, parisDays)
	m.NativeGrammar = true
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "weather?"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherDays), ToolChoice: json.RawMessage(`"required"`), MaxTokens: 128}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if f.params.Grammar == "" || !strings.Contains(f.params.Grammar, "get_weather") || !strings.Contains(f.params.Grammar, "days") {
		t.Fatalf("grammar not installed:\n%s", f.params.Grammar)
	}
	if f.params.LogitProcessor != nil {
		t.Fatal("native grammar also installed the goinfer masker")
	}
	if res.FinishReason != "tool_calls" || len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "get_weather" || !strings.Contains(res.ToolCalls[0].Function.Arguments, `"days":3`) {
		t.Fatalf("%+v", res)
	}
	if st := m.ToolStats(); st.GrammarFailures != 0 || st.ParseFailures != 0 {
		t.Fatalf("stats %+v", st)
	}
}

// Auto leaves the answer to the model, so no grammar is installed.
func TestAutoToolHasNoGrammar(t *testing.T) {
	m, f := toolModel(t, parisCall)
	m.NativeGrammar = true
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "weather?"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 128}, nil)
	if err != nil || len(res.ToolCalls) != 1 {
		t.Fatal(err, res)
	}
	if f.params.Grammar != "" {
		t.Fatalf("auto request was constrained:\n%s", f.params.Grammar)
	}
}

// A named tool_choice constrains the name as well as the arguments.
func TestForcedToolGrammarNamesOneFunction(t *testing.T) {
	m, f := toolModel(t, parisCall)
	m.NativeGrammar = true
	choice := json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`)
	if _, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "weather?"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherDays), ToolChoice: choice, MaxTokens: 128}, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(f.params.Grammar, "get_weather") {
		t.Fatalf("chosen tool missing:\n%s", f.params.Grammar)
	}
	if strings.Contains(f.params.Grammar, "get_time") {
		t.Fatalf("unchosen tool still allowed:\n%s", f.params.Grammar)
	}
}

// A schema outside the enforced subset is rejected before generation instead
// of silently decoding unconstrained.
func TestToolGrammarRejectsUnsupportedSchema(t *testing.T) {
	m, _ := toolModel(t, parisCall)
	m.NativeGrammar = true
	tools := toolDefs(t, `[{"type":"function","function":{"name":"pick","parameters":{"type":"object","properties":{"x":{"anyOf":[{"type":"string"},{"type":"number"}]}}}}}]`)
	_, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "pick"}},
		contracts.ChatOptions{Tools: tools, ToolChoice: json.RawMessage(`"required"`), MaxTokens: 32}, nil)
	if err == nil || !strings.Contains(err.Error(), "anyOf") {
		t.Fatalf("error %v does not name anyOf", err)
	}
}

// A rejected invocation is counted, not just returned.
func TestToolParseFailureCounted(t *testing.T) {
	m, _ := toolModel(t, `<tool_call>{"name":"nope","arguments":{}}</tool_call>`)
	_, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 128}, nil)
	if err == nil {
		t.Fatal("undeclared call accepted")
	}
	if st := m.ToolStats(); st.ParseFailures != 1 {
		t.Fatalf("stats %+v", st)
	}
}

// Parallel calls are allowed by default and arrive as separate blocks in
// order. Setting parallel_tool_calls=false makes the grammar single-call.
func TestMultipleToolCalls(t *testing.T) {
	script := `<tool_call>{"name":"get_weather","arguments":{"city":"Paris","days":3}}</tool_call>
<tool_call>{"name":"get_time","arguments":{"city":"Paris"}}</tool_call>`
	m, f := toolModel(t, script)
	m.NativeGrammar = true
	var rec recorder
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherDays), OnBlock: rec.on, MaxTokens: 200}, nil)
	if err != nil || len(res.ToolCalls) != 2 {
		t.Fatal(err, res.ToolCalls)
	}
	want := []string{
		"0:start:tool_use(get_weather)", `0:delta:tool_use={"city":"Paris","days":3}`, "0:stop:tool_use",
		"1:start:tool_use(get_time)", `1:delta:tool_use={"city":"Paris"}`, "1:stop:tool_use",
	}
	if got := rec.compact(); !slices.Equal(got, want) {
		t.Fatalf("events %q", got)
	}

	m, f = toolModel(t, parisCall)
	m.NativeGrammar = true
	off := false
	_, err = m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), ToolChoice: json.RawMessage(`"required"`), ParallelToolCalls: &off, MaxTokens: 128}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(f.params.Grammar, `("\n"`) {
		t.Fatalf("single-call grammar repeats:\n%s", f.params.Grammar)
	}
}

// The counters are exposed to status and metrics readers.
func TestToolStatsSnapshot(t *testing.T) {
	m, _ := toolModel(t, "ok")
	m.NoteGrammarFailure(errors.New("test grammar"))
	if st := m.ToolStats(); st.GrammarFailures != 1 {
		t.Fatalf("stats %+v", st)
	}
}

// A native install failure reported by the backend marks the request as a
// parser recovery, so the fallback is visible in the repaired counter.
func TestGrammarFallbackCountsRepaired(t *testing.T) {
	script := `<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>
<tool_call>{"name":"get_weather","arguments":{"city":"Lyon"}}</tool_call>`
	m, f := toolModel(t, script)
	m.NativeGrammar = true
	m.Decode = func(ctx context.Context, ids []int, limit int, state cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (int, error) {
		if sampling.Grammar == "" {
			t.Fatal("grammar not requested")
		}
		if sampling.OnGrammarFallback == nil {
			t.Fatal("fallback callback missing")
		}
		sampling.OnGrammarFallback()
		return f.decode(ctx, ids, limit, state, sampling, yield)
	}
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), ToolChoice: json.RawMessage(`"required"`), MaxTokens: 256}, nil)
	if err != nil || len(res.ToolCalls) != 2 {
		t.Fatal(err, res.ToolCalls)
	}
	if st := m.ToolStats(); st.Repaired != 2 {
		t.Fatalf("stats %+v", st)
	}
}

// GoInfer keeps its existing masker: a schema the native GBNF subset rejects
// still decodes there, constrained by whatever the lenient compiler enforces.
func TestGoInferKeepsMaskerForWiderSchemas(t *testing.T) {
	m, _ := toolModel(t, parisCall)
	tools := toolDefs(t, `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"mode":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["city"]}}}]`)
	m.Decode = func(_ context.Context, _ []int, limit int, _ cache.State, sampling generation.Sampling, yield func(decoder.SampleInfo) error) (int, error) {
		if sampling.Grammar != "" || sampling.LogitProcessor == nil {
			t.Fatalf("GoInfer did not use its masker: grammar=%q", sampling.Grammar)
		}
		for i := 0; i < len(parisCall) && i < limit; i++ {
			if err := yield(decoder.SampleInfo{ID: int(parisCall[i])}); err != nil {
				return 0, err
			}
		}
		return 0, nil
	}
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: tools, ToolChoice: json.RawMessage(`"required"`), MaxTokens: 128}, nil)
	if err != nil || len(res.ToolCalls) != 1 {
		t.Fatal(err, res)
	}
}
