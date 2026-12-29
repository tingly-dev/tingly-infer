package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/sampling"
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
	if len(f.params.Triggers) != 0 {
		t.Fatalf("forced call installed a lazy grammar: %q", f.params.Triggers)
	}
	if res.FinishReason != "tool_calls" || len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "get_weather" || !strings.Contains(res.ToolCalls[0].Function.Arguments, `"days":3`) {
		t.Fatalf("%+v", res)
	}
	if st := m.ToolStats(); st.GrammarFailures != 0 || st.ParseFailures != 0 {
		t.Fatalf("stats %+v", st)
	}
}

// Auto installs the same grammar lazily: the marker triggers it, so a plain
// answer is untouched while a call the model starts must match the schema.
func TestAutoToolUsesLazyGrammar(t *testing.T) {
	m, f := toolModel(t, parisCall)
	m.NativeGrammar = true
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "weather?"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 128}, nil)
	if err != nil || len(res.ToolCalls) != 1 {
		t.Fatal(err, res)
	}
	if f.params.Grammar == "" || f.params.LogitProcessor != nil {
		t.Fatalf("auto request did not use a native lazy grammar")
	}
	if len(f.params.Triggers) != 1 || f.params.Triggers[0] != "<tool_call>" {
		t.Fatalf("triggers %q", f.params.Triggers)
	}
	if !strings.Contains(f.params.Grammar, `"<tool_call>\n"`) || !strings.Contains(f.params.Grammar, `\n</tool_call>`) {
		t.Fatalf("lazy grammar does not frame the call:\n%s", f.params.Grammar)
	}
}

// A plain answer never reaches the trigger, so the lazy grammar leaves the
// text alone. The fake backend records the grammar but decodes the script.
func TestAutoLazyGrammarLeavesPlainAnswerAlone(t *testing.T) {
	m, f := toolModel(t, "It is sunny in Paris.")
	m.NativeGrammar = true
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "weather?"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 128}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "It is sunny in Paris." || len(res.ToolCalls) != 0 || res.FinishReason != "stop" {
		t.Fatalf("%+v", res)
	}
	if f.params.Grammar == "" || len(f.params.Triggers) == 0 {
		t.Fatal("auto request lost its lazy grammar")
	}
}

// Without a native grammar (GoInfer) auto keeps prompt parsing only.
func TestAutoWithoutNativeGrammarHasNoGrammar(t *testing.T) {
	m, f := toolModel(t, parisCall)
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "weather?"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 128}, nil)
	if err != nil || len(res.ToolCalls) != 1 {
		t.Fatal(err, res)
	}
	if f.params.Grammar != "" || f.params.LogitProcessor != nil || len(f.params.Triggers) != 0 {
		t.Fatalf("GoInfer auto was constrained")
	}
}

// The diagnostic switch decodes auto through the prompt parser too.
func TestAutoDisableToolGrammarHasNoGrammar(t *testing.T) {
	m, f := toolModel(t, parisCall)
	m.NativeGrammar, m.DisableToolGrammar = true, true
	if _, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 128}, nil); err != nil {
		t.Fatal(err)
	}
	if f.params.Grammar != "" || len(f.params.Triggers) != 0 {
		t.Fatalf("disabled grammar installed: %q", f.params.Grammar)
	}
}

// tool_choice none drops the tools, so no grammar is installed.
func TestToolChoiceNoneHasNoGrammar(t *testing.T) {
	m, f := toolModel(t, "plain")
	m.NativeGrammar = true
	if _, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), ToolChoice: json.RawMessage(`"none"`), MaxTokens: 32}, nil); err != nil {
		t.Fatal(err)
	}
	if f.params.Grammar != "" || len(f.params.Triggers) != 0 {
		t.Fatalf("tool_choice none installed a grammar: %q", f.params.Grammar)
	}
}

// Auto permits several enveloped calls in one answer unless the caller turns
// parallel calls off.
func TestAutoLazyGrammarMultiCall(t *testing.T) {
	script := parisDays + "\n" + parisDays
	m, f := toolModel(t, script)
	m.NativeGrammar = true
	res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 220}, nil)
	if err != nil || len(res.ToolCalls) != 2 {
		t.Fatal(err, res.ToolCalls)
	}
	if !strings.Contains(f.params.Grammar, `("\n" `) {
		t.Fatalf("lazy grammar does not repeat calls:\n%s", f.params.Grammar)
	}
	off := false
	m, f = toolModel(t, parisDays)
	m.NativeGrammar = true
	if _, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), ParallelToolCalls: &off, MaxTokens: 128}, nil); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(f.params.Grammar, `("\n" `) {
		t.Fatalf("single-call lazy grammar repeats:\n%s", f.params.Grammar)
	}
}

// A template whose call has no marker (llama3's bare object) has nothing to
// trigger on, so auto stays unconstrained there.
func TestAutoWithoutMarkerHasNoGrammar(t *testing.T) {
	m, f := toolModel(t, "plain")
	m.NativeGrammar = true
	m.Format = chat.Llama3()
	m.Adapter = "llama3"
	if _, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "q"}},
		contracts.ChatOptions{Tools: toolDefs(t, weatherTools), MaxTokens: 32}, nil); err != nil {
		t.Fatal(err)
	}
	if f.params.Grammar != "" || len(f.params.Triggers) != 0 {
		t.Fatalf("markerless template installed a lazy grammar:\n%s", f.params.Grammar)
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
	tools := toolDefs(t, `[{"type":"function","function":{"name":"pick","parameters":{"type":"object","properties":{"x":{"allOf":[{"type":"string"},{"type":"string","pattern":"^a$"}]}}}}}]`)
	_, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "pick"}},
		contracts.ChatOptions{Tools: tools, ToolChoice: json.RawMessage(`"required"`), MaxTokens: 32}, nil)
	if err == nil || !strings.Contains(err.Error(), "allOf") {
		t.Fatalf("error %v does not name allOf", err)
	}
}

// Auto fails closed too: a schema outside the subset is a client error
// naming the keyword, never an unconstrained decode.
func TestAutoToolGrammarRejectsUnsupportedSchema(t *testing.T) {
	m, _ := toolModel(t, parisCall)
	m.NativeGrammar = true
	tools := toolDefs(t, `[{"type":"function","function":{"name":"pick","parameters":{"type":"object","properties":{"x":{"oneOf":[{"type":"string"},{"type":"string","pattern":"^a$"}]}}}}}]`)
	_, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "pick"}},
		contracts.ChatOptions{Tools: tools, MaxTokens: 32}, nil)
	if err == nil || !strings.Contains(err.Error(), "oneOf") {
		t.Fatalf("error %v does not name oneOf", err)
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
	m.Decode = func(ctx context.Context, ids []int, limit int, state cache.State, opts generation.Sampling, yield func(sampling.Result) error) (int, error) {
		if opts.Grammar == "" {
			t.Fatal("grammar not requested")
		}
		if opts.OnGrammarFallback == nil {
			t.Fatal("fallback callback missing")
		}
		opts.OnGrammarFallback()
		return f.decode(ctx, ids, limit, state, opts, yield)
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

// A backend without a native grammar sampler runs the same GBNF through the
// in-house Go masker.
func TestMaskerWithoutNativeGrammar(t *testing.T) {
	m, _ := toolModel(t, parisCall)
	tools := toolDefs(t, `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"mode":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["city"]}}}]`)
	m.Decode = func(_ context.Context, _ []int, limit int, _ cache.State, opts generation.Sampling, yield func(sampling.Result) error) (int, error) {
		if opts.Grammar != "" || opts.LogitProcessor == nil {
			t.Fatalf("the Go masker was not installed: grammar=%q", opts.Grammar)
		}
		for i := 0; i < len(parisCall) && i < limit; i++ {
			if err := yield(sampling.Result{ID: int(parisCall[i])}); err != nil {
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

// Without a native sampler the schema subset is the same: a keyword outside
// it is a client error, not a silent fallback to prompt parsing.
func TestMaskerRejectsUnsupportedSchema(t *testing.T) {
	m, _ := toolModel(t, parisCall)
	tools := toolDefs(t, `[{"type":"function","function":{"name":"pick","parameters":{"type":"object","properties":{"x":{"allOf":[{"type":"string"}]}}}}}]`)
	_, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "pick"}},
		contracts.ChatOptions{Tools: tools, ToolChoice: json.RawMessage(`"required"`), MaxTokens: 32}, nil)
	if err == nil || !strings.Contains(err.Error(), "allOf") {
		t.Fatalf("error %v does not name allOf", err)
	}
}

// The Go masker must admit the spacing models write. Qwen2.5 spells a call
// {"name": "f", "arguments": {...}}; a compact-only grammar masks the space
// after every separator, so a decoder that prefers the trained spelling
// derails at the first ':' and never closes the call (the MLX regression of
// TestEngineToolCallQwen after workstream F). The fake decoder applies the
// processor to real logits and takes the argmax, as mlxgo does.
func TestMaskerAdmitsTrainedSpacing(t *testing.T) {
	const spaced = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>"
	for _, script := range []string{spaced, parisDays} {
		m, _ := toolModel(t, "")
		m.Decode = func(_ context.Context, _ []int, limit int, _ cache.State, opts generation.Sampling, yield func(sampling.Result) error) (int, error) {
			if opts.LogitProcessor == nil {
				t.Fatal("the Go masker was not installed")
			}
			var generated []int
			for len(generated) < limit {
				logits := make([]float32, m.VocabSize)
				want := endOfTurn
				if len(generated) < len(script) {
					want = int(script[len(generated)])
				}
				logits[want] = 10
				opts.LogitProcessor(generated, logits)
				id := 0
				for i, v := range logits {
					if v > logits[id] {
						id = i
					}
				}
				if slices.Contains(opts.StopIDs, id) {
					break
				}
				if err := yield(sampling.Result{ID: id}); err != nil {
					return 0, err
				}
				generated = append(generated, id)
			}
			return 0, nil
		}
		res, err := m.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "weather?"}},
			contracts.ChatOptions{Tools: toolDefs(t, weatherDays), ToolChoice: json.RawMessage(`"required"`), MaxTokens: 160}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if res.FinishReason != "tool_calls" || len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "get_weather" ||
			!strings.Contains(res.ToolCalls[0].Function.Arguments, "Paris") {
			t.Fatalf("%q: %+v", script, res)
		}
	}
}
