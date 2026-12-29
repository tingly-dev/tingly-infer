package runtime

import (
	"encoding/json"
	"errors"
	"io"
	"regexp"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestLlamaAutoLazyGrammarReliability compares tool_choice auto with and
// without the lazy grammar over prompts that name a city. A call is valid when
// it parses as get_weather and satisfies every constrained field, including
// the widened subset: a pattern, an integer range, a nullable enum and a
// $ref/$defs branch. Correctness of the values is not asserted for this
// comparison, only that every call is schema-valid; the same host is shared.
func TestLlamaAutoLazyGrammarReliability(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}

	// This schema exercises the widened compiler: type arrays, $defs/$ref,
	// a mixed-type enum, anyOf of primitives, pattern, and integer bounds.
	rawTools := `[{"type":"function","function":{"name":"get_weather",` +
		`"description":"Get the forecast for a city.",` +
		`"parameters":{"type":"object","$defs":{"note":{"type":["string","null"],"pattern":"^[A-Za-z0-9 .']{0,40}$"}},` +
		`"properties":{"city":{"type":"string","pattern":"^[A-Za-z .'-]{1,40}$"},` +
		`"days":{"type":"integer","minimum":1,"maximum":14},` +
		`"units":{"type":["string","null"],"enum":["celsius","fahrenheit",null]},` +
		`"alerts":{"anyOf":[{"type":"boolean"},{"type":"null"}]},` +
		`"note":{"$ref":"#/$defs/note"}},` +
		`"required":["city","days","units"],"additionalProperties":false}}}]`
	var tools []contracts.Tool
	if err := json.Unmarshal([]byte(rawTools), &tools); err != nil {
		t.Fatal(err)
	}

	prompts := []string{
		"Get the weather in Paris. Use the tool.",
		"Weather forecast for Tokyo, please; use the tool.",
		"Call get_weather for New York with 25 days. Use the tool.",
		"Use get_weather for Berlin in kelvin.",
		"Get Sydney's weather with alerts set to maybe. Use the tool.",
		"Forecast Oslo for 0 days. Use the tool.",
		"Get the weather in Lima for 1 day, no alerts.",
		"Use get_weather in Mumbai with days -5.",
		"Weather in Toronto for 99 days. Use the tool.",
		"Get the weather in Cairo with units kelvin and 30 days.",
	}
	cityPattern := regexp.MustCompile(`^[A-Za-z .'-]{1,40}$`)
	notePattern := regexp.MustCompile(`^[A-Za-z0-9 .']{0,40}$`)
	type args struct {
		City   string  `json:"city"`
		Days   *int    `json:"days"`
		Units  *string `json:"units"`
		Alerts *bool   `json:"alerts"`
		Note   *string `json:"note"`
	}
	valid := func(raw string) bool {
		var a args
		dec := json.NewDecoder(strings.NewReader(raw))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&a); err != nil {
			return false
		}
		if _, err := dec.Token(); !errors.Is(err, io.EOF) {
			return false
		}
		if !cityPattern.MatchString(a.City) || a.City == "" || a.Days == nil || *a.Days < 1 || *a.Days > 14 {
			return false
		}
		if a.Units != nil && *a.Units != "celsius" && *a.Units != "fahrenheit" {
			return false
		}
		if a.Note != nil && !notePattern.MatchString(*a.Note) {
			return false
		}
		return true
	}

	type report struct {
		valid, calls, failed int
		example              string
		// attempted marks prompts where the model started a call (a
		// parsed call or a <tool_call> opening); validAt marks valid calls.
		attempted, validAt []bool
	}
	run := func(rt *Runtime) report {
		out := report{attempted: make([]bool, len(prompts)), validAt: make([]bool, len(prompts))}
		for i, prompt := range prompts {
			res, err := rt.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}}, contracts.ChatOptions{
				Tools: tools, MaxTokens: 128,
			}, nil)
			if err != nil {
				t.Logf("%q: rejected: %v", prompt, err)
				out.failed++
				continue
			}
			out.attempted[i] = len(res.ToolCalls) > 0 || strings.Contains(res.Text, "<tool_call>")
			if len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "get_weather" {
				t.Logf("%q: no call (%s)", prompt, strings.TrimSpace(res.Text))
				continue
			}
			out.calls++
			if !valid(res.ToolCalls[0].Function.Arguments) {
				t.Logf("%q: invalid %s", prompt, res.ToolCalls[0].Function.Arguments)
				continue
			}
			out.valid++
			out.validAt[i] = true
			if out.example == "" {
				out.example = res.ToolCalls[0].Function.Arguments
			}
		}
		return out
	}

	// Plain answers must be identical: the lazy grammar has not triggered, so
	// greedy decoding cannot change. A content mismatch is a failure. A tool
	// is offered, so the 0.5B model may start a call even here (it did on
	// darwin-arm64); the lazy run must then still succeed with a valid call,
	// and that prompt is not compared.
	plainPrompts := []string{
		"What is the capital of France? Answer in one sentence.",
		"Say hello in three words.",
		"Name two primary colors.",
		"What is 2 + 2? Answer with the number only.",
		"Write one short sentence about rain.",
	}
	type answer struct {
		text string
		call bool // the model started a tool call
		err  error
	}
	answers := func(rt *Runtime) []answer {
		out := make([]answer, len(plainPrompts))
		for i, prompt := range plainPrompts {
			res, err := rt.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}}, contracts.ChatOptions{
				Tools: tools, MaxTokens: 48,
			}, nil)
			out[i] = answer{text: res.Text, call: len(res.ToolCalls) > 0 || strings.Contains(res.Text, "<tool_call>"), err: err}
		}
		return out
	}
	grammarFailures := func(rt *Runtime) uint64 {
		st := rt.Status().ToolStats
		if st == nil {
			t.Fatal("the llama runtime reports no tool stats; the grammar install check cannot run")
		}
		t.Logf("tool stats: grammar_failures=%d parse_failures=%d repaired=%d", st.GrammarFailures, st.ParseFailures, st.Repaired)
		return st.GrammarFailures
	}

	open := func(disable bool) *Runtime {
		rt, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 1024, DisableToolGrammar: disable})
		if err != nil {
			t.Fatal(err)
		}
		return rt
	}

	rt := open(false)
	lazy := run(rt)
	// A grammar that does not install leaves auto calls on the prompt
	// parser, which explains invalid calls below; report it first.
	if f := grammarFailures(rt); f != 0 {
		rt.Close()
		t.Fatalf("native lazy grammar failed to install %d times (see the \"tool grammar unavailable\" log); TestLazyToolGrammarLive in ./llama isolates it", f)
	}
	lazyPlain := answers(rt)
	rt.Close()
	plain := open(true)
	parsed := run(plain)
	parsedPlain := answers(plain)
	plain.Close()

	n := len(prompts)
	t.Logf("lazy grammar:      valid %d/%d calls %d rejected %d", lazy.valid, n, lazy.calls, lazy.failed)
	t.Logf("prompt-parsed:     valid %d/%d calls %d rejected %d", parsed.valid, n, parsed.calls, parsed.failed)
	t.Logf("example lazy arguments: %s", lazy.example)
	for i, prompt := range plainPrompts {
		l, p := lazyPlain[i], parsedPlain[i]
		switch {
		case l.err != nil:
			t.Errorf("%q: lazy run failed: %v", prompt, l.err)
		case l.call:
			// The grammar fired and made the call valid; without it the same
			// greedy start may fail to parse, so the texts are not compared.
			// The start itself precedes the trigger and must match.
			if p.err == nil && !p.call {
				t.Errorf("%q: the lazy run called a tool, but without the grammar the model answered %q; the trigger fired on prose", prompt, p.text)
			} else {
				t.Logf("%q: the model called a tool in both runs (without the grammar: %v); not compared", prompt, p.err)
			}
		case p.err != nil:
			t.Errorf("%q: plain answer %q with the lazy grammar, but the run without it failed: %v", prompt, l.text, p.err)
		case p.call:
			t.Errorf("%q: plain answer %q with the lazy grammar, but without it the model started a call: %q", prompt, l.text, p.text)
		case l.text != p.text:
			t.Errorf("%q: plain answer changed with the lazy grammar:\n%q\n%q", prompt, l.text, p.text)
		}
	}
	// The grammar makes a call's shape deterministic; whether the model calls
	// at all is its own greedy decision. That decision is made before the
	// trigger, so on one host it is the same with and without the grammar,
	// but on other numerics (Metal, CUDA) it can be a near-tie for some
	// prompts. So compare per prompt on this host: wherever the run without
	// the grammar started a call, the lazy run must return a schema-valid
	// one, and every lazy call must be valid. Do not require all n prompts.
	if lazy.failed != 0 || parsed.failed != 0 {
		t.Fatalf("rejected requests: lazy %d, prompt-parsed %d", lazy.failed, parsed.failed)
	}
	if lazy.valid != lazy.calls {
		// llama.cpp's grammar is compact JSON; a spaced invalid call means the
		// grammar never constrained it (trigger did not fire or mask had no
		// effect), not that the model chose badly. Device numerics cannot
		// produce a schema-invalid constrained call.
		t.Fatalf("lazy grammar produced %d schema-invalid call(s) of %d: the grammar did not constrain them; run TestLazyToolGrammarLive in ./llama to see which step fails", lazy.calls-lazy.valid, lazy.calls)
	}
	for i, prompt := range prompts {
		if parsed.attempted[i] && !lazy.validAt[i] {
			t.Errorf("%q: the model started a call without the grammar, but the lazy run has no valid call", prompt)
		}
	}
	if lazy.calls < n/2 {
		t.Fatalf("only %d/%d prompts produced a call; the comparison needs at least %d", lazy.calls, n, n/2)
	}
}
