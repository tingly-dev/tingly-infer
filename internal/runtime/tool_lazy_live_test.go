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
	}
	run := func(rt *Runtime) report {
		var out report
		for _, prompt := range prompts {
			res, err := rt.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}}, contracts.ChatOptions{
				Tools: tools, MaxTokens: 128,
			}, nil)
			if err != nil {
				t.Logf("%q: rejected: %v", prompt, err)
				out.failed++
				continue
			}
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
			if out.example == "" {
				out.example = res.ToolCalls[0].Function.Arguments
			}
		}
		return out
	}

	// Plain answers must be identical: the lazy grammar has not triggered, so
	// greedy decoding cannot change. A content mismatch is a failure.
	plainPrompts := []string{
		"What is the capital of France? Answer in one sentence.",
		"Say hello in three words.",
		"Name two primary colors.",
		"What is 2 + 2? Answer with the number only.",
		"Write one short sentence about rain.",
	}
	answers := func(rt *Runtime) []string {
		out := make([]string, len(plainPrompts))
		for i, prompt := range plainPrompts {
			res, err := rt.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}}, contracts.ChatOptions{
				Tools: tools, MaxTokens: 48,
			}, nil)
			if err != nil {
				t.Fatalf("%q: %v", prompt, err)
			}
			out[i] = res.Text
		}
		return out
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
	stats := rt.Status().ToolStats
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
	for i := range plainPrompts {
		if lazyPlain[i] != parsedPlain[i] {
			t.Fatalf("plain answer %d changed with the lazy grammar:\n%q\n%q", i, lazyPlain[i], parsedPlain[i])
		}
	}
	if stats != nil {
		t.Logf("tool stats: grammar_failures=%d parse_failures=%d repaired=%d", stats.GrammarFailures, stats.ParseFailures, stats.Repaired)
		if stats.GrammarFailures != 0 {
			t.Fatalf("native lazy grammar failed to install %d times", stats.GrammarFailures)
		}
	}
	// The grammar makes a call's shape deterministic; whether the model calls
	// at all is its own greedy decision, made before the trigger and so the
	// same with and without the grammar on one host, but a near-tie for some
	// prompts on other numerics (Metal, CUDA). So require every lazy call to
	// be schema-valid, no call the prompt parser found to be lost, and enough
	// calls for the comparison to mean something; do not require all n.
	if lazy.failed != 0 {
		t.Fatalf("lazy grammar rejected %d request(s)", lazy.failed)
	}
	if lazy.valid != lazy.calls {
		t.Fatalf("lazy grammar produced %d schema-invalid call(s) of %d", lazy.calls-lazy.valid, lazy.calls)
	}
	if lazy.calls < parsed.calls {
		t.Fatalf("lazy grammar lost calls: %d, prompt-parsed %d", lazy.calls, parsed.calls)
	}
	if lazy.calls < n/2 {
		t.Fatalf("only %d/%d prompts produced a call; the comparison needs at least %d", lazy.calls, n, n/2)
	}
}
