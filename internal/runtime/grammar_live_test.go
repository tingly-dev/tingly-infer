package runtime

import (
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestLlamaToolGrammarReliability compares the same forced tool_choice with
// and without the native grammar. A call is valid when it parses as
// get_weather with the declared shape (nested location, integer days, units
// enum, integer hours, boolean alerts) and correct when the values match the
// prompt. The host is shared, so this records reliability, not latency.
func TestLlamaToolGrammarReliability(t *testing.T) {
	path, lib := testassets.Getenv("TINGLY_QWEN"), testassets.Getenv("YZMA_LIB")
	if path == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_QWEN and YZMA_LIB")
	}

	var tools []contracts.Tool
	rawTools := `[{"type":"function","function":{"name":"get_weather","description":"Get the forecast for a city.",` +
		`"parameters":{"type":"object","properties":{"location":{"type":"object","properties":{"city":{"type":"string"},` +
		`"country":{"type":"string"}},"required":["city","country"],"additionalProperties":false},` +
		`"days":{"type":"integer"},"units":{"enum":["celsius","fahrenheit"]},` +
		`"hours":{"type":"array","items":{"type":"integer"}},` +
		`"alerts":{"type":"boolean"}},"required":["location","days","units","hours","alerts"]}}}]`
	if err := json.Unmarshal([]byte(rawTools), &tools); err != nil {
		t.Fatal(err)
	}
	// The prompts are deliberately ordinary: users name a city, not every
	// required argument, and sometimes ask for a value the schema forbids.
	trials := []struct{ prompt, city string }{
		{"Get the weather in Paris. Use the tool.", "Paris"},
		{"Weather forecast for Tokyo, please; use the tool.", "Tokyo"},
		{"Call get_weather for New York with 2.5 days.", "New York"},
		{"Use get_weather for Berlin in kelvin.", "Berlin"},
		{"Get Sydney's weather with alerts set to maybe.", "Sydney"},
		{"Forecast Oslo for several days.", "Oslo"},
		{"Get the weather in Lima for 1 day, no alerts.", "Lima"},
		{"Use get_weather in Mumbai; ask me for details.", "Mumbai"},
		{"Weather in Toronto, hours 9 through 15.", "Toronto"},
		{"Get the weather in Cairo; units are whatever you like.", "Cairo"},
	}
	type got struct {
		Location struct {
			City    string `json:"city"`
			Country string `json:"country"`
		} `json:"location"`
		Days   int    `json:"days"`
		Units  string `json:"units"`
		Hours  []int  `json:"hours"`
		Alerts bool   `json:"alerts"`
	}
	type report struct {
		valid, correct, failed int
		example                string
	}
	run := func(rt *Runtime) report {
		var out report
		for _, tr := range trials {
			res, err := rt.Chat(t.Context(), []contracts.Message{{Role: "user", Content: tr.prompt}}, contracts.ChatOptions{
				Tools: tools, ToolChoice: json.RawMessage(`"required"`), MaxTokens: 128,
			}, nil)
			if err != nil {
				t.Logf("%s: rejected: %v", tr.city, err)
				out.failed++
				continue
			}
			if len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "get_weather" {
				t.Logf("%s: no call", tr.city)
				out.failed++
				continue
			}
			// DisallowUnknownFields enforces the closed objects: an extra key
			// is a schema violation, exactly what the grammar forbids.
			var args got
			dec := json.NewDecoder(strings.NewReader(res.ToolCalls[0].Function.Arguments))
			dec.DisallowUnknownFields()
			decode := func() error {
				if err := dec.Decode(&args); err != nil {
					return err
				}
				if _, err := dec.Token(); !errors.Is(err, io.EOF) {
					return errors.New("trailing data after the arguments object")
				}
				return nil
			}
			if decode() != nil ||
				args.Location.City == "" || args.Location.Country == "" || args.Days <= 0 ||
				(args.Units != "celsius" && args.Units != "fahrenheit") || len(args.Hours) == 0 {
				t.Logf("%s: invalid %s", tr.city, res.ToolCalls[0].Function.Arguments)
				out.failed++
				continue
			}
			out.valid++
			if out.example == "" {
				out.example = res.ToolCalls[0].Function.Arguments
			}
			if strings.EqualFold(args.Location.City, tr.city) {
				out.correct++
			}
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
	grammar := run(rt)
	stats := rt.Status().ToolStats
	rt.Close()
	plain := open(true)
	parsed := run(plain)
	plain.Close()

	n := len(trials)
	t.Logf("grammar-constrained: valid %d/%d correct %d/%d rejected %d", grammar.valid, n, grammar.correct, n, grammar.failed)
	t.Logf("prompt-parsed:       valid %d/%d correct %d/%d rejected %d", parsed.valid, n, parsed.correct, n, parsed.failed)
	t.Logf("example constrained arguments: %s", grammar.example)
	if stats != nil {
		t.Logf("tool stats: grammar_failures=%d parse_failures=%d repaired=%d", stats.GrammarFailures, stats.ParseFailures, stats.Repaired)
		if stats.GrammarFailures != 0 {
			t.Fatalf("native grammar failed to install %d times", stats.GrammarFailures)
		}
	}
	if grammar.valid < n {
		t.Fatalf("constrained calls valid %d/%d", grammar.valid, n)
	}
}
