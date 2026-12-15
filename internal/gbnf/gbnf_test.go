package gbnf

import (
	"encoding/json"
	"strings"
	"testing"
)

const weather = `{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}`

func grammar(t *testing.T, prefix, suffix, key string, array, multiple bool, tools ...Tool) string {
	t.Helper()
	g, err := ToolCalls(prefix, suffix, key, array, multiple, tools)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestToolCallsChatML(t *testing.T) {
	g := grammar(t, "<tool_call>\n", "\n</tool_call>", "arguments", false, false,
		Tool{Name: "get_weather", Parameters: json.RawMessage(weather)})
	for _, want := range []string{
		"root ::= call",
		`"<tool_call>\n"`,
		`"\"get_weather\""`,
		`"\"city\""`,
		`"\"days\""`,
		`jsonint`,
		`jsonstr`,
	} {
		if !strings.Contains(g, want) {
			t.Fatalf("grammar lacks %q:\n%s", want, g)
		}
	}
	if strings.Contains(g, `"\n" call`) {
		t.Fatalf("single-call grammar repeats:\n%s", g)
	}
}

func TestToolCallsMultiple(t *testing.T) {
	g := grammar(t, "<tool_call>\n", "\n</tool_call>", "arguments", false, true,
		Tool{Name: "get_weather", Parameters: json.RawMessage(weather)})
	if !(strings.Contains(g, `("\n" `) && strings.Contains(g, `)*`)) {
		t.Fatalf("grammar does not repeat calls:\n%s", g)
	}
}

func TestToolCallsMistralArray(t *testing.T) {
	g := grammar(t, "[TOOL_CALLS] ", "", "arguments", true, true,
		Tool{Name: "a", Parameters: json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`)},
		Tool{Name: "b", Parameters: json.RawMessage(`{"type":"object","properties":{"x":{"type":"boolean"}},"required":["x"]}`)})
	for _, want := range []string{`"["`, `("," `, `\"a\"`, `\"b\"`, `jsonbool`, `\"x\"`} {
		if !strings.Contains(g, want) {
			t.Fatalf("grammar lacks %q:\n%s", want, g)
		}
	}
}

func TestOptionalPropertyIsSkippable(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false,
		Tool{Name: "t", Parameters: json.RawMessage(weather)})
	// days is optional, so its position has an alternative that skips it.
	var optional bool
	for _, line := range strings.Split(g, "\n") {
		if strings.Contains(line, `"\"days\""`) && strings.Contains(line, " | ") {
			optional = true
		}
	}
	if !optional {
		t.Fatalf("optional property is not skippable:\n%s", g)
	}
	for _, line := range strings.Split(g, "\n") {
		if strings.Contains(line, `"\"city\""`) && strings.Contains(line, " | ") {
			t.Fatalf("required property is skippable:\n%s", line)
		}
	}
}

func TestEnumValues(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false,
		Tool{Name: "t", Parameters: json.RawMessage(`{"type":"object","properties":{"units":{"type":"string","enum":["celsius","fahrenheit"]},"n":{"type":"integer","enum":[1,2]}},"required":["units","n"]}`)})
	for _, want := range []string{`"\"celsius\""`, `"\"fahrenheit\""`, `"1" | "2"`} {
		if !strings.Contains(g, want) {
			t.Fatalf("grammar lacks %q:\n%s", want, g)
		}
	}
}

func TestEscapedEnumValue(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false,
		Tool{Name: "t", Parameters: json.RawMessage(`{"type":"object","properties":{"q":{"enum":["a\"b\\c"]}},"required":["q"]}`)})
	if !strings.Contains(g, `"\"a\\\"b\\\\c\""`) {
		t.Fatalf("escaped enum literal missing:\n%s", g)
	}
}

func TestUnsupportedSchemas(t *testing.T) {
	for _, tc := range []struct {
		name   string
		schema string
		want   string
	}{
		{"anyOf", `{"type":"object","properties":{"x":{"anyOf":[{"type":"string"},{"type":"number"}]}}}`, "anyOf"},
		{"oneOf", `{"type":"object","properties":{"x":{"oneOf":[{"type":"string"}]}}}`, "oneOf"},
		{"allOf", `{"type":"object","properties":{"x":{"allOf":[{"type":"string"}]}}}`, "allOf"},
		{"$ref", `{"type":"object","properties":{"x":{"$ref":"#/$defs/x"}}}`, "$ref"},
		{"pattern", `{"type":"object","properties":{"x":{"type":"string","pattern":"^a$"}}}`, "pattern"},
		{"minLength", `{"type":"object","properties":{"x":{"type":"string","minLength":1}}}`, "minLength"},
		{"format", `{"type":"object","properties":{"x":{"type":"string","format":"email"}}}`, "format"},
		{"minimum", `{"type":"object","properties":{"x":{"type":"number","minimum":0}}}`, "minimum"},
		{"additionalProperties true", `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":true}`, "additionalProperties"},
		{"additionalProperties schema", `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":{"type":"string"}}`, "additionalProperties"},
		{"additionalProperties null", `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":null}`, "additionalProperties"},
		{"type array", `{"type":"object","properties":{"x":{"type":["string","null"]}}}`, `"type"`},
		{"no type", `{"type":"object","properties":{"x":{}}}`, `"type"`},
		{"bad type", `{"type":"object","properties":{"x":{"type":"date"}}}`, `"date"`},
		{"items missing", `{"type":"object","properties":{"x":{"type":"array"}}}`, "items"},
		{"array bounds", `{"type":"object","properties":{"x":{"type":"array","items":{"type":"string"},"minItems":1}}}`, "minItems"},
		{"enum object", `{"type":"object","properties":{"x":{"enum":[{"a":1}]}}}`, "enum"},
		{"required unknown", `{"type":"object","properties":{"x":{"type":"string"}},"required":["y"]}`, "required"},
		{"nested unsupported", `{"type":"object","properties":{"x":{"type":"object","properties":{"y":{"type":"string","pattern":"z"}}}}}`, "pattern"},
		{"free nested object", `{"type":"object","properties":{"options":{"type":"object"}},"required":["options"]}`, "additionalProperties"},
		{"enum type mismatch", `{"type":"object","properties":{"mode":{"type":"string","enum":["fast",1]}},"required":["mode"]}`, "enum"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ToolCalls("", "", "parameters", false, false, []Tool{{Name: "t", Parameters: json.RawMessage(tc.schema)}})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %v does not name %q", err, tc.want)
			}
		})
	}
}

func TestTypelessParametersAreObjects(t *testing.T) {
	for _, params := range []string{
		`{"properties":{"x":{"type":"string"}},"required":["x"]}`,
		`{"description":"takes no arguments"}`,
	} {
		g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(params)})
		if !strings.Contains(g, `"{"`) {
			t.Fatalf("no object rule for %q:\n%s", params, g)
		}
	}
	// A document that describes another shape keeps that shape and is refused.
	if _, err := ToolCalls("", "", "parameters", false, false, []Tool{{Name: "t", Parameters: json.RawMessage(`{"enum":["a"]}`)}}); err == nil || !strings.Contains(err.Error(), "object") {
		t.Fatalf("enum parameters accepted: %v", err)
	}
}

func TestIntegralEnumValue(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false,
		Tool{Name: "t", Parameters: json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer","enum":[1.0]}},"required":["n"]}`)})
	if !strings.Contains(g, `"1.0"`) {
		t.Fatalf("integer enum literal missing:\n%s", g)
	}
}

func TestToolNameEscaped(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false,
		Tool{Name: `wea"ther`, Parameters: json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`)})
	if !strings.Contains(g, `"\"wea\\\"ther\""`) {
		t.Fatalf("tool name not escaped:\n%s", g)
	}
}

func TestEmptyArguments(t *testing.T) {
	for _, params := range []string{"", `{"type":"object"}`, `{"type":"object","properties":{}}`} {
		g := grammar(t, "", "", "parameters", false, false, Tool{Name: "ping", Parameters: json.RawMessage(params)})
		if !strings.Contains(g, `"{" "}"`) {
			t.Fatalf("empty argument object missing for %q:\n%s", params, g)
		}
	}
}

func TestInvalidCalls(t *testing.T) {
	for _, tc := range []struct {
		name    string
		prefix  string
		key     string
		array   bool
		repeat  bool
		tools   []Tool
		wantErr string
	}{
		{"no tools", "", "parameters", false, false, nil, "no tools"},
		{"empty key", "", "", false, false, []Tool{{Name: "a"}}, "arguments key"},
		{"reserved key", "", "name", false, false, []Tool{{Name: "a"}}, "name"},
		{"repeat without wrapper", "", "parameters", false, true, []Tool{{Name: "a"}}, "wrapping"},
		{"empty name", "", "parameters", false, false, []Tool{{Name: ""}}, "empty tool name"},
		{"non-object parameters", "", "parameters", false, false, []Tool{{Name: "a", Parameters: json.RawMessage(`{"type":"string"}`)}}, "object"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ToolCalls(tc.prefix, "", tc.key, tc.array, tc.repeat, tc.tools)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %v does not contain %q", err, tc.wantErr)
			}
		})
	}
}
