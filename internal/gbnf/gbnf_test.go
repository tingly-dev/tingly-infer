package gbnf

import (
	"encoding/json"
	"strconv"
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

// localRules returns only the rules this compiler generated with one of the
// prefixes, so an assertion cannot be satisfied by the shared JSON rules.
func localRules(g string, prefixes ...string) string {
	var b strings.Builder
	for _, line := range strings.Split(g, "\n") {
		for _, prefix := range prefixes {
			if strings.HasPrefix(line, prefix) {
				b.WriteString(line)
				b.WriteByte('\n')
				break
			}
		}
	}
	return b.String()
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
		{"oneOf overlapping", `{"type":"object","properties":{"x":{"oneOf":[{"type":"string"},{"type":"string","pattern":"^a$"}]}}}`, "oneOf"},
		{"oneOf number and integer", `{"type":"object","properties":{"x":{"oneOf":[{"type":"number"},{"type":"integer"}]}}}`, "oneOf"},
		{"oneOf shared tag", `{"type":"object","properties":{"x":{"oneOf":[{"type":"object","properties":{"k":{"const":"a"}},"required":["k"]},{"type":"object","properties":{"k":{"const":"a"}},"required":["k"]}]}}}`, "oneOf"},
		{"oneOf sibling", `{"type":"object","properties":{"x":{"oneOf":[{"type":"string"}],"type":"string"}}}`, "type"},
		{"ref cycle without container", `{"type":"object","$defs":{"a":{"$ref":"#/$defs/b"},"b":{"anyOf":[{"$ref":"#/$defs/a"},{"type":"null"}]}},"properties":{"x":{"$ref":"#/$defs/a"}}}`, "cycle"},
		{"allOf", `{"type":"object","properties":{"x":{"allOf":[{"type":"string"}]}}}`, "allOf"},
		{"ref missing", `{"type":"object","properties":{"x":{"$ref":"#/$defs/x"}}}`, "$ref"},
		{"ref external", `{"type":"object","properties":{"x":{"$ref":"other.json#/$defs/x"}}}`, "$ref"},
		{"ref with sibling", `{"type":"object","$defs":{"x":{"type":"string"}},"properties":{"x":{"$ref":"#/$defs/x","minLength":1}}}`, "minLength"},
		{"unanchored pattern", `{"type":"object","properties":{"x":{"type":"string","pattern":"[a-z]+"}}}`, "pattern"},
		{"pattern backreference", `{"type":"object","properties":{"x":{"type":"string","pattern":"^(a)\\1$"}}}`, "pattern"},
		{"minLength", `{"type":"object","properties":{"x":{"type":"string","minLength":1}}}`, "minLength"},
		{"format with pattern", `{"type":"object","properties":{"x":{"type":"string","format":"email","pattern":"^a$"}}}`, "format"},
		{"format not a string", `{"type":"object","properties":{"x":{"type":"string","format":1}}}`, "format"},
		{"minimum on number", `{"type":"object","properties":{"x":{"type":"number","minimum":1}}}`, "minimum"},
		{"exclusiveMinimum draft 4", `{"type":"object","properties":{"x":{"type":"integer","minimum":0,"exclusiveMinimum":true}}}`, "exclusiveMinimum"},
		{"exclusiveMinimum on number", `{"type":"object","properties":{"x":{"type":"number","exclusiveMinimum":0}}}`, "exclusiveMinimum"},
		{"additionalProperties true", `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":true}`, "additionalProperties"},
		{"additionalProperties schema", `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":{"type":"string"}}`, "additionalProperties"},
		{"additionalProperties null", `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":null}`, "additionalProperties"},
		{"bad type array", `{"type":"object","properties":{"x":{"type":["date"]}}}`, `"date"`},
		{"empty type array", `{"type":"object","properties":{"x":{"type":[]}}}`, `"type"`},
		{"no type", `{"type":"object","properties":{"x":{}}}`, `"type"`},
		{"bad type", `{"type":"object","properties":{"x":{"type":"date"}}}`, `"date"`},
		{"items missing", `{"type":"object","properties":{"x":{"type":"array"}}}`, "items"},
		{"array bounds inverted", `{"type":"object","properties":{"x":{"type":"array","items":{"type":"string"},"minItems":3,"maxItems":2}}}`, "minItems"},
		{"array bound too large", `{"type":"object","properties":{"x":{"type":"array","items":{"type":"string"},"maxItems":5000}}}`, "maxItems"},
		{"array bound negative", `{"type":"object","properties":{"x":{"type":"array","items":{"type":"string"},"minItems":-1}}}`, "minItems"},
		{"required unknown", `{"type":"object","properties":{"x":{"type":"string"}},"required":["y"]}`, "required"},
		{"nested unsupported", `{"type":"object","properties":{"x":{"type":"object","properties":{"y":{"type":"string","maxLength":3}}}}}`, "maxLength"},
		{"free nested object", `{"type":"object","properties":{"options":{"type":"object"}},"required":["options"]}`, "additionalProperties"},
		{"enum type mismatch", `{"type":"object","properties":{"mode":{"type":"string","enum":[1,2]}},"required":["mode"]}`, "enum"},
		{"empty integer range", `{"type":"object","properties":{"x":{"type":"integer","minimum":5,"maximum":2}}}`, `"minimum"`},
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

func TestTypeArray(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
		`{"type":"object","properties":{"x":{"type":["string","null"]},"n":{"type":["integer","null"],"minimum":1,"maximum":3}},"required":["x","n"]}`)})
	unions := localRules(g, "types")
	if !strings.Contains(unions, "jsonstr | jsonnull") || strings.Count(unions, "jsonnull") < 2 {
		t.Fatalf("type unions missing:\n%s", unions)
	}
}

func TestLocalDefinitions(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
		`{"type":"object","$defs":{"unit":{"type":"string","enum":["celsius","fahrenheit"]},"loc":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}},"properties":{"unit":{"$ref":"#/$defs/unit"},"where":{"$ref":"#/definitions/loc"}},"required":["unit","where"],"definitions":{"loc":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}`)})
	for _, want := range []string{`"\"celsius\""`, `"\"fahrenheit\""`, `"\"city\""`} {
		if !strings.Contains(g, want) {
			t.Fatalf("grammar lacks %q:\n%s", want, g)
		}
	}
}

func TestTopLevelRef(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
		`{"$ref":"#/$defs/args","$defs":{"args":{"type":"object","properties":{"x":{"type":"boolean"}},"required":["x"]}}}`)})
	if !strings.Contains(g, `"\"x\""`) || !strings.Contains(g, `jsonbool`) {
		t.Fatalf("top-level ref not resolved:\n%s", g)
	}
}

func TestRefCycle(t *testing.T) {
	_, err := ToolCalls("", "", "parameters", false, false, []Tool{{Name: "t", Parameters: json.RawMessage(
		`{"type":"object","$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"properties":{"x":{"$ref":"#/$defs/a"}}}`)}})
	if err == nil || !strings.Contains(err.Error(), "$ref") {
		t.Fatalf("error %v does not name $ref", err)
	}
}

func TestMixedEnumWithTypeArray(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
		`{"type":"object","properties":{"v":{"type":["string","integer","null"],"enum":["auto",1,null]}},"required":["v"]}`)})
	for _, want := range []string{`"\"auto\""`, `"1"`, `"null"`} {
		if !strings.Contains(g, want) {
			t.Fatalf("grammar lacks %q:\n%s", want, g)
		}
	}
}

func TestAnyOfPrimitives(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
		`{"type":"object","properties":{"v":{"anyOf":[{"type":"string"},{"type":"integer","minimum":0,"maximum":7},{"type":"null"}]}},"required":["v"]}`)})
	unions := localRules(g, "anyOfs")
	if !strings.Contains(unions, "jsonstr |") || !strings.Contains(unions, "jsonnull") {
		t.Fatalf("anyOf union missing primitives:\n%s", unions)
	}
}

func TestIntegerRange(t *testing.T) {
	for _, tc := range []struct {
		name   string
		bounds string
		want   []string
	}{
		{"small", `"minimum":1,"maximum":5`, []string{`[2-4]`, `"1"`, `"5"`}},
		{"crosses zero", `"minimum":-2,"maximum":2`, []string{`"-"`, `"0"`, `"2"`}},
		{"lower only", `"minimum":100`, []string{`{3,}`}},
		{"upper only", `"maximum":9`, []string{`"0"`, `[1-9]`}},
		{"single", `"minimum":7,"maximum":7`, []string{`"7"`}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
				`{"type":"object","properties":{"n":{"type":"integer",` + tc.bounds + `}},"required":["n"]}`)})
			for _, want := range tc.want {
				if !strings.Contains(g, want) {
					t.Fatalf("grammar lacks %q for %s:\n%s", want, tc.bounds, g)
				}
			}
		})
	}
}

func TestPatternClasses(t *testing.T) {
	for _, tc := range []struct {
		name, pattern string
		want          []string
	}{
		{"slug", `^[a-zA-Z0-9_-]+$`, []string{`[\-0-9A-Z_a-z]`}},
		{"digits", `^\d{4}-\d{2}-\d{2}$`, []string{`[0-9]{4}`, `"-"`}},
		{"non-space", `^\S+$`, []string{`[^`, ` `}},
		{"group", `^[a-z]+(\.[a-z]+)*$`, []string{`[.]`, `[a-z]+`}},
		{"alternation", `^(cat|dog)$`, []string{`"c" "a" "t"`, `"d" "o" "g"`}},
		{"one char any", `^.$`, []string{`[^`}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
				`{"type":"object","properties":{"s":{"type":"string","pattern":` + strconv.Quote(tc.pattern) + `}},"required":["s"]}`)})
			for _, want := range tc.want {
				if !strings.Contains(g, want) {
					t.Fatalf("grammar lacks %q for %s:\n%s", want, tc.pattern, g)
				}
			}
		})
	}
}

func TestPatternRefusesUnsafeClass(t *testing.T) {
	_, err := ToolCalls("", "", "parameters", false, false, []Tool{{Name: "t", Parameters: json.RawMessage(
		`{"type":"object","properties":{"s":{"type":"string","pattern":"^[\u0001-\u001f]$"}}}`)}})
	if err == nil || !strings.Contains(err.Error(), "pattern") {
		t.Fatalf("error %v does not name pattern", err)
	}
}

// Hand-written samples of the shapes the current OpenAI and Anthropic SDKs
// generate for function parameters: closed objects, nullable primitives as
// type arrays, bounded integers, and local definitions.
func TestGeneratedSDKSchemas(t *testing.T) {
	for _, tc := range []struct {
		name, schema string
		want         []string
	}{
		{"openai strict function", `{
  "type":"object",
  "properties":{
    "query":{"type":"string","description":"Search query"},
    "limit":{"type":"integer","minimum":1,"maximum":20,"default":10},
    "sort":{"type":["string","null"],"enum":["relevance","date",null]},
    "tags":{"type":"array","items":{"type":"string","pattern":"^[a-z0-9_-]{1,32}$"}}
  },
  "required":["query"],
  "additionalProperties":false
}`, []string{`"\"query\""`, `"\"limit\""`, `"\"sort\""`, `[\-0-9_a-z]{1,32}`}},
		{"anthropic input_schema", `{
  "type":"object",
  "properties":{
    "path":{"type":"string","pattern":"^[A-Za-z0-9_./-]{1,200}$"},
    "recursive":{"type":["boolean","null"]},
    "max_depth":{"type":"integer","minimum":0,"maximum":64},
    "mode":{"anyOf":[{"type":"string"},{"type":"null"}]}
  },
  "required":["path"],
  "additionalProperties":false
}`, []string{`"\"path\""`, `jsonbool`, `jsonnull`, `jsonint`}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := grammar(t, "<tool_call>\n", "\n</tool_call>", "arguments", false, true,
				Tool{Name: "sample", Parameters: json.RawMessage(tc.schema)})
			for _, want := range tc.want {
				if !strings.Contains(g, want) {
					t.Fatalf("grammar lacks %q:\n%s", want, g)
				}
			}
		})
	}
}

// A negated class must stay negated: rendering its exclusions as a positive
// class would compile the complement of the pattern.
func TestNegatedClassStaysNegated(t *testing.T) {
	for _, pattern := range []string{`^\S+$`, `^.$`, `^[^abc]+$`} {
		g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
			`{"type":"object","properties":{"s":{"type":"string","pattern":` + strconv.Quote(pattern) + `}},"required":["s"]}`)})
		local := localRules(g, "string", "re")
		if !strings.Contains(local, `[^`) {
			t.Fatalf("pattern %s rendered without a negated class:\n%s", pattern, local)
		}
	}
}

// Unsupported escapes are errors, not the literal letter they name.
func TestPatternRejectsUnknownEscapes(t *testing.T) {
	for _, pattern := range []string{`^a\nb$`, `^a\tb$`, `^\bword\b$`, `^\p{L}+$`, `^a\0b$`} {
		_, err := ToolCalls("", "", "parameters", false, false, []Tool{{Name: "t", Parameters: json.RawMessage(
			`{"type":"object","properties":{"s":{"type":"string","pattern":` + strconv.Quote(pattern) + `}}}`)}})
		if err == nil || !strings.Contains(err.Error(), "pattern") {
			t.Fatalf("pattern %s: error %v does not name pattern", pattern, err)
		}
	}
}

// A number branch cannot carry integer bounds: compiling only the integer
// branch would leave decimals unbounded.
func TestNumberBranchBoundsRejected(t *testing.T) {
	_, err := ToolCalls("", "", "parameters", false, false, []Tool{{Name: "t", Parameters: json.RawMessage(
		`{"type":"object","properties":{"n":{"type":["number","integer"],"minimum":1}}}`)}})
	if err == nil || !strings.Contains(err.Error(), "minimum") {
		t.Fatalf("error %v does not name minimum", err)
	}
}

// A tool may declare its arguments as an object inside a top-level type
// array; the arguments value itself is still an object.
func TestTopLevelTypeArray(t *testing.T) {
	g := grammar(t, "", "", "parameters", false, false, Tool{Name: "t", Parameters: json.RawMessage(
		`{"type":["object","null"],"properties":{"x":{"type":"string"}},"required":["x"]}`)})
	if !strings.Contains(g, `"\"x\""`) {
		t.Fatalf("type-array parameters not compiled:\n%s", g)
	}
}
