package eval

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func parseCheck(t *testing.T, block string) *Check {
	t.Helper()
	src := suiteYAML("  - id: c\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    checks:\n" + block + "\n")
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("parse check: %v", err)
	}
	return &suite.Cases[0].Checks[0]
}

// parseToolCheck parses a tool_call check against a case that declares a
// get_weather tool whose parameters schema is the given flow-style YAML.
func parseToolCheck(t *testing.T, params, block string) *Check {
	t.Helper()
	src := suiteYAML("  - id: c\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    options:\n      tools:\n        - type: function\n          function:\n            name: get_weather\n            parameters: " + params + "\n    checks:\n" + block + "\n")
	suite, err := Parse([]byte(src))
	if err != nil {
		t.Fatalf("parse tool check: %v", err)
	}
	return &suite.Cases[0].Checks[0]
}

func toolSample(args string) Sample {
	s := textSample("")
	s.ToolCalls = []contracts.ToolCall{toolCall("get_weather", args)}
	return s
}

func textSample(text string) Sample {
	return Sample{Text: text, FinishReason: "stop", PromptTokens: 5, CompletionTokens: 4}
}

func toolCall(name, args string) contracts.ToolCall {
	var c contracts.ToolCall
	c.ID = "call_abc"
	c.Type = "function"
	c.Function.Name = name
	c.Function.Arguments = args
	return c
}

// TestExtractJSONMalformedPatternIsBounded keeps a short repeated pattern of
// openers in model output from making extraction rescan the remaining suffix
// at every candidate (quadratic CPU).
func TestExtractJSONMalformedPatternIsBounded(t *testing.T) {
	hostile := strings.Repeat(`{"{"`, 16384) // 64 KiB
	start := time.Now()
	if _, ok := extractJSONShape(hostile, shapeObject); ok {
		t.Fatal("malformed pattern was accepted as JSON")
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("hostile extraction took %v", elapsed)
	}
	// A valid object later in prose is still found.
	if v, ok := extractJSONShape(`bad {"{" prose {"ok":1}`, shapeObject); !ok {
		t.Fatal("valid object after malformed prose was not found")
	} else if m, ok := v.(map[string]any); !ok || m["ok"] == nil {
		t.Fatalf("extracted %#v", v)
	}
}

func TestToolCallSchemaValidation(t *testing.T) {
	closed := `{type: object, properties: {city: {type: string}}, required: [city], additionalProperties: false}`
	open := `{type: object, properties: {city: {type: string}}, required: [city]}`
	nested := `{type: object, properties: {guest: {type: object, properties: {name: {type: string}}}}, required: [guest]}`
	schemaEcho := `{"city":"Paris","type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}`
	cases := []struct {
		name   string
		params string
		check  string
		args   string
		want   bool
		wantIn string
	}{
		{
			name:   "schema pass",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			args:   `{"city":"Paris"}`,
			want:   true,
		},
		{
			name:   "schema extra key fails",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			args:   `{"city":"Paris","units":"celsius"}`,
			want:   false,
			wantIn: "additional property not allowed",
		},
		{
			name:   "schema echo fails",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			args:   schemaEcho,
			want:   false,
			wantIn: "additional property not allowed",
		},
		{
			name:   "schema echo without validate_schema still subset-only",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}}`,
			args:   schemaEcho,
			want:   true,
		},
		{
			name:   "schema wrong type fails",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			args:   `{"city":7}`,
			want:   false,
			wantIn: "$.city: expected string, got integer",
		},
		{
			name:   "schema missing required fails",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true}`,
			args:   `{"units":"celsius"}`,
			want:   false,
			wantIn: `missing required property "city"`,
		},
		{
			name:   "schema still enforces args subset",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: London}, validate_schema: true}`,
			args:   `{"city":"Paris"}`,
			want:   false,
			wantIn: `argument "city" is "Paris"`,
		},
		{
			name:   "open schema allows extra key",
			params: open,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true}`,
			args:   `{"city":"Paris","units":"celsius"}`,
			want:   true,
		},
		{
			name:   "strict_args rejects extra key on open schema",
			params: open,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"city":"Paris","units":"celsius"}`,
			want:   false,
			wantIn: "$.units: undeclared argument",
		},
		{
			name:   "strict_args declares nested keys",
			params: nested,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"guest":{"name":"Li"}}`,
			want:   true,
		},
		{
			name:   "strict_args rejects nested extra key",
			params: nested,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"guest":{"name":"Li","phone":"123"}}`,
			want:   false,
			wantIn: "$.guest.phone: undeclared argument",
		},
		{
			name:   "strict_args follows allOf anyOf declarations",
			params: `{type: object, allOf: [{anyOf: [{properties: {a: {type: string}}, required: [a]}]}]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"a":"x"}`,
			want:   true,
		},
		{
			name:   "strict_args follows anyOf array items",
			params: `{type: object, properties: {items: {anyOf: [{type: array, items: {type: object, properties: {k: {type: string}}}}]}}, required: [items]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"items":[{"k":"x"}]}`,
			want:   true,
		},
		{
			name:   "strict_args rejects undeclared anyOf array item key",
			params: `{type: object, properties: {items: {anyOf: [{type: array, items: {type: object, properties: {k: {type: string}}}}]}}, required: [items]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"items":[{"k":"x","extra":1}]}`,
			want:   false,
			wantIn: "$.items[0].extra: undeclared argument",
		},
		{
			name:   "strict_args unions allOf property schemas",
			params: `{type: object, properties: {guest: {type: object, properties: {name: {type: string}}}}, allOf: [{properties: {guest: {type: object, properties: {phone: {type: string}}}}}]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"guest":{"name":"Li","phone":"123"}}`,
			want:   true,
		},
		{
			name:   "strict_args rejects extra key in merged allOf property",
			params: `{type: object, properties: {guest: {type: object, properties: {name: {type: string}}}}, allOf: [{properties: {guest: {type: object, properties: {phone: {type: string}}}}}]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"guest":{"name":"Li","phone":"123","x":1}}`,
			want:   false,
			wantIn: "$.guest.x: undeclared argument",
		},
		{
			name:   "strict_args allows unconstrained array items",
			params: `{type: object, properties: {items: {type: array}}, required: [items]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"items":[{"anything":1}]}`,
			want:   true,
		},
		{
			name:   "strict_args allows array items true schema",
			params: `{type: object, properties: {items: {type: array, items: true}}, required: [items]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"items":[{"anything":1}]}`,
			want:   true,
		},
		{
			name:   "strict_args allows boolean true property",
			params: `{type: object, properties: {payload: true}}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"payload":{"anything":1}}`,
			want:   true,
		},
		{
			name:   "strict_args allows empty schema property",
			params: `{type: object, properties: {payload: {}}}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"payload":{"anything":1}}`,
			want:   true,
		},
		{
			name:   "strict_args still enforces constrained allOf beside true",
			params: `{type: object, properties: {payload: {allOf: [true, {type: object, properties: {a: {type: string}}}]}}}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"payload":{"a":"x","b":1}}`,
			want:   false,
			wantIn: "$.payload.b: undeclared argument",
		},
		{
			name:   "strict_args allows anyOf true branch",
			params: `{type: object, properties: {payload: {anyOf: [{type: object, properties: {a: {type: string}}}, true]}}}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"payload":{"b":1}}`,
			want:   true,
		},
		{
			name:   "strict_args allows allOf true only",
			params: `{type: object, properties: {payload: {allOf: [true]}}}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"payload":{"b":1}}`,
			want:   true,
		},
		{
			name:   "strict_args allows empty properties map",
			params: `{type: object, properties: {payload: {properties: {}}}}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"payload":{"b":1}}`,
			want:   true,
		},
		{
			name:   "strict_args allows no-op bounds",
			params: `{type: object, properties: {payload: {minProperties: 0, minItems: 0, minLength: 0}}}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true, strict_args: true}`,
			args:   `{"payload":{"b":1}}`,
			want:   true,
		},
		{
			name:   "schema exact decimal bound rejects below",
			params: `{type: object, properties: {x: {type: number, minimum: 0.10000000000000000001, maximum: 1e400}}, required: [x]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true}`,
			args:   `{"x":0.100000000000000000005}`,
			want:   false,
			wantIn: "expected >=",
		},
		{
			name:   "schema exact decimal bound accepts equal and huge",
			params: `{type: object, properties: {x: {type: number, minimum: 0.10000000000000000001, maximum: 1e400}}, required: [x]}`,
			check:  `{type: tool_call, name: c, tool: get_weather, validate_schema: true}`,
			args:   `{"x":1e400}`,
			want:   true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			chk := parseToolCheck(t, tc.params, "      - "+tc.check)
			res := Evaluate(chk, []Sample{toolSample(tc.args)})
			if res.Passed != tc.want {
				t.Fatalf("passed = %v, want %v (detail %q)", res.Passed, tc.want, res.Detail)
			}
			if !tc.want && tc.wantIn != "" && !strings.Contains(res.Detail, tc.wantIn) {
				t.Fatalf("detail %q does not contain %q", res.Detail, tc.wantIn)
			}
		})
	}
}

func TestToolCallSchemaValidatesEveryMatchingCall(t *testing.T) {
	closed := `{type: object, properties: {city: {type: string}}, required: [city], additionalProperties: false}`
	open := `{type: object, properties: {city: {type: string}}, required: [city]}`
	cases := []struct {
		name   string
		params string
		check  string
		calls  []contracts.ToolCall
		want   bool
		wantIn string
	}{
		{
			name:   "valid then schema-invalid matching call fails",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			calls: []contracts.ToolCall{
				toolCall("get_weather", `{"city":"Paris"}`),
				toolCall("get_weather", `{"city":"Paris","units":"celsius"}`),
			},
			want:   false,
			wantIn: "additional property not allowed",
		},
		{
			name:   "schema-invalid then valid matching call fails",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			calls: []contracts.ToolCall{
				toolCall("get_weather", `{"city":"Paris","units":"celsius"}`),
				toolCall("get_weather", `{"city":"Paris"}`),
			},
			want:   false,
			wantIn: "additional property not allowed",
		},
		{
			name:   "valid then strict-args-invalid matching call fails",
			params: open,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true, strict_args: true}`,
			calls: []contracts.ToolCall{
				toolCall("get_weather", `{"city":"Paris"}`),
				toolCall("get_weather", `{"city":"Paris","units":"celsius"}`),
			},
			want:   false,
			wantIn: "$.units: undeclared argument",
		},
		{
			name:   "valid then malformed matching call fails with schema",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			calls: []contracts.ToolCall{
				toolCall("get_weather", `{"city":"Paris"}`),
				toolCall("get_weather", `{bad`),
			},
			want:   false,
			wantIn: "not valid JSON",
		},
		{
			name:   "all matching calls schema valid with one args match passes",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			calls: []contracts.ToolCall{
				toolCall("get_weather", `{"city":"London"}`),
				toolCall("get_weather", `{"city":"Paris"}`),
			},
			want: true,
		},
		{
			name:   "other tool invalid arguments ignored",
			params: closed,
			check:  `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}, validate_schema: true}`,
			calls: []contracts.ToolCall{
				toolCall("get_time", `{"zone":7}`),
				toolCall("get_weather", `{"city":"Paris"}`),
			},
			want: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			chk := parseToolCheck(t, tc.params, "      - "+tc.check)
			sample := textSample("")
			sample.ToolCalls = tc.calls
			res := Evaluate(chk, []Sample{sample})
			if res.Passed != tc.want {
				t.Fatalf("passed = %v, want %v (detail %q)", res.Passed, tc.want, res.Detail)
			}
			if !tc.want && tc.wantIn != "" && !strings.Contains(res.Detail, tc.wantIn) {
				t.Fatalf("detail %q does not contain %q", res.Detail, tc.wantIn)
			}
		})
	}
}

func TestToolCallSchemaValidationLoadErrors(t *testing.T) {
	cases := []struct {
		name  string
		tools string
		check string
		want  string
	}{
		{
			name:  "undeclared tool",
			tools: "",
			check: `{type: tool_call, name: c, tool: get_weather, validate_schema: true}`,
			want:  `tool "get_weather" is not declared in options.tools`,
		},
		{
			name:  "missing parameters",
			tools: "\n      tools:\n        - type: function\n          function:\n            name: get_weather",
			check: `{type: tool_call, name: c, tool: get_weather, validate_schema: true}`,
			want:  `tool "get_weather" has no parameters schema`,
		},
		{
			name:  "unsupported schema keyword",
			tools: "\n      tools:\n        - type: function\n          function:\n            name: get_weather\n            parameters: {type: object, properties: {city: {type: string, format: email}}}",
			check: `{type: tool_call, name: c, tool: get_weather, validate_schema: true}`,
			want:  `unsupported JSON Schema keyword "format"`,
		},
		{
			name:  "strict_args without validate_schema",
			tools: "\n      tools:\n        - type: function\n          function:\n            name: get_weather\n            parameters: {type: object, properties: {city: {type: string}}}",
			check: `{type: tool_call, name: c, tool: get_weather, strict_args: true}`,
			want:  "strict_args requires validate_schema: true",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			options := tc.tools
			if options == "" {
				options = " {}"
			}
			src := suiteYAML("  - id: c\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    options:" + options + "\n    checks:\n      - " + tc.check + "\n")
			_, err := Parse([]byte(src))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestEvaluateEachCheckPassAndFail(t *testing.T) {
	type tc struct {
		name    string
		check   string
		sample  Sample
		samples []Sample
		want    bool
		wantIn  string // expected substring of failure detail
	}
	chatSample := textSample("Paris")
	chatSample.ToolCalls = []contracts.ToolCall{toolCall("get_weather", `{"city":"Paris","units":"celsius"}`)}
	jsonSample := textSample(`{"answer": 42, "name": "Alice", "tags": ["a"], "nested": {"ok": true}}`)

	cases := []tc{
		// exact
		{name: "exact pass", check: `{type: exact, name: c, value: "Paris"}`, sample: textSample("  Paris\n"), want: true},
		{name: "exact fail", check: `{type: exact, name: c, value: "Paris"}`, sample: textSample("London"), want: false, wantIn: `got "London"`},
		{name: "exact insensitive pass", check: `{type: exact, name: c, value: "paris", case_sensitive: false}`, sample: textSample("PARIS"), want: true},
		{name: "exact field pass", check: `{type: exact, name: c, value: Alice, field: name}`, sample: jsonSample, want: true},
		{name: "exact field fail", check: `{type: exact, name: c, value: Bob, field: name}`, sample: jsonSample, want: false, wantIn: "got"},
		{name: "exact field missing", check: `{type: exact, name: c, value: x, field: missing}`, sample: jsonSample, want: false, wantIn: `field "missing" not found`},
		// contains
		{name: "contains pass", check: `{type: contains, name: c, value: aris}`, sample: chatSample, want: true},
		{name: "contains fail", check: `{type: contains, name: c, value: London}`, sample: chatSample, want: false, wantIn: "does not contain"},
		{name: "contains insensitive pass", check: `{type: contains, name: c, value: PARIS, case_sensitive: false}`, sample: chatSample, want: true},
		{name: "contains keeps whitespace", check: `{type: contains, name: c, value: "Paris "}`, sample: chatSample, want: false, wantIn: "does not contain"},
		{name: "contains whitespace value", check: `{type: contains, name: c, value: " "}`, sample: textSample("nospace"), want: false, wantIn: "does not contain"},
		// echo
		{name: "echo restated", check: `{type: echo, name: c, value: "2"}`, sample: textSample("The answer is **2**."), want: true},
		{name: "echo cjk", check: `{type: echo, name: c, value: "2"}`, sample: textSample("答案是２。"), want: true},
		{name: "echo not a substring of a number", check: `{type: echo, name: c, value: "2"}`, sample: textSample("12"), want: false, wantIn: "does not echo"},
		{name: "echo variants", check: `{type: echo, name: c, values: ["北京", "Beijing"]}`, sample: textSample("It is beijing!"), want: true},
		{name: "echo whole pass", check: `{type: echo, name: c, value: "hello", whole: true}`, sample: textSample(" **HELLO!** "), want: true},
		{name: "echo whole rejects restatement", check: `{type: echo, name: c, value: "paris", whole: true}`, sample: textSample("It is Paris."), want: false, wantIn: "is not"},
		{name: "echo field", check: `{type: echo, name: c, value: "alice", field: name}`, sample: jsonSample, want: true},
		// regex
		{name: "regex pass", check: `{type: regex, name: c, pattern: "^P[a-z]+$"}`, sample: chatSample, want: true},
		{name: "regex fail", check: `{type: regex, name: c, pattern: "^L"}`, sample: chatSample, want: false, wantIn: "does not match"},
		{name: "regex field pass", check: `{type: regex, name: c, pattern: "^A", field: name}`, sample: jsonSample, want: true},
		// json_schema
		{name: "schema pass whole", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: jsonSample, want: true},
		{name: "schema pass fence", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("```json\n{\"answer\": 7}\n```"), want: true},
		{name: "schema pass prose", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("Here you go: {\"answer\": 7} thanks"), want: true},
		{name: "schema fail type", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: string}}, required: [answer]}}`, sample: jsonSample, want: false, wantIn: "$.answer: expected string, got integer"},
		{name: "schema fail required", check: `{type: json_schema, name: c, schema: {type: object, required: [missing]}}`, sample: jsonSample, want: false, wantIn: `missing required property "missing"`},
		{name: "schema fail additional", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, additionalProperties: false}}`, sample: jsonSample, want: false, wantIn: "additional"},
		{name: "schema fail no json", check: `{type: json_schema, name: c, schema: {type: object}}`, sample: textSample("no json here"), want: false, wantIn: "no complete JSON"},
		{name: "schema enum pass", check: `{type: json_schema, name: c, schema: {type: object, properties: {name: {enum: [Alice, Bob]}}}}`, sample: jsonSample, want: true},
		{name: "schema enum fail", check: `{type: json_schema, name: c, schema: {type: object, properties: {name: {enum: [Bob, Carol]}}}}`, sample: jsonSample, want: false, wantIn: "is not one of"},
		{name: "schema nested fail", check: `{type: json_schema, name: c, schema: {type: object, properties: {nested: {type: object, properties: {ok: {type: string}}}}}}`, sample: jsonSample, want: false, wantIn: "$.nested.ok"},
		{name: "schema scalar whole pass", check: `{type: json_schema, name: c, schema: {type: integer, minimum: 40}}`, sample: textSample(" 42\n"), want: true},
		{name: "schema scalar trailing prose fail", check: `{type: json_schema, name: c, schema: {type: integer, minimum: 40}}`, sample: textSample("42 because the answer is 42"), want: false, wantIn: "not a single JSON value"},
		{name: "schema scalar fenced fail", check: `{type: json_schema, name: c, schema: {type: integer}}`, sample: textSample("```json\n42\n```"), want: false, wantIn: "not a single JSON value"},
		{name: "schema scalar wrong type", check: `{type: json_schema, name: c, schema: {type: integer}}`, sample: textSample("42.5"), want: false, wantIn: "expected integer"},
		{name: "schema array trailing prose fail", check: `{type: json_schema, name: c, schema: {type: array, items: {type: integer}}}`, sample: textSample("[1, 2] extra"), want: false, wantIn: "not a single JSON value"},
		{name: "schema scalar union trailing prose fail", check: `{type: json_schema, name: c, schema: {anyOf: [{type: integer}, {type: string}]}}`, sample: textSample("42 because"), want: false, wantIn: "not a single JSON value"},
		{name: "schema enum scalar trailing prose fail", check: `{type: json_schema, name: c, schema: {enum: [42, 43]}}`, sample: textSample(`42 because`), want: false, wantIn: "not a single JSON value"},
		{name: "schema scalar string trailing prose fail", check: `{type: json_schema, name: c, schema: {type: string}}`, sample: textSample(`"ok" because`), want: false, wantIn: "not a single JSON value"},
		{name: "schema scalar pass with whitespace", check: `{type: json_schema, name: c, schema: {type: string, enum: [ok]}}`, sample: textSample("\n\"ok\"\n"), want: true},
		{name: "schema object still extracts prose", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("The result is {\"answer\": 42} as requested."), want: true},
		{name: "schema object skips earlier array", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("[1, 2] {\"answer\": 42}"), want: true},
		{name: "schema object skips fenced earlier array", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("```json\n[1, 2]\n{\"answer\": 42}\n```"), want: true},
		{name: "schema object fails when only array present", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("[{\"answer\": 42}]"), want: false, wantIn: "no complete JSON object"},
		{name: "schema object fails with only non-object", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("[1, 2]"), want: false, wantIn: "no complete JSON object"},
		{name: "schema union accepts whole-document scalar", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object, required: [a]}, {type: string}]}}`, sample: textSample(`"ok"`), want: true},
		{name: "schema union fenced scalar fail", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object, required: [a]}, {type: string}]}}`, sample: textSample("```json\n\"ok\"\n```"), want: false, wantIn: "no accepted JSON value"},
		{name: "schema union fenced object pass", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object, required: [a]}, {type: string}]}}`, sample: textSample("```json\n{\"a\": 1}\n```"), want: true},
		{name: "schema array scalar union fenced array pass", check: `{type: json_schema, name: c, schema: {anyOf: [{type: array, items: {type: integer}}, {type: string}]}}`, sample: textSample("```json\n[1, 2]\n```"), want: true},
		{name: "schema array scalar union prose array pass", check: `{type: json_schema, name: c, schema: {anyOf: [{type: array, items: {type: integer}}, {type: string}]}}`, sample: textSample("Result: [1, 2]"), want: true},
		{name: "schema array scalar union fenced scalar fail", check: `{type: json_schema, name: c, schema: {anyOf: [{type: array, items: {type: integer}}, {type: string}]}}`, sample: textSample("```json\n\"ok\"\n```"), want: false, wantIn: "no accepted JSON value"},
		{name: "schema object scalar disallowed array diagnostic", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object}, {type: string}]}}`, sample: textSample("[1, 2]"), want: false, wantIn: "no accepted JSON value"},
		{name: "schema untyped properties accepts whole-document array", check: `{type: json_schema, name: c, schema: {properties: {a: {type: string}}}}`, sample: textSample(`[1, 2]`), want: true},
		{name: "schema union skips earlier array", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object, required: [a]}, {type: string}]}}`, sample: textSample(`[1, 2] {"a": 1}`), want: true},
		{name: "schema object skips fenced array then prose object", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("```json\n[1, 2]\n```\nFinal: {\"answer\": 42}"), want: true},
		{name: "schema object skips fenced scalar then prose object", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("```json\n42\n```\nFinal: {\"answer\": 42}"), want: true},
		{name: "schema object skips fenced array then fenced object", check: `{type: json_schema, name: c, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}`, sample: textSample("```json\n[1, 2]\n```\n```json\n{\"answer\": 42}\n```"), want: true},
		{name: "schema untyped scalar keyword rejects prose array", check: `{type: json_schema, name: c, schema: {minLength: 5}}`, sample: textSample("Result: [1, 2, 3]"), want: false, wantIn: "not a single JSON value"},
		{name: "schema untyped scalar keyword rejects fenced array", check: `{type: json_schema, name: c, schema: {minLength: 5}}`, sample: textSample("```json\n[1, 2, 3]\n```"), want: false, wantIn: "not a single JSON value"},
		{name: "schema untyped scalar keyword accepts whole array", check: `{type: json_schema, name: c, schema: {minLength: 5}}`, sample: textSample("[1, 2, 3]"), want: true},
		{name: "schema untyped scalar keyword accepts whole object", check: `{type: json_schema, name: c, schema: {minLength: 5}}`, sample: textSample(`{"a": 1}`), want: true},
		{name: "schema untyped array keyword rejects prose array", check: `{type: json_schema, name: c, schema: {items: {type: integer}}}`, sample: textSample("Result: [1, 2]"), want: false, wantIn: "not a single JSON value"},
		{name: "schema untyped array keyword rejects fenced array", check: `{type: json_schema, name: c, schema: {items: {type: integer}}}`, sample: textSample("```json\n[1, 2]\n```"), want: false, wantIn: "not a single JSON value"},
		{name: "schema untyped array keyword accepts whole scalar", check: `{type: json_schema, name: c, schema: {items: {type: integer}}}`, sample: textSample("42"), want: true},
		{name: "schema untyped mixed keyword rejects prose array", check: `{type: json_schema, name: c, schema: {minLength: 5, items: {type: integer}}}`, sample: textSample("Result: [1, 2]"), want: false, wantIn: "not a single JSON value"},
		{name: "schema not only rejects prose container", check: `{type: json_schema, name: c, schema: {not: {type: string}}}`, sample: textSample("Result: [1, 2]"), want: false, wantIn: "not a single JSON value"},
		{name: "schema not only accepts whole array", check: `{type: json_schema, name: c, schema: {not: {type: string}}}`, sample: textSample("[1, 2]"), want: true},
		{name: "schema union object untyped scalar keyword accepts whole array", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object}, {minLength: 5}]}}`, sample: textSample("[1, 2]"), want: true},
		{name: "schema union object untyped array keyword accepts whole scalar", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object}, {minItems: 1}]}}`, sample: textSample("42"), want: true},
		{name: "schema anyOf object allOf untyped keyword extracts prose", check: `{type: json_schema, name: c, schema: {anyOf: [{type: object}], allOf: [{minLength: 5}]}}`, sample: textSample(`Here: {"a": 1}`), want: true},
		// tool_call
		{name: "tool pass", check: `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}}`, sample: chatSample, want: true},
		{name: "tool numeric subset pass", check: `{type: tool_call, name: c, tool: get_weather, args: {city: Paris}}`, sample: func() Sample {
			s := textSample("")
			s.ToolCalls = []contracts.ToolCall{toolCall("get_weather", `{"city":"Paris","days":3}`)}
			return s
		}(), want: true},
		{name: "tool fail name", check: `{type: tool_call, name: c, tool: get_time}`, sample: chatSample, want: false, wantIn: `no tool call named "get_time"`},
		{name: "tool fail arg", check: `{type: tool_call, name: c, tool: get_weather, args: {city: London}}`, sample: chatSample, want: false, wantIn: `argument "city" is "Paris"`},
		{name: "tool fail missing arg", check: `{type: tool_call, name: c, tool: get_weather, args: {zip: 1}}`, sample: chatSample, want: false, wantIn: `missing argument "zip"`},
		{name: "tool fail no calls", check: `{type: tool_call, name: c, tool: get_weather}`, sample: textSample("hi"), want: false, wantIn: "no tool calls returned"},
		{name: "tool fail bad args", check: `{type: tool_call, name: c, tool: get_weather}`, sample: func() Sample {
			s := textSample("")
			s.ToolCalls = []contracts.ToolCall{toolCall("get_weather", `{bad`)}
			return s
		}(), want: false, wantIn: "not valid JSON"},
		{name: "tool second candidate matches", check: `{type: tool_call, name: c, tool: get_weather, args: {city: London}}`, sample: func() Sample {
			s := textSample("")
			s.ToolCalls = []contracts.ToolCall{toolCall("get_weather", `{"city":"Paris"}`), toolCall("get_weather", `{"city":"London"}`)}
			return s
		}(), want: true},
		// numeric
		{name: "numeric pass", check: `{type: numeric, name: c, target: 42, tolerance: 0}`, sample: textSample("The answer is 42."), want: true},
		{name: "numeric tolerance pass", check: `{type: numeric, name: c, target: 42, tolerance: 0.5}`, sample: textSample("42.4"), want: true},
		{name: "numeric fail", check: `{type: numeric, name: c, target: 42, tolerance: 0.5}`, sample: textSample("41"), want: false, wantIn: "off by 1"},
		{name: "numeric negative pass", check: `{type: numeric, name: c, target: -3.5, tolerance: 0}`, sample: textSample("-3.5"), want: true},
		{name: "numeric field pass", check: `{type: numeric, name: c, field: answer, target: 42, tolerance: 0}`, sample: jsonSample, want: true},
		{name: "numeric field fail", check: `{type: numeric, name: c, field: answer, target: 41, tolerance: 0}`, sample: jsonSample, want: false, wantIn: "want 41"},
		{name: "numeric field skips earlier array", check: `{type: numeric, name: c, field: answer, target: 42, tolerance: 0}`, sample: textSample(`[1, 2] {"answer": 42}`), want: true},
		{name: "numeric no number", check: `{type: numeric, name: c, target: 1, tolerance: 0}`, sample: textSample("none"), want: false, wantIn: "no number found"},
		{name: "numeric field rejects NaN string", check: `{type: numeric, name: c, field: x, target: 42, tolerance: 100}`, sample: textSample(`{"x": "NaN"}`), want: false, wantIn: "not a finite number"},
		{name: "numeric field rejects Inf string", check: `{type: numeric, name: c, field: x, target: 42, tolerance: 100}`, sample: textSample(`{"x": "Inf"}`), want: false, wantIn: "not a finite number"},
		{name: "numeric field rejects negative Inf string", check: `{type: numeric, name: c, field: x, target: 42, tolerance: 100}`, sample: textSample(`{"x": "-Infinity"}`), want: false, wantIn: "not a finite number"},
		{name: "numeric field rejects overflow number", check: `{type: numeric, name: c, field: x, target: 42, tolerance: 100}`, sample: textSample(`{"x": 1e999}`), want: false, wantIn: "out of range"},
		{name: "numeric field rejects overflow string", check: `{type: numeric, name: c, field: x, target: 42, tolerance: 100}`, sample: textSample(`{"x": "1e999"}`), want: false, wantIn: "out of range"},
		{name: "numeric text rejects overflow literal", check: `{type: numeric, name: c, target: 42, tolerance: 100}`, sample: textSample("value 1e999"), want: false, wantIn: "no finite number"},
		{name: "exact field skips earlier array", check: `{type: exact, name: c, value: Alice, field: name}`, sample: textSample(`[1, 2] {"name": "Alice"}`), want: true},
		// max_tokens
		{name: "max_tokens pass", check: `{type: max_tokens, name: c, finish_reason: stop, min_tokens: 1, max_tokens: 8}`, sample: textSample("hi"), want: true},
		{name: "max_tokens length pass", check: `{type: max_tokens, name: c, finish_reason: length}`, sample: Sample{Text: "hi", FinishReason: "length", CompletionTokens: 4}, want: true},
		{name: "max_tokens reason fail", check: `{type: max_tokens, name: c, finish_reason: length}`, sample: textSample("hi"), want: false, wantIn: `finish_reason "stop", want "length"`},
		{name: "max_tokens max fail", check: `{type: max_tokens, name: c, max_tokens: 3}`, sample: textSample("hi"), want: false, wantIn: "completion tokens 4, want at most 3"},
		{name: "max_tokens min fail", check: `{type: max_tokens, name: c, min_tokens: 5}`, sample: textSample("hi"), want: false, wantIn: "want at least 5"},
		// seed_hash
		{name: "seed_hash pass", check: `{type: seed_hash, name: c}`, samples: []Sample{textSample("same"), textSample("same")}, want: true},
		{name: "seed_hash fail", check: `{type: seed_hash, name: c}`, samples: []Sample{textSample("one"), textSample("two")}, want: false, wantIn: "runs differ"},
		{name: "seed_hash count fail", check: `{type: seed_hash, name: c, count: 3}`, samples: []Sample{textSample("same"), textSample("same")}, want: false, wantIn: "at least 3 runs"},
		{name: "seed_hash expected pass", check: `{type: seed_hash, name: c, value: "` + OutputHash("same", nil) + `"}`, samples: []Sample{textSample("same"), textSample("same")}, want: true},
		{name: "seed_hash expected fail", check: `{type: seed_hash, name: c, value: "` + strings.Repeat("0", 64) + `"}`, samples: []Sample{textSample("same"), textSample("same")}, want: false, wantIn: "output hash"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			chk := parseCheck(t, "      - "+c.check)
			samples := c.samples
			if samples == nil {
				samples = []Sample{c.sample}
			}
			res := Evaluate(chk, samples)
			if res.Name != chk.Name || res.Type != chk.Type {
				t.Fatalf("result identity %+v vs check %+v", res, chk)
			}
			if res.Passed != c.want {
				t.Fatalf("passed = %v, want %v (detail %q)", res.Passed, c.want, res.Detail)
			}
			if !c.want && c.wantIn != "" && !strings.Contains(res.Detail, c.wantIn) {
				t.Fatalf("detail %q does not contain %q", res.Detail, c.wantIn)
			}
		})
	}
}

func TestEvaluateRequestError(t *testing.T) {
	chk := parseCheck(t, "      - {type: contains, name: c, value: hi}")
	res := Evaluate(chk, []Sample{{Error: "boom"}})
	if res.Passed || !strings.Contains(res.Detail, "request failed: boom") {
		t.Fatalf("single run error: %+v", res)
	}
	res = Evaluate(chk, []Sample{textSample("hi"), {Error: "boom"}})
	if res.Passed || !strings.Contains(res.Detail, "run 2 request failed: boom") {
		t.Fatalf("second run error: %+v", res)
	}
	// Extra repetitions must pass too.
	res = Evaluate(chk, []Sample{textSample("hi"), textSample("no")})
	if res.Passed || !strings.Contains(res.Detail, "run 2 failed") {
		t.Fatalf("second run failed check: %+v", res)
	}
	res = Evaluate(chk, []Sample{textSample("hi"), textSample("hi")})
	if !res.Passed {
		t.Fatalf("both runs pass: %+v", res)
	}
}

func TestOutputHashCanonical(t *testing.T) {
	a := OutputHash("hi", []contracts.ToolCall{toolCall("f", `{"b": 2, "a": 1}`)})
	b := OutputHash("hi", []contracts.ToolCall{toolCall("f", `{"a":1,"b":2}`)})
	if a != b {
		t.Fatalf("key order/whitespace changed hash: %s vs %s", a, b)
	}
	// Tool call IDs are not part of the hash.
	c := toolCall("f", `{"a":1,"b":2}`)
	c.ID = "call_other"
	if OutputHash("hi", []contracts.ToolCall{c}) != a {
		t.Fatal("tool call ID changed hash")
	}
	if OutputHash("bye", []contracts.ToolCall{toolCall("f", `{"a":1,"b":2}`)}) == a {
		t.Fatal("text change did not change hash")
	}
	if OutputHash("hi", []contracts.ToolCall{toolCall("f", `{"a":1,"b":3}`)}) == a {
		t.Fatal("argument change did not change hash")
	}
	// Malformed arguments with trailing data must not canonicalize to the prefix.
	if OutputHash("", []contracts.ToolCall{toolCall("f", `{"a":1} junk`)}) == OutputHash("", []contracts.ToolCall{toolCall("f", `{"a":1}`)}) {
		t.Fatal("trailing data after JSON arguments was ignored")
	}
	if len(a) != 64 {
		t.Fatalf("hash length %d", len(a))
	}
}

func TestToolCallNumericEquality(t *testing.T) {
	chk := parseCheck(t, "      - {type: tool_call, name: c, tool: add, args: {a: 3, b: 4}}")
	s := textSample("")
	s.ToolCalls = []contracts.ToolCall{toolCall("add", `{"a": 3.0, "b": 4}`)}
	if res := Evaluate(chk, []Sample{s}); !res.Passed {
		t.Fatalf("3 vs 3.0 should match: %+v", res)
	}
	s.ToolCalls = []contracts.ToolCall{toolCall("add", `{"a": 3, "b": 5}`)}
	if res := Evaluate(chk, []Sample{s}); res.Passed {
		t.Fatal("wrong numeric arg matched")
	}
}

func TestNestedToolArgsSubset(t *testing.T) {
	chk := parseCheck(t, "      - {type: tool_call, name: c, tool: create_booking, args: {hotel: Grand, guest: {name: Li}}}")
	s := textSample("")
	s.ToolCalls = []contracts.ToolCall{toolCall("create_booking", `{"hotel":"Grand","nights":2,"guest":{"name":"Li","phone":"123"}}`)}
	if res := Evaluate(chk, []Sample{s}); !res.Passed {
		t.Fatalf("nested subset failed: %+v", res)
	}
	s.ToolCalls = []contracts.ToolCall{toolCall("create_booking", `{"hotel":"Grand","nights":2,"guest":{"phone":"123"}}`)}
	if res := Evaluate(chk, []Sample{s}); res.Passed {
		t.Fatal("missing nested key matched")
	}
}

func TestJSONSchemaSubsetValidator(t *testing.T) {
	src := `{
	  "type": "object",
	  "properties": {
	    "name": {"type": "string", "minLength": 2, "maxLength": 5, "pattern": "^[A-Z]"},
	    "count": {"type": "integer", "minimum": 1, "maximum": 10},
	    "kind": {"const": "x"},
	    "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2, "uniqueItems": true},
	    "choice": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
	    "extra": {"not": {"type": "null"}}
	  },
	  "required": ["name", "count"],
	  "additionalProperties": false
	}`
	schema, err := compileSchema([]byte(src), "test")
	if err != nil {
		t.Fatal(err)
	}
	valid, ok := extractJSON(`{"name": "Ada", "count": 2, "kind": "x", "tags": ["a"], "choice": "s", "extra": 1}`)
	if !ok || schema.Validate(valid) != nil {
		t.Fatalf("valid doc rejected: %v", schema.Validate(valid))
	}
	bad := []struct{ doc, want string }{
		{`{"name": "A", "count": 2}`, "length >= 2"},
		{`{"name": "Ada", "count": 2, "kind": "y"}`, "expected \"x\""},
		{`{"name": "Ada", "count": 2.5}`, "expected integer"},
		{`{"name": "Ada", "count": 11}`, "<= 10"},
		{`{"name": "Ada", "count": 2, "tags": ["a","a"]}`, "duplicate item"},
		{`{"name": "Ada", "count": 2, "tags": []}`, "at least 1 items"},
		{`{"name": "Ada", "count": 2, "choice": true}`, "oneOf"},
		{`{"name": "Ada", "count": 2, "extra": null}`, "not"},
		{`{"name": "Ada", "count": 2, "unknown": 1}`, "additional"},
		{`{"name": "ada", "count": 2}`, "pattern"},
		{`{"name": 5, "count": 2}`, "expected string, got integer"},
		{`{"name": "Ada"}`, "missing required property \"count\""},
	}
	for _, tc := range bad {
		v, ok := extractJSON(tc.doc)
		if !ok {
			t.Fatalf("extract %s", tc.doc)
		}
		err := schema.Validate(v)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v, want containing %q", tc.doc, err, tc.want)
		}
	}
	if err := schema.Validate(true); err == nil || !strings.Contains(err.Error(), "expected object") {
		t.Fatalf("root type: %v", err)
	}
	// Boolean schemas.
	yes, err := compileSchema([]byte(`true`), "yes")
	if err != nil || yes.Validate(123) != nil {
		t.Fatalf("true schema: %v", err)
	}
	no, err := compileSchema([]byte(`false`), "no")
	if err != nil || no.Validate(123) == nil {
		t.Fatalf("false schema: %v", err)
	}
	// Unsupported keywords are rejected at compile time.
	if _, err := compileSchema([]byte(`{"type":"string","format":"email"}`), "bad"); err == nil || !strings.Contains(err.Error(), `unsupported JSON Schema keyword "format"`) {
		t.Fatalf("unsupported keyword: %v", err)
	}
}

func TestExtractJSON(t *testing.T) {
	cases := []struct {
		in   string
		want bool
	}{
		{`{"a":1}`, true},
		{"```json\n{\"a\":1}\n```", true},
		{"prefix {not json} then {\"a\":1} suffix", true},
		{"[1,2,3]", true},
		{"42 because the answer", false},
		{"{\"a\":1} trailing", true},
		{"no json", false},
		{"{broken", false},
	}
	for _, tc := range cases {
		v, ok := extractJSON(tc.in)
		if ok != tc.want {
			t.Errorf("extractJSON(%q) ok = %v, want %v (v=%v)", tc.in, ok, tc.want, v)
		}
	}
}

func TestExtractJSONShapeMatchesTopLevelShape(t *testing.T) {
	v, ok := extractJSONShape(`[1, 2] {"answer": 42}`, shapeObject)
	if !ok {
		t.Fatal("array before object was not skipped")
	}
	obj, ok := v.(map[string]any)
	if !ok || obj["answer"] == nil {
		t.Fatalf("extracted %#v, want the object", v)
	}
	if _, ok := extractJSONShape(`[{"answer": 42}]`, shapeObject); ok {
		t.Fatal("an object nested inside an array must not satisfy object extraction")
	}
	if _, ok := extractJSONShape(`[{"answer": 42}`, shapeObject); ok {
		t.Fatal("a truncated array must not yield its nested object")
	}
	if _, ok := extractJSONShape(`"see [1, 2]"`, shapeArray); ok {
		t.Fatal("an array inside a JSON string must not be extracted")
	}
	v, ok = extractJSONShape(`{"answer": 42} [1, 2]`, shapeArray)
	if !ok {
		t.Fatal("object before array was not skipped for array extraction")
	}
	if _, ok := v.([]any); !ok {
		t.Fatalf("extracted %#v, want the array", v)
	}
}

func TestParseRejectsNonFiniteNumericTargets(t *testing.T) {
	for _, tc := range []struct {
		check string
		want  string
	}{
		{`{type: numeric, name: c, target: .nan, tolerance: 1}`, "target must be finite"},
		{`{type: numeric, name: c, target: 1, tolerance: .inf}`, "tolerance must be finite"},
	} {
		src := suiteYAML("  - id: c\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    checks:\n      - " + tc.check + "\n")
		if _, err := Parse([]byte(src)); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: err = %v, want %q", tc.check, err, tc.want)
		}
	}
	src := suiteYAML("  - id: c\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    options: {temperature: .nan}\n    checks: [{type: contains, name: a, value: hi}]\n")
	if _, err := Parse([]byte(src)); err == nil || !strings.Contains(err.Error(), "temperature must be finite") {
		t.Fatalf("NaN temperature: err = %v, want finite error", err)
	}
}

func TestSchemaRejectsOutOfRangeNumbersAgainstBounds(t *testing.T) {
	schema, err := compileSchema([]byte(`{
	  "type": "object",
	  "properties": {
	    "x": {"type": "number", "minimum": -10, "maximum": 10},
	    "items": {"type": "array", "uniqueItems": true}
	  }
	}`), "test")
	if err != nil {
		t.Fatal(err)
	}
	for _, doc := range []string{
		`{"x": 1e400}`,
		`{"x": -1e400}`,
		`{"items": [1e400, 1e400]}`,
	} {
		v, ok := extractJSON(doc)
		if !ok {
			t.Fatalf("extract %s", doc)
		}
		if err := schema.Validate(v); err == nil {
			t.Errorf("%s: out-of-range number should fail validation", doc)
		}
	}
	v, ok := extractJSON(`{"x": 1, "items": [1e400, 2e400]}`)
	if !ok {
		t.Fatal("extract distinct out-of-range numbers")
	}
	if err := schema.Validate(v); err != nil {
		t.Fatalf("distinct out-of-range numbers are not duplicates: %v", err)
	}
	if !matchesType("integer", json.Number("1e400")) || matchesType("integer", json.Number("1.5")) {
		t.Fatal("integer type check should handle out-of-range numbers")
	}
}

func TestCompileSchemaRejectsTrailingTokens(t *testing.T) {
	for _, raw := range []string{`{"type":"object"}]`, `{"type":"object"} }`} {
		if _, err := compileSchema([]byte(raw), "test"); err == nil {
			t.Errorf("compileSchema(%s) accepted trailing token", raw)
		}
	}
}

// TestEvaluateOnHost: a host-pinned value is compared only on its host;
// elsewhere it is skipped, but seed_hash still requires the runs to agree.
func TestEvaluateOnHost(t *testing.T) {
	contains := parseCheck(t, "      - {type: contains, name: c, value: abc, host: linux-amd64-cpu}")
	other := []Sample{textSample("xyz")}
	if r := EvaluateOnHost(contains, other, "linux-amd64-cpu"); r.Passed || r.Skipped {
		t.Fatalf("same host = %+v, want compared and failed", r)
	}
	if r := EvaluateOnHost(contains, other, ""); r.Passed {
		t.Fatalf("unknown host = %+v, want compared", r)
	}
	r := EvaluateOnHost(contains, other, "darwin-arm64-cpu")
	if !r.Passed || !r.Skipped || !strings.Contains(r.Detail, "recorded on linux-amd64-cpu, not compared on darwin-arm64-cpu") {
		t.Fatalf("other host = %+v, want skipped", r)
	}

	want := OutputHash("a", nil)
	seed := parseCheck(t, "      - {type: seed_hash, name: s, value: "+strings.Repeat("0", 64)+", host: linux-amd64-cpu}")
	agree := []Sample{textSample("a"), textSample("a")}
	if r := EvaluateOnHost(seed, agree, "linux-amd64-cpu"); r.Passed {
		t.Fatalf("pinned seed_hash on its host = %+v, want hash mismatch (got %s)", r, want)
	}
	if r := EvaluateOnHost(seed, agree, "darwin-arm64-metal"); !r.Passed || !r.Skipped {
		t.Fatalf("seed_hash on other host = %+v, want runs-agree pass", r)
	}
	if r := EvaluateOnHost(seed, []Sample{textSample("a"), textSample("b")}, "darwin-arm64-metal"); r.Passed {
		t.Fatalf("diverging runs on other host = %+v, want fail", r)
	}
}

func TestCheckHostValidated(t *testing.T) {
	src := suiteYAML("  - id: c\n    tags: [t]\n    messages: [{role: user, content: hi}]\n    checks:\n      - {type: contains, name: c, value: abc, host: Linux/AMD64}\n")
	if _, err := Parse([]byte(src)); err == nil || !strings.Contains(err.Error(), "host") {
		t.Fatalf("bad host accepted: %v", err)
	}
}
