package generation

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func prunePlan(t *testing.T, defs ...contracts.Tool) toolPlan {
	t.Helper()
	p, err := planTools(contracts.ChatOptions{Tools: defs})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func rawTool(name string, schema string, strict bool) contracts.Tool {
	t := contracts.Tool{Type: "function"}
	t.Function.Name = name
	t.Function.Parameters = json.RawMessage(schema)
	t.Function.Strict = strict
	return t
}

func publishCall(t *testing.T, plan toolPlan, envelope string) (*toolReply, error) {
	t.Helper()
	tmpl := chat.ChatML()
	opener, _ := tmpl.ToolCallOpener()
	r := &toolReply{template: tmpl, plan: plan, prose: chat.NewBareAwareProseStreamer(opener), text: func(string) error { return nil }}
	if err := r.push("<tool_call>" + envelope + "</tool_call>"); err != nil {
		return r, err
	}
	return r, r.finish(false, nil)
}

// A prompt-parsed model once echoed schema keywords such as "required" into a
// call's arguments. When the declared schema forbids extra properties they are
// removed before the call leaves the runtime, including nested objects and
// array items.
func TestToolCallPrunesUndeclaredArguments(t *testing.T) {
	plan := prunePlan(t,
		rawTool("get_weather", `{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"],"additionalProperties":false}`, false),
		rawTool("add", `{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"],"additionalProperties":false}`, false),
		rawTool("create_booking", `{"type":"object","properties":{"hotel":{"type":"string"},"nights":{"type":"integer"},"guest":{"type":"object","properties":{"name":{"type":"string"},"phone":{"type":"string"}},"required":["name"],"additionalProperties":false},"tags":{"type":"array","items":{"type":"object","properties":{"label":{"type":"string"}},"additionalProperties":false}}},"required":["hotel","nights","guest"],"additionalProperties":false}`, false),
	)
	for _, tc := range []struct{ name, envelope, want string }{
		{
			"schema keywords dropped",
			`{"name":"get_weather","arguments":{"city":"Paris","required":["city"],"type":"object","additionalProperties":false}}`,
			`{"city":"Paris"}`,
		},
		{
			"declared optional kept",
			`{"name":"get_weather","arguments":{"city":"Paris","units":"celsius","required":["city"]}}`,
			`{"city":"Paris","units":"celsius"}`,
		},
		{
			"numbers stay integers",
			`{"name":"add","arguments":{"a":3,"b":4,"required":["a","b"]}}`,
			`{"a":3,"b":4}`,
		},
		{
			"nested objects and array items",
			`{"name":"create_booking","arguments":{"hotel":"Grand","nights":2,"required":["hotel"],"guest":{"name":"Li","type":"object","phone":"123"},"tags":[{"label":"vip","required":[]}]}}`,
			`{"guest":{"name":"Li","phone":"123"},"hotel":"Grand","nights":2,"tags":[{"label":"vip"}]}`,
		},
	} {
		r, err := publishCall(t, plan, tc.envelope)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if len(r.calls) != 1 || r.calls[0].Function.Arguments != tc.want {
			t.Fatalf("%s: calls = %+v, want args %s", tc.name, r.calls, tc.want)
		}
	}
}

// Schemas that allow additional properties (absent, true, or a schema) are
// authoritative too: arguments are left exactly as the model produced them.
func TestToolCallKeepsAllowedAdditionalProperties(t *testing.T) {
	for _, tc := range []struct {
		name, schema, args string
	}{
		{"absent", `{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`, `{"city":"Paris","extra":1}`},
		{"true", `{"type":"object","properties":{"city":{"type":"string"}},"additionalProperties":true}`, `{"city":"Paris","extra":1}`},
		{"schema", `{"type":"object","properties":{"city":{"type":"string"}},"additionalProperties":{"type":"integer"}}`, `{"city":"Paris","extra":1}`},
	} {
		plan := prunePlan(t, rawTool("get_weather", tc.schema, false))
		r, err := publishCall(t, plan, `{"name":"get_weather","arguments":`+tc.args+`}`)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if len(r.calls) != 1 || r.calls[0].Function.Arguments != tc.args {
			t.Fatalf("%s: calls = %+v, want args %s", tc.name, r.calls, tc.args)
		}
	}
}

// Strict calls reject an out-of-schema argument instead of rewriting it.
func TestToolCallStrictRejectsUndeclaredArguments(t *testing.T) {
	plan := prunePlan(t, rawTool("get_weather", `{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}`, true))
	r, err := publishCall(t, plan, `{"name":"get_weather","arguments":{"city":"Paris","required":["city"]}}`)
	if !errors.Is(err, contracts.ErrBackend) || len(r.calls) != 0 {
		t.Fatalf("err = %v, calls = %+v", err, r.calls)
	}
}

func TestPruneArgumentsNoChangeKeepsRaw(t *testing.T) {
	node := compileSchema(json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"additionalProperties":false}`))
	raw := json.RawMessage(`{ "city" : "Paris" }`)
	got, changed := pruneArguments(node, raw)
	if changed || string(got) != string(raw) {
		t.Fatalf("changed = %v, args = %s, want raw %s", changed, got, raw)
	}
	trailing := json.RawMessage(`{"city":"Paris","extra":1}junk`)
	if got, changed := pruneArguments(node, trailing); changed || string(got) != string(trailing) {
		t.Fatalf("trailing data pruned: changed = %v, args = %s", changed, got)
	}
	for _, schema := range []string{
		`{"$ref":"#/defs/weather"}`,
		`{"$dynamicRef":"#weather"}`,
		`{"type":"object","properties":{"kind":{"type":"string"}},"anyOf":[{"properties":{"a":{"type":"string"}}}],"additionalProperties":false}`,
		`{"type":"object","properties":{"kind":{"type":"string"}},"allOf":[{"properties":{"a":{"type":"string"}}}],"additionalProperties":false}`,
		`{"type":"object","properties":{"kind":{"type":"string"}},"oneOf":[{"properties":{"a":{"type":"string"}}}],"additionalProperties":false}`,
		`{"type":"object","properties":{"kind":{"type":"string"}},"not":{"properties":{"a":{"type":"string"}}},"additionalProperties":false}`,
		`{"type":"object","properties":{"kind":{"type":"string"}},"if":{"required":["a"]},"then":{"properties":{"b":{}}},"additionalProperties":false}`,
		`{"type":"object","properties":{"kind":{"type":"string"}},"dependentSchemas":{"kind":{"properties":{"a":{}}}},"additionalProperties":false}`,
		`{"type":"object","properties":{"city":{"type":"string"}},"patternProperties":{"^x-":{"type":"string"}},"additionalProperties":false}`,
		`{"type":"object","properties":{"city":{"type":"string"}},"unevaluatedProperties":false}`,
		`{"type":"object","properties":{"points":{"type":"array","prefixItems":[{"properties":{"x":{"type":"integer"}}}],"items":{"properties":{"y":{"type":"integer"}}},"additionalProperties":false}}}`,
		`{"type":"object","properties":{"points":{"items":[{"properties":{"x":{"type":"integer"}}}]}}}`,
		`not json`,
	} {
		if node := compileSchema(json.RawMessage(schema)); node != nil {
			t.Fatalf("schema %s compiled to %+v, want nil", schema, node)
		}
	}
}

// A tool declared without parameters gets a closed default schema for grammar
// compilation, but pruning must not erase arguments the model still produces.
func TestToolCallSchemalessKeepsArguments(t *testing.T) {
	plan := prunePlan(t, rawTool("search", "", false))
	r, err := publishCall(t, plan, `{"name":"search","arguments":{"query":"go"}}`)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.calls) != 1 || r.calls[0].Function.Arguments != `{"query":"go"}` {
		t.Fatalf("calls = %+v", r.calls)
	}
}
