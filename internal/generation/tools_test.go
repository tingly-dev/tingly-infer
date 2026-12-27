package generation

import (
	"encoding/json"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/chat"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

func weatherPlan(t *testing.T) toolPlan {
	t.Helper()
	var defs []contracts.Tool
	if err := json.Unmarshal([]byte(weather), &defs); err != nil {
		t.Fatal(err)
	}
	defs[0].Function.Strict = true
	p, err := planTools(contracts.ChatOptions{Tools: defs})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func testReply(t *testing.T, out *strings.Builder) *toolReply {
	t.Helper()
	tmpl := chat.ChatML()
	opener, _ := tmpl.ToolCallOpener()
	return &toolReply{template: tmpl, plan: weatherPlan(t), prose: chat.NewBareAwareProseStreamer(opener), text: func(s string) error { out.WriteString(s); return nil }}
}

const paris = `<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>`

func TestToolChunkBoundaries(t *testing.T) {
	xml := "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
	for _, envelope := range []string{paris, xml} {
		for split := 0; split <= len(envelope); split++ {
			var out strings.Builder
			r := testReply(t, &out)
			if err := r.push("查询中 " + envelope[:split]); err != nil {
				t.Fatal(split, err)
			}
			if out.String() != "查询中" || (split < len(envelope) && len(r.calls) != 0) {
				t.Fatalf("premature output %d %q %+v", split, out.String(), r.calls)
			}
			if err := r.push(envelope[split:]); err != nil {
				t.Fatal(split, err)
			}
			if len(r.calls) != 1 {
				t.Fatal("call delayed past closing tag")
			}
			if err := r.finish(false, nil); err != nil {
				t.Fatal(err)
			}
			if out.String() != "查询中" || r.calls[0].Function.Arguments != `{"city":"Paris"}` {
				t.Fatalf("%d %q %+v", split, out.String(), r.calls)
			}
		}
	}
}

func TestToolDeltas(t *testing.T) {
	w := httptest.NewRecorder()
	stream := server.NewEventStream(w, "test")
	r := testReply(t, &strings.Builder{})
	r.emit = stream.Call
	for _, ch := range paris + "\n" + paris {
		if err := r.push(string(ch)); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.finish(false, nil); err != nil {
		t.Fatal(err)
	}
	stream.Finish(contracts.Result{FinishReason: "tool_calls", CompletionTokens: 10}, true)
	if !w.Flushed || len(r.calls) != 2 || r.calls[0].ID == r.calls[1].ID {
		t.Fatal("missing distinct calls")
	}
	body := w.Body.String()
	if strings.Count(body, `"finish_reason":"tool_calls"`) != 1 || strings.Count(body, `"usage":`) != 1 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Fatal(body)
	}
	var deltas []struct {
		Index    int
		ID       string
		Function struct{ Name, Arguments string }
	}
	for _, line := range strings.Split(body, "\n") {
		if !strings.Contains(line, `"tool_calls":[`) {
			continue
		}
		var frame struct {
			Choices []struct {
				Delta struct {
					Calls []struct {
						Index    int
						ID       string
						Function struct{ Name, Arguments string }
					} `json:"tool_calls"`
				}
			}
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &frame); err != nil {
			t.Fatal(err)
		}
		deltas = append(deltas, frame.Choices[0].Delta.Calls...)
	}
	if len(deltas) != 4 {
		t.Fatal(body)
	}
	for i, c := range r.calls {
		a, b := deltas[2*i], deltas[2*i+1]
		if a.Index != i || b.Index != i || a.ID != c.ID || a.Function.Name != c.Function.Name || b.Function.Arguments != c.Function.Arguments {
			t.Fatal(body)
		}
	}
}

func TestToolFailureAndTruncation(t *testing.T) {
	for i := 1; i < len(paris); i++ {
		var out strings.Builder
		r := testReply(t, &out)
		if err := r.push(paris[:i]); err != nil {
			t.Fatal(err)
		}
		if err := r.finish(true, nil); err != nil || out.Len() != 0 || len(r.calls) > 0 {
			t.Fatalf("cut %d leaked %q %+v", i, out.String(), r.calls)
		}
	}
	for _, bad := range []string{
		strings.Replace(paris, "get_weather", "undeclared", 1),
		strings.Replace(paris, `"Paris"`, "123", 1),
		strings.Replace(paris, `"city":"Paris"`, "", 1),
		strings.Replace(paris, "}</tool_call>", "}bad</tool_call>", 1),
		"<tool_call>bad</tool_call>",
	} {
		r := testReply(t, &strings.Builder{})
		if err := r.push(bad); !errors.Is(err, contracts.ErrBackend) || len(r.calls) > 0 {
			t.Fatal(bad, err)
		}
	}
	r := testReply(t, &strings.Builder{})
	r.plan.single = true
	if err := r.push(paris + paris); !errors.Is(err, contracts.ErrBackend) {
		t.Fatal(err)
	}
	stopped := errors.New("closed")
	r = testReply(t, &strings.Builder{})
	r.emit = func(int, contracts.ToolCall) error { return stopped }
	if err := r.push(paris); !errors.Is(err, stopped) {
		t.Fatal(err)
	}
}

func TestToolHistory(t *testing.T) {
	var m contracts.Message
	err := json.Unmarshal([]byte(`{"role":"assistant","content":null,"refusal":"","function_call":{"arguments":"","name":""},"tool_calls":[{"id":"x","type":"function","custom":{"name":"","input":""},"function":{"name":"get_weather","arguments":"{}"}}]}`), &m)
	if err != nil {
		t.Fatal(err)
	}
	user := contracts.Message{Role: "user", Content: "hi"}
	result := contracts.Message{Role: "tool", ToolCallID: "x", Content: "sunny"}
	_, turns, _, _, err := conversation([]contracts.Message{user, m, result}, "")
	if err != nil || turns[2].ToolName != "get_weather" {
		t.Fatal(turns, err)
	}
	for _, msgs := range [][]contracts.Message{{user, m}, {user, result}, {user, m, result, result}, {user, m, {Role: "tool", ToolCallID: "other"}}, {user, m, result, m, result}} {
		if _, _, _, _, err := conversation(msgs, ""); err == nil {
			t.Fatal("accepted invalid history", msgs)
		}
	}
}

func TestInklingToolChannel(t *testing.T) {
	sp := chat.Inkling2().NewReplySplitter(nil)
	data := "<|message_model|><|content_thinking|>hidden<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>" + `{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>`
	for _, ch := range data {
		if _, text := sp.Push(string(ch)); text != "" {
			t.Fatal(text)
		}
	}
	if _, text, _ := sp.Finish(); text != "" {
		t.Fatal(text)
	}
	r := toolReply{plan: weatherPlan(t)}
	if err := r.finish(false, sp.ToolCalls()); err != nil || len(r.calls) != 1 {
		t.Fatal(err, r.calls)
	}
}

func TestToolChoiceValidation(t *testing.T) {
	var defs []contracts.Tool
	if err := json.Unmarshal([]byte(weather), &defs); err != nil {
		t.Fatal(err)
	}
	for _, opt := range []contracts.ChatOptions{
		{Tools: append(defs, defs...)},
		{Tools: defs, ToolChoice: json.RawMessage(`{"type":"function","function":{"name":"other"}}`)},
		{Tools: defs, ToolChoice: json.RawMessage(`"sometimes"`)},
		{ToolChoice: json.RawMessage(`"required"`)},
		{Tools: defs, ToolChoice: json.RawMessage(`"required"`), EnableThinking: true},
	} {
		if _, err := planTools(opt); err == nil {
			t.Fatal("invalid tool configuration accepted")
		}
	}
	p, err := planTools(contracts.ChatOptions{Tools: defs, ToolChoice: json.RawMessage(`"none"`)})
	if err != nil || len(p.tools) > 0 || len(p.allowed) > 0 {
		t.Fatal(err, p)
	}
	defs[0].Function.Strict = true
	defs[0].Function.Parameters = json.RawMessage(`{"type":"object","additionalProperties":true}`)
	if _, err := planTools(contracts.ChatOptions{Tools: defs}); err == nil {
		t.Fatal("unsupported strict constraint accepted")
	}
}

func TestToolProseOrBareJSON(t *testing.T) {
	for _, tc := range []struct {
		raw, text string
		calls     int
	}{
		{"普通回答 <tool_x>", "普通回答 <tool_x>", 0},
		{`{"city":"Paris"}`, `{"city":"Paris"}`, 0},
		{`{"name":"get_weather","arguments":{"city":"Paris"}}`, "", 1},
	} {
		var out strings.Builder
		r := testReply(t, &out)
		for _, ch := range tc.raw {
			if err := r.push(string(ch)); err != nil {
				t.Fatal(err)
			}
		}
		if err := r.finish(false, nil); err != nil || out.String() != tc.text || len(r.calls) != tc.calls {
			t.Fatal(err, out.String(), r.calls)
		}
	}
}

func TestToolSchemaRestoresXMLTypes(t *testing.T) {
	var out strings.Builder
	r := testReply(t, &out)
	r.plan.tools[0].Parameters = json.RawMessage(`{"type":"object","properties":{"days":{"type":"integer"},"city":{"type":"string"}}}`)
	r.plan.strict = nil
	if err := r.push("<tool_call><function=get_weather>\n<parameter=days>\n2\n</parameter>\n<parameter=city>\n007\n</parameter>\n</function></tool_call>"); err != nil {
		t.Fatal(err)
	}
	var args struct {
		City string
		Days int
	}
	if len(r.calls) != 1 || json.Unmarshal([]byte(r.calls[0].Function.Arguments), &args) != nil || args.Days != 2 || args.City != "007" {
		t.Fatal(r.calls)
	}
}

const weather = `[{"type":"function","function":{"name":"get_weather","description":"Get current weather in a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`

// Strict calls are validated by value against the in-house arguments
// grammar: formatting and member order do not matter, the schema does.
func TestStrictValidatesValues(t *testing.T) {
	for _, tc := range []struct {
		args string
		ok   bool
	}{
		{`{"city":"Paris"}`, true},
		{`{ "city" : "Paris" }`, true},
		{"{\n  \"city\": \"Par\\u0069s\"\n}", true},
		{`{"city":1}`, false},
		{`{}`, false},
		{`{"city":"Paris","days":2}`, false}, // the strict default closes the object
		{`{"city":"Paris","city":"Rome"}`, false},
	} {
		r := testReply(t, &strings.Builder{})
		failed := 0
		r.fail = func() { failed++ }
		err := r.push(`<tool_call>{"name":"get_weather","arguments":` + tc.args + `}</tool_call>`)
		if tc.ok != (err == nil && len(r.calls) == 1) || tc.ok == (failed > 0) {
			t.Errorf("%s: err %v calls %d failed %d", tc.args, err, len(r.calls), failed)
		}
		if tc.ok && r.calls[0].Function.Arguments != tc.args {
			t.Errorf("%s: arguments rewritten to %s", tc.args, r.calls[0].Function.Arguments)
		}
	}
}
