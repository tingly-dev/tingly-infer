package chat

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestParseQwenXMLTyping(t *testing.T) {
	tools := []Tool{{Name: "f", Parameters: json.RawMessage(`{"properties":{"n":{"type":"integer"},"s":{"type":"string"}}}`)}}
	out := "lead\n<tool_call>\n<function=f>\n<parameter=n>\n42\n</parameter>\n<parameter=s>\n42\n</parameter>\n</function>\n</tool_call>"
	calls, lead := parseChatML(out, tools)
	if lead != "lead" || len(calls) != 1 || string(calls[0].Arguments) != `{"n":42,"s":"42"}` {
		t.Fatalf("got %v %q", calls, lead)
	}
}

func TestParseQwenXMLValueContainsCloseTag(t *testing.T) {
	out := "<tool_call>\n<function=f>\n<parameter=s>\na</parameter>b\n</parameter>\n</function>\n</tool_call>"
	calls, _ := parseChatML(out, nil)
	var args map[string]string
	if len(calls) != 1 || json.Unmarshal(calls[0].Arguments, &args) != nil || args["s"] != "a</parameter>b" {
		t.Fatalf("got %v", calls)
	}
}

func TestParseFlintMalformed(t *testing.T) {
	for _, out := range []string{
		"<tool_call>bad name<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>",
		"<tool_call>f<arg_key>a</arg_key>1</tool_call>",
		"<tool_call>f<arg_key>a</arg_key><arg_value>1</tool_call>",
	} {
		if calls, _ := parseFlint(out, nil); len(calls) != 0 {
			t.Errorf("%q parsed: %v", out, calls)
		}
	}
	calls, lead := parseFlint("hi<tool_call>f<arg_key>a</arg_key><arg_value>true</arg_value></tool_call>", nil)
	if lead != "hi" || len(calls) != 1 || string(calls[0].Arguments) != `{"a":true}` {
		t.Fatalf("got %v %q", calls, lead)
	}
}

func TestParseMistralLlama3(t *testing.T) {
	calls, lead := parseMistral(`ok [TOOL_CALLS] [{"name":"f","arguments":{"a":1}}]`)
	if lead != "ok" || len(calls) != 1 || calls[0].Name != "f" {
		t.Fatalf("mistral: %v %q", calls, lead)
	}
	calls, lead = parseLlama3(`<|python_tag|>x {"name":"g","parameters":{"b":2}}`)
	if lead != "x" || len(calls) != 1 || string(calls[0].Arguments) != `{"b":2}` {
		t.Fatalf("llama3: %v %q", calls, lead)
	}
}

func TestRenderChatMLToolsGroupsResults(t *testing.T) {
	turns := []Turn{{Role: "user", Content: "q"}, {Role: "tool", Content: "a"}, {Role: "tool", Content: "b"}}
	s := joinSegments(renderChatMLTools(nil, "", turns, []Tool{{Name: "f"}}, histNone, true))
	if !strings.Contains(s, "<|im_start|>user\n<tool_response>\na\n</tool_response>\n<tool_response>\nb\n</tool_response><|im_end|>\n") {
		t.Fatal(s)
	}
}

func TestParseLlama3_braceInProse(t *testing.T) {
	calls, lead := parseLlama3(`I'll call it {now}: {"name":"get_time","parameters":{}}`)
	if len(calls) != 1 || calls[0].Name != "get_time" || lead != "I'll call it {now}:" {
		t.Fatalf("calls=%+v lead=%q", calls, lead)
	}
}
