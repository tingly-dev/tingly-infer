package chat

import "testing"

func TestParseHarmonyTools(t *testing.T) {
	in := "<|channel|>analysis<|message|>t<|end|><|start|>assistant<|channel|>commentary<|message|>Checking.<|end|><|start|>assistant to=functions.f<|channel|>commentary json<|message|>{ \"a\": 1 }<|call|>"
	calls, prose := parseHarmonyTools(in)
	if len(calls) != 1 || calls[0].Name != "f" || string(calls[0].Arguments) != `{"a":1}` || prose != "Checking." {
		t.Fatalf("got %+v %q", calls, prose)
	}
	if c, p := parseHarmonyTools("plain"); c != nil || p != "plain" {
		t.Fatalf("no calls: %v %q", c, p)
	}
}

func TestHarmonySegmentsTail(t *testing.T) {
	segs := harmonySegments(timeNow(), "low", "", []Turn{{Role: "user", Content: "hi"}}, nil)
	if segs[len(segs)-1].Text != "assistant" || segs[len(segs)-2].Text != "<|start|>" {
		t.Fatalf("tail: %+v", segs[len(segs)-2:])
	}
}
