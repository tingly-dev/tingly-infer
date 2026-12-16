package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer"
)

// fakeModel replays scripted results and records what the loop sent it.
type fakeModel struct {
	replies  []infer.Result
	history  [][]infer.Message
	options  []infer.ChatOptions
	streamed []string
}

func (f *fakeModel) Chat(_ context.Context, msgs []infer.Message, opt infer.ChatOptions, emit func(string) error) (infer.Result, error) {
	f.history = append(f.history, append([]infer.Message(nil), msgs...))
	f.options = append(f.options, opt)
	i := len(f.options) - 1
	if i >= len(f.replies) {
		return infer.Result{}, errors.New("fake model ran out of scripted replies")
	}
	r := f.replies[i]
	if r.Text != "" && emit != nil {
		f.streamed = append(f.streamed, r.Text)
		if err := emit(r.Text); err != nil {
			return r, err
		}
	}
	return r, nil
}

func (f *fakeModel) Close() error { return nil }

func call(id, name, args string) infer.ToolCall {
	var c infer.ToolCall
	c.ID, c.Type = id, "function"
	c.Function.Name, c.Function.Arguments = name, args
	return c
}

func testAgent(t *testing.T, quiet bool, replies ...infer.Result) (*agent, *fakeModel, *bytes.Buffer) {
	t.Helper()
	fake := &fakeModel{replies: replies}
	var buf bytes.Buffer
	return &agent{
		model:     fake,
		tools:     testToolbox(t),
		out:       &buf,
		quiet:     quiet,
		choice:    "auto",
		maxSteps:  5,
		maxTokens: 512,
	}, fake, &buf
}

func TestTwoCallsThenAnswer(t *testing.T) {
	a, fake, out := testAgent(t, false,
		infer.Result{
			ToolCalls:        []infer.ToolCall{call("t1", "calculator", `{"expression":"23*17"}`), call("t2", "clock", `{"timezone":"Asia/Shanghai"}`)},
			PromptTokens:     100,
			CompletionTokens: 30,
		},
		infer.Result{Text: "23×17=391，北京现在是 16:30。", PromptTokens: 200, CompletionTokens: 12},
	)
	s, err := a.run(context.Background(), "先算 23*17，再查一下现在北京几点。")
	if err != nil {
		t.Fatal(err)
	}
	if !s.Answered || s.Steps != 2 || s.ToolCalls != 2 || s.Executions != 2 || s.Duplicates != 0 {
		t.Fatalf("stats = %+v", s)
	}
	if s.PromptTokens != 300 || s.CompletionTokens != 42 {
		t.Fatalf("tokens = %+v", s)
	}
	text := out.String()
	for _, want := range []string{
		"user> 先算 23*17",
		"── step 1/5 ──",
		"→ calculator {\"expression\":\"23*17\"}",
		"← 391",
		"→ clock {\"timezone\":\"Asia/Shanghai\"}",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("output missing %q:\n%s", want, text)
		}
	}
	if !strings.Contains(text, "+0800 CST") {
		t.Errorf("clock result missing from output:\n%s", text)
	}
	if !strings.Contains(text, "step 1:") || !strings.Contains(text, "summary: 2 steps · 2 tool calls") {
		t.Errorf("missing per-step or final stats:\n%s", text)
	}
	if len(fake.options) != 2 || string(fake.options[0].ToolChoice) != `"auto"` {
		t.Fatalf("options = %+v", fake.options)
	}
	if len(fake.options[0].Tools) != 4 {
		t.Fatalf("tools = %d, want 4", len(fake.options[0].Tools))
	}
	// The second request carries the assistant calls and both results in order.
	second := fake.history[1]
	if len(second) != 5 {
		t.Fatalf("second request has %d messages: %+v", len(second), second)
	}
	if second[2].Role != "assistant" || len(second[2].ToolCalls) != 2 {
		t.Fatalf("assistant turn = %+v", second[2])
	}
	if second[3].Role != "tool" || second[3].ToolCallID != "t1" || second[3].Content != "391" {
		t.Fatalf("first result = %+v", second[3])
	}
	if second[4].Role != "tool" || second[4].ToolCallID != "t2" || !strings.Contains(second[4].Content, "Asia/Shanghai") {
		t.Fatalf("second result = %+v", second[4])
	}
}

func TestInvalidArgumentsBecomeToolError(t *testing.T) {
	a, fake, out := testAgent(t, false,
		infer.Result{ToolCalls: []infer.ToolCall{call("t1", "calculator", `{"expression":`)}},
		infer.Result{Text: "抱歉，刚才的参数有误。"},
	)
	s, err := a.run(context.Background(), "算一下")
	if err != nil {
		t.Fatal(err)
	}
	if s.Executions != 1 || !s.Answered {
		t.Fatalf("stats = %+v", s)
	}
	last := fake.history[1][len(fake.history[1])-1]
	if last.Role != "tool" || !strings.HasPrefix(last.Content, "error: arguments are not valid JSON") {
		t.Fatalf("tool result fed back = %+v", last)
	}
	if !strings.Contains(out.String(), "← error: arguments are not valid JSON") {
		t.Fatalf("output:\n%s", out.String())
	}
}

func TestDuplicateNudgeThenAnswer(t *testing.T) {
	a, _, out := testAgent(t, false,
		infer.Result{ToolCalls: []infer.ToolCall{call("t1", "calculator", `{"expression":"23*17"}`)}},
		// Same call with reordered/spaced arguments still counts as a duplicate.
		infer.Result{ToolCalls: []infer.ToolCall{call("t2", "calculator", `{ "expression" : "23*17" }`)}},
		infer.Result{Text: "结果是 391。"},
	)
	s, err := a.run(context.Background(), "算一下")
	if err != nil {
		t.Fatal(err)
	}
	if !s.Answered || s.ToolCalls != 2 || s.Executions != 1 || s.Duplicates != 1 || s.Nudges != 1 {
		t.Fatalf("stats = %+v", s)
	}
	if !strings.Contains(out.String(), "duplicate call ignored") {
		t.Fatalf("output:\n%s", out.String())
	}
}

func TestDuplicateAfterNudgeStops(t *testing.T) {
	dup := infer.Result{ToolCalls: []infer.ToolCall{call("t1", "calculator", `{"expression":"23*17"}`)}}
	a, _, out := testAgent(t, false, dup, dup, dup)
	s, err := a.run(context.Background(), "算一下")
	if !errors.Is(err, errLoop) {
		t.Fatalf("err = %v, want errLoop", err)
	}
	if s.Steps != 3 || s.ToolCalls != 3 || s.Executions != 1 || s.Nudges != 1 || s.Answered {
		t.Fatalf("stats = %+v", s)
	}
	if !strings.Contains(err.Error(), "calculator") || !strings.Contains(out.String(), "no final answer") {
		t.Fatalf("err = %v\noutput:\n%s", err, out.String())
	}
}

func TestMaxStepsStopsWithoutAnswer(t *testing.T) {
	a, _, out := testAgent(t, false,
		infer.Result{ToolCalls: []infer.ToolCall{call("t1", "calculator", `{"expression":"1+1"}`)}},
		infer.Result{ToolCalls: []infer.ToolCall{call("t2", "calculator", `{"expression":"2+1"}`)}},
		infer.Result{ToolCalls: []infer.ToolCall{call("t3", "calculator", `{"expression":"3+1"}`)}},
	)
	a.maxSteps = 2
	s, err := a.run(context.Background(), "一直算")
	if !errors.Is(err, errMaxSteps) {
		t.Fatalf("err = %v, want errMaxSteps", err)
	}
	if s.Steps != 2 || s.ToolCalls != 2 || s.Answered {
		t.Fatalf("stats = %+v", s)
	}
	if !strings.Contains(err.Error(), "2 steps") || !strings.Contains(out.String(), "no final answer") {
		t.Fatalf("err = %v\noutput:\n%s", err, out.String())
	}
}

func TestRequiredModeIsPassedThrough(t *testing.T) {
	a, fake, _ := testAgent(t, true,
		infer.Result{ToolCalls: []infer.ToolCall{call("t1", "clock", `{"timezone":"UTC"}`)}},
		infer.Result{Text: "现在 08:30 UTC。"},
	)
	a.choice = "required"
	s, err := a.run(context.Background(), "现在几点")
	if err != nil || !s.Answered {
		t.Fatalf("run = %+v, %v", s, err)
	}
	for i, opt := range fake.options {
		if string(opt.ToolChoice) != `"required"` {
			t.Fatalf("request %d tool_choice = %s", i+1, opt.ToolChoice)
		}
	}
}

func TestFailedCallCanBeRetried(t *testing.T) {
	// A failed tool call is not remembered as a duplicate, so the model may
	// send the same arguments again after correcting the problem.
	a, _, _ := testAgent(t, false,
		infer.Result{ToolCalls: []infer.ToolCall{call("t1", "calculator", `{"expression":"1/0"}`)}},
		infer.Result{ToolCalls: []infer.ToolCall{call("t2", "calculator", `{"expression":"1/0"}`)}},
		infer.Result{Text: "0 不能作除数。"},
	)
	s, err := a.run(context.Background(), "算一下")
	if err != nil {
		t.Fatal(err)
	}
	if !s.Answered || s.Executions != 2 || s.Duplicates != 0 || s.Nudges != 0 {
		t.Fatalf("stats = %+v", s)
	}
}

func TestTruncatedAnswerStops(t *testing.T) {
	a, _, _ := testAgent(t, false, infer.Result{
		Text:         "北京是中国的",
		FinishReason: "length",
	})
	s, err := a.run(context.Background(), "介绍一下北京")
	if err == nil || !strings.Contains(err.Error(), "cut off at the -max-tokens budget") {
		t.Fatalf("err = %v", err)
	}
	if s.Answered {
		t.Fatalf("truncated answer counted as answered: %+v", s)
	}
}

func TestEmptyTruncatedStepNamesBudget(t *testing.T) {
	a, _, _ := testAgent(t, false, infer.Result{FinishReason: "length"})
	_, err := a.run(context.Background(), "算一下")
	if err == nil || !strings.Contains(err.Error(), "-max-tokens budget (512) before producing an answer") {
		t.Fatalf("err = %v", err)
	}
}

func TestQuietTranscript(t *testing.T) {
	a, _, out := testAgent(t, true,
		infer.Result{ToolCalls: []infer.ToolCall{call("t1", "calculator", `{"expression":"23*17"}`)}},
		infer.Result{Text: "391。"},
	)
	a.color = true // paint must still suppress escapes in quiet mode
	if _, err := a.run(context.Background(), "算一下"); err != nil {
		t.Fatal(err)
	}
	text := out.String()
	for _, want := range []string{"[user] 算一下", "[tool] calculator", "[result] 391", "[assistant] 391。", "summary: 2 steps"} {
		if !strings.Contains(text, want) {
			t.Errorf("quiet output missing %q:\n%s", want, text)
		}
	}
	if strings.Contains(text, "── step") || strings.Contains(text, "\x1b[") {
		t.Errorf("quiet output has headers or colors:\n%s", text)
	}
}

func TestEmptyAnswerIsAnError(t *testing.T) {
	a, _, _ := testAgent(t, false, infer.Result{})
	s, err := a.run(context.Background(), "你好")
	if err == nil || !strings.Contains(err.Error(), "neither text nor a tool call") {
		t.Fatalf("err = %v, stats = %+v", err, s)
	}
}

func TestCallArgumentsRenderCompactly(t *testing.T) {
	var c infer.ToolCall
	if err := json.Unmarshal([]byte(`{"id":"x","type":"function","function":{"name":"note","arguments":"{ \"action\" : \"write\", \"name\" : \"a\", \"text\" : \"b\" }"}}`), &c); err != nil {
		t.Fatal(err)
	}
	if got := compactJSON(c.Function.Arguments); got != `{"action":"write","name":"a","text":"b"}` {
		t.Fatalf("compactJSON = %s", got)
	}
	if got := compactJSON("not json"); got != "not json" {
		t.Fatalf("compactJSON fallback = %s", got)
	}
	if got := oneLine("北京欢迎你", 2); got != "北京…" {
		t.Fatalf("oneLine cut a multi-byte character: %q", got)
	}
}
