package runtime

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/isolate"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// overflowHandler serves a fake backend with a small context window and the
// given overflow policy.
func overflowHandler(t *testing.T, p Policy, window int, script string) (*generation.Model, *fakeDecoder, http.Handler) {
	t.Helper()
	m, f := fakeModel(t, script)
	m.Window = window
	m.Tools = true
	h := modelHandler(map[string]*endpoint{"fake": {caps: Capabilities{Streaming: true, Tools: true}, generate: m.Chat, policy: p,
		admission: scheduler.NewAdmission(1, 0, 0), window: window, observations: new(observe.Recorder)}})
	return m, f, h
}

type overflowResponse struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Param   string `json:"param"`
		Code    string `json:"code"`
	} `json:"error"`
	Usage struct {
		Prompt     int `json:"prompt_tokens"`
		Truncated  int `json:"truncated_tokens"`
		Completion int `json:"completion_tokens"`
	} `json:"usage"`
	Choices []struct {
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
}

func postMessages(t *testing.T, h http.Handler, msgs []contracts.Message, fields map[string]any) (int, overflowResponse, string) {
	t.Helper()
	body := map[string]any{"model": "fake", "messages": msgs}
	for k, v := range fields {
		body[k] = v
	}
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	w := post(h, string(raw))
	var r overflowResponse
	_ = json.Unmarshal(w.Body.Bytes(), &r)
	return w.Code, r, w.Body.String()
}

func weatherTool(t *testing.T) contracts.Tool {
	t.Helper()
	var defs []contracts.Tool
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"weather","description":"look up weather","parameters":{"type":"object","properties":{}}}}]`), &defs); err != nil {
		t.Fatal(err)
	}
	return defs[0]
}

// Dropped tokens are exported as request metrics for successful truncations.
func TestContextOverflowMetrics(t *testing.T) {
	m, _ := fakeModel(t, "ok")
	m.Window, m.Tools = 80, true
	ep := &endpoint{caps: Capabilities{Streaming: true, Tools: true}, generate: m.Chat,
		policy: Policy{ContextOverflow: contracts.OverflowTruncate}, admission: scheduler.NewAdmission(1, 0, 0),
		window: 80, observations: new(observe.Recorder)}
	h := modelHandler(map[string]*endpoint{"fake": ep})
	msgs := []contracts.Message{
		{Role: "user", Content: strings.Repeat("o", 160)},
		{Role: "assistant", Content: "old"},
		{Role: "user", Content: "NEW"},
	}
	if status, _, body := postMessages(t, h, msgs, map[string]any{"max_tokens": 8}); status != 200 {
		t.Fatalf("status %d: %s", status, body)
	}
	got := ep.observations.Snapshot()
	if got.TruncatedRequests != 1 || got.TruncatedTokens == 0 {
		t.Fatalf("metrics %+v", got)
	}
}

// The default policy rejects a prompt plus output budget that exceeds the
// window with a 400 that names the prompt, context and max_tokens.
func TestContextOverflowErrorPolicy(t *testing.T) {
	_, f, h := overflowHandler(t, Policy{}, 64, "ok")
	status, r, body := postMessages(t, h, []contracts.Message{{Role: "user", Content: strings.Repeat("x", 300)}}, map[string]any{"max_tokens": 8})
	if status != 400 {
		t.Fatalf("status %d: %s", status, body)
	}
	if r.Error.Param != "messages" || r.Error.Code != "context_length_exceeded" || r.Error.Type != "invalid_request_error" {
		t.Fatalf("error object: %+v", r.Error)
	}
	for _, want := range []string{"prompt is", "context is 64", "max_tokens is 8"} {
		if !strings.Contains(r.Error.Message, want) {
			t.Fatalf("message %q lacks %q", r.Error.Message, want)
		}
	}
	if f.prompt != nil {
		t.Fatal("decoder ran for a rejected prompt")
	}
}

// Truncate drops complete older rounds and reports the dropped token count.
func TestContextOverflowTruncateOldestRounds(t *testing.T) {
	m, f, h := overflowHandler(t, Policy{ContextOverflow: contracts.OverflowTruncate}, 80, "ok")
	msgs := []contracts.Message{
		{Role: "user", Content: "OLD-" + strings.Repeat("o", 160)},
		{Role: "assistant", Content: "an old answer"},
		{Role: "user", Content: "NEW QUESTION"},
	}
	status, r, body := postMessages(t, h, msgs, map[string]any{"max_tokens": 8})
	if status != 200 {
		t.Fatalf("status %d: %s", status, body)
	}
	if r.Usage.Truncated <= 0 {
		t.Fatalf("no dropped tokens reported: %+v", r)
	}
	if r.Usage.Prompt == 0 || r.Usage.Prompt+8 > 80 {
		t.Fatalf("prompt %d does not fit with output 8 in 80", r.Usage.Prompt)
	}
	decoded, err := m.Tokens.Decode(f.prompt)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(decoded, "NEW QUESTION") || strings.Contains(decoded, "OLD-") || strings.Contains(decoded, "an old answer") {
		t.Fatalf("wrong history retained: %q", decoded)
	}
	if len(f.prompt) != r.Usage.Prompt {
		t.Fatalf("decoded prompt %d != reported %d", len(f.prompt), r.Usage.Prompt)
	}
}

// An omitted max_tokens is sized after truncation, so a long history still
// answers instead of failing on the full prompt.
func TestContextOverflowTruncateWithOmittedLimit(t *testing.T) {
	_, f, h := overflowHandler(t, Policy{ContextOverflow: contracts.OverflowTruncate}, 80, strings.Repeat("a", 16))
	msgs := []contracts.Message{
		{Role: "user", Content: strings.Repeat("o", 200)},
		{Role: "assistant", Content: "old"},
		{Role: "user", Content: "NEW"},
	}
	status, r, body := postMessages(t, h, msgs, nil)
	if status != 200 || r.Usage.Truncated <= 0 {
		t.Fatalf("status %d %+v %s", status, r, body)
	}
	if f.limit < 1 || len(f.prompt)+f.limit > 80 {
		t.Fatalf("limit %d leaves prompt %d over the window", f.limit, len(f.prompt))
	}
}

// Trimming the system prompt never splits a multi-byte rune.
func TestContextOverflowTruncateSystemRuneBoundary(t *testing.T) {
	m, f, h := overflowHandler(t, Policy{ContextOverflow: contracts.OverflowTruncate}, 48, "ok")
	system := strings.Repeat("系统提示。", 40)
	msgs := []contracts.Message{
		{Role: "system", Content: system},
		{Role: "user", Content: "请只回答：北京"},
	}
	status, r, body := postMessages(t, h, msgs, map[string]any{"max_tokens": 8})
	if status != 200 {
		t.Fatalf("status %d: %s", status, body)
	}
	if r.Usage.Truncated <= 0 || r.Usage.Prompt+8 > 48 {
		t.Fatalf("not trimmed into the window: %+v", r)
	}
	decoded, err := m.Tokens.Decode(f.prompt)
	if err != nil {
		t.Fatal(err)
	}
	if !utf8.ValidString(decoded) || strings.ContainsRune(decoded, '�') {
		t.Fatalf("system trim split a rune: %q", decoded)
	}
	if !strings.Contains(decoded, "请只回答：北京") {
		t.Fatalf("user turn lost: %q", decoded)
	}
}

// Dropping the oldest round keeps every tool result with, and only with, its
// tool_use: the whole call/result/follow-up round goes together.
func TestContextOverflowTruncateKeepsToolPairs(t *testing.T) {
	// ChatML adds a fixed ~530-token tool instruction block.
	m, f, h := overflowHandler(t, Policy{ContextOverflow: contracts.OverflowTruncate}, 700, "ok")
	call := contracts.ToolCall{ID: "call_1", Type: "function"}
	call.Function.Name = "weather"
	call.Function.Arguments = `{}`
	msgs := []contracts.Message{
		{Role: "user", Content: "OLD-" + strings.Repeat("o", 160)},
		{Role: "assistant", ToolCalls: []contracts.ToolCall{call}},
		{Role: "tool", ToolCallID: "call_1", Content: "sunny"},
		{Role: "assistant", Content: "an old answer"},
		{Role: "user", Content: "NEW QUESTION"},
	}
	status, r, body := postMessages(t, h, msgs, map[string]any{"max_tokens": 8, "tools": []contracts.Tool{weatherTool(t)}})
	if status != 200 {
		t.Fatalf("status %d: %s", status, body)
	}
	if r.Usage.Truncated <= 0 {
		t.Fatalf("oldest round was not dropped: %+v", r)
	}
	decoded, err := m.Tokens.Decode(f.prompt)
	if err != nil {
		t.Fatal(err)
	}
	// The declared tool remains in the prompt; its old call and result must not.
	for _, gone := range []string{"call_1", "sunny", "an old answer", "OLD-"} {
		if strings.Contains(decoded, gone) {
			t.Fatalf("dropped round leaked %q into %q", gone, decoded)
		}
	}
	if !strings.Contains(decoded, "NEW QUESTION") {
		t.Fatalf("latest turn lost: %q", decoded)
	}
}

// A single huge user turn cannot be split, so truncate reports the failure
// rather than silently sending a partial message.
func TestContextOverflowTruncateCannotSplitLastTurn(t *testing.T) {
	_, f, h := overflowHandler(t, Policy{ContextOverflow: contracts.OverflowTruncate}, 48, "ok")
	status, r, body := postMessages(t, h, []contracts.Message{{Role: "user", Content: strings.Repeat("x", 400)}}, map[string]any{"max_tokens": 8})
	if status != 400 {
		t.Fatalf("status %d: %s", status, body)
	}
	if r.Error.Code != "context_length_exceeded" || !strings.Contains(r.Error.Message, "after truncation") {
		t.Fatalf("error %+v", r.Error)
	}
	if f.prompt != nil {
		t.Fatal("decoder ran for an unfittable prompt")
	}
}

// An isolated worker keeps the counted overflow fields across the wire, so the
// host returns the same 400 body and typed error as an in-process run.
func TestContextOverflowWorkerWire(t *testing.T) {
	in := &contracts.ContextOverflowError{PromptTokens: 780, Context: 512, MaxTokens: 32}
	code := errorCode(in)
	if code != "context" {
		t.Fatalf("wire code %q", code)
	}
	out := wireError(&isolate.Error{Code: code, Message: in.Error(), Detail: errorDetail(in)})
	var got *contracts.ContextOverflowError
	if !errors.As(out, &got) || got.PromptTokens != 780 || got.Context != 512 || got.MaxTokens != 32 {
		t.Fatalf("round trip %v", out)
	}
	if !errors.Is(out, contracts.ErrContextOverflow) {
		t.Fatalf("sentinel lost: %v", out)
	}
}
