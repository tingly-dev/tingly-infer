package protocol

import (
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"
)

func parseError(t *testing.T, err error) *Error {
	t.Helper()
	var pe *Error
	if !errors.As(err, &pe) {
		t.Fatalf("want *protocol.Error, got %T: %v", err, err)
	}
	return pe
}

func TestParseChatRequestFixture(t *testing.T) {
	f, err := os.Open("testdata/chat_request.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	req, err := ParseChatRequest(f)
	if err != nil {
		t.Fatal(err)
	}
	if req.Model != "m" || len(req.Messages) != 1 {
		t.Fatalf("request %+v", req)
	}
	m := req.Messages[0]
	// Ordered text, image and audio parts become blocks.
	if m.Role != "user" || len(m.Blocks) != 3 {
		t.Fatalf("message %+v", m)
	}
	if m.Blocks[0].Type != BlockText || m.Blocks[0].Text != "a" {
		t.Fatalf("text block %+v", m.Blocks[0])
	}
	if m.Blocks[1].Type != BlockImage || m.Blocks[1].Source == nil || m.Blocks[1].Source.MediaType != "image/png" {
		t.Fatalf("image block %+v", m.Blocks[1])
	}
	if m.Blocks[2].Type != BlockAudio || m.Blocks[2].Source == nil || m.Blocks[2].Source.MediaType != "audio/wav" {
		t.Fatalf("audio block %+v", m.Blocks[2])
	}
	if m.Content != "" {
		t.Fatalf("media content should stay in blocks: %q", m.Content)
	}
	opt, err := req.Options()
	if err != nil {
		t.Fatal(err)
	}
	if len(opt.Stop) != 1 || opt.Stop[0] != "x" || opt.ResponseFormat == nil || opt.ResponseFormat.Type != "json_object" {
		t.Fatalf("options %+v", opt)
	}
	if opt.Adapter != "tone" || opt.AdapterScale != 1 || opt.MaxTokens != 0 || !opt.FitContext {
		t.Fatalf("adapter/defaults %+v", opt)
	}
}

func TestParseChatRequestDeveloperRole(t *testing.T) {
	req, err := ParseChatRequest(strings.NewReader(`{"model":"m","messages":[{"role":"developer","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if req.Messages[0].Role != "system" || req.Messages[0].Content != "hi" {
		t.Fatalf("%+v", req.Messages[0])
	}
}

func TestParseChatRequestRejections(t *testing.T) {
	cases := []struct {
		name, body string
		status     int
		want       string
		code       string
		options    bool
	}{
		{"unknown field", `{"model":"m","messages":[],"priority":9}`, 400, "unsupported parameter: priority", "unsupported_parameter", false},
		{"trailing object", `{"model":"m"} {}`, 400, "expected a single JSON object", "", false},
		{"wrong type", `{"model":"m","messages":"x"}`, 400, "invalid type for messages", "", false},
		{"remote image", `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`, 400, "remote image URLs", "", false},
		{"missing schema", `{"model":"m","messages":[],"response_format":{"type":"json_schema"}}`, 400, "json_schema needs", "", true},
		{"stop shape", `{"model":"m","stop":3}`, 400, "stop must be", "", true},
		{"adapter scale", `{"model":"m","adapter_scale":1}`, 400, "adapter_scale requires adapter", "", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req, err := ParseChatRequest(strings.NewReader(tc.body))
			if err == nil && tc.options {
				_, err = req.Options()
			}
			if err == nil {
				t.Fatal("expected an error")
			}
			pe := parseError(t, err)
			if pe.Status != tc.status || !strings.Contains(pe.Message, tc.want) || pe.Code != tc.code {
				t.Fatalf("%+v", pe)
			}
		})
	}
}

func TestDecodeJSONBodyLimit(t *testing.T) {
	var v map[string]any
	err := DecodeJSON(strings.NewReader(`{"a":"`+strings.Repeat("x", 100)+`"}`), 16, &v)
	if err == nil {
		t.Fatal("expected a limit error")
	}
	pe := parseError(t, err)
	if pe.Status != StatusRequestEntityTooLarge || pe.Message != "request body too large" {
		t.Fatalf("%+v", pe)
	}
}

func TestChatOptionsDefaults(t *testing.T) {
	req := ChatRequest{Model: "m"}
	opt, err := req.Options()
	if err != nil {
		t.Fatal(err)
	}
	if opt.MaxTokens != 0 || !opt.FitContext {
		t.Fatalf("omitted limit should fit the context: %+v", opt)
	}
	if req, err := (ChatRequest{Model: "m", MaxTokens: intPtr(5), MaxCompletionTokens: intPtr(5)}).Options(); err == nil || req.MaxTokens != 0 {
		t.Fatalf("both limits should fail: %+v %v", req, err)
	}
	if _, err := (ChatRequest{Model: "m", N: intPtr(2)}).Options(); err == nil || !strings.Contains(err.Error(), "n=1") {
		t.Fatal(err)
	}
}

func intPtr(v int) *int { return &v }

func TestParseCompletionPrompt(t *testing.T) {
	if got, err := ParseCompletionPrompt(json.RawMessage(`"hi"`)); err != nil || len(got) != 1 || got[0] != "hi" {
		t.Fatalf("%v %v", got, err)
	}
	for _, raw := range []string{``, `null`, `""`, `[]`, `[null]`, `[1]`} {
		if _, err := ParseCompletionPrompt(json.RawMessage(raw)); err == nil {
			t.Fatalf("%q should fail", raw)
		}
	}
}

func TestCompletionOptionsLegacyDefaults(t *testing.T) {
	req := CompletionRequest{Model: "m", Prompt: json.RawMessage(`"p"`)}
	opt, err := req.Options()
	if err != nil {
		t.Fatal(err)
	}
	if !opt.Raw || opt.MaxTokens != 16 || opt.Temperature != 1 || opt.FitContext {
		t.Fatalf("options %+v", opt)
	}
	if _, err := (CompletionRequest{Stream: true, Logprobs: intPtr(1)}).Options(); err == nil {
		t.Fatal("logprobs with stream should fail")
	}
}
