package protocol

import (
	"bytes"
	"encoding/json"
	"os"
	"testing"
	"time"
)

var goldenNow = time.Unix(1700000000, 123456789)

func golden(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return bytes.TrimSuffix(data, []byte("\n"))
}

func TestEncodeChatResponseGolden(t *testing.T) {
	got, err := EncodeChatResponse(goldenNow, "m", ChatResult{
		Text: "hello", FinishReason: "stop",
		PromptTokens: 3, CompletionTokens: 2, CachedTokens: 1,
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	if want := golden(t, "chat_response.json"); !bytes.Equal(got, want) {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
}

func TestEncodeChatResponseToolCall(t *testing.T) {
	call := ToolCall{ID: "c1", Type: "function"}
	call.Function.Name = "f"
	call.Function.Arguments = "{}"
	got, err := EncodeChatResponse(goldenNow, "m", ChatResult{ToolCalls: []ToolCall{call}, FinishReason: "tool_calls"}, false)
	if err != nil {
		t.Fatal(err)
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content   *string    `json:"content"`
				ToolCalls []ToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(got, &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices) != 1 || out.Choices[0].Message.Content != nil || len(out.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("%s", got)
	}
}

func TestEncodeCompletionResponseGolden(t *testing.T) {
	got, err := EncodeCompletionResponse(goldenNow, "m", []string{"Hello"},
		[]ChatResult{{Text: " world", FinishReason: "stop", PromptTokens: 2, CompletionTokens: 1}}, true, false)
	if err != nil {
		t.Fatal(err)
	}
	if want := golden(t, "completion_response.json"); !bytes.Equal(got, want) {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
}

func TestEncodeEmbeddingsResponseGolden(t *testing.T) {
	got, err := EncodeEmbeddingsResponse("emb", [][]float32{{0.5, -1}}, 7)
	if err != nil {
		t.Fatal(err)
	}
	if want := golden(t, "embeddings_response.json"); !bytes.Equal(got, want) {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
}

func TestEncodeImageResponseGolden(t *testing.T) {
	got, err := EncodeImageResponse(goldenNow, [][]byte{{1, 2, 3}}, ImageUsage{
		Images: 1, Steps: 1, Megapixels: 0.5, QueueWait: 2 * time.Millisecond, Duration: 3 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	if want := golden(t, "image_response.json"); !bytes.Equal(got, want) {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
}

func TestEncodeRerankResponseGolden(t *testing.T) {
	got, err := EncodeRerankResponse(goldenNow, "emb", []RerankResult{{Index: 1, Score: 0.75, Document: "b", HasDocument: true}}, 4)
	if err != nil {
		t.Fatal(err)
	}
	if want := golden(t, "rerank_response.json"); !bytes.Equal(got, want) {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
}

func TestEncodeTranscriptionGolden(t *testing.T) {
	result := SpeechResult{Text: "hi", Language: "en", Task: "translate", Audio: 1500 * time.Millisecond,
		Segments: []SpeechSegment{{Text: "hi", Start: 250 * time.Millisecond, End: 1500 * time.Millisecond}}}
	got, ct, err := EncodeTranscription(result, "verbose_json")
	if err != nil {
		t.Fatal(err)
	}
	if ct != "application/json" {
		t.Fatalf("content type %q", ct)
	}
	if want := golden(t, "transcription_verbose.json"); !bytes.Equal(got, want) {
		t.Fatalf("got  %s\nwant %s", got, want)
	}

	text, ct, err := EncodeTranscription(SpeechResult{Text: "plain"}, "text")
	if err != nil || string(text) != "plain" || ct != "text/plain; charset=utf-8" {
		t.Fatalf("%q %q %v", text, ct, err)
	}
}

func TestChatStreamEvents(t *testing.T) {
	s := NewChatStream("chatcmpl-1", "m", "rid", goldenNow.Unix())
	if s.Started() {
		t.Fatal("stream started before any event")
	}
	start, err := s.Start()
	if err != nil || len(start) != 1 || !bytes.Contains(start[0], []byte(`"role":"assistant"`)) {
		t.Fatalf("%q %v", start, err)
	}
	if again, err := s.Start(); err != nil || len(again) != 0 {
		t.Fatalf("second start %q %v", again, err)
	}
	content, err := s.Content("hi")
	if err != nil || len(content) != 1 || !bytes.HasPrefix(content[0], []byte("data: ")) || !bytes.HasSuffix(content[0], []byte("\n\n")) {
		t.Fatalf("%q %v", content, err)
	}
	var frame struct {
		Choices []struct {
			Delta struct{ Content string } `json:"delta"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(bytes.TrimSuffix(bytes.TrimPrefix(content[0], []byte("data: ")), []byte("\n\n")), &frame); err != nil {
		t.Fatal(err)
	}
	if frame.Choices[0].Delta.Content != "hi" {
		t.Fatalf("%s", content[0])
	}
	call := ToolCall{ID: "c1"}
	call.Function.Name = "f"
	call.Function.Arguments = "{}"
	events, err := s.Call(1, call)
	if err != nil || len(events) != 2 {
		t.Fatalf("%d %v", len(events), err)
	}
	finish := s.Finish(ChatResult{FinishReason: "tool_calls", PromptTokens: 1, CompletionTokens: 2}, true)
	if len(finish) != 3 || string(finish[2]) != "data: [DONE]\n\n" ||
		!bytes.Contains(finish[0], []byte(`"finish_reason":"tool_calls"`)) ||
		!bytes.Contains(finish[0], []byte(`"request_id":"rid"`)) ||
		!bytes.Contains(finish[1], []byte(`"usage"`)) {
		t.Fatalf("%q", finish)
	}
}

func TestCompletionStreamEvents(t *testing.T) {
	s := NewCompletionStream("cmpl-1", "m", "", "Hello", goldenNow.Unix())
	start, err := s.Start()
	if err != nil || len(start) != 1 || !bytes.Contains(start[0], []byte(`"text":"Hello"`)) {
		t.Fatalf("%q %v", start, err)
	}
	content, err := s.Content(" world")
	if err != nil || len(content) != 1 || !bytes.Contains(content[0], []byte(`"text":" world"`)) {
		t.Fatalf("%q %v", content, err)
	}
	finish := s.Finish(ChatResult{FinishReason: "stop", PromptTokens: 2, CompletionTokens: 1}, true)
	if len(finish) != 3 || string(finish[2]) != "data: [DONE]\n\n" {
		t.Fatalf("%q", finish)
	}
	if !bytes.Contains(finish[1], []byte(`"usage"`)) {
		t.Fatalf("%q", finish[1])
	}
}

func TestFailureEvent(t *testing.T) {
	s := NewChatStream("id", "m", "rid", 0)
	body := s.Failure()
	if !bytes.Contains(body, []byte(`"message":"inference interrupted"`)) || !bytes.Contains(body, []byte(`"request_id":"rid"`)) {
		t.Fatalf("%s", body)
	}
}

func TestErrorBody(t *testing.T) {
	body := ErrorBody(404, "missing", "model", "model_not_found", "rid")
	e := body["error"].(map[string]any)
	if e["type"] != "not_found_error" || e["param"] != "model" || e["code"] != "model_not_found" || body["request_id"] != "rid" {
		t.Fatalf("%+v", body)
	}
	pe := &Error{Status: 500, Message: "boom"}
	if got := ErrorResponse(pe, "")["error"].(map[string]any)["type"]; got != "server_error" {
		t.Fatalf("%v", got)
	}
}
