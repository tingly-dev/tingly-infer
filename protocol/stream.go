package protocol

import (
	"encoding/json"
)

// ChatStream builds the OpenAI Chat Completions SSE events as pure byte
// slices. The transport writes each event, flushes, and decides when to send
// the SSE headers (on the first event, so a rejected request can still answer
// with a status code). No writer is involved here.
type ChatStream struct {
	ID, Model string
	// RequestID is echoed in the final chunk and in a failure event so a
	// client can correlate the stream without exposing its content.
	RequestID string
	Created   int64
	started   bool
}

// NewChatStream returns a stream with the identifiers the caller chose.
func NewChatStream(id, model, requestID string, created int64) *ChatStream {
	return &ChatStream{ID: id, Model: model, RequestID: requestID, Created: created}
}

// Started reports whether the role event has been produced.
func (s *ChatStream) Started() bool { return s.started }

// Start returns the role event, or nothing when the stream already started.
// A transport calls it explicitly when it must send headers before the first
// content delta.
func (s *ChatStream) Start() ([][]byte, error) { return s.start() }

// Content returns the events for one text delta, prefixed by the role event on
// the first call.
func (s *ChatStream) Content(text string) ([][]byte, error) {
	out, err := s.start()
	if err != nil {
		return nil, err
	}
	frame, err := s.chunk(map[string]string{"content": text}, nil, nil)
	if err != nil {
		return nil, err
	}
	return append(out, frame), nil
}

// Call returns the two tool-call deltas for one call, so clients can correlate
// arguments by index. Never split or expose unvalidated model syntax as
// assistant content.
func (s *ChatStream) Call(index int, call ToolCall) ([][]byte, error) {
	out, err := s.start()
	if err != nil {
		return nil, err
	}
	send := func(delta map[string]any) ([][]byte, error) {
		delta["index"] = index
		frame, err := s.chunk(map[string]any{"tool_calls": []any{delta}}, nil, nil)
		if err != nil {
			return nil, err
		}
		return [][]byte{frame}, nil
	}
	first, err := send(map[string]any{"id": call.ID, "type": "function", "function": map[string]string{"name": call.Function.Name, "arguments": ""}})
	if err != nil {
		return nil, err
	}
	second, err := send(map[string]any{"function": map[string]string{"arguments": call.Function.Arguments}})
	if err != nil {
		return nil, err
	}
	return append(out, append(first, second...)...), nil
}

// Finish returns the final choice event, an optional usage-only event and the
// [DONE] sentinel.
func (s *ChatStream) Finish(result ChatResult, includeUsage bool) [][]byte {
	out, err := s.start()
	if err != nil {
		return nil
	}
	frame, err := s.chunk(map[string]string{}, result.FinishReason, nil)
	if err != nil {
		return nil
	}
	out = append(out, frame)
	if includeUsage {
		usage, err := s.chunk(nil, nil, result.Usage())
		if err != nil {
			return nil
		}
		out = append(out, usage)
	}
	return append(out, doneEvent())
}

// Failure returns the terminal server-error event for an interrupted stream.
func (s *ChatStream) Failure() []byte {
	return failureEvent(s.RequestID)
}

func (s *ChatStream) start() ([][]byte, error) {
	if s.started {
		return nil, nil
	}
	s.started = true
	frame, err := s.chunk(map[string]string{"role": "assistant", "content": ""}, nil, nil)
	if err != nil {
		return nil, err
	}
	return [][]byte{frame}, nil
}

func (s *ChatStream) chunk(delta any, reason any, counts map[string]any) ([]byte, error) {
	choices := []any{}
	if counts == nil {
		choices = append(choices, map[string]any{"index": 0, "delta": delta, "finish_reason": reason})
	}
	frame := map[string]any{"object": "chat.completion.chunk", "model": s.Model, "id": s.ID, "created": s.Created, "choices": choices}
	if reason != nil && s.RequestID != "" {
		frame["request_id"] = s.RequestID
	}
	if counts != nil {
		frame["usage"] = counts
	}
	return sseEvent(frame)
}

// CompletionStream builds the legacy text_completion SSE events. The first
// frame carries the echoed prompt, then one frame per generated delta.
type CompletionStream struct {
	ID, Model, RequestID string
	Echo                 string
	Created              int64
	started              bool
}

// NewCompletionStream returns a completion stream. echo is prefixed to the
// first choice frame when the request asked to echo the prompt.
func NewCompletionStream(id, model, requestID, echo string, created int64) *CompletionStream {
	return &CompletionStream{ID: id, Model: model, RequestID: requestID, Echo: echo, Created: created}
}

// Started reports whether the first frame has been produced.
func (s *CompletionStream) Started() bool { return s.started }

// Start returns the first (echo) event, or nothing when the stream already
// started.
func (s *CompletionStream) Start() ([][]byte, error) { return s.start() }

// Content returns the events for one text delta, prefixed by the echo frame on
// the first call.
func (s *CompletionStream) Content(text string) ([][]byte, error) {
	out, err := s.start()
	if err != nil {
		return nil, err
	}
	frame, err := s.frame([]any{s.choice(text, nil)}, nil)
	if err != nil {
		return nil, err
	}
	return append(out, frame), nil
}

// Finish returns the final choice event, an optional usage-only event and the
// [DONE] sentinel. Streaming accepts one prompt, so the index is zero.
func (s *CompletionStream) Finish(result ChatResult, includeUsage bool) [][]byte {
	out, err := s.start()
	if err != nil {
		return nil
	}
	frame, err := s.frame([]any{s.choice("", result.FinishReason)}, nil)
	if err != nil {
		return nil
	}
	out = append(out, frame)
	if includeUsage {
		u := map[string]any{"prompt_tokens": result.PromptTokens, "completion_tokens": result.CompletionTokens,
			"total_tokens": result.PromptTokens + result.CompletionTokens}
		usage, err := s.frame([]any{}, u)
		if err != nil {
			return nil
		}
		out = append(out, usage)
	}
	return append(out, doneEvent())
}

// Failure returns the terminal server-error event for an interrupted stream.
func (s *CompletionStream) Failure() []byte { return failureEvent(s.RequestID) }

func (s *CompletionStream) start() ([][]byte, error) {
	if s.started {
		return nil, nil
	}
	s.started = true
	frame, err := s.frame([]any{s.choice(s.Echo, nil)}, nil)
	if err != nil {
		return nil, err
	}
	return [][]byte{frame}, nil
}

func (s *CompletionStream) choice(text string, reason any) map[string]any {
	return map[string]any{"index": 0, "text": text, "logprobs": nil, "finish_reason": reason}
}

func (s *CompletionStream) frame(choices []any, usage map[string]any) ([]byte, error) {
	out := map[string]any{"id": s.ID, "object": "text_completion", "created": s.Created, "model": s.Model, "choices": choices}
	if usage != nil {
		out["usage"] = usage
	}
	return sseEvent(out)
}

func sseEvent(v any) ([]byte, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return []byte("data: " + string(data) + "\n\n"), nil
}

func doneEvent() []byte { return []byte("data: [DONE]\n\n") }

func failureEvent(requestID string) []byte {
	body := map[string]any{"error": map[string]any{"type": "server_error", "message": "inference interrupted", "param": nil, "code": nil}}
	if requestID != "" {
		body["request_id"] = requestID
	}
	data, err := json.Marshal(body)
	if err != nil {
		return nil
	}
	return []byte("data: " + string(data) + "\n\n")
}
