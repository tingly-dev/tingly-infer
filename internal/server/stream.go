package server

import (
	"fmt"
	"net/http"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/protocol"
)

// Delay the first event until input validation and prefill have succeeded.
// This leaves HTTP status codes available for a rejected request. The event
// bytes themselves come from protocol.ChatStream; this type only writes,
// flushes and owns the SSE headers.
type eventStream struct {
	w       http.ResponseWriter
	inner   *protocol.ChatStream
	started bool
}

func NewEventStream(w http.ResponseWriter, model string) *eventStream {
	return NewEventStreamWithID(w, model, "")
}

// NewEventStreamWithID fixes the correlation id before the first event, so the
// terminal chunk and a failure event always carry it.
func NewEventStreamWithID(w http.ResponseWriter, model, requestID string) *eventStream {
	now := time.Now()
	return &eventStream{w: w, inner: protocol.NewChatStream(fmt.Sprintf("chatcmpl-%d", now.UnixNano()), model, requestID, now.Unix())}
}

// Started reports whether the stream has emitted its first event. A handler
// uses it to decide between an SSE failure event and a JSON error response.
func (s *eventStream) Started() bool { return s.started }

func (s *eventStream) write(events [][]byte) error { return writeSSE(s.w, events) }

func (s *eventStream) start() error {
	if s.started {
		return nil
	}
	s.started = true
	events, err := s.inner.Start()
	if err != nil {
		return err
	}
	setSSEHeaders(s.w)
	return s.write(events)
}

func (s *eventStream) content(text string) error {
	if err := s.start(); err != nil {
		return err
	}
	events, err := s.inner.Content(text)
	if err != nil {
		return err
	}
	return s.write(events)
}

func (s *eventStream) Finish(result contracts.Result, includeUsage bool) {
	if s.start() != nil {
		return
	}
	s.write(s.inner.Finish(toProtocolResult(result), includeUsage))
}

func (s *eventStream) failure() {
	s.write([][]byte{s.inner.Failure()})
}

// Call is a pair of deltas so clients can correlate arguments by index.
// Never split or expose unvalidated model syntax as assistant content.
func (s *eventStream) Call(index int, call contracts.ToolCall) error {
	if err := s.start(); err != nil {
		return err
	}
	events, err := s.inner.Call(index, toProtocolToolCall(call))
	if err != nil {
		return err
	}
	return s.write(events)
}

// setSSEHeaders marks a response as an unbuffered event stream.
func setSSEHeaders(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Accel-Buffering", "no")
	w.Header().Set("X-Content-Type-Options", "nosniff")
}

// writeSSE writes encoded events and flushes after each one.
func writeSSE(w http.ResponseWriter, events [][]byte) error {
	for _, event := range events {
		if len(event) == 0 {
			continue
		}
		if _, err := w.Write(event); err != nil {
			return err
		}
		if err := http.NewResponseController(w).Flush(); err != nil {
			return err
		}
	}
	return nil
}
