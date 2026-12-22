package server

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/protocol"
)

// handleCompletions serves POST /v1/completions. It is a thin compatibility
// wrapper over the chat run: the prompt becomes one user message and the raw
// option skips the model's chat template. Admission, metrics, tracing, prefix
// reuse and session handling are the same as chat.
func handleCompletions(w http.ResponseWriter, r *http.Request, routes map[string]Run) {
	r, trace := beginRequest(w, r)
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	failWith := func(err error) { respondProtocolError(w, trace, err) }
	r.Body = limitBody(w, r.Body, protocol.MaxTextBytes)
	wire, err := protocol.ParseCompletionRequest(r.Body)
	if err != nil {
		failWith(err)
		return
	}
	if !wire.Stream && wire.StreamOptions != nil {
		failWith(protocol.Invalid("stream_options", "stream_options requires stream=true"))
		return
	}
	target, ok := routes[wire.Model]
	if !ok {
		respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
		return
	}
	prompts, err := protocol.ParseCompletionPrompt(wire.Prompt)
	if err != nil {
		failWith(err)
		return
	}
	if wire.Stream && len(prompts) != 1 {
		failWith(protocol.Invalid("prompt", "streaming requires a single prompt string"))
		return
	}
	opt, err := wire.Options()
	if err != nil {
		failWith(err)
		return
	}
	options := toContractsOptions(opt)
	if untrustedIdentity(r) {
		fail(400, identityRejection)
		return
	}
	if options.Identity = identityFrom(r.Context()); !options.Identity.IsZero() {
		options.Prefix = cache.PrefixKey{Scope: "http:" + r.Header.Get("Authorization")}
	}
	session := contracts.SessionRequest{Key: r.Header.Get(SessionHeader), Owner: "http:" + r.Header.Get("Authorization"), Publish: func(key string) {
		w.Header().Set(SessionHeader, key)
		w.Header().Set("Cache-Control", "no-store")
	}}
	var stream *completionStream
	var emit func(string) error
	if wire.Stream {
		echo := ""
		if wire.Echo {
			echo = prompts[0]
		}
		stream = newCompletionStream(w, wire.Model, trace.ID(), echo)
		emit = stream.content
	}
	trace.Decoded()
	created := time.Now()
	results := make([]protocol.ChatResult, len(prompts))
	for i, prompt := range prompts {
		messages := []contracts.Message{{Role: "user", Content: prompt}}
		result, err := target(r.Context(), messages, options, emit, session)
		if err != nil {
			w.Header().Del(SessionHeader)
			if stream != nil {
				if stream.started {
					stream.failure()
					return
				}
				writeCompletionRunError(w, r, trace, err)
				return
			}
			writeCompletionRunError(w, r, trace, err)
			return
		}
		if stream != nil {
			stream.Finish(result, wire.StreamOptions != nil && wire.StreamOptions.IncludeUsage)
			return
		}
		results[i] = toProtocolResult(result)
	}
	data, err := protocol.EncodeCompletionResponse(created, wire.Model, prompts, results, wire.Echo, wire.Logprobs != nil)
	if err != nil {
		fail(500, contracts.ErrBackend.Error())
		return
	}
	respondBytes(w, 200, data)
}

// writeCompletionRunError maps a run failure to the legacy route's status. It
// mirrors the chat and embedding routes so clients see one error contract.
func writeCompletionRunError(w http.ResponseWriter, r *http.Request, trace *observe.Trace, err error) {
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
		fail(protocol.StatusGatewayTimeout, "request deadline exceeded")
		return
	}
	if r.Context().Err() != nil {
		return
	}
	var overflow *contracts.ContextOverflowError
	if errors.As(err, &overflow) {
		respond(w, 400, errorBodyID(400, overflow.Error(), "prompt", "context_length_exceeded", trace.ID()))
		return
	}
	if errors.Is(err, scheduler.ErrBusy) {
		w.Header().Set("Retry-After", "1")
		fail(429, err.Error())
		return
	}
	if errors.Is(err, cache.ErrStale) {
		fail(409, err.Error())
		return
	}
	if errors.Is(err, contracts.ErrBackend) {
		fail(500, contracts.ErrBackend.Error())
		return
	}
	fail(400, err.Error())
}

// completionStream writes the legacy text_completion SSE shape. The first
// frame carries the echoed prompt, then one frame per generated delta. The
// event bytes come from protocol.CompletionStream.
type completionStream struct {
	w       http.ResponseWriter
	inner   *protocol.CompletionStream
	started bool
}

func newCompletionStream(w http.ResponseWriter, model, requestID, echo string) *completionStream {
	now := time.Now()
	return &completionStream{w: w, inner: protocol.NewCompletionStream(fmt.Sprintf("cmpl-%d", now.UnixNano()), model, requestID, echo, now.Unix())}
}

func (s *completionStream) start() error {
	if s.started {
		return nil
	}
	s.started = true
	events, err := s.inner.Start()
	if err != nil {
		return err
	}
	setSSEHeaders(s.w)
	return writeSSE(s.w, events)
}

func (s *completionStream) content(text string) error {
	if err := s.start(); err != nil {
		return err
	}
	events, err := s.inner.Content(text)
	if err != nil {
		return err
	}
	return writeSSE(s.w, events)
}

// Finish writes the final choice frame, optionally a usage-only frame, then
// the [DONE] sentinel. Streaming accepts one prompt, so the index is zero.
func (s *completionStream) Finish(result contracts.Result, includeUsage bool) {
	if s.start() != nil {
		return
	}
	writeSSE(s.w, s.inner.Finish(toProtocolResult(result), includeUsage))
}

func (s *completionStream) failure() {
	writeSSE(s.w, [][]byte{s.inner.Failure()})
}
