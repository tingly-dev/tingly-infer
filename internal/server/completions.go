package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// completionRequest is the supported subset of the legacy OpenAI Completions
// inputs. Plain prompt completion is deprecated in the OpenAI API; Infer keeps
// it only for client compatibility and routes it through the chat engine with
// a raw template, so no chat template is applied. Unknown fields are rejected.
type completionRequest struct {
	Model     string          `json:"model"`
	Prompt    json.RawMessage `json:"prompt"`
	MaxTokens *int            `json:"max_tokens"`
	// Temperature nil takes the legacy OpenAI default of 1, unlike the chat
	// route where an omitted temperature is greedy.
	Temperature *float64        `json:"temperature"`
	TopP        float64         `json:"top_p"`
	Stop        json.RawMessage `json:"stop"`
	Seed        *int64          `json:"seed"`
	Stream      bool            `json:"stream"`
	Echo        bool            `json:"echo"`
	N           *int            `json:"n"`
	// Logprobs is the legacy integer form: 0 keeps only the chosen token's
	// log-probability, 1..5 keeps that many alternatives.
	Logprobs      *int `json:"logprobs"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	// User is accepted for SDK compatibility and ignored, exactly as on the
	// chat route. Identity comes only from trusted middleware.
	User string `json:"user"`
}

// maxCompletionLogprobs is OpenAI's legacy upper bound.
const maxCompletionLogprobs = 5

// maxCompletionPrompts bounds one request's prompt array. The route runs the
// prompts sequentially through the shared admission point, so an unbounded
// array in a 32 KiB body would fan out into thousands of generations.
const maxCompletionPrompts = 64

// options applies the completion fields to the shared chat options. The caller
// has already validated the prompt list shape.
func (req completionRequest) options() (contracts.ChatOptions, error) {
	if req.N != nil && *req.N != 1 {
		return contracts.ChatOptions{}, invalid("n", "only n=1 is supported")
	}
	if req.Logprobs != nil {
		if *req.Logprobs < 0 || *req.Logprobs > maxCompletionLogprobs {
			return contracts.ChatOptions{}, invalid("logprobs", "logprobs must be between 0 and %d", maxCompletionLogprobs)
		}
		if req.Stream {
			return contracts.ChatOptions{}, invalid("logprobs", "logprobs requires stream=false")
		}
		if req.Echo {
			return contracts.ChatOptions{}, invalid("logprobs", "logprobs cannot be combined with echo: prompt token log-probabilities are not available")
		}
	}
	stop, err := parseStop(req.Stop)
	if err != nil {
		return contracts.ChatOptions{}, err
	}
	if len(stop) > 4 {
		return contracts.ChatOptions{}, invalid("stop", "stop accepts at most 4 sequences")
	}
	// The legacy API defaults to 16 tokens and temperature 1. They differ from
	// the chat route, which leaves the budget to the model and decodes greedily
	// when temperature is omitted; matching the legacy defaults is the point of
	// this compatibility surface.
	limit := 16
	if req.MaxTokens != nil {
		limit = *req.MaxTokens
	}
	temperature := 1.0
	if req.Temperature != nil {
		temperature = *req.Temperature
	}
	seed := rand.Int64()
	if req.Seed != nil {
		seed = *req.Seed
	}
	logprobs, top := false, 0
	if req.Logprobs != nil {
		logprobs, top = true, *req.Logprobs
	}
	return contracts.ChatOptions{Raw: true, MaxTokens: limit,
		Temperature: temperature, TopP: req.TopP, Seed: seed, Stop: stop,
		Logprobs: logprobs, TopLogprobs: top}, nil
}

// parseCompletionPrompt accepts one prompt or an array of prompts. An array
// produces one completion per prompt, as the OpenAI route does. Empty prompts
// are rejected: the engine has no content to encode verbatim.
func parseCompletionPrompt(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, invalid("prompt", "prompt is required")
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		if one == "" {
			return nil, invalid("prompt", "prompt must not be empty")
		}
		return []string{one}, nil
	}
	var many []*string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, invalid("prompt", "prompt must be a string or an array of strings; token ID arrays are not supported")
	}
	if len(many) == 0 {
		return nil, invalid("prompt", "prompt array must contain at least one string")
	}
	if len(many) > maxCompletionPrompts {
		return nil, invalid("prompt", "prompt array accepts at most %d strings", maxCompletionPrompts)
	}
	out := make([]string, len(many))
	for i, text := range many {
		if text == nil {
			return nil, invalid("prompt", "prompt array must contain only strings")
		}
		if *text == "" {
			return nil, invalid("prompt", "prompt array entries must not be empty")
		}
		out[i] = *text
	}
	return out, nil
}

// handleCompletions serves POST /v1/completions. It is a thin compatibility
// wrapper over the chat run: the prompt becomes one user message and the raw
// option skips the model's chat template. Admission, metrics, tracing, prefix
// reuse and session handling are the same as chat.
func handleCompletions(w http.ResponseWriter, r *http.Request, routes map[string]Run) {
	r, trace := beginRequest(w, r)
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	failWith := func(err error) {
		var api *APIError
		if errors.As(err, &api) {
			respond(w, api.Status, errorBodyID(api.Status, api.Message, api.Param, api.Code, trace.ID()))
			return
		}
		fail(400, err.Error())
	}
	var req completionRequest
	d := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxTextBytes))
	d.DisallowUnknownFields()
	if err := d.Decode(&req); err != nil {
		failWith(decodeError(err))
		return
	}
	if d.Decode(new(any)) != io.EOF {
		fail(400, "expected a single JSON object")
		return
	}
	if !req.Stream && req.StreamOptions != nil {
		failWith(invalid("stream_options", "stream_options requires stream=true"))
		return
	}
	target, ok := routes[req.Model]
	if !ok {
		respond(w, 404, errorBodyID(404, "model unavailable, see /v1/models", "model", "model_not_found", trace.ID()))
		return
	}
	prompts, err := parseCompletionPrompt(req.Prompt)
	if err != nil {
		failWith(err)
		return
	}
	if req.Stream && len(prompts) != 1 {
		failWith(invalid("prompt", "streaming requires a single prompt string"))
		return
	}
	opt, err := req.options()
	if err != nil {
		failWith(err)
		return
	}
	if untrustedIdentity(r) {
		fail(400, identityRejection)
		return
	}
	if opt.Identity = identityFrom(r.Context()); !opt.Identity.IsZero() {
		opt.Prefix = cache.PrefixKey{Scope: "http:" + r.Header.Get("Authorization")}
	}
	session := contracts.SessionRequest{Key: r.Header.Get(SessionHeader), Owner: "http:" + r.Header.Get("Authorization"), Publish: func(key string) {
		w.Header().Set(SessionHeader, key)
		w.Header().Set("Cache-Control", "no-store")
	}}
	var stream *completionStream
	var emit func(string) error
	if req.Stream {
		echo := ""
		if req.Echo {
			echo = prompts[0]
		}
		stream = newCompletionStream(w, req.Model, trace.ID(), echo)
		emit = stream.content
	}
	trace.Decoded()
	created := time.Now()
	choices := make([]map[string]any, len(prompts))
	var total contracts.Result
	for i, prompt := range prompts {
		messages := []contracts.Message{{Role: "user", Content: prompt}}
		result, err := target(r.Context(), messages, opt, emit, session)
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
		total.PromptTokens += result.PromptTokens
		total.CompletionTokens += result.CompletionTokens
		total.CachedTokens += result.CachedTokens
		total.CacheWriteTokens += result.CacheWriteTokens
		total.CacheWrite1hTokens += result.CacheWrite1hTokens
		if stream != nil {
			stream.Finish(result, req.StreamOptions != nil && req.StreamOptions.IncludeUsage)
			return
		}
		text := result.Text
		if req.Echo {
			text = prompt + text
		}
		choices[i] = map[string]any{"index": i, "text": text, "finish_reason": result.FinishReason,
			"logprobs": completionLogprobs(req.Logprobs != nil, result)}
	}
	respond(w, 200, map[string]any{
		"id": fmt.Sprintf("cmpl-%d", created.UnixNano()), "object": "text_completion",
		"created": created.Unix(), "model": req.Model, "choices": choices,
		"usage": map[string]any{"prompt_tokens": total.PromptTokens, "completion_tokens": total.CompletionTokens,
			"total_tokens": total.PromptTokens + total.CompletionTokens},
	})
}

// writeCompletionRunError maps a run failure to the legacy route's status. It
// mirrors the chat and embedding routes so clients see one error contract.
func writeCompletionRunError(w http.ResponseWriter, r *http.Request, trace *observe.Trace, err error) {
	fail := func(status int, msg string) { respond(w, status, errorBodyID(status, msg, "", "", trace.ID())) }
	if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
		fail(http.StatusGatewayTimeout, "request deadline exceeded")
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

// completionLogprobs renders the legacy logprobs object. nil keeps the field
// null, matching a request without logprobs.
func completionLogprobs(requested bool, r contracts.Result) any {
	if !requested {
		return nil
	}
	tokens := make([]string, len(r.Logprobs))
	values := make([]float64, len(r.Logprobs))
	offsets := make([]int, len(r.Logprobs))
	// Legacy top_logprobs uses null for a token with no alternatives, not {}.
	tops := make([]any, len(r.Logprobs))
	offset := 0
	for i, e := range r.Logprobs {
		tokens[i], values[i], offsets[i] = e.Token, e.Logprob, offset
		if len(e.Top) > 0 {
			top := make(map[string]float64, len(e.Top))
			for _, alt := range e.Top {
				top[alt.Token] = alt.Logprob
			}
			tops[i] = top
		}
		offset += len([]byte(e.Token))
	}
	return map[string]any{"tokens": tokens, "token_logprobs": values, "top_logprobs": tops, "text_offset": offsets}
}

// completionStream writes the legacy text_completion SSE shape. The first
// frame carries the echoed prompt, then one frame per generated delta.
type completionStream struct {
	w         http.ResponseWriter
	id, model string
	requestID string
	echo      string
	created   int64
	started   bool
}

func newCompletionStream(w http.ResponseWriter, model, requestID, echo string) *completionStream {
	now := time.Now()
	return &completionStream{w: w, id: fmt.Sprintf("cmpl-%d", now.UnixNano()), model: model,
		requestID: requestID, echo: echo, created: now.Unix()}
}

func (s *completionStream) send(data []byte) error {
	if _, err := fmt.Fprintf(s.w, "data: %s\n\n", data); err != nil {
		return err
	}
	return http.NewResponseController(s.w).Flush()
}

func (s *completionStream) frame(choices []any, usage map[string]any) error {
	out := map[string]any{"id": s.id, "object": "text_completion", "created": s.created, "model": s.model, "choices": choices}
	if usage != nil {
		out["usage"] = usage
	}
	data, err := json.Marshal(out)
	if err != nil {
		return err
	}
	return s.send(data)
}

func (s *completionStream) start() error {
	if s.started {
		return nil
	}
	s.started = true
	s.w.Header().Set("Content-Type", "text/event-stream")
	s.w.Header().Set("Cache-Control", "no-store")
	s.w.Header().Set("X-Accel-Buffering", "no")
	s.w.Header().Set("X-Content-Type-Options", "nosniff")
	return s.frame([]any{s.choice(s.echo, nil)}, nil)
}

func (s *completionStream) choice(text string, reason any) map[string]any {
	return map[string]any{"index": 0, "text": text, "logprobs": nil, "finish_reason": reason}
}

func (s *completionStream) content(text string) error {
	if err := s.start(); err != nil {
		return err
	}
	return s.frame([]any{s.choice(text, nil)}, nil)
}

// Finish writes the final choice frame, optionally a usage-only frame, then
// the [DONE] sentinel. Streaming accepts one prompt, so the index is zero.
func (s *completionStream) Finish(result contracts.Result, includeUsage bool) {
	if s.start() != nil || s.frame([]any{s.choice("", result.FinishReason)}, nil) != nil {
		return
	}
	if includeUsage {
		u := map[string]any{"prompt_tokens": result.PromptTokens, "completion_tokens": result.CompletionTokens,
			"total_tokens": result.PromptTokens + result.CompletionTokens}
		if s.frame([]any{}, u) != nil {
			return
		}
	}
	s.send([]byte("[DONE]"))
}

func (s *completionStream) failure() {
	body := map[string]any{"error": map[string]any{"type": "server_error", "message": "inference interrupted", "param": nil, "code": nil}}
	if s.requestID != "" {
		body["request_id"] = s.requestID
	}
	data, err := json.Marshal(body)
	if err != nil {
		return
	}
	s.send(data)
}
