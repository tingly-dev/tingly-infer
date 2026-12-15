package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// ChatRequest is the supported subset of Chat Completions inputs.
type ChatRequest struct {
	Tools             []contracts.Tool    `json:"tools"`
	ToolChoice        json.RawMessage     `json:"tool_choice"`
	ParallelToolCalls *bool               `json:"parallel_tool_calls"`
	EnableThinking    bool                `json:"enable_thinking"`
	Model             string              `json:"model"`
	Messages          []contracts.Message `json:"messages"`
	TopP              float64             `json:"top_p"`
	Seed              int64               `json:"seed"`
	StreamOptions     *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	MaxTokens           *int    `json:"max_tokens"`
	MaxCompletionTokens *int    `json:"max_completion_tokens"`
	Stream              bool    `json:"stream"`
	Temperature         float64 `json:"temperature"`
}

func respond(w http.ResponseWriter, status int, data any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(data)
}

const SessionHeader = "X-Tingly-Infer-Session"

type Run func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error)

// The routes and advertised list belong to the same immutable snapshot.
// metrics writes the Prometheus text exposition served at /metrics. Like
// /healthz it is protected only by the middleware wrapping this handler.
func Handler[T any](routes map[string]Run, statusSnapshot func() map[string]T, metrics func(io.Writer) error) http.Handler {
	return HandlerWith(routes, statusSnapshot, metrics, nil)
}

// HandlerWith lets health add top-level /healthz fields, such as the
// configuration generation of a reloadable catalog.
func HandlerWith[T any](routes map[string]Run, statusSnapshot func() map[string]T, metrics func(io.Writer) error, health func(map[string]any)) http.Handler {
	mux := http.NewServeMux()
	models := make([]map[string]any, 0, len(routes))
	for _, id := range slices.Sorted(maps.Keys(routes)) {
		models = append(models, map[string]any{"id": id, "object": "model", "created": 0, "owned_by": "tingly-infer"})
	}
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		respond(w, 200, map[string]any{"object": "list", "data": models})
	})
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		body := map[string]any{"status": "ready", "models": statusSnapshot()}
		if health != nil {
			health(body)
		}
		respond(w, 200, body)
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, r *http.Request) { observe.Serve(w, metrics) })
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		fail := func(status int, msg string) {
			kind := "invalid_request_error"
			if status >= 500 {
				kind = "server_error"
			}
			if status == 429 {
				kind = "rate_limit_error"
			}
			respond(w, status, map[string]any{"error": map[string]string{"message": msg, "type": kind}})
		}
		var req ChatRequest
		d := json.NewDecoder(http.MaxBytesReader(w, r.Body, 32<<10))
		d.DisallowUnknownFields()
		if err := d.Decode(&req); err != nil {
			fail(400, err.Error())
			return
		}
		if d.Decode(new(any)) != io.EOF {
			fail(400, "expected a single JSON object")
			return
		}
		modelID := req.Model
		target, ok := routes[modelID]
		if !ok {
			fail(404, "model unavailable, see /v1/models")
			return
		}
		if !req.Stream && req.StreamOptions != nil {
			fail(400, "stream_options requires stream=true")
			return
		}
		opt, err := req.Options()
		if err != nil {
			fail(400, err.Error())
			return
		}
		if untrustedIdentity(r) {
			fail(400, identityRejection)
			return
		}
		// Identity comes only from trusted middleware, never from the body.
		// It also enables automatic prefix reuse within this credential.
		if opt.Identity = identityFrom(r.Context()); !opt.Identity.IsZero() {
			opt.Prefix = cache.PrefixKey{Scope: "http:" + r.Header.Get("Authorization")}
		}
		session := contracts.SessionRequest{Key: r.Header.Get(SessionHeader), Owner: "http:" + r.Header.Get("Authorization"), Publish: func(key string) {
			w.Header().Set(SessionHeader, key)
			w.Header().Set("Cache-Control", "no-store")
		}}
		var stream *eventStream
		var emit func(string) error
		if req.Stream {
			stream = NewEventStream(w, modelID)
			emit = stream.content
			opt.OnToolCall = stream.Call
			contracts.BindStart(&opt, stream.start)
		}
		result, err := target(r.Context(), req.Messages, opt, emit, session)
		if err != nil {
			w.Header().Del(SessionHeader)
			if errors.Is(r.Context().Err(), context.DeadlineExceeded) {
				if stream != nil && stream.started {
					stream.failure()
				} else {
					fail(http.StatusGatewayTimeout, "request deadline exceeded")
				}
				return
			}
			if r.Context().Err() != nil {
				return
			}
			if stream != nil && stream.started {
				stream.failure()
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
			return
		}

		if stream != nil {
			stream.Finish(result, req.StreamOptions != nil && req.StreamOptions.IncludeUsage)
			return
		}
		message := map[string]any{"role": "assistant", "content": result.Text}
		if len(result.ToolCalls) > 0 {
			message["tool_calls"] = result.ToolCalls
			if result.Text == "" {
				message["content"] = nil
			}
		}
		now := time.Now()
		respond(w, 200, map[string]any{
			"id": fmt.Sprintf("chatcmpl-%d", now.UnixNano()), "created": now.Unix(), "object": "chat.completion", "model": modelID,
			"choices": []any{map[string]any{"index": 0, "finish_reason": result.FinishReason, "message": message}},
			"usage":   usage(result),
		})
	})
	return mux
}

// Options applies the same limits and defaults for HTTP and native clients.
func (req ChatRequest) Options() (contracts.ChatOptions, error) {
	limit := 64
	if req.MaxTokens != nil {
		limit = *req.MaxTokens
	}
	if req.MaxCompletionTokens != nil {
		if req.MaxTokens != nil {
			return contracts.ChatOptions{}, errors.New("specify only one token limit")
		}
		limit = *req.MaxCompletionTokens
	}
	return contracts.ChatOptions{Tools: req.Tools, ToolChoice: req.ToolChoice, ParallelToolCalls: req.ParallelToolCalls, EnableThinking: req.EnableThinking, MaxTokens: limit, Temperature: req.Temperature, TopP: req.TopP, Seed: req.Seed}, nil
}
