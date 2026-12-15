package runtime

import (
	"context"
	"errors"
	"io"
	"net/http"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// Handler exposes a small OpenAI-compatible subset for a trusted loopback listener.
func (m *Model) Handler() http.Handler {
	return handler(ModelID, 2, m.Generate)
}

func handler(modelID string, concurrency int, generate func(context.Context, string, int) (contracts.Result, error)) http.Handler {
	return chatHandler(modelID, concurrency, func(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
		if len(opt.Tools) > 0 || len(opt.ToolChoice) > 0 || opt.EnableThinking || emit != nil || opt.Temperature != 0 || opt.TopP != 0 || opt.Seed != 0 || len(msgs) != 1 || msgs[0].Role != "user" {
			return contracts.Result{}, errors.New("this backend supports a single user message with greedy decoding and stream=false")
		}
		return generate(ctx, msgs[0].Content, opt.MaxTokens)
	})
}

func chatHandler(modelID string, concurrency int, generate chatFunc) http.Handler {
	capacity := window
	if modelID != ModelID {
		capacity = model.DefaultContext
	}
	return modelHandler(map[string]*endpoint{modelID: {caps: Capabilities{Streaming: modelID != ModelID}, generate: generate, admission: scheduler.NewAdmission(concurrency, 0, 0), window: capacity, observations: new(observe.Recorder)}})
}

func modelHandler(routes map[string]*endpoint) http.Handler {
	dispatch := make(map[string]server.Run, len(routes))
	for id, e := range routes {
		dispatch[id] = e.run
	}
	return server.Handler(dispatch, func() map[string]Status { return snapshotStatus(routes) }, func(w io.Writer) error { return writeEndpointMetrics(w, routes) })
}
