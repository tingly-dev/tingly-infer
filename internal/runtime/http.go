package runtime

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"

	"github.com/tingly-dev/tingly-infer/internal/backend/stories"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// Handler exposes a small OpenAI-compatible subset for a trusted loopback listener.
func (m *Model) Handler() http.Handler {
	return handler(ModelID, 2, m.Generate, (*stories.Model)(m).PromptTokens)
}

// count sizes the prompt for requests that leave the output budget to the server.
func handler(modelID string, concurrency int, generate func(context.Context, string, int) (contracts.Result, error), count func(string) int) http.Handler {
	return chatHandler(modelID, concurrency, func(ctx context.Context, msgs []contracts.Message, opt contracts.ChatOptions, emit func(string) error) (contracts.Result, error) {
		if len(opt.Tools) > 0 || len(opt.ToolChoice) > 0 || opt.EnableThinking || emit != nil || opt.OnBlock != nil || opt.Temperature != 0 || opt.TopP != 0 || !opt.Plain() || len(msgs) != 1 || msgs[0].Role != "user" || len(msgs[0].Blocks) > 0 {
			return contracts.Result{}, errors.New("this backend supports a single user message with greedy decoding and stream=false")
		}
		limit := opt.MaxTokens
		if opt.FitContext {
			limit = contracts.FitOutput(window, count(msgs[0].Content), limit)
		}
		return generate(ctx, msgs[0].Content, limit)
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
	chat := make(map[string]server.Run, len(routes))
	images := map[string]server.ImageRun{}
	embeddings := map[string]server.EmbedRun{}
	speech := map[string]server.SpeechRun{}
	caps := make(map[string]server.ModelCap, len(routes))
	for id, e := range routes {
		c := server.ModelCap{}
		switch {
		case e.image != nil:
			images[id] = e.runImage
			c.Images = true
		case e.speech != nil:
			speech[id] = e.runSpeech
			c.Transcriptions = true
		case e.caps.EmbeddingOnly:
			// Encoder-only checkpoints are advertised without chat.
			embeddings[id] = endpointEmbedRun(e)
			c.Embeddings = true
		default:
			chat[id] = e.run
			c.Chat = true
			// caps.Embedding also covers an isolated endpoint, which carries
			// the vectors over the worker wire and has no local embed func.
			if e.caps.Embedding {
				embeddings[id] = endpointEmbedRun(e)
				c.Embeddings = true
			}
		}
		caps[id] = c
	}
	batch := func(ctx context.Context, id string, reqs []contracts.BatchRequest) ([]contracts.BatchResult, error) {
		e := routes[id]
		if e == nil {
			return nil, fmt.Errorf("unknown model %q", id)
		}
		return runBatch(ctx, e, reqs)
	}
	return server.HandlerWithSpeechModels(chat, images, embeddings, speech, caps, func() map[string]Status { return snapshotStatus(routes) }, func(w io.Writer) error { return writeEndpointMetrics(w, routes) }, nil, batch)
}
