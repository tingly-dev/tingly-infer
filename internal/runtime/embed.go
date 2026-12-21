package runtime

import (
	"context"
	"errors"
	"fmt"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// Embed runs one embedding request on this single-model runtime. Texts are
// encoded verbatim: the caller supplies any model-specific instruction prefix
// (for example BGE's query instruction); Infer never adds one. The returned
// usage reports the encoded input tokens.
func (r *Runtime) Embed(ctx context.Context, texts []string) ([][]float32, contracts.Usage, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return nil, contracts.Usage{}, ErrClosed
	}
	return r.ep.runEmbed(ctx, texts)
}

// Embed routes an embedding request to a ready replica. A chat model without
// embedding metadata returns ErrUnsupported, just as Chat on an encoder-only
// embedding model does.
func (m *Manager) Embed(ctx context.Context, id string, texts []string) (vectors [][]float32, usage contracts.Usage, err error) {
	ctx, _ = observe.Begin(ctx, "")
	ctx = withRequestLog(ctx, "")
	// Validation failures before a replica is reached still finish the trace
	// and write one line; serveEmbed owns the later paths.
	reached := false
	defer func() {
		if err != nil && !reached && !errors.Is(err, errRetired) {
			logUnreached(ctx, "embedding", id, err)
		}
	}()
	// Validate before a cold start can load or evict another model.
	if err := checkEmbedInputs(texts); err != nil {
		return nil, contracts.Usage{}, err
	}
	for attempt := 0; ; attempt++ {
		m.mu.Lock()
		svc := m.models[id]
		m.mu.Unlock()
		if svc == nil {
			return nil, contracts.Usage{}, fmt.Errorf("unknown model %q", id)
		}
		if svc.image != nil || !svc.info.Embedding {
			return nil, contracts.Usage{}, fmt.Errorf("%w: model %q has no embedding metadata", ErrUnsupported, id)
		}
		if !svc.embedding {
			return nil, contracts.Usage{}, fmt.Errorf("%w: model %q embeddings require the llama backend", ErrUnsupported, id)
		}
		reached = true
		vectors, usage, err = m.serveEmbed(ctx, svc, texts)
		if !errors.Is(err, errRetired) || attempt == 3 {
			return vectors, usage, err
		}
	}
}

func (m *Manager) serveEmbed(ctx context.Context, svc *service, texts []string) (vectors [][]float32, usage contracts.Usage, err error) {
	ctx, _ = observe.Begin(ctx, "")
	ctx = withRequestLog(ctx, "")
	reached := false
	defer func() {
		if err != nil && !reached && !errors.Is(err, errRetired) {
			logUnreached(ctx, "embedding", svc.config.ID, err)
		}
	}()
	e, ep, err := m.acquireRoute(ctx, svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil {
		if !errors.Is(err, ErrBusy) && !errors.Is(err, ErrClosed) && !errors.Is(err, cache.ErrStale) && ctx.Err() == nil {
			err = fmt.Errorf("%w: %w", contracts.ErrBackend, err)
		}
		return nil, contracts.Usage{}, err
	}
	defer m.release(e)
	reached = true
	return ep.runEmbed(ctx, texts)
}

// MaxEmbedBytes bounds the total text of one embedding request. The HTTP
// endpoint caps its body at 4 MiB and an isolated worker would otherwise
// copy an unbounded payload through gob and the pipe.
const MaxEmbedBytes = 4 << 20

// checkEmbedInputs rejects malformed batches before admission.
func checkEmbedInputs(texts []string) error {
	if len(texts) == 0 {
		return errors.New("embedding input is empty")
	}
	if len(texts) > llamacpp.MaxEmbedInputs {
		return fmt.Errorf("embedding input has %d texts, limit %d", len(texts), llamacpp.MaxEmbedInputs)
	}
	total := 0
	for _, text := range texts {
		total += len(text)
		if total > MaxEmbedBytes {
			return fmt.Errorf("embedding input exceeds %d bytes", MaxEmbedBytes)
		}
	}
	return nil
}

func (m *Manager) embedRoute(id string) server.EmbedRun {
	return func(ctx context.Context, texts []string) (server.EmbedResult, error) {
		vectors, usage, err := m.Embed(ctx, id, texts)
		return server.EmbedResult{Vectors: vectors, PromptTokens: usage.InputTokens}, err
	}
}

// endpointEmbedRun adapts one endpoint's native embedding path to the thin
// HTTP surface.
func endpointEmbedRun(e *endpoint) server.EmbedRun {
	return func(ctx context.Context, texts []string) (server.EmbedResult, error) {
		vectors, usage, err := e.runEmbed(ctx, texts)
		return server.EmbedResult{Vectors: vectors, PromptTokens: usage.InputTokens}, err
	}
}

// runEmbed is the embedding admission point. It validates before reserving a
// slot and records every outcome through the shared request recorder, so
// embedding requests appear in /metrics next to chat requests.
func (e *endpoint) runEmbed(ctx context.Context, texts []string) (vectors [][]float32, usage contracts.Usage, err error) {
	if e.image != nil {
		return nil, usage, fmt.Errorf("%w: image model cannot serve embeddings", ErrUnsupported)
	}
	if e.speech != nil {
		return nil, usage, fmt.Errorf("%w: speech model cannot serve embeddings", ErrUnsupported)
	}
	if e.embed == nil && e.remote == nil {
		if e.spec.Embedding {
			return nil, usage, fmt.Errorf("%w: model %q embeddings require the llama backend", ErrUnsupported, e.spec.ID)
		}
		return nil, usage, fmt.Errorf("%w: model %q has no embedding metadata", ErrUnsupported, e.spec.ID)
	}
	if e.remote != nil && !e.spec.Embedding {
		return nil, usage, fmt.Errorf("%w: model %q has no embedding metadata", ErrUnsupported, e.spec.ID)
	}
	if err := checkEmbedInputs(texts); err != nil {
		return nil, usage, err
	}
	ctx, trace := observe.Start(ctx)
	ctx = withRequestLog(ctx, trace.ID())
	defer func() {
		outcome := "ok"
		switch {
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			outcome = "canceled"
		case errors.Is(err, ErrWorker):
			outcome = "error" // the request failed, it was not turned away
		case errors.Is(err, scheduler.ErrBusy):
			outcome = "busy"
		case err != nil:
			outcome = "error"
		}
		sample := trace.Finish(outcome, 0, 0)
		sample.Embedding = true
		sample.Model, sample.Backend = e.spec.ID, e.backend
		e.observations.Record(ctx, sample)
		logRequest(ctx, "embedding", sample, err)
	}()
	if err := ctx.Err(); err != nil {
		return nil, usage, err
	}
	trace.Queue()
	if err := e.admission.Acquire(ctx); err != nil {
		return nil, usage, err
	}
	defer e.admission.Release()
	trace.Admit()
	// Embeddings have no decode phase; Begin anchors prepare and queue time.
	trace.Begin(0)
	if e.remote != nil {
		// The worker owns the embedding context; texts cross verbatim and the
		// result keeps the input order.
		vectors, usage, err = e.remote.embed(ctx, trace, texts)
	} else {
		var res backend.Embeddings
		res, err = e.embed(ctx, texts)
		vectors, usage = res.Vectors, contracts.Usage{InputTokens: res.Tokens}
	}
	if err != nil {
		return nil, usage, err
	}
	if err := ctx.Err(); err != nil {
		return nil, usage, err
	}
	trace.Inputs(usage.InputTokens)
	return vectors, usage, nil
}
