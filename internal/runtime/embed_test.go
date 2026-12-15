package runtime

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func fakeEmbeddingEndpoint(id string, run func(context.Context, []string) (backend.Embeddings, error)) *endpoint {
	return &endpoint{
		spec:         model.Spec{Info: model.Info{ID: id, Embedding: true, EmbeddingOnly: true}},
		caps:         Capabilities{Embedding: true, EmbeddingOnly: true},
		backend:      "llama",
		admission:    scheduler.NewAdmission(1, 0, 0),
		observations: new(observe.Recorder),
		embed:        run,
	}
}

func TestRuntimeEmbed(t *testing.T) {
	calls := 0
	ep := fakeEmbeddingEndpoint("emb", func(_ context.Context, texts []string) (backend.Embeddings, error) {
		calls++
		vectors := make([][]float32, len(texts))
		for i := range vectors {
			vectors[i] = []float32{1, 0}
		}
		return backend.Embeddings{Vectors: vectors, Tokens: 3 * len(texts)}, nil
	})
	r := &Runtime{id: "emb", ep: ep}
	vectors, usage, err := r.Embed(t.Context(), []string{"a", "b"})
	if err != nil || len(vectors) != 2 || usage.InputTokens != 6 {
		t.Fatalf("%v %v %+v", vectors, err, usage)
	}
	if m := r.Metrics(); m.EmbeddingRequests != 1 || m.EmbeddingTokens != 6 || m.Prompt != 6 {
		t.Fatalf("metrics %+v", m)
	}
	var text bytes.Buffer
	if err := writeEndpointMetrics(&text, map[string]*endpoint{"emb": ep}); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`tingly_infer_embedding_requests_total{model="emb",replica="0",outcome="ok"} 1`, `tingly_infer_embedding_input_tokens_total{model="emb",replica="0"} 6`} {
		if !strings.Contains(text.String(), want) {
			t.Fatalf("missing %q in\n%s", want, text.String())
		}
	}
	if _, _, err := r.Embed(t.Context(), nil); err == nil || calls != 1 {
		t.Fatalf("empty input: %v calls %d", err, calls)
	}
	r.closed = true
	if _, _, err := r.Embed(t.Context(), []string{"a"}); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
}

func TestEmbedUnsupported(t *testing.T) {
	// A chat model without embedding metadata rejects Embed.
	chat := &endpoint{spec: model.Spec{Info: model.Info{ID: "chat"}}, caps: Capabilities{Streaming: true},
		admission: scheduler.NewAdmission(1, 0, 0), generate: func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
			return contracts.Result{}, nil
		}}
	r := &Runtime{id: "chat", ep: chat}
	if _, _, err := r.Embed(t.Context(), []string{"x"}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("embed on chat model: %v", err)
	}
	// An encoder-only model rejects Chat.
	emb := fakeEmbeddingEndpoint("emb", func(context.Context, []string) (backend.Embeddings, error) {
		return backend.Embeddings{Vectors: [][]float32{{1}}}, nil
	})
	re := &Runtime{id: "emb", ep: emb}
	if _, err := re.Chat(t.Context(), []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 1}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("chat on embedding model: %v", err)
	}
}

func TestManagerEmbed(t *testing.T) {
	m := &Manager{models: map[string]*service{}}
	svc := &service{config: ModelConfig{ID: "emb"}, info: model.Info{ID: "emb", Embedding: true, EmbeddingOnly: true}, affinity: map[string]int{}}
	e := &managed{svc: svc, index: 0, obs: new(observe.Recorder)}
	e.prepare = func() (loader, error) {
		return func([]string) (*endpoint, error) {
			return fakeEmbeddingEndpoint("emb", func(_ context.Context, texts []string) (backend.Embeddings, error) {
				return backend.Embeddings{Vectors: [][]float32{{0.5, 0.5}}, Tokens: len(texts)}, nil
			}), nil
		}, nil
	}
	svc.replicas = []*managed{e}
	m.models["emb"] = svc
	m.all = []*managed{e}

	vectors, usage, err := m.Embed(t.Context(), "emb", []string{"x"})
	if err != nil || len(vectors) != 1 || usage.InputTokens != 1 {
		t.Fatalf("%v %v %+v", vectors, err, usage)
	}
	if _, err := m.Chat(t.Context(), "emb", []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 1}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("chat on embedding service: %v", err)
	}
	// A chat service has no embedding capability.
	chat := &service{config: ModelConfig{ID: "chat"}, info: model.Info{ID: "chat"}, affinity: map[string]int{}}
	m.models["chat"] = chat
	if _, _, err := m.Embed(t.Context(), "chat", []string{"x"}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("embed on chat service: %v", err)
	}
	if _, _, err := m.Embed(t.Context(), "missing", []string{"x"}); err == nil || !slices.Contains([]string{"unknown model \"missing\""}, err.Error()) {
		t.Fatalf("unknown model: %v", err)
	}
}
