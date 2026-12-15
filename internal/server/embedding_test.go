package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func embedHandler(t *testing.T, run EmbedRun) http.Handler {
	t.Helper()
	return HandlerWithModels(nil, nil,
		map[string]EmbedRun{"emb": run},
		map[string]ModelCap{"emb": {Embeddings: true}, "chat": {Chat: true}},
		func() map[string]any { return nil },
		func(io.Writer) error { return nil }, nil, nil)
}

func TestEmbeddingsEndpoint(t *testing.T) {
	var got []string
	h := embedHandler(t, func(_ context.Context, texts []string) (EmbedResult, error) {
		got = texts
		vectors := make([][]float32, len(texts))
		for i := range vectors {
			vectors[i] = []float32{0.25, -0.5}
		}
		if len(vectors) == 2 {
			vectors[1] = []float32{1, 0}
		}
		return EmbedResult{Vectors: vectors, PromptTokens: 7 * len(texts)}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings",
		strings.NewReader(`{"model":"emb","input":["cat","dog"],"encoding_format":"float"}`)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var out struct {
		Object string `json:"object"`
		Model  string `json:"model"`
		Data   []struct {
			Object    string    `json:"object"`
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			Prompt int `json:"prompt_tokens"`
			Total  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out.Object != "list" || out.Model != "emb" || len(out.Data) != 2 ||
		out.Data[0].Object != "embedding" || out.Data[0].Index != 0 || out.Data[1].Index != 1 ||
		out.Data[1].Embedding[0] != 1 || out.Usage.Prompt != 14 || out.Usage.Total != 14 {
		t.Fatalf("response %s", w.Body.String())
	}
	if len(got) != 2 || got[0] != "cat" || got[1] != "dog" {
		t.Fatalf("texts %v", got)
	}

	// A single string is one input, and an omitted encoding_format is float.
	got = nil
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(`{"model":"emb","input":"cat"}`)))
	if w.Code != 200 || len(got) != 1 || got[0] != "cat" {
		t.Fatalf("%d %v %s", w.Code, got, w.Body.String())
	}
}

func TestEmbeddingsRejections(t *testing.T) {
	h := embedHandler(t, func(context.Context, []string) (EmbedResult, error) {
		t.Fatal("rejected request reached the engine")
		return EmbedResult{}, nil
	})
	check := func(body string, status int, want string) {
		t.Helper()
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(body)))
		if w.Code != status || !strings.Contains(w.Body.String(), want) {
			t.Fatalf("%s: %d %s", body, w.Code, w.Body.String())
		}
	}
	check(`{"model":"emb","input":"x","encoding_format":"base64"}`, 400, "encoding_format")
	check(`{"model":"emb","input":"x","dimensions":128}`, 400, "dimensions")
	check(`{"model":"emb","input":[1,2,3]}`, 400, "token ID arrays")
	check(`{"model":"emb","input":[]}`, 400, "at least one")
	check(`{"model":"emb","input":[null]}`, 400, "only strings")
	check(`{"model":"emb"}`, 400, "input is required")
	check(`{"model":"emb","input":"x","truncate":"end"}`, 400, "unsupported parameter")
	check(`{"model":"missing","input":"x"}`, 404, "model_not_found")
	// A chat-only ID is not an embedding route.
	check(`{"model":"chat","input":"x"}`, 404, "model_not_found")
}

func TestEmbeddingsErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		err    error
		status int
		retry  bool
	}{
		{"busy", scheduler.ErrBusy, 429, true},
		{"backend", contracts.ErrBackend, 500, false},
		{"request", errors.New("embedding batch has 9 tokens, limit 8"), 400, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := embedHandler(t, func(context.Context, []string) (EmbedResult, error) {
				return EmbedResult{}, tc.err
			})
			w := httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(`{"model":"emb","input":"x"}`)))
			if w.Code != tc.status {
				t.Fatalf("%d %s", w.Code, w.Body.String())
			}
			if tc.retry && w.Header().Get("Retry-After") != "1" {
				t.Fatal("missing Retry-After")
			}
		})
	}
}

func TestModelsCapabilities(t *testing.T) {
	h := embedHandler(t, func(context.Context, []string) (EmbedResult, error) {
		return EmbedResult{Vectors: [][]float32{{1}}}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	var list struct {
		Data []struct {
			ID   string   `json:"id"`
			Caps ModelCap `json:"capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	want := map[string]ModelCap{"emb": {Embeddings: true}, "chat": {Chat: true}}
	if len(list.Data) != len(want) {
		t.Fatalf("models %s", w.Body.String())
	}
	for _, m := range list.Data {
		if m.Caps != want[m.ID] {
			t.Fatalf("%s capabilities %+v", m.ID, m.Caps)
		}
	}
	// The single-model lookup returns the same capability flag.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models/emb", nil))
	var one struct {
		ID   string   `json:"id"`
		Caps ModelCap `json:"capabilities"`
	}
	if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &one) != nil || one.ID != "emb" || !one.Caps.Embeddings || one.Caps.Chat {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	// The route answers method mismatches with an API error, not a 405 page.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/embeddings", nil))
	if w.Code != 405 || w.Header().Get("Allow") != "POST" {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
}
