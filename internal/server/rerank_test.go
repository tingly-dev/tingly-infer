package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func rerankHandler(run EmbedRun) http.Handler {
	return HandlerWithModels(nil, nil, map[string]EmbedRun{"emb": run}, nil,
		func() map[string]int { return nil }, nil, nil, nil)
}

func vectorFor(text string) []float32 {
	switch text {
	case "cat":
		return []float32{1, 0}
	case "cat food":
		return []float32{0.9, 0.1}
	case "quantum physics":
		return []float32{0, 1}
	}
	return []float32{0.5, 0.5}
}

func TestRerankEndpoint(t *testing.T) {
	var batches [][]string
	h := rerankHandler(func(_ context.Context, texts []string) (EmbedResult, error) {
		batches = append(batches, texts)
		vectors := make([][]float32, len(texts))
		for i, text := range texts {
			vectors[i] = vectorFor(text)
		}
		return EmbedResult{Vectors: vectors, PromptTokens: 3 * len(texts)}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank",
		strings.NewReader(`{"model":"emb","query":"cat","documents":["quantum physics","cat food","cat"],"top_n":2,"return_documents":true}`)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var out struct {
		Results []struct {
			Index int     `json:"index"`
			Score float64 `json:"relevance_score"`
			Doc   struct {
				Text string `json:"text"`
			} `json:"document"`
		} `json:"results"`
		Usage struct {
			Prompt int `json:"prompt_tokens"`
			Total  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Results) != 2 || out.Results[0].Index != 2 || out.Results[0].Score != 1 ||
		out.Results[1].Index != 1 || out.Results[1].Doc.Text != "cat food" ||
		!strings.HasPrefix(fmt.Sprintf("%.4f", out.Results[1].Score), "0.9939") {
		t.Fatalf("results %s", w.Body.String())
	}
	if out.Usage.Prompt != 12 || out.Usage.Total != 12 {
		t.Fatalf("usage %s", w.Body.String())
	}
	if len(batches) != 1 || len(batches[0]) != 4 || batches[0][0] != "cat" || batches[0][3] != "cat" {
		t.Fatalf("batches %v", batches)
	}
}

func TestRerankTextsAlias(t *testing.T) {
	h := rerankHandler(func(_ context.Context, texts []string) (EmbedResult, error) {
		vectors := make([][]float32, len(texts))
		for i, text := range texts {
			vectors[i] = vectorFor(text)
		}
		return EmbedResult{Vectors: vectors}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank",
		strings.NewReader(`{"model":"emb","query":"cat","texts":["quantum physics","cat"]}`)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var out struct {
		Results []struct {
			Index int `json:"index"`
		} `json:"results"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Results) != 2 || out.Results[0].Index != 1 {
		t.Fatalf("results %s", w.Body.String())
	}
}

func TestRerankChunksDocuments(t *testing.T) {
	var sizes []int
	h := rerankHandler(func(_ context.Context, texts []string) (EmbedResult, error) {
		sizes = append(sizes, len(texts))
		vectors := make([][]float32, len(texts))
		for i := range vectors {
			vectors[i] = []float32{1, float32(i)}
		}
		return EmbedResult{Vectors: vectors, PromptTokens: len(texts)}, nil
	})
	docs := make([]string, maxEmbedInputs)
	for i := range docs {
		docs[i] = fmt.Sprintf("doc-%d", i)
	}
	body, err := json.Marshal(map[string]any{"model": "emb", "query": "q", "documents": docs})
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank", strings.NewReader(string(body))))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	if len(sizes) != 2 || sizes[0] != maxEmbedInputs || sizes[1] != 1 {
		t.Fatalf("batch sizes %v", sizes)
	}
}

func TestRerankRejections(t *testing.T) {
	h := rerankHandler(func(context.Context, []string) (EmbedResult, error) {
		t.Fatal("rejected request reached the engine")
		return EmbedResult{}, nil
	})
	check := func(body string, status int, want string) {
		t.Helper()
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank", strings.NewReader(body)))
		if w.Code != status || !strings.Contains(w.Body.String(), want) {
			t.Fatalf("%s: %d %s", body, w.Code, w.Body.String())
		}
	}
	check(`{"model":"emb","query":"q"}`, 400, "documents must contain at least one")
	check(`{"model":"emb","query":"q","documents":[]}`, 400, "documents must contain at least one")
	check(`{"model":"emb","query":"q","texts":[]}`, 400, "texts must contain at least one")
	check(`{"model":"emb","query":"q","documents":["a"],"texts":["b"]}`, 400, "not both")
	check(`{"model":"emb","query":"q","documents":[],"texts":["b"]}`, 400, "not both")
	check(`{"model":"emb","query":"q","documents":[null]}`, 400, "only strings")
	check(`{"model":"emb","query":"q","documents":[""]}`, 400, "must not be empty")
	check(`{"model":"emb","query":"q","documents":["a"],"top_n":2}`, 400, "top_n")
	check(`{"model":"emb","query":"q","documents":["a"],"top_n":0}`, 400, "top_n")
	check(`{"model":"emb","documents":["a"]}`, 400, "query is required")
	check(`{"model":"emb","query":"q","documents":["a"],"truncate":true}`, 400, "unsupported parameter")
	check(`{"model":"missing","query":"q","documents":["a"]}`, 404, "model_not_found")
}

func TestRerankErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		err    error
		status int
		retry  bool
	}{
		{"busy", scheduler.ErrBusy, 429, true},
		{"backend", contracts.ErrBackend, 500, false},
		{"request", errors.New("embedding input is empty"), 400, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := rerankHandler(func(context.Context, []string) (EmbedResult, error) {
				return EmbedResult{}, tc.err
			})
			w := httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank", strings.NewReader(`{"model":"emb","query":"q","documents":["a"]}`)))
			if w.Code != tc.status {
				t.Fatalf("%d %s", w.Code, w.Body.String())
			}
			if tc.retry && w.Header().Get("Retry-After") != "1" {
				t.Fatal("missing Retry-After")
			}
		})
	}
	// A route that returns the wrong vector count is a backend fault.
	h := rerankHandler(func(context.Context, []string) (EmbedResult, error) {
		return EmbedResult{Vectors: [][]float32{{1, 0}}}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank", strings.NewReader(`{"model":"emb","query":"q","documents":["a"]}`)))
	if w.Code != 500 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
}

func TestCosine(t *testing.T) {
	for _, tc := range []struct {
		name string
		a, b []float32
		want float64
	}{
		{"identical", []float32{1, 2}, []float32{1, 2}, 1},
		{"orthogonal", []float32{1, 0}, []float32{0, 1}, 0},
		{"opposite", []float32{1, 0}, []float32{-1, 0}, -1},
		{"unnormalised", []float32{2, 0}, []float32{8, 0}, 1},
		{"zero", []float32{0, 0}, []float32{1, 0}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := cosine(tc.a, tc.b)
			if err != nil || got != tc.want {
				t.Fatalf("%v, %v", got, err)
			}
		})
	}
	if _, err := cosine([]float32{1}, []float32{1, 2}); err == nil {
		t.Fatal("expected a width mismatch error")
	}
}
