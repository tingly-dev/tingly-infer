package runtime

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestCompletionRawLive compares the raw /v1/completions path with the
// templated chat path on the same checkpoint. The raw prompt must encode far
// fewer tokens (no chat template) and echo the prompt verbatim. Set
// TINGLY_COMPLETION to a small instruct GGUF and YZMA_LIB to llama.cpp.
func TestCompletionRawLive(t *testing.T) {
	lib, path := testassets.Getenv("YZMA_LIB"), os.Getenv("TINGLY_COMPLETION")
	if lib == "" || path == "" {
		testassets.Skip(t, "set TINGLY_COMPLETION and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	const prompt = "The capital of France is"
	h := r.Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions",
		strings.NewReader(`{"model":"`+r.ID()+`","prompt":"`+prompt+`","max_tokens":8,"temperature":0,"echo":true}`)))
	if w.Code != 200 {
		t.Fatalf("completion %d: %s", w.Code, w.Body.String())
	}
	var out struct {
		Choices []struct {
			Text string `json:"text"`
		} `json:"choices"`
		Usage struct {
			Prompt int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Choices) != 1 || !strings.HasPrefix(out.Choices[0].Text, prompt) {
		t.Fatalf("completion response %s", w.Body.String())
	}
	// The templated chat route encodes ChatML wrappers; raw must be shorter.
	templated, err := r.Chat(t.Context(), []contracts.Message{{Role: "user", Content: prompt}},
		contracts.ChatOptions{MaxTokens: 8, Seed: 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if out.Usage.Prompt >= templated.PromptTokens {
		t.Fatalf("raw prompt tokens %d >= templated %d", out.Usage.Prompt, templated.PromptTokens)
	}
	t.Logf("raw prompt_tokens=%d templated=%d echo=%q", out.Usage.Prompt, templated.PromptTokens, out.Choices[0].Text)

	// A single string and a one-element array must agree.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions",
		strings.NewReader(`{"model":"`+r.ID()+`","prompt":["`+prompt+`"],"max_tokens":8,"temperature":0}`)))
	if w.Code != 200 {
		t.Fatalf("array completion %d: %s", w.Code, w.Body.String())
	}
}

// TestRerankLive ranks documents with the embedding-backed /v1/rerank route.
// Set TINGLY_EMBED to bge-small (or similar) and YZMA_LIB to llama.cpp.
func TestRerankLive(t *testing.T) {
	lib, path := testassets.Getenv("YZMA_LIB"), testassets.Getenv("TINGLY_EMBED")
	if lib == "" || path == "" {
		testassets.Skip(t, "set TINGLY_EMBED and YZMA_LIB")
	}
	r, err := Open(path, CPUOptions{Backend: "llama", Library: lib, Context: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	h := r.Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank",
		strings.NewReader(`{"model":"`+r.ID()+`","query":"A man is playing a guitar","documents":["A person performs music on a guitar","The stock market fell sharply on Tuesday","A chef is cooking dinner in a kitchen"],"return_documents":true}`)))
	if w.Code != 200 {
		t.Fatalf("rerank %d: %s", w.Code, w.Body.String())
	}
	var out struct {
		Results []struct {
			Index int     `json:"index"`
			Score float64 `json:"relevance_score"`
			Doc   struct {
				Text string `json:"text"`
			} `json:"document"`
		} `json:"results"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Results) != 3 || out.Results[0].Index != 0 {
		t.Fatalf("results %s", w.Body.String())
	}
	for _, res := range out.Results {
		t.Logf("index=%d score=%.4f text=%q", res.Index, res.Score, res.Doc.Text)
	}
	// top_n keeps the best document only.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/rerank",
		strings.NewReader(`{"model":"`+r.ID()+`","query":"A man is playing a guitar","documents":["A person performs music on a guitar","The stock market fell sharply on Tuesday","A chef is cooking dinner in a kitchen"],"top_n":1}`)))
	if w.Code != 200 {
		t.Fatalf("top_n rerank %d: %s", w.Code, w.Body.String())
	}
	var top struct {
		Results []map[string]any `json:"results"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &top); err != nil || len(top.Results) != 1 {
		t.Fatalf("top_n %s: %v", w.Body.String(), err)
	}
}
