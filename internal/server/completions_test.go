package server

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func completionHandler(run Run) http.Handler {
	return HandlerWithModels(map[string]Run{"m": run}, nil, nil, nil,
		func() map[string]int { return nil }, nil, nil, nil)
}

func TestCompletionsEndpoint(t *testing.T) {
	var got []contracts.Message
	var opt contracts.ChatOptions
	h := completionHandler(func(_ context.Context, msgs []contracts.Message, o contracts.ChatOptions, _ func(string) error, _ contracts.SessionRequest) (contracts.Result, error) {
		got, opt = msgs, o
		return contracts.Result{Text: " world", PromptTokens: 3, CompletionTokens: 2, FinishReason: "stop"}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions",
		strings.NewReader(`{"model":"m","prompt":"Hello","max_tokens":5,"temperature":0.5,"top_p":0.9,"stop":["x"],"echo":true,"seed":7}`)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var out struct {
		Object  string `json:"object"`
		Choices []struct {
			Text         string `json:"text"`
			Index        int    `json:"index"`
			FinishReason string `json:"finish_reason"`
			Logprobs     any    `json:"logprobs"`
		} `json:"choices"`
		Usage struct {
			Prompt     int `json:"prompt_tokens"`
			Completion int `json:"completion_tokens"`
			Total      int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out.Object != "text_completion" || len(out.Choices) != 1 || out.Choices[0].Text != "Hello world" ||
		out.Choices[0].Index != 0 || out.Choices[0].FinishReason != "stop" || out.Choices[0].Logprobs != nil ||
		out.Usage.Prompt != 3 || out.Usage.Completion != 2 || out.Usage.Total != 5 {
		t.Fatalf("response %s", w.Body.String())
	}
	if len(got) != 1 || got[0].Role != "user" || got[0].Content != "Hello" {
		t.Fatalf("messages %+v", got)
	}
	if !opt.Raw || opt.MaxTokens != 5 || opt.FitContext || opt.Temperature != 0.5 || opt.TopP != 0.9 ||
		len(opt.Stop) != 1 || opt.Stop[0] != "x" || opt.Seed != 7 {
		t.Fatalf("options %+v", opt)
	}
}

func TestCompletionsPromptArray(t *testing.T) {
	var seen []string
	var opt contracts.ChatOptions
	h := completionHandler(func(_ context.Context, msgs []contracts.Message, o contracts.ChatOptions, _ func(string) error, _ contracts.SessionRequest) (contracts.Result, error) {
		seen = append(seen, msgs[0].Content)
		opt = o
		return contracts.Result{Text: "->" + msgs[0].Content, PromptTokens: 1, CompletionTokens: 1, FinishReason: "stop"}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions",
		strings.NewReader(`{"model":"m","prompt":["a","b","c"]}`)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var out struct {
		Choices []struct {
			Text  string `json:"text"`
			Index int    `json:"index"`
		} `json:"choices"`
		Usage struct {
			Prompt int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 3 || len(out.Choices) != 3 || out.Choices[2].Text != "->c" || out.Choices[2].Index != 2 || out.Usage.Prompt != 3 {
		t.Fatalf("seen %v response %s", seen, w.Body.String())
	}
	// Legacy defaults: 16 tokens and temperature 1, not the chat route's
	// remaining-window budget and greedy decode.
	if !opt.Raw || opt.MaxTokens != 16 || opt.FitContext || opt.Temperature != 1 {
		t.Fatalf("default options %+v", opt)
	}
}

func TestCompletionsLogprobs(t *testing.T) {
	h := completionHandler(func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error) {
		return contracts.Result{Text: "hi", PromptTokens: 1, CompletionTokens: 2, FinishReason: "stop",
			Logprobs: []contracts.TokenLogprob{
				{Token: "h", Logprob: -0.1, Top: []contracts.TokenLogprob{{Token: "h", Logprob: -0.1}}},
				{Token: "i", Logprob: -0.2},
			}}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions", strings.NewReader(`{"model":"m","prompt":"p","logprobs":1}`)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var out struct {
		Choices []struct {
			Logprobs struct {
				Tokens        []string             `json:"tokens"`
				TokenLogprobs []float64            `json:"token_logprobs"`
				TopLogprobs   []map[string]float64 `json:"top_logprobs"`
				TextOffset    []int                `json:"text_offset"`
			} `json:"logprobs"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	lp := out.Choices[0].Logprobs
	if len(lp.Tokens) != 2 || lp.Tokens[1] != "i" || lp.TokenLogprobs[1] != -0.2 ||
		len(lp.TextOffset) != 2 || lp.TextOffset[0] != 0 || lp.TextOffset[1] != 1 ||
		lp.TopLogprobs[0]["h"] != -0.1 || lp.TopLogprobs[1] != nil {
		t.Fatalf("logprobs %s", w.Body.String())
	}
}

func TestCompletionsRejections(t *testing.T) {
	h := completionHandler(func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error) {
		t.Fatal("rejected request reached the engine")
		return contracts.Result{}, nil
	})
	check := func(body string, status int, want string) {
		t.Helper()
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions", strings.NewReader(body)))
		if w.Code != status || !strings.Contains(w.Body.String(), want) {
			t.Fatalf("%s: %d %s", body, w.Code, w.Body.String())
		}
	}
	check(`{"model":"m","prompt":"p","n":2}`, 400, "n=1")
	check(`{"model":"m","prompt":"p","logprobs":6}`, 400, "between 0 and 5")
	check(`{"model":"m","prompt":"p","logprobs":1,"echo":true}`, 400, "echo")
	check(`{"model":"m","prompt":"p","logprobs":1,"stream":true}`, 400, "stream=false")
	check(`{"model":"m","prompt":["a","b"],"stream":true}`, 400, "single prompt")
	check(`{"model":"m","prompt":[]}`, 400, "at least one")
	check(`{"model":"m","prompt":[null]}`, 400, "only strings")
	check(`{"model":"m","prompt":[1,2]}`, 400, "token ID arrays")
	check(`{"model":"m"}`, 400, "prompt is required")
	check(`{"model":"m","prompt":""}`, 400, "must not be empty")
	check(`{"model":"m","prompt":"p","best_of":2}`, 400, "unsupported parameter")
	check(`{"model":"missing","prompt":"p"}`, 404, "model_not_found")
	check(`{"model":"m","prompt":"p","stream":false,"stream_options":{"include_usage":true}}`, 400, "stream_options")
	many := `{"model":"m","prompt":[` + strings.TrimSuffix(strings.Repeat(`"p",`, maxCompletionPrompts+1), ",") + `]}`
	check(many, 400, "at most")
}

func TestCompletionsErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		err    error
		status int
		retry  bool
	}{
		{"busy", scheduler.ErrBusy, 429, true},
		{"backend", contracts.ErrBackend, 500, false},
		{"request", errors.New("conversation fills the 64-token context"), 400, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := completionHandler(func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error) {
				return contracts.Result{}, tc.err
			})
			w := httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions", strings.NewReader(`{"model":"m","prompt":"p"}`)))
			if w.Code != tc.status {
				t.Fatalf("%d %s", w.Code, w.Body.String())
			}
			if tc.retry && w.Header().Get("Retry-After") != "1" {
				t.Fatal("missing Retry-After")
			}
		})
	}
}

func TestCompletionsStream(t *testing.T) {
	h := completionHandler(func(_ context.Context, _ []contracts.Message, _ contracts.ChatOptions, emit func(string) error, _ contracts.SessionRequest) (contracts.Result, error) {
		if err := emit(" world"); err != nil {
			return contracts.Result{}, err
		}
		return contracts.Result{Text: " world", PromptTokens: 2, CompletionTokens: 1, FinishReason: "stop"}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/completions",
		strings.NewReader(`{"model":"m","prompt":"Hello","stream":true,"echo":true,"stream_options":{"include_usage":true}}`)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var frames []map[string]any
	for _, line := range strings.Split(w.Body.String(), "\n") {
		line = strings.TrimPrefix(line, "data: ")
		if line == "" || line == "[DONE]" {
			continue
		}
		var frame map[string]any
		if err := json.Unmarshal([]byte(line), &frame); err != nil {
			t.Fatalf("frame %q: %v", line, err)
		}
		frames = append(frames, frame)
	}
	if len(frames) != 4 {
		t.Fatalf("frames %v", frames)
	}
	if frames[0]["object"] != "text_completion" {
		t.Fatalf("object %v", frames[0]["object"])
	}
	first := frames[0]["choices"].([]any)[0].(map[string]any)
	if first["text"] != "Hello" || first["finish_reason"] != nil {
		t.Fatalf("first frame %v", first)
	}
	delta := frames[1]["choices"].([]any)[0].(map[string]any)
	if delta["text"] != " world" {
		t.Fatalf("delta %v", delta)
	}
	last := frames[2]["choices"].([]any)[0].(map[string]any)
	if last["text"] != "" || last["finish_reason"] != "stop" {
		t.Fatalf("finish frame %v", last)
	}
	usageFrame := frames[3]["usage"].(map[string]any)
	if usageFrame["prompt_tokens"].(float64) != 2 || usageFrame["completion_tokens"].(float64) != 1 {
		t.Fatalf("usage frame %v", frames[3])
	}
	if !strings.Contains(w.Body.String(), "data: [DONE]") {
		t.Fatal("missing [DONE]")
	}
}

// The raw option must never leak into the chat route's JSON schema.
func TestChatRejectsRawField(t *testing.T) {
	h := completionHandler(func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error) {
		t.Fatal("request reached the engine")
		return contracts.Result{}, nil
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions",
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"raw":true}`)))
	if w.Code != 400 || !strings.Contains(w.Body.String(), "unsupported parameter") {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
}
