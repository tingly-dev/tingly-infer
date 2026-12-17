package eval

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

type fakeServer struct {
	mu     sync.Mutex
	models []string
	auth   []string
	chats  []map[string]any
	embeds []map[string]any
	images []map[string]any
	chatFn func(w http.ResponseWriter, req map[string]any)
}

func newFakeServer(t *testing.T, models ...string) (*fakeServer, *httptest.Server) {
	t.Helper()
	f := &fakeServer{models: models}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.auth = append(f.auth, r.Header.Get("Authorization"))
		ids := append([]string(nil), f.models...)
		f.mu.Unlock()
		data := make([]map[string]any, len(ids))
		for i, id := range ids {
			data[i] = map[string]any{"id": id, "object": "model"}
		}
		writeJSON(w, 200, map[string]any{"object": "list", "data": data})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		f.mu.Lock()
		f.auth = append(f.auth, r.Header.Get("Authorization"))
		f.chats = append(f.chats, req)
		fn := f.chatFn
		f.mu.Unlock()
		if fn != nil {
			fn(w, req)
			return
		}
		writeJSON(w, 200, map[string]any{
			"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": "ok"}}},
			"usage":   map[string]any{"prompt_tokens": 3, "completion_tokens": 1},
		})
	})
	mux.HandleFunc("POST /v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		f.mu.Lock()
		f.embeds = append(f.embeds, req)
		f.mu.Unlock()
		writeJSON(w, 200, map[string]any{"object": "list", "data": []any{
			map[string]any{"index": 1, "embedding": []float32{4, 5, 6}},
			map[string]any{"index": 0, "embedding": []float32{1, 2, 3}},
		}})
	})
	mux.HandleFunc("POST /v1/images/generations", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		f.mu.Lock()
		f.images = append(f.images, req)
		f.mu.Unlock()
		writeJSON(w, 200, map[string]any{"created": 1, "data": []any{map[string]any{"b64_json": base64.StdEncoding.EncodeToString(testPNG(t))}}})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return f, srv
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeAPIError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{"error": map[string]any{"message": msg, "type": "invalid_request_error"}})
}

func testPNG(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.RGBA{R: 255, A: 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestHTTPEngineModelSelection(t *testing.T) {
	_, multi := newFakeServer(t, "alpha", "beta")
	eng, err := NewHTTPEngine(context.Background(), multi.URL, "beta", nil, "secret-token")
	if err != nil {
		t.Fatalf("select beta: %v", err)
	}
	if eng.Info().Mode != "http" || eng.Info().Engine != "http" || eng.Info().ModelID != "beta" {
		t.Fatalf("info: %+v", eng.Info())
	}
	if _, err := NewHTTPEngine(context.Background(), multi.URL, "gamma", nil, ""); err == nil || !strings.Contains(err.Error(), "not served") || !strings.Contains(err.Error(), "alpha, beta") {
		t.Fatalf("unknown model: %v", err)
	}
	if _, err := NewHTTPEngine(context.Background(), multi.URL, "", nil, ""); err == nil || !strings.Contains(err.Error(), "several models") {
		t.Fatalf("ambiguous model: %v", err)
	}
	// A single model is selected even when the argument names the catalog model.
	_, single := newFakeServer(t, "served-id")
	eng, err = NewHTTPEngine(context.Background(), single.URL, "qwen2.5-0.5b", nil, "")
	if err != nil || eng.Info().ModelID != "served-id" {
		t.Fatalf("single model fallback: %+v %v", eng, err)
	}
	// Auth token is sent as a bearer credential.
	f, srv2 := newFakeServer(t, "m")
	if _, err := NewHTTPEngine(context.Background(), srv2.URL, "m", nil, "secret-token"); err != nil {
		t.Fatal(err)
	}
	f.mu.Lock()
	gotAuth := f.auth
	f.mu.Unlock()
	if len(gotAuth) == 0 || gotAuth[0] != "Bearer secret-token" {
		t.Fatalf("auth header: %v", gotAuth)
	}
	// Unreachable server fails.
	if _, err := NewHTTPEngine(context.Background(), "http://127.0.0.1:1", "m", &http.Client{}, ""); err == nil {
		t.Fatal("unreachable server should fail")
	}
}

func TestHTTPEngineChatPayloadAndResponse(t *testing.T) {
	f, srv := newFakeServer(t, "m")
	f.chatFn = func(w http.ResponseWriter, req map[string]any) {
		writeJSON(w, 200, map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role":    "assistant",
					"content": nil,
					"tool_calls": []any{map[string]any{
						"id": "call_1", "type": "function",
						"function": map[string]any{"name": "get_weather", "arguments": `{"city":"Paris"}`},
					}},
				},
			}},
			"usage": map[string]any{"prompt_tokens": 11, "completion_tokens": 7},
		})
	}
	eng, err := NewHTTPEngine(context.Background(), srv.URL, "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	msgs := []contracts.Message{{
		Role: "user",
		Blocks: []contracts.Block{
			{Type: contracts.BlockText, Text: "describe"},
			{Type: contracts.BlockImage, Source: &contracts.MediaSource{Type: "base64", MediaType: "image/png", Data: "aGk="}},
			{Type: contracts.BlockAudio, Source: &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: "UklGRg=="}},
		},
	}}
	opt := contracts.ChatOptions{
		MaxTokens:      16,
		Temperature:    0,
		Seed:           42,
		Stop:           []string{"END"},
		Tools:          []contracts.Tool{{Type: "function"}},
		ToolChoice:     json.RawMessage(`"required"`),
		ResponseFormat: &contracts.ResponseFormat{Type: "json_schema", Schema: json.RawMessage(`{"type":"object"}`)},
		Adapter:        "astro",
		AdapterScale:   0.5,
	}
	opt.Tools[0].Function.Name = "get_weather"
	res, err := eng.Chat(context.Background(), msgs, opt)
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if res.Text != "" || res.FinishReason != "tool_calls" || len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "get_weather" ||
		res.PromptTokens != 11 || res.CompletionTokens != 7 {
		t.Fatalf("response: %+v", res)
	}
	f.mu.Lock()
	req := f.chats[0]
	f.mu.Unlock()
	if req["model"] != "m" || req["max_tokens"] != float64(16) || req["temperature"] != float64(0) || req["seed"] != float64(42) {
		t.Fatalf("scalar fields: %+v", req)
	}
	if req["stop"] != "END" || req["tool_choice"] != "required" || req["adapter"] != "astro" || req["adapter_scale"] != 0.5 {
		t.Fatalf("option fields: %+v", req)
	}
	rf, ok := req["response_format"].(map[string]any)
	if !ok || rf["type"] != "json_schema" {
		t.Fatalf("response_format: %+v", req["response_format"])
	}
	js, ok := rf["json_schema"].(map[string]any)
	if !ok || js["name"] != "eval" || js["schema"] == nil {
		t.Fatalf("response_format json_schema: %+v", rf)
	}
	messages, ok := req["messages"].([]any)
	if !ok || len(messages) != 1 {
		t.Fatalf("messages: %+v", req["messages"])
	}
	m0 := messages[0].(map[string]any)
	parts, ok := m0["content"].([]any)
	if !ok || len(parts) != 3 {
		t.Fatalf("content parts: %+v", m0["content"])
	}
	p0 := parts[0].(map[string]any)
	if p0["type"] != "text" || p0["text"] != "describe" {
		t.Fatalf("text part: %+v", p0)
	}
	p1 := parts[1].(map[string]any)
	if p1["type"] != "image_url" {
		t.Fatalf("image part: %+v", p1)
	}
	url := p1["image_url"].(map[string]any)["url"].(string)
	if url != "data:image/png;base64,aGk=" {
		t.Fatalf("image url: %q", url)
	}
	p2 := parts[2].(map[string]any)
	if p2["type"] != "input_audio" {
		t.Fatalf("audio part: %+v", p2)
	}
	ia := p2["input_audio"].(map[string]any)
	if ia["data"] != "UklGRg==" || ia["format"] != "wav" {
		t.Fatalf("input_audio: %+v", ia)
	}
}

func TestHTTPEngineErrors(t *testing.T) {
	f, srv := newFakeServer(t, "m")
	f.chatFn = func(w http.ResponseWriter, req map[string]any) {
		writeAPIError(w, 400, "tool parameters must be an object schema")
	}
	eng, err := NewHTTPEngine(context.Background(), srv.URL, "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	_, err = eng.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 4})
	if err == nil || !strings.Contains(err.Error(), "http 400") || !strings.Contains(err.Error(), "tool parameters must be an object schema") {
		t.Fatalf("api error: %v", err)
	}
	// thinking_budget is refused without calling the server.
	before := len(f.chats)
	_, err = eng.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 4, EnableThinking: true, ThinkingBudget: 8})
	if err == nil || !strings.Contains(err.Error(), "thinking_budget") {
		t.Fatalf("thinking budget: %v", err)
	}
	if len(f.chats) != before {
		t.Fatal("thinking_budget request should not reach the server")
	}
	// Bad block type for HTTP.
	_, err = eng.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{{Type: contracts.BlockToolUse}}}}, contracts.ChatOptions{MaxTokens: 4})
	if err == nil || !strings.Contains(err.Error(), "not supported over HTTP") {
		t.Fatalf("bad block: %v", err)
	}
}

func TestHTTPRunSuite(t *testing.T) {
	f, srv := newFakeServer(t, "m")
	f.chatFn = func(w http.ResponseWriter, req map[string]any) {
		messages := req["messages"].([]any)
		content := messages[0].(map[string]any)["content"]
		var text string
		switch c := content.(type) {
		case string:
			text = c
		case []any:
			text = c[0].(map[string]any)["text"].(string)
		}
		switch text {
		case "json":
			writeJSON(w, 200, map[string]any{
				"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"content": `{"answer": 15}`}}},
				"usage":   map[string]any{"prompt_tokens": 4, "completion_tokens": 4},
			})
		case "tool":
			writeJSON(w, 200, map[string]any{
				"choices": []any{map[string]any{"finish_reason": "tool_calls", "message": map[string]any{
					"content":    "",
					"tool_calls": []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "get_weather", "arguments": `{"city":"Paris"}`}}},
				}}},
				"usage": map[string]any{"prompt_tokens": 5, "completion_tokens": 6},
			})
		case "bad":
			writeAPIError(w, 400, "tool parameters must be an object schema")
		default:
			writeJSON(w, 200, map[string]any{
				"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"content": "Paris"}}},
				"usage":   map[string]any{"prompt_tokens": 3, "completion_tokens": 1},
			})
		}
	}
	eng, err := NewHTTPEngine(context.Background(), srv.URL, "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	suite := mustParse(t, `
suite: http
version: 1
models: {env: TINGLY_QWEN}
cases:
  - id: text
    tags: [text]
    messages: [{role: user, content: hello}]
    options: {max_tokens: 8, stop: ["END"]}
    checks:
      - {type: contains, name: paris, value: Paris}
  - id: json
    tags: [json]
    messages: [{role: user, content: json}]
    options:
      max_tokens: 16
      response_format:
        type: json_schema
        schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}
    checks:
      - {type: json_schema, name: schema, schema: {type: object, properties: {answer: {type: integer}}, required: [answer]}}
      - {type: numeric, name: answer, field: answer, target: 15, tolerance: 0}
  - id: tool
    tags: [tools]
    messages: [{role: user, content: tool}]
    options:
      max_tokens: 32
      tools:
        - type: function
          function:
            name: get_weather
            parameters: {type: object, properties: {city: {type: string}}, required: [city]}
      tool_choice: required
    checks:
      - {type: tool_call, name: weather, tool: get_weather, args: {city: Paris}}
  - id: reject
    tags: [tools]
    messages: [{role: user, content: bad}]
    expect_error: "object schema"
`)
	sr := RunSuite(context.Background(), suite, eng, RunOptions{ModelName: "m"})
	if sr.Passed != 4 || sr.Failed != 0 {
		t.Fatalf("http suite failed: %+v", sr.Cases)
	}
	f.mu.Lock()
	chats := append([]map[string]any(nil), f.chats...)
	f.mu.Unlock()
	if len(chats) != 4 {
		t.Fatalf("chat requests = %d", len(chats))
	}
	for _, req := range chats {
		if req["model"] != "m" || req["temperature"] != float64(0) || req["seed"] != float64(42) {
			t.Fatalf("deterministic defaults not sent: %+v", req)
		}
	}
	if chats[0]["stop"] != "END" {
		t.Fatalf("stop not sent: %+v", chats[0])
	}
}

func TestHTTPEngineEmbedAndImage(t *testing.T) {
	f, srv := newFakeServer(t, "m")
	eng, err := NewHTTPEngine(context.Background(), srv.URL, "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := eng.Embed(context.Background(), []string{"a", "b"})
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}
	if len(vecs) != 2 || fmt.Sprint(vecs[0]) != "[1 2 3]" || fmt.Sprint(vecs[1]) != "[4 5 6]" {
		t.Fatalf("vectors out of order: %v", vecs)
	}
	f.mu.Lock()
	embedReq := f.embeds[0]
	f.mu.Unlock()
	if embedReq["model"] != "m" || embedReq["encoding_format"] != "float" {
		t.Fatalf("embed request: %+v", embedReq)
	}

	seed := int64(7)
	outs, err := eng.GenerateImage(context.Background(), ImageRequest{Prompt: "cube", NegativePrompt: "blur", Width: 64, Height: 48, Steps: 2, Count: 1, Seed: &seed})
	if err != nil {
		t.Fatalf("GenerateImage: %v", err)
	}
	if len(outs) != 1 || outs[0].Width != 2 || outs[0].Height != 2 || len(outs[0].PNG) == 0 {
		t.Fatalf("image outputs: %+v", outs)
	}
	f.mu.Lock()
	imgReq := f.images[0]
	f.mu.Unlock()
	if imgReq["model"] != "m" || imgReq["prompt"] != "cube" || imgReq["negative_prompt"] != "blur" || imgReq["size"] != "64x48" ||
		imgReq["steps"] != float64(2) || imgReq["seed"] != float64(7) || imgReq["response_format"] != "b64_json" {
		t.Fatalf("image request: %+v", imgReq)
	}
}

func TestHTTPEngineMalformedResponse(t *testing.T) {
	f, srv := newFakeServer(t, "m")
	f.chatFn = func(w http.ResponseWriter, req map[string]any) {
		writeJSON(w, 200, map[string]any{"choices": []any{}})
	}
	eng, err := NewHTTPEngine(context.Background(), srv.URL, "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := eng.Chat(context.Background(), []contracts.Message{{Role: "user", Content: "hi"}}, contracts.ChatOptions{MaxTokens: 4}); err == nil || !strings.Contains(err.Error(), "choices") {
		t.Fatalf("empty choices: %v", err)
	}
}
