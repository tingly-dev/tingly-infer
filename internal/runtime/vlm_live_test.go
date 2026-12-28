package runtime

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestVisionLive asks a tiny VLM about a generated solid-red square. It is
// skipped unless a model, its mmproj and a llama.cpp library are provided:
//
//	TINGLY_VLM=/models/SmolVLM-256M-Instruct-Q8_0.gguf \
//	TINGLY_MMPROJ=/models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf \
//	YZMA_LIB=lib/b13368/linux-amd64-cpu \
//	go test ./internal/runtime -run TestVisionLive -v
func TestVisionLive(t *testing.T) {
	weights, projector, lib := testassets.Getenv("TINGLY_VLM"), testassets.Getenv("TINGLY_MMPROJ"), testassets.Getenv("YZMA_LIB")
	if weights == "" || projector == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_VLM, TINGLY_MMPROJ and YZMA_LIB")
	}
	img := image.NewRGBA(image.Rect(0, 0, 128, 128))
	for y := range 128 {
		for x := range 128 {
			img.Set(x, y, color.RGBA{R: 220, G: 30, B: 30, A: 255})
		}
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, img); err != nil {
		t.Fatal(err)
	}
	m, err := Open(weights, CPUOptions{Backend: "llama", Library: lib, MMProj: projector, Context: 2048, Sessions: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if !m.Capabilities().Vision || !m.ModelInfo().Vision || m.ModelInfo().Projector.SHA256 == "" {
		t.Fatalf("vision not reported: %+v %+v", m.Capabilities(), m.ModelInfo())
	}
	res, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(encoded.Bytes())}},
		{Type: contracts.BlockText, Text: "What color is this square? Answer with one word."},
	}}}, contracts.ChatOptions{MaxTokens: 16, Temperature: 0}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prompt=%d tokens output=%q", res.PromptTokens, res.Text)
	if res.PromptTokens <= 0 || res.CachedTokens != 0 {
		t.Fatalf("unexpected usage: %+v", res)
	}
	if !strings.Contains(strings.ToLower(res.Text), "red") {
		t.Fatalf("expected red, got %q", res.Text)
	}

	// The OpenAI-compatible surface must reach the same path.
	h := m.Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if w.Code != 200 || !strings.Contains(w.Body.String(), `"vision":true`) {
		t.Fatalf("models: %d %s", w.Code, w.Body)
	}
	body, _ := json.Marshal(map[string]any{
		"model": m.ID(), "max_tokens": 16, "temperature": 0,
		"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "What color is this square? Answer with one word."},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + base64.StdEncoding.EncodeToString(encoded.Bytes())}},
		}}},
	})
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body)))
	if w.Code != 200 || !strings.Contains(strings.ToLower(w.Body.String()), "red") {
		t.Fatalf("chat: %d %s", w.Code, w.Body)
	}
	t.Logf("http: %s", w.Body)

	// A media request leaves a live context with no token history. Reusing
	// that session for a text-only request must clear the old positions.
	image := []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockImage, Source: &contracts.ImageSource{Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(encoded.Bytes())}},
		{Type: contracts.BlockText, Text: "What color is this square?"},
	}}}
	opt := contracts.ChatOptions{MaxTokens: 8, Temperature: 0}
	if _, key, err := m.ChatSession(context.Background(), "vlm-live", "", image, opt, nil); err != nil || key == "" {
		t.Fatalf("image session: %v key=%q", err, key)
	} else if res, _, err := m.ChatSession(context.Background(), "vlm-live", key, []contracts.Message{{Role: "user", Content: "Say hello."}}, opt, nil); err != nil {
		t.Fatalf("text request on media session: %v", err)
	} else {
		t.Logf("follow-up: %q", res.Text)
	}
}
