package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"io"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

func dataPNG(t *testing.T) string {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 5, 5))); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func TestChatAcceptsImageDataURI(t *testing.T) {
	var got []contracts.Message
	run := func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, emit func(string) error, _ contracts.SessionRequest) (contracts.Result, error) {
		got = msgs
		if emit != nil {
			emit("ok")
		}
		return contracts.Result{Text: "ok", PromptTokens: 3}, nil
	}
	h := Handler(map[string]Run{"vlm": run}, func() map[string]struct{} { return nil }, func(io.Writer) error { return nil })
	body, _ := json.Marshal(map[string]any{
		"model": "vlm", "max_tokens": 4,
		"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "what"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": dataPNG(t)}},
		}}},
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body)))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	if len(got) != 1 || len(got[0].Blocks) != 2 || got[0].Blocks[0].Text != "what" || got[0].Blocks[1].Type != contracts.BlockImage ||
		got[0].Blocks[1].Source == nil || got[0].Blocks[1].Source.MediaType != "image/png" {
		t.Fatalf("%+v", got)
	}
}

func TestChatRejectsRemoteImageURL(t *testing.T) {
	run := func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error) {
		t.Fatal("backend reached")
		return contracts.Result{}, nil
	}
	h := Handler(map[string]Run{"vlm": run}, func() map[string]struct{} { return nil }, func(io.Writer) error { return nil })
	body := `{"model":"vlm","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/x.png"}}]}]}`
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
	if w.Code != 400 || !strings.Contains(w.Body.String(), "remote image URLs") {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
}

func TestChatRejectsOversizedText(t *testing.T) {
	run := func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error, contracts.SessionRequest) (contracts.Result, error) {
		t.Fatal("backend reached")
		return contracts.Result{}, nil
	}
	h := Handler(map[string]Run{"vlm": run}, func() map[string]struct{} { return nil }, func(io.Writer) error { return nil })
	body, _ := json.Marshal(map[string]any{"model": "vlm", "messages": []any{map[string]any{"role": "user", "content": strings.Repeat("x", 33<<10)}}})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body)))
	if w.Code != 400 || !strings.Contains(w.Body.String(), "text exceeds") {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
}

type visionStatus struct{}

func (visionStatus) ModelCapabilities() ModelCap { return ModelCap{Vision: true} }

func TestModelsReportVisionCapability(t *testing.T) {
	h := Handler(map[string]Run{"vlm": nil}, func() map[string]visionStatus { return map[string]visionStatus{"vlm": {}} }, func(io.Writer) error { return nil })
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	var out struct {
		Data []struct {
			Capabilities ModelCap `json:"capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil || len(out.Data) != 1 || !out.Data[0].Capabilities.Vision {
		t.Fatalf("%s %v", w.Body, err)
	}
	// A model without the optional method still lists, without capabilities.
	h = Handler(map[string]Run{"plain": nil}, func() map[string]struct{} { return nil }, func(io.Writer) error { return nil })
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if w.Code != 200 || strings.Contains(w.Body.String(), "capabilities") {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
}

func TestChatAcceptsInputAudio(t *testing.T) {
	for _, tc := range []struct{ format, mt string }{{"wav", "audio/wav"}, {"mp3", "audio/mpeg"}} {
		t.Run(tc.format, func(t *testing.T) {
			var got []contracts.Message
			run := func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, emit func(string) error, _ contracts.SessionRequest) (contracts.Result, error) {
				got = msgs
				if emit != nil {
					emit("ok")
				}
				return contracts.Result{Text: "ok", PromptTokens: 3}, nil
			}
			h := Handler(map[string]Run{"asr": run}, func() map[string]struct{} { return nil }, func(io.Writer) error { return nil })
			body, _ := json.Marshal(map[string]any{
				"model": "asr", "max_tokens": 4,
				"messages": []any{map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": "UklGRg==", "format": tc.format}},
					map[string]any{"type": "text", "text": "transcribe"},
				}}},
			})
			w := httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body)))
			if w.Code != 200 {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
			if len(got) != 1 || len(got[0].Blocks) != 2 || got[0].Blocks[0].Type != contracts.BlockAudio ||
				got[0].Blocks[0].Source == nil || got[0].Blocks[0].Source.MediaType != tc.mt || got[0].Blocks[1].Text != "transcribe" {
				t.Fatalf("%+v", got)
			}
		})
	}
}
