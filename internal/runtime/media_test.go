package runtime

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func mediaImage(t *testing.T) contracts.Block {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 4, 4))); err != nil {
		t.Fatal(err)
	}
	return contracts.Block{Type: contracts.BlockImage, Source: &contracts.ImageSource{
		Type: "base64", MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(buf.Bytes()),
	}}
}

func mediaEndpoint(vision bool, generate chatFunc) *endpoint {
	return &endpoint{
		caps:         Capabilities{Streaming: true, Vision: vision},
		admission:    scheduler.NewAdmission(1, 0, 0),
		window:       1024,
		generate:     generate,
		observations: new(observe.Recorder),
	}
}

func TestEndpointRejectsImagesWithoutVision(t *testing.T) {
	ep := mediaEndpoint(false, func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
		t.Fatal("generation reached")
		return contracts.Result{}, nil
	})
	_, err := ep.run(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{mediaImage(t)}}}, contracts.ChatOptions{MaxTokens: 8}, nil, contracts.SessionRequest{})
	if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "image input") {
		t.Fatalf("got %v", err)
	}
}

func TestEndpointRejectsImagesOnNonUserTurns(t *testing.T) {
	ep := mediaEndpoint(true, func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
		t.Fatal("generation reached")
		return contracts.Result{}, nil
	})
	_, err := ep.run(context.Background(), []contracts.Message{{Role: "assistant", Blocks: []contracts.Block{mediaImage(t)}}}, contracts.ChatOptions{MaxTokens: 8}, nil, contracts.SessionRequest{})
	if err == nil || !strings.Contains(err.Error(), "user messages") {
		t.Fatalf("got %v", err)
	}
}

func TestEndpointAcceptsImagesWithVision(t *testing.T) {
	seen := false
	ep := mediaEndpoint(true, func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
		seen = len(msgs) == 1 && len(msgs[0].Blocks) == 1 && msgs[0].Blocks[0].Type == contracts.BlockImage
		return contracts.Result{Text: "red", PromptTokens: 5}, nil
	})
	res, err := ep.run(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{mediaImage(t)}}}, contracts.ChatOptions{MaxTokens: 8}, nil, contracts.SessionRequest{})
	if err != nil || !seen || res.Text != "red" {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestModelsAdvertiseVisionFromStatus(t *testing.T) {
	ep := mediaEndpoint(true, nil)
	h := modelHandler(map[string]*endpoint{"vlm": ep})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	var out struct {
		Data []struct {
			Capabilities struct {
				Vision bool `json:"vision"`
			} `json:"capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil || len(out.Data) != 1 || !out.Data[0].Capabilities.Vision {
		t.Fatalf("%s %v", w.Body, err)
	}
}

func TestStatusModelCapabilities(t *testing.T) {
	s := Status{Capabilities: Capabilities{Vision: true}}
	if !s.ModelCapabilities().Vision {
		t.Fatal("vision missing from the model card")
	}
}

// TestManagerVisionPreflight proves the managed preflight carries the
// declared projector capability, so image requests reach the replica.
func TestManagerVisionPreflight(t *testing.T) {
	f := newFakeFiles("vlm")
	m := f.manager(t, []ModelConfig{entry("vlm", func(c *ModelConfig) { c.Options.MMProj = "proj.gguf" })}, 0)
	res, err := m.Chat(t.Context(), "vlm", []contracts.Message{{Role: "user", Blocks: []contracts.Block{mediaImage(t)}}}, contracts.ChatOptions{MaxTokens: 8}, nil)
	if err != nil || res.Text != "vlm#1" {
		t.Fatalf("%+v %v", res, err)
	}
}

func mediaAudio(t *testing.T) contracts.Block {
	t.Helper()
	var b bytes.Buffer
	put := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("RIFF")
	put(uint32(40))
	b.WriteString("WAVEfmt ")
	put(uint32(16))
	put(uint16(1))
	put(uint16(1))
	put(uint32(16000))
	put(uint32(32000))
	put(uint16(2))
	put(uint16(16))
	b.WriteString("data")
	put(uint32(4))
	put(int16(0))
	put(int16(1000))
	return contracts.Block{Type: contracts.BlockAudio, Source: &contracts.MediaSource{
		Type: "base64", MediaType: "audio/wav", Data: base64.StdEncoding.EncodeToString(b.Bytes()),
	}}
}

func TestEndpointRejectsAudioWithoutCapability(t *testing.T) {
	ep := &endpoint{
		caps:      Capabilities{Streaming: true, Vision: true},
		admission: scheduler.NewAdmission(1, 0, 0),
		window:    1024,
		generate: func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
			return contracts.Result{Text: "ok"}, nil
		},
		observations: new(observe.Recorder),
	}
	_, err := ep.run(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{mediaAudio(t)}}}, contracts.ChatOptions{MaxTokens: 8}, nil, contracts.SessionRequest{})
	if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "audio input") {
		t.Fatalf("got %v", err)
	}
}

func TestEndpointAcceptsAudioWithCapability(t *testing.T) {
	seen := false
	ep := &endpoint{
		caps:      Capabilities{Streaming: true, Audio: true},
		admission: scheduler.NewAdmission(1, 0, 0),
		window:    1024,
		generate: func(_ context.Context, msgs []contracts.Message, _ contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
			seen = msgs[0].Blocks[0].Type == contracts.BlockAudio
			return contracts.Result{Text: "new york", PromptTokens: 7}, nil
		},
		observations: new(observe.Recorder),
	}
	res, err := ep.run(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{mediaAudio(t)}}}, contracts.ChatOptions{MaxTokens: 8}, nil, contracts.SessionRequest{})
	if err != nil || !seen || res.Text != "new york" {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestEndpointRejectsMixedMedia(t *testing.T) {
	ep := &endpoint{
		caps:      Capabilities{Streaming: true, Vision: true, Audio: true},
		admission: scheduler.NewAdmission(1, 0, 0),
		window:    1024,
		generate: func(context.Context, []contracts.Message, contracts.ChatOptions, func(string) error) (contracts.Result, error) {
			return contracts.Result{}, nil
		},
		observations: new(observe.Recorder),
	}
	msgs := []contracts.Message{{Role: "user", Blocks: []contracts.Block{mediaAudio(t), mediaImage(t)}}}
	if _, err := ep.run(context.Background(), msgs, contracts.ChatOptions{MaxTokens: 8}, nil, contracts.SessionRequest{}); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "cannot be combined") {
		t.Fatalf("got %v", err)
	}
}

func TestModelsAdvertiseAudioFromStatus(t *testing.T) {
	ep := &endpoint{caps: Capabilities{Streaming: true, Audio: true}, admission: scheduler.NewAdmission(1, 0, 0), observations: new(observe.Recorder)}
	h := modelHandler(map[string]*endpoint{"asr": ep})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	var out struct {
		Data []struct {
			Capabilities struct {
				Audio bool `json:"audio"`
			} `json:"capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil || len(out.Data) != 1 || !out.Data[0].Capabilities.Audio {
		t.Fatalf("%s %v", w.Body, err)
	}
}

func TestManagerAudioPreflight(t *testing.T) {
	f := newFakeFiles("asr")
	m := f.manager(t, []ModelConfig{entry("asr", func(c *ModelConfig) { c.Options.MMProj = "proj.gguf" })}, 0)
	res, err := m.Chat(t.Context(), "asr", []contracts.Message{{Role: "user", Blocks: []contracts.Block{mediaAudio(t)}}}, contracts.ChatOptions{MaxTokens: 8}, nil)
	if err != nil || res.Text != "asr#1" {
		t.Fatalf("%+v %v", res, err)
	}
}
