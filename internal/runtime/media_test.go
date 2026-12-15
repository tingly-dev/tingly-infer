package runtime

import (
	"bytes"
	"context"
	"encoding/base64"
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
