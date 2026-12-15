package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

func imageHandler(t *testing.T, run ImageRun) http.Handler {
	t.Helper()
	return HandlerWithImages(nil, map[string]ImageRun{"img": run},
		func() map[string]any { return nil },
		func(io.Writer) error { return nil }, nil)
}

func TestImageEndpoint(t *testing.T) {
	var got ImageRequest
	h := imageHandler(t, func(_ context.Context, req ImageRequest) (ImageResult, error) {
		got = req
		return ImageResult{
			Images: []GeneratedImage{{PNG: []byte{1, 2, 3}, Width: 256, Height: 256}},
			Seed:   11, Usage: ImageUsage{Images: 1, Steps: 1, Megapixels: 0.065536},
		}, nil
	})

	body := `{"model":"img","prompt":"a cat","negative_prompt":"blurry","size":"256x512","n":2,"steps":3,"cfg_scale":1.5,"seed":7,"sampler":"euler_a"}`
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(body)))
	if rec.Code != 200 {
		t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
	}
	var out struct {
		Created int64 `json:"created"`
		Data    []struct {
			B64     string `json:"b64_json"`
			Revised any    `json:"revised_prompt"`
		} `json:"data"`
		Usage map[string]any `json:"usage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Data) != 1 || out.Created == 0 || out.Usage["images"] != float64(1) {
		t.Fatalf("response %s", rec.Body.String())
	}
	if b, err := base64.StdEncoding.DecodeString(out.Data[0].B64); err != nil || string(b) != string([]byte{1, 2, 3}) {
		t.Fatalf("b64 %q: %v", out.Data[0].B64, err)
	}
	if got.Prompt != "a cat" || got.NegativePrompt != "blurry" || got.Width != 256 || got.Height != 512 ||
		got.Count != 2 || got.Steps != 3 || got.CFG != 1.5 || got.Seed == nil || *got.Seed != 7 || got.Sampler != "euler_a" {
		t.Fatalf("decoded request %+v", got)
	}
}

func TestImageEndpointRejections(t *testing.T) {
	h := imageHandler(t, func(context.Context, ImageRequest) (ImageResult, error) {
		t.Fatal("rejected request reached the engine")
		return ImageResult{}, nil
	})
	check := func(body string, status int, want string) {
		t.Helper()
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(body)))
		if rec.Code != status || !strings.Contains(rec.Body.String(), want) {
			t.Fatalf("%s: %d %s", body, rec.Code, rec.Body.String())
		}
	}
	check(`{"model":"img","prompt":"x","response_format":"url"}`, 400, "b64_json")
	check(`{"model":"img","prompt":"x","background":"opaque"}`, 400, "unsupported parameter")
	check(`{"model":"missing","prompt":"x"}`, 404, "model_not_found")
	check(`{"model":"img","prompt":"x","size":"wide"}`, 400, "size")
	check(`{"model":"img","prompt":"x","n":0}`, 400, "n must be")
	check(`{"model":"img","prompt":" "}`, 400, "prompt is required")

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/v1/images/generations", nil))
	if rec.Code != 405 {
		t.Fatalf("GET images: %d %s", rec.Code, rec.Body.String())
	}
}

func TestImageEndpointErrorsAndModels(t *testing.T) {
	h := imageHandler(t, func(context.Context, ImageRequest) (ImageResult, error) {
		return ImageResult{}, errors.Join(scheduler.ErrBusy, errors.New("queue full"))
	})
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(`{"model":"img","prompt":"x"}`)))
	if rec.Code != 429 || rec.Header().Get("Retry-After") == "" {
		t.Fatalf("busy: %d %s", rec.Code, rec.Body.String())
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/v1/models", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"id":"img"`) {
		t.Fatalf("models: %d %s", rec.Code, rec.Body.String())
	}
}
