package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"mime/multipart"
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

func testImagePNG(t *testing.T, w, h int, white bool) []byte {
	t.Helper()
	m := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			c := color.NRGBA{A: 255}
			if white {
				c = color.NRGBA{R: 255, G: 255, B: 255, A: 255}
			}
			m.SetNRGBA(x, y, c)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, m); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// imageEditBody builds a multipart/form-data body. Parts are written in a
// fixed order so a test can add duplicates by hand if it needs to.
func imageEditBody(t *testing.T, fields [][2]string, image, mask []byte) (*bytes.Buffer, string) {
	t.Helper()
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	for _, kv := range fields {
		if err := w.WriteField(kv[0], kv[1]); err != nil {
			t.Fatal(err)
		}
	}
	write := func(name string, data []byte) {
		if data == nil {
			return
		}
		part, err := w.CreateFormFile(name, name+".png")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	write("image", image)
	write("mask", mask)
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	return &buf, w.FormDataContentType()
}

func TestImageEditsEndpoint(t *testing.T) {
	var got ImageRequest
	h := imageHandler(t, func(_ context.Context, req ImageRequest) (ImageResult, error) {
		got = req
		return ImageResult{
			Images: []GeneratedImage{{PNG: []byte{4, 5, 6}, Width: 64, Height: 64}},
			Seed:   9, Usage: ImageUsage{Images: 1, Steps: 2, Megapixels: 0.004096},
		}, nil
	})
	initPNG := testImagePNG(t, 64, 64, false)
	maskPNG := testImagePNG(t, 64, 64, true)
	body, ct := imageEditBody(t, [][2]string{
		{"model", "img"}, {"prompt", "make it blue"}, {"negative_prompt", "blurry"},
		{"size", "64x64"}, {"n", "1"}, {"steps", "2"}, {"cfg_scale", "1"},
		{"strength", "0.5"}, {"seed", "3"}, {"sampler", "euler_a"},
	}, initPNG, maskPNG)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/images/edits", body)
	req.Header.Set("Content-Type", ct)
	h.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
	}
	var out struct {
		Data []struct {
			B64 string `json:"b64_json"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Data) != 1 {
		t.Fatalf("response %s", rec.Body.String())
	}
	if b, err := base64.StdEncoding.DecodeString(out.Data[0].B64); err != nil || !bytes.Equal(b, []byte{4, 5, 6}) {
		t.Fatalf("b64 %q: %v", out.Data[0].B64, err)
	}
	if got.Prompt != "make it blue" || got.NegativePrompt != "blurry" ||
		got.Width != 64 || got.Height != 64 || got.Count != 1 || got.Steps != 2 ||
		got.CFG != 1 || got.Strength != .5 || got.Seed == nil || *got.Seed != 3 ||
		got.Sampler != "euler_a" || !bytes.Equal(got.InitImage, initPNG) || !bytes.Equal(got.Mask, maskPNG) {
		t.Fatalf("decoded request %+v", got)
	}
}

func TestImageEditsRejections(t *testing.T) {
	h := imageHandler(t, func(context.Context, ImageRequest) (ImageResult, error) {
		t.Fatal("rejected request reached the engine")
		return ImageResult{}, nil
	})
	initPNG := testImagePNG(t, 32, 32, false)
	send := func(body *bytes.Buffer, ct string) *httptest.ResponseRecorder {
		t.Helper()
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/images/edits", body)
		req.Header.Set("Content-Type", ct)
		h.ServeHTTP(rec, req)
		return rec
	}
	check := func(fields [][2]string, image []byte, status int, want string) {
		t.Helper()
		body, ct := imageEditBody(t, fields, image, nil)
		rec := send(body, ct)
		if rec.Code != status || !strings.Contains(rec.Body.String(), want) {
			t.Fatalf("%v: %d %s", fields, rec.Code, rec.Body.String())
		}
	}
	base := [][2]string{{"model", "img"}, {"prompt", "x"}}
	// The image part is mandatory.
	check(base, nil, 400, "image is required")
	// An edit produces exactly one image.
	check([][2]string{{"model", "img"}, {"prompt", "x"}, {"n", "2"}}, initPNG, 400, "n must be 1")
	check([][2]string{{"model", "img"}, {"prompt", "x"}, {"n", "0"}}, initPNG, 400, "n must be")
	// Strength is a fraction in (0,1].
	check([][2]string{{"model", "img"}, {"prompt", "x"}, {"strength", "0"}}, initPNG, 400, "strength")
	check([][2]string{{"model", "img"}, {"prompt", "x"}, {"strength", "2"}}, initPNG, 400, "strength")
	check([][2]string{{"model", "img"}, {"prompt", "x"}, {"strength", "abc"}}, initPNG, 400, "strength")
	// Only inline output is offered; unknown fields are rejected.
	check([][2]string{{"model", "img"}, {"prompt", "x"}, {"response_format", "url"}}, initPNG, 400, "b64_json")
	check([][2]string{{"model", "img"}, {"prompt", "x"}, {"background", "opaque"}}, initPNG, 400, "unsupported parameter")
	check([][2]string{{"model", "missing"}, {"prompt", "x"}}, initPNG, 404, "model_not_found")
	// A prompt is required.
	body, ct := imageEditBody(t, [][2]string{{"model", "img"}}, initPNG, nil)
	if rec := send(body, ct); rec.Code != 400 || !strings.Contains(rec.Body.String(), "prompt") {
		t.Fatalf("missing prompt: %d %s", rec.Code, rec.Body.String())
	}
	// A per-part cap applies to the init image.
	big := bytes.Repeat([]byte{0}, MaxImageInputBytes+1)
	check(base, big, 413, "exceeds")
	// Duplicate files are ambiguous.
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	mw.WriteField("model", "img")
	mw.WriteField("prompt", "x")
	for range 2 {
		p, _ := mw.CreateFormFile("image", "image.png")
		p.Write(initPNG)
	}
	mw.Close()
	if rec := send(&buf, mw.FormDataContentType()); rec.Code != 400 || !strings.Contains(rec.Body.String(), "more than once") {
		t.Fatalf("duplicate image: %d %s", rec.Code, rec.Body.String())
	}
	// A non-multipart body is rejected.
	if rec := send(bytes.NewBufferString("{}"), "application/json"); rec.Code != 400 ||
		!strings.Contains(rec.Body.String(), "multipart") {
		t.Fatalf("json body: %d %s", rec.Code, rec.Body.String())
	}
}
