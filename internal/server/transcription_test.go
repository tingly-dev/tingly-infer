package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/protocol"
)

func speechHandler(run SpeechRun) http.Handler {
	status := func() map[string]any {
		return map[string]any{"whisper-small": map[string]any{"state": "idle"}}
	}
	return HandlerWithSpeechModels[any](nil, nil, nil,
		map[string]SpeechRun{"whisper-small": run}, nil, status, nil, nil, nil)
}

func multipartSpeech(t *testing.T, fields map[string]string, file []byte) (*bytes.Buffer, string) {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	for k, v := range fields {
		if err := mw.WriteField(k, v); err != nil {
			t.Fatal(err)
		}
	}
	if file != nil {
		fw, err := mw.CreateFormFile("file", "speech.wav")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := fw.Write(file); err != nil {
			t.Fatal(err)
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	return &body, mw.FormDataContentType()
}

func postSpeech(t *testing.T, h http.Handler, fields map[string]string, file []byte) *httptest.ResponseRecorder {
	t.Helper()
	body, ct := multipartSpeech(t, fields, file)
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", body)
	req.Header.Set("Content-Type", ct)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w
}

func TestTranscriptionJSON(t *testing.T) {
	var got SpeechRequest
	run := func(_ context.Context, req SpeechRequest) (SpeechResult, error) {
		got = req
		return SpeechResult{Text: "hello world", Language: "en", Audio: 2 * time.Second,
			Segments: []SpeechSegment{{Text: "hello ", Start: 0, End: time.Second}, {Text: "world", Start: time.Second, End: 2 * time.Second}}}, nil
	}
	w := postSpeech(t, speechHandler(run), map[string]string{"model": "whisper-small", "language": "en", "prompt": "names", "temperature": "0.2", "translate": "false"}, []byte("RIFFxxxxWAVE"))
	if w.Code != 200 {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
	if got.Language != "en" || got.Prompt != "names" || got.Temperature != 0.2 || string(got.Audio) != "RIFFxxxxWAVE" || got.Filename != "speech.wav" {
		t.Fatalf("request %+v", got)
	}
	if got.Translate == nil || *got.Translate {
		t.Fatalf("translate = %v, want an explicit false", got.Translate)
	}
	var out map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out["text"] != "hello world" {
		t.Fatalf("body %s", w.Body)
	}
}

func TestTranscriptionText(t *testing.T) {
	run := func(context.Context, SpeechRequest) (SpeechResult, error) {
		return SpeechResult{Text: "plain text"}, nil
	}
	w := postSpeech(t, speechHandler(run), map[string]string{"model": "whisper-small", "response_format": "text"}, []byte("x"))
	if w.Code != 200 || w.Body.String() != "plain text" || !strings.HasPrefix(w.Header().Get("Content-Type"), "text/plain") {
		t.Fatalf("%d %q %s", w.Code, w.Body.String(), w.Header().Get("Content-Type"))
	}
}

func TestTranscriptionVerboseJSON(t *testing.T) {
	run := func(context.Context, SpeechRequest) (SpeechResult, error) {
		return SpeechResult{Text: "hi", Language: "en", Task: "translate", Audio: 1500 * time.Millisecond,
			Segments: []SpeechSegment{{Text: "hi", Start: 250 * time.Millisecond, End: 1500 * time.Millisecond}}}, nil
	}
	w := postSpeech(t, speechHandler(run), map[string]string{"model": "whisper-small", "response_format": "verbose_json"}, []byte("x"))
	if w.Code != 200 {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
	var out struct {
		Task     string  `json:"task"`
		Language string  `json:"language"`
		Duration float64 `json:"duration"`
		Segments []struct {
			Start float64 `json:"start"`
			End   float64 `json:"end"`
			Text  string  `json:"text"`
		} `json:"segments"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out.Task != "translate" || out.Language != "en" || out.Duration != 1.5 || len(out.Segments) != 1 ||
		out.Segments[0].Start != 0.25 || out.Segments[0].End != 1.5 || out.Segments[0].Text != "hi" {
		t.Fatalf("body %s", w.Body)
	}
}

func TestTranscriptionRejections(t *testing.T) {
	run := func(context.Context, SpeechRequest) (SpeechResult, error) { return SpeechResult{}, nil }
	h := speechHandler(run)
	cases := []struct {
		name   string
		fields map[string]string
		file   []byte
		status int
		want   string
	}{
		{"missing model", nil, []byte("x"), 400, "model is required"},
		{"unknown model", map[string]string{"model": "nope"}, []byte("x"), 404, "model unavailable"},
		{"missing file", map[string]string{"model": "whisper-small"}, nil, 400, "file is required"},
		{"srt deferred", map[string]string{"model": "whisper-small", "response_format": "srt"}, []byte("x"), 400, "not supported"},
		{"bad format", map[string]string{"model": "whisper-small", "response_format": "yaml"}, []byte("x"), 400, "not supported"},
		{"bad temperature", map[string]string{"model": "whisper-small", "temperature": "2"}, []byte("x"), 400, "temperature"},
		{"bad translate", map[string]string{"model": "whisper-small", "translate": "maybe"}, []byte("x"), 400, "translate"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w := postSpeech(t, h, tc.fields, tc.file)
			if w.Code != tc.status || !strings.Contains(w.Body.String(), tc.want) {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
		})
	}
}

func TestTranscriptionUnknownField(t *testing.T) {
	run := func(context.Context, SpeechRequest) (SpeechResult, error) { return SpeechResult{}, nil }
	w := postSpeech(t, speechHandler(run), map[string]string{"model": "whisper-small", "bogus": "x"}, []byte("x"))
	if w.Code != 400 || !strings.Contains(w.Body.String(), "unsupported parameter") {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
}

func TestTranscriptionRunErrorMapping(t *testing.T) {
	cases := []struct {
		err    error
		status int
		retry  bool
	}{
		{fmt.Errorf("%w: full", scheduler.ErrBusy), 429, true},
		{fmt.Errorf("%w: native", contracts.ErrBackend), 500, false},
		{errors.New("bad audio"), 400, false},
	}
	for _, tc := range cases {
		run := func(context.Context, SpeechRequest) (SpeechResult, error) { return SpeechResult{}, tc.err }
		w := postSpeech(t, speechHandler(run), map[string]string{"model": "whisper-small"}, []byte("x"))
		if w.Code != tc.status {
			t.Fatalf("%v: status %d, want %d: %s", tc.err, w.Code, tc.status, w.Body)
		}
		if tc.retry != (w.Header().Get("Retry-After") != "") {
			t.Fatalf("%v: Retry-After %q", tc.err, w.Header().Get("Retry-After"))
		}
	}
}

func TestTranscriptionCapabilityAndMethod(t *testing.T) {
	run := func(context.Context, SpeechRequest) (SpeechResult, error) { return SpeechResult{}, nil }
	h := speechHandler(run)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if w.Code != 200 || !strings.Contains(w.Body.String(), `"transcriptions":true`) || strings.Contains(w.Body.String(), `"chat":true`) {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/audio/transcriptions", nil))
	if w.Code != 405 || w.Header().Get("Allow") != "POST" {
		t.Fatalf("%d Allow=%q %s", w.Code, w.Header().Get("Allow"), w.Body)
	}
}

func TestReadTranscribeFormEmptyFile(t *testing.T) {
	body, ct := multipartSpeech(t, map[string]string{"model": "whisper-small"}, []byte{})
	req := httptest.NewRequest(http.MethodPost, "/", body)
	req.Header.Set("Content-Type", ct)
	mr, err := req.MultipartReader()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := protocol.ParseTranscribeForm(mr); err == nil || !strings.Contains(err.Error(), "empty") {
		t.Fatalf("err = %v", err)
	}
}

// A streaming body that is not multipart must fail with a request error.
func TestReadTranscribeFormNotMultipart(t *testing.T) {
	req := httptest.NewRequest(http.MethodPost, "/", io.NopCloser(strings.NewReader("{}")))
	req.Header.Set("Content-Type", "application/json")
	if _, err := req.MultipartReader(); err == nil {
		t.Fatal("expected an error")
	}
}
