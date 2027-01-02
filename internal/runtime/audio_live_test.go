package runtime

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestAudioLive asks a small speech model to identify the publisher named in
// a news clip. It is skipped unless a model, its audio mmproj and a llama.cpp
// library are provided:
//
//	TINGLY_AUDIO=/models/LFM2-Audio-1.5B-Q8_0.gguf \
//	TINGLY_AUDIO_MMPROJ=/models/mmproj-LFM2-Audio-1.5B-Q8_0.gguf \
//	YZMA_LIB=lib/b13865/linux-amd64-cpu \
//	go test ./internal/runtime -run TestAudioLive -v
func TestAudioLive(t *testing.T) {
	weights, projector, lib := testassets.Getenv("TINGLY_AUDIO"), testassets.Getenv("TINGLY_AUDIO_MMPROJ"), testassets.Getenv("YZMA_LIB")
	if weights == "" || projector == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_AUDIO, TINGLY_AUDIO_MMPROJ and YZMA_LIB")
	}
	m, err := Open(weights, CPUOptions{Backend: "llama", Library: lib, MMProj: projector, Context: 2048})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if !m.Capabilities().Audio || !m.ModelInfo().Audio || m.ModelInfo().Projector.SHA256 == "" {
		t.Fatalf("audio not reported: %+v %+v", m.Capabilities(), m.ModelInfo())
	}
	if m.Capabilities().Vision {
		t.Fatalf("audio projector advertised vision: %+v", m.Capabilities())
	}
	// Both the WAV and pure-Go MP3 decoders feed the same mtmd audio path:
	// native blocks carry the media type, and the OpenAI surface maps the
	// format name back to it.
	for _, fx := range []struct{ name, file, mediaType, format string }{
		{"wav", "testdata/audio/newspaper-10s.wav", "audio/wav", "wav"},
		{"mp3", "testdata/audio/newspaper-10s.mp3", "audio/mpeg", "mp3"},
	} {
		t.Run(fx.name, func(t *testing.T) {
			data, err := os.ReadFile(fx.file)
			if err != nil {
				t.Fatal(err)
			}
			encoded := base64.StdEncoding.EncodeToString(data)
			res, err := m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{
				{Type: contracts.BlockAudio, Source: &contracts.MediaSource{Type: "base64", MediaType: fx.mediaType, Data: encoded}},
				{Type: contracts.BlockText, Text: "what is the publisher name of the newspaper?"},
			}}}, contracts.ChatOptions{MaxTokens: 32, Temperature: 0}, nil)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("prompt=%d tokens output=%q", res.PromptTokens, res.Text)
			if res.PromptTokens <= 0 || res.CachedTokens != 0 {
				t.Fatalf("unexpected usage: %+v", res)
			}
			answer := strings.ToLower(res.Text)
			if !strings.Contains(answer, "new york") && !(strings.Contains(answer, "men") && strings.Contains(answer, "walk")) {
				t.Fatalf("expected the newspaper publisher, got %q", res.Text)
			}

			// The OpenAI-compatible surface maps input_audio onto the same blocks.
			h := m.Handler()
			w := httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
			if w.Code != 200 || !strings.Contains(w.Body.String(), `"audio":true`) {
				t.Fatalf("models: %d %s", w.Code, w.Body)
			}
			body, _ := json.Marshal(map[string]any{
				"model": m.ID(), "max_tokens": 32, "temperature": 0,
				"messages": []any{map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": encoded, "format": fx.format}},
					map[string]any{"type": "text", "text": "what is the publisher name of the newspaper?"},
				}}},
			})
			w = httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body)))
			if w.Code != 200 {
				t.Fatalf("chat: %d %s", w.Code, w.Body)
			}
			if got := strings.ToLower(w.Body.String()); !strings.Contains(got, "new york") && !(strings.Contains(got, "men") && strings.Contains(got, "walk")) {
				t.Fatalf("http chat: %s", w.Body)
			}
			t.Logf("http: %s", w.Body)
		})
	}
}

// TestAudioLiveRejectsWrongModality proves a text-only model does not accept
// audio on the same path.
func TestAudioLiveRejectsWrongModality(t *testing.T) {
	weights, lib := testassets.Getenv("TINGLY_MODEL"), testassets.Getenv("YZMA_LIB")
	if weights == "" || lib == "" {
		testassets.Skip(t, "set TINGLY_MODEL and YZMA_LIB")
	}
	m, err := Open(weights, CPUOptions{Backend: "llama", Library: lib, Context: 1024})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.Capabilities().Audio {
		t.Skip("chosen model has an audio projector")
	}
	_, err = m.Chat(context.Background(), []contracts.Message{{Role: "user", Blocks: []contracts.Block{
		{Type: contracts.BlockAudio, Source: &contracts.MediaSource{Type: "base64", MediaType: "audio/wav", Data: minimalWAV()}},
		{Type: contracts.BlockText, Text: "transcribe"},
	}}}, contracts.ChatOptions{MaxTokens: 8}, nil)
	if err == nil || !strings.Contains(err.Error(), "audio projector") {
		t.Fatalf("got %v", err)
	}
}

// minimalWAV is a valid 16 kHz mono PCM16 file with two silent samples, so a
// capability rejection cannot be confused with a decode failure.
func minimalWAV() string {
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
	put(int16(0))
	return base64.StdEncoding.EncodeToString(b.Bytes())
}
