package whisper

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestRealTranscription loads a real whisper.cpp build and model. It needs the
// dylib/so/dll directory and the ggml file:
//
//	WHISPER_LIB=lib/whisper/b5907/linux-amd64-cpu \
//	WHISPER_MODEL=~/.tingly-infer/models/whisper-small/model.bin \
//	CGO_ENABLED=0 go test ./whisper -run TestRealTranscription -v
func TestRealTranscription(t *testing.T) {
	libPath, modelPath := testassets.Getenv("WHISPER_LIB"), testassets.Getenv("WHISPER_MODEL")
	if libPath == "" || modelPath == "" {
		testassets.Skip(t, "set WHISPER_LIB and WHISPER_MODEL to run the live transcription")
	}
	data, err := os.ReadFile(filepath.Join("..", "benchmark", "media", "audio-quick-brown-fox.wav"))
	if err != nil {
		t.Fatal(err)
	}
	samples, rate, err := media.DecodeWAV(data)
	if err != nil {
		t.Fatal(err)
	}
	if rate != SampleRate {
		samples = media.Resample(samples, rate, SampleRate)
	}
	if len(samples) == 0 {
		t.Fatal("fixture decoded to no samples")
	}

	lib, err := Load(libPath)
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Close()
	if got := lib.Version(); got != LibraryVersion {
		t.Fatalf("library version = %q, want %q", got, LibraryVersion)
	}
	t.Logf("library %s, system: %s", lib.Version(), lib.SystemInfo())

	ctx, err := lib.NewContext(modelPath, ContextParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	info, err := ctx.Info()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("model %s, multilingual %v, vocab %d, text ctx %d, audio ctx %d",
		info.ModelType, info.Multilingual, info.Vocabulary, info.TextContext, info.AudioContext)
	if info.Vocabulary <= 0 || info.TextContext <= 0 {
		t.Fatalf("implausible model info: %+v", info)
	}
	if _, err := ctx.Transcribe(samples, Params{Language: "not-a-language"}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("unknown language = %v", err)
	}

	params := Params{Language: "en", Threads: 2}
	res, err := ctx.Transcribe(samples, params)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("transcript: %q (language %q, %d segments, timings %+v)", res.Text(), res.Language, len(res.Segments), ctx.Timings())
	if !strings.Contains(strings.ToLower(res.Text()), "quick brown fox") {
		t.Errorf("transcript %q does not contain the fixture sentence", res.Text())
	}
	if len(res.Segments) == 0 || res.Segments[len(res.Segments)-1].End <= 0 {
		t.Errorf("segment times = %+v", res.Segments)
	}

	again, err := ctx.Transcribe(samples, params)
	if err != nil {
		t.Fatal(err)
	}
	if again.Text() != res.Text() || len(again.Segments) != len(res.Segments) {
		t.Errorf("greedy decode is not deterministic:\n%q\n%q", res.Text(), again.Text())
	}
}
