package infer_test

import (
	"context"
	"errors"
	"image"
	"runtime"
	"testing"

	infer "github.com/tingly-dev/tingly-infer"
)

// TB can inject its own recognizer or synthesizer and reach the capability
// report through the root package, without importing internal packages.
type fakeNativeRecognizer struct{}

func (fakeNativeRecognizer) Recognize(context.Context, image.Image, infer.NativeOCROptions) (infer.NativeOCRResult, error) {
	return infer.NativeOCRResult{Lines: []infer.NativeOCRLine{{Text: "ok", Confidence: 0.5, Box: infer.NativeOCRBox{Width: 1, Height: 1}}}}, nil
}

type fakeNativeSynthesizer struct{}

func (fakeNativeSynthesizer) Synthesize(context.Context, string, infer.NativeSpeechOptions) (infer.NativeSpeechResult, error) {
	return infer.NativeSpeechResult{
		SampleRate: 22050,
		Channels:   1,
		Samples:    []int16{1, 2, 3, 4},
		Voice:      infer.NativeVoice{Identifier: "v", Language: "en-US"},
	}, nil
}

func (fakeNativeSynthesizer) Voices(context.Context) ([]infer.NativeVoice, error) {
	return []infer.NativeVoice{{Identifier: "v", Name: "Voice", Language: "en-US"}}, nil
}

var (
	_ infer.NativeRecognizer                                                                = fakeNativeRecognizer{}
	_ infer.NativeSynthesizer                                                               = fakeNativeSynthesizer{}
	_ func(infer.NativeOCROptions) (*infer.NativeOCR, error)                                = infer.NewNativeOCR
	_ func(infer.NativeRecognizer, infer.NativeOCROptions) (*infer.NativeOCR, error)        = infer.NewNativeOCRWithRecognizer
	_ func(infer.NativeSpeechOptions) (*infer.NativeSpeech, error)                          = infer.NewNativeSpeech
	_ func(infer.NativeSynthesizer, infer.NativeSpeechOptions) (*infer.NativeSpeech, error) = infer.NewNativeSpeechWithSynthesizer
	_ func() []infer.NativeCapability                                                       = infer.NativeCapabilities
	_                                                                                       = infer.ErrNativeRecognition
	_                                                                                       = infer.ErrNativeSynthesis
)

func capability(t *testing.T, name string) infer.NativeCapability {
	t.Helper()
	for _, cap := range infer.NativeCapabilities() {
		if cap.Name == name {
			return cap
		}
	}
	t.Fatalf("capability %q is missing", name)
	return infer.NativeCapability{}
}

func TestNativeOCRContract(t *testing.T) {
	ocr := capability(t, infer.NativeVisionOCR)
	if ocr.Detail == "" {
		t.Fatalf("capability: %+v", ocr)
	}
	if runtime.GOOS != "darwin" {
		if ocr.Available {
			t.Fatalf("vision advertised on %s", runtime.GOOS)
		}
		if _, err := infer.NewNativeOCR(infer.NativeOCROptions{}); !errors.Is(err, infer.ErrNativeUnsupported) {
			t.Fatalf("want ErrNativeUnsupported, got %v", err)
		}
	}
	engine, err := infer.NewNativeOCRWithRecognizer(fakeNativeRecognizer{}, infer.NativeOCROptions{Level: infer.NativeOCRLevelFast})
	if err != nil {
		t.Fatal(err)
	}
	res, err := engine.Recognize(t.Context(), image.NewRGBA(image.Rect(0, 0, 2, 2)))
	if err != nil || res.Text() != "ok" || engine.Options().Level != infer.NativeOCRLevelFast {
		t.Fatalf("result: %+v %v", res, err)
	}
	if _, err := infer.NewNativeOCRWithRecognizer(nil, infer.NativeOCROptions{}); !errors.Is(err, infer.ErrNativeInvalidParam) {
		t.Fatalf("nil recognizer: %v", err)
	}
}

func TestNativeSpeechContract(t *testing.T) {
	tts := capability(t, infer.NativeSpeechTTS)
	if tts.Detail == "" {
		t.Fatalf("capability: %+v", tts)
	}
	if runtime.GOOS != "darwin" {
		if tts.Available {
			t.Fatalf("speech advertised on %s", runtime.GOOS)
		}
		if _, err := infer.NewNativeSpeech(infer.NativeSpeechOptions{}); !errors.Is(err, infer.ErrNativeUnsupported) {
			t.Fatalf("want ErrNativeUnsupported, got %v", err)
		}
	}
	engine, err := infer.NewNativeSpeechWithSynthesizer(fakeNativeSynthesizer{}, infer.NativeSpeechOptions{Language: "en-US"})
	if err != nil {
		t.Fatal(err)
	}
	res, err := engine.Synthesize(t.Context(), "hello")
	if err != nil || res.Frames() != 4 || res.Voice.Identifier != "v" || engine.Options().Language != "en-US" {
		t.Fatalf("result: %+v %v", res, err)
	}
	if wav := res.WAV(); len(wav) != 44+8 || string(wav[0:4]) != "RIFF" {
		t.Fatalf("wav: %d bytes", len(wav))
	}
	voices, err := engine.Voices(t.Context())
	if err != nil || len(voices) != 1 || voices[0].Identifier != "v" {
		t.Fatalf("voices: %+v %v", voices, err)
	}
	if _, err := infer.NewNativeSpeechWithSynthesizer(nil, infer.NativeSpeechOptions{}); !errors.Is(err, infer.ErrNativeInvalidParam) {
		t.Fatalf("nil synthesizer: %v", err)
	}
}
