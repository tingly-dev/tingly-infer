package infer_test

import (
	"context"
	"errors"
	"image"
	"runtime"
	"testing"

	infer "github.com/tingly-dev/tingly-infer"
)

// TB can inject its own recognizer and reach the capability report through the
// root package, without importing internal packages.
type fakeNativeRecognizer struct{}

func (fakeNativeRecognizer) Recognize(context.Context, image.Image, infer.NativeOCROptions) (infer.NativeOCRResult, error) {
	return infer.NativeOCRResult{Lines: []infer.NativeOCRLine{{Text: "ok", Confidence: 0.5, Box: infer.NativeOCRBox{Width: 1, Height: 1}}}}, nil
}

var (
	_ infer.NativeRecognizer                                                         = fakeNativeRecognizer{}
	_ func(infer.NativeOCROptions) (*infer.NativeOCR, error)                         = infer.NewNativeOCR
	_ func(infer.NativeRecognizer, infer.NativeOCROptions) (*infer.NativeOCR, error) = infer.NewNativeOCRWithRecognizer
	_ func() []infer.NativeCapability                                                = infer.NativeCapabilities
	_                                                                                = infer.ErrNativeRecognition
)

func TestNativeOCRContract(t *testing.T) {
	caps := infer.NativeCapabilities()
	if len(caps) != 1 || caps[0].Name != infer.NativeVisionOCR || caps[0].Detail == "" {
		t.Fatalf("capabilities: %+v", caps)
	}
	if runtime.GOOS != "darwin" {
		if caps[0].Available {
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
