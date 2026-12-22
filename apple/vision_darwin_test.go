//go:build darwin

package apple

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestVisionFixture runs the real framework over the committed invoice image
// that the Qwen2.5-VL OCR suite also uses. It needs no model or library, so it
// runs on any macOS host; a missing fixture skips instead of failing a partial
// checkout.
func TestVisionFixture(t *testing.T) {
	path := filepath.Join("..", "eval", "fixtures", "ocr-invoice-en.png")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("fixture unavailable: %v", err)
	}
	engine, err := New(Options{Languages: []string{"en-US"}})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	res, err := engine.RecognizeBytes(ctx, data)
	if err != nil {
		t.Fatalf("RecognizeBytes: %v", err)
	}
	if len(res.Lines) == 0 {
		t.Fatalf("no text recognized: %+v", res)
	}
	text := res.Text()
	for _, want := range []string{"INVOICE", "A-1024"} {
		if !strings.Contains(text, want) {
			t.Errorf("recognized text lacks %q:\n%s", want, text)
		}
	}
	for i, line := range res.Lines {
		if line.Text == "" || line.Confidence < 0 || line.Confidence > 1 {
			t.Errorf("line %d: %+v", i, line)
		}
		b := line.Box
		if b.X < -0.01 || b.Y < -0.01 || b.Width <= 0 || b.Height <= 0 || b.X+b.Width > 1.01 || b.Y+b.Height > 1.01 {
			t.Errorf("line %d box outside the image: %+v", i, b)
		}
	}

	fast, err := New(Options{Level: LevelFast, DisableLanguageCorrection: true})
	if err != nil {
		t.Fatalf("New fast: %v", err)
	}
	if res, err := fast.RecognizeBytes(ctx, data); err != nil || len(res.Lines) == 0 {
		t.Fatalf("fast recognition: %+v %v", res, err)
	}
}

// TestVisionRejectsUnsupportedLanguage proves a typo is reported instead of
// producing wrong text. The supported-language query arrived in macOS 12; an
// older host cannot validate and the test is skipped only there.
func TestVisionRejectsUnsupportedLanguage(t *testing.T) {
	if !enumerationSupported() {
		t.Skip("this host cannot enumerate supported languages; the tag is passed through")
	}
	_, err := New(Options{Languages: []string{"xx-XX"}})
	if !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("want ErrInvalidParam, got %v", err)
	}
}

// TestVisionUnavailableOnNilImage keeps the new path honest about the shared
// validation in Engine.Recognize.
func TestVisionUnavailableOnNilImage(t *testing.T) {
	engine, err := New(Options{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := engine.Recognize(context.Background(), nil); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil image: %v", err)
	}
}
