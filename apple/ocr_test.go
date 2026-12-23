package apple

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"math"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeImage carries bounds without allocating pixels, which lets the tests
// exercise the size guards.
type fakeImage struct{ rect image.Rectangle }

func (f fakeImage) ColorModel() color.Model { return color.RGBAModel }
func (f fakeImage) Bounds() image.Rectangle { return f.rect }
func (f fakeImage) At(int, int) color.Color { return color.RGBA{} }

type fakeRecognizer struct {
	fn func(context.Context, image.Image, Options) (Result, error)
}

func (f *fakeRecognizer) Recognize(ctx context.Context, img image.Image, opts Options) (Result, error) {
	return f.fn(ctx, img, opts)
}

func TestNormalize(t *testing.T) {
	got, err := normalize(Options{})
	if err != nil || got.Level != LevelAccurate || got.Concurrency != DefaultConcurrency || got.Languages != nil || got.DisableLanguageCorrection {
		t.Fatalf("defaults: %+v %v", got, err)
	}
	got, err = normalize(Options{Level: LevelFast, Concurrency: 4, Languages: []string{" en-US ", "EN-us", "zh-Hans"}})
	if err != nil || got.Level != LevelFast || got.Concurrency != 4 || len(got.Languages) != 2 || got.Languages[0] != "en-US" || got.Languages[1] != "zh-Hans" {
		t.Fatalf("fast: %+v %v", got, err)
	}
	for _, tc := range []Options{
		{Level: "turbo"},
		{MinimumTextHeight: -0.1},
		{MinimumTextHeight: 1.1},
		{MinimumTextHeight: math.NaN()},
		{Concurrency: -1},
		{Concurrency: 17},
		{Languages: []string{""}},
		{Languages: []string{"en", "  "}},
		{Languages: []string{string([]byte{0xff})}},
	} {
		if _, err := normalize(tc); !errors.Is(err, ErrInvalidParam) {
			t.Fatalf("%+v: want ErrInvalidParam, got %v", tc, err)
		}
	}
}

func TestNewWithRecognizerValidation(t *testing.T) {
	if _, err := NewWithRecognizer(nil, Options{}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil recognizer: %v", err)
	}
	if _, err := NewWithRecognizer(&fakeRecognizer{}, Options{Level: "bad"}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("bad options: %v", err)
	}
}

func TestRecognizeRoutesNormalizedOptions(t *testing.T) {
	var seen Options
	rec := &fakeRecognizer{fn: func(_ context.Context, _ image.Image, opts Options) (Result, error) {
		seen = opts
		return Result{Lines: []Line{{Text: "hello", Confidence: 0.9, Box: Box{X: 0.1, Y: 0.2, Width: 0.3, Height: 0.4}}}}, nil
	}}
	e, err := NewWithRecognizer(rec, Options{Level: LevelFast, Languages: []string{"en-US"}})
	if err != nil {
		t.Fatal(err)
	}
	res, err := e.Recognize(t.Context(), image.NewRGBA(image.Rect(0, 0, 4, 2)))
	if err != nil || len(res.Lines) != 1 || res.Lines[0].Text != "hello" || res.Text() != "hello" {
		t.Fatalf("result: %+v %v", res, err)
	}
	if seen.Level != LevelFast || seen.Concurrency != DefaultConcurrency || len(seen.Languages) != 1 || seen.Languages[0] != "en-US" {
		t.Fatalf("opts: %+v", seen)
	}
	if got := e.Options(); got.Level != seen.Level || got.Concurrency != seen.Concurrency || len(got.Languages) != 1 || got.Languages[0] != seen.Languages[0] {
		t.Fatalf("engine options: %+v", got)
	}
}

func TestRecognizeErrors(t *testing.T) {
	sentinel := errors.New("native failure")
	e, err := NewWithRecognizer(&fakeRecognizer{fn: func(context.Context, image.Image, Options) (Result, error) {
		return Result{}, sentinel
	}}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Recognize(t.Context(), image.NewRGBA(image.Rect(0, 0, 2, 2))); !errors.Is(err, sentinel) {
		t.Fatalf("error not propagated: %v", err)
	}
}

func TestRecognizeValidation(t *testing.T) {
	e, err := NewWithRecognizer(&fakeRecognizer{fn: func(context.Context, image.Image, Options) (Result, error) {
		t.Error("recognizer must not run")
		return Result{}, nil
	}}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	// A nil context must be rejected rather than panic.
	if _, err := e.Recognize(nil, image.NewRGBA(image.Rect(0, 0, 2, 2))); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil context: %v", err)
	}
	if _, err := e.Recognize(t.Context(), nil); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil image: %v", err)
	}
	var typedNil *image.RGBA
	if _, err := e.Recognize(t.Context(), typedNil); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("typed nil image: %v", err)
	}
	if _, err := e.Recognize(t.Context(), fakeImage{}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("empty image: %v", err)
	}
	if _, err := e.Recognize(t.Context(), fakeImage{rect: image.Rect(0, 0, 9000, 9000)}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("oversized image: %v", err)
	}
}

func TestRecognizeBytes(t *testing.T) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 3, 3))); err != nil {
		t.Fatal(err)
	}
	var calls int
	e, err := NewWithRecognizer(&fakeRecognizer{fn: func(_ context.Context, img image.Image, _ Options) (Result, error) {
		calls++
		if img.Bounds() != image.Rect(0, 0, 3, 3) {
			t.Errorf("bounds: %v", img.Bounds())
		}
		return Result{}, nil
	}}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.RecognizeBytes(t.Context(), buf.Bytes()); err != nil || calls != 1 {
		t.Fatalf("png: %v calls=%d", err, calls)
	}
	if _, err := e.RecognizeBytes(t.Context(), []byte("not an image")); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("bad bytes: %v", err)
	}
	if _, err := e.RecognizeBytes(t.Context(), nil); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil bytes: %v", err)
	}
}

// hugePNG builds a valid PNG header with the given dimensions and no image
// data. DecodeConfig reads the header without allocating pixels, which is the
// path the size guard must protect.
func hugePNG(width, height uint32) []byte {
	var buf bytes.Buffer
	buf.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	ihdr := make([]byte, 13)
	binary.BigEndian.PutUint32(ihdr[0:], width)
	binary.BigEndian.PutUint32(ihdr[4:], height)
	ihdr[8], ihdr[9] = 8, 6 // bit depth 8, RGBA
	var chunk bytes.Buffer
	chunk.WriteString("IHDR")
	chunk.Write(ihdr)
	length := make([]byte, 4)
	binary.BigEndian.PutUint32(length, uint32(len(ihdr)))
	buf.Write(length)
	buf.Write(chunk.Bytes())
	sum := make([]byte, 4)
	binary.BigEndian.PutUint32(sum, crc32.ChecksumIEEE(chunk.Bytes()))
	buf.Write(sum)
	return buf.Bytes()
}

func TestRecognizeBytesRejectsHugeHeader(t *testing.T) {
	e, err := NewWithRecognizer(&fakeRecognizer{fn: func(context.Context, image.Image, Options) (Result, error) {
		t.Error("recognizer must not run")
		return Result{}, nil
	}}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	_, err = e.RecognizeBytes(t.Context(), hugePNG(20000, 20000))
	if !errors.Is(err, ErrInvalidParam) || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("huge header: %v", err)
	}
}

func TestRecognizeCancellation(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var released atomic.Bool
	rec := &fakeRecognizer{fn: func(context.Context, image.Image, Options) (Result, error) {
		if !released.Load() {
			close(started)
			<-release
		}
		return Result{Lines: []Line{{Text: "late"}}}, nil
	}}
	e, err := NewWithRecognizer(rec, Options{Concurrency: 1})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	go func() {
		<-started
		cancel()
	}()
	if _, err := e.Recognize(ctx, image.NewRGBA(image.Rect(0, 0, 2, 2))); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled: %v", err)
	}
	// The slot stays busy until the abandoned native call returns.
	released.Store(true)
	close(release)
	deadline, done := context.WithTimeout(t.Context(), 2*time.Second)
	defer done()
	if _, err := e.Recognize(deadline, image.NewRGBA(image.Rect(0, 0, 2, 2))); err != nil {
		t.Fatalf("slot not released: %v", err)
	}
}

func TestRecognizeConcurrencyBound(t *testing.T) {
	var active, peak atomic.Int64
	rec := &fakeRecognizer{fn: func(context.Context, image.Image, Options) (Result, error) {
		n := active.Add(1)
		defer active.Add(-1)
		for {
			old := peak.Load()
			if n <= old || peak.CompareAndSwap(old, n) {
				break
			}
		}
		time.Sleep(5 * time.Millisecond)
		return Result{}, nil
	}}
	e, err := NewWithRecognizer(rec, Options{Concurrency: 2})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := e.Recognize(t.Context(), image.NewRGBA(image.Rect(0, 0, 2, 2))); err != nil {
				t.Errorf("recognize: %v", err)
			}
		}()
	}
	wg.Wait()
	if peak.Load() > 2 {
		t.Fatalf("peak concurrency %d exceeds 2", peak.Load())
	}
}

func TestCapabilities(t *testing.T) {
	caps := Capabilities()
	if len(caps) != 2 {
		t.Fatalf("capabilities: %+v", caps)
	}
	seen := map[string]bool{}
	for _, cap := range caps {
		if cap.Name == "" || cap.Detail == "" {
			t.Fatalf("incomplete capability: %+v", cap)
		}
		seen[cap.Name] = true
		if runtime.GOOS != "darwin" && cap.Available {
			t.Fatalf("%s advertised on %s", cap.Name, runtime.GOOS)
		}
	}
	if !seen[VisionOCR] || !seen[SpeechTTS] {
		t.Fatalf("capabilities lack OCR or TTS: %+v", caps)
	}
}

func TestNewUnsupported(t *testing.T) {
	if runtime.GOOS == "darwin" {
		t.Skip("Vision is available on this host")
	}
	if _, err := New(Options{}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("want ErrUnsupported, got %v", err)
	}
}

func TestResultText(t *testing.T) {
	r := Result{Lines: []Line{{Text: "a"}, {Text: ""}, {Text: "b"}}}
	if got := r.Text(); got != "a\n\nb" {
		t.Fatalf("Text: %q", got)
	}
	if got := (Result{}).Text(); got != "" {
		t.Fatalf("empty Text: %q", got)
	}
}

// TestImagePixelBound pins the lowered 16-megapixel cap (about 12 bytes per
// pixel transiently in conversion) and that a 4096x4096 page still fits.
func TestImagePixelBound(t *testing.T) {
	if err := checkSize(4096, 4096); err != nil {
		t.Fatalf("4096x4096 rejected: %v", err)
	}
	if err := checkSize(4097, 4096); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("over-limit image accepted: %v", err)
	}
}
