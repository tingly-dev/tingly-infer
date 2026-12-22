package apple

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	_ "image/gif"  // register GIF so image.Decode accepts what the runtime accepts
	_ "image/jpeg" // register JPEG
	_ "image/png"  // register PNG
	"slices"
	"strings"
	"unicode/utf8"
)

// VisionOCR is the capability name reported by Capabilities for Apple Vision
// text recognition.
const VisionOCR = "apple-vision.ocr"

// MaxImagePixels bounds one image at 64 megapixels. A larger image is refused
// before the native conversion allocates four bytes per pixel; the limit is
// deliberately generous for screenshots and scanned pages.
const MaxImagePixels = 64 << 20

// DefaultConcurrency is the number of native recognitions an Engine allows at
// once when Options.Concurrency is zero. Vision serializes internally and
// Apple's own samples submit a handful of tasks, not one per core.
const DefaultConcurrency = 2

// Errors reported by the package. Failures from the native frameworks are
// wrapped, so test them with errors.Is.
var (
	// ErrUnsupported means this build platform has no native implementation.
	// On a macOS host New fails only when the framework itself is missing,
	// which is reported as ErrUnavailable.
	ErrUnsupported = errors.New("apple: native capability is unsupported on this platform")
	// ErrUnavailable means the host is macOS but a framework or class the
	// capability needs is missing, for example text recognition before
	// macOS 10.15.
	ErrUnavailable = errors.New("apple: native framework is unavailable")
	// ErrInvalidParam matches a request this package refuses before calling
	// into the framework.
	ErrInvalidParam = errors.New("apple: invalid parameter")
)

func errInvalidParam(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalidParam, fmt.Sprintf(format, args...))
}

// Level selects the Vision recognition level. The zero value is accurate.
type Level string

const (
	// LevelAccurate recognizes more text, including smaller and less regular
	// glyphs, at a higher cost.
	LevelAccurate Level = "accurate"
	// LevelFast favors latency and is suitable for clean screenshots.
	LevelFast Level = "fast"
)

// Capability describes one host-native feature. Unavailable entries carry a
// human-readable Detail and are not advertised to callers.
type Capability struct {
	Name      string `json:"name"`
	Available bool   `json:"available"`
	Detail    string `json:"detail,omitempty"`
}

// Box is a rectangle in Vision's normalized coordinate space: x and y are the
// lower-left corner, and width and height are fractions of the image, all in
// [0, 1]. Multiply by the pixel size to get a pixel rectangle; the origin is
// at the bottom-left, matching Vision and CoreGraphics.
type Box struct {
	X      float64 `json:"x"`
	Y      float64 `json:"y"`
	Width  float64 `json:"width"`
	Height float64 `json:"height"`
}

// Line is one recognized text observation with its strongest candidate. Vision
// returns observations, not lines of a layout: one observation can cover a
// whole short paragraph, and punctuation is included in Text.
type Line struct {
	Text       string  `json:"text"`
	Confidence float64 `json:"confidence"`
	Box        Box     `json:"box"`
}

// Result is one recognition pass. Lines keep Vision's order, which is stable
// for a given image and revision but is not a reading-order guarantee.
type Result struct {
	Lines []Line `json:"lines"`
}

// Text joins the recognized lines with newlines.
func (r Result) Text() string {
	parts := make([]string, len(r.Lines))
	for i, line := range r.Lines {
		parts[i] = line.Text
	}
	return strings.Join(parts, "\n")
}

// Options configures one Engine. The zero value is accurate recognition, all
// Vision languages, language correction enabled and two concurrent calls.
type Options struct {
	// Languages is an ordered list of BCP-47 tags such as "en-US" or
	// "zh-Hans". Empty lets Vision use its default order, which handles
	// mixed scripts. On macOS 12 and later New rejects a tag the recognition
	// level does not support instead of letting the framework misread it.
	Languages []string `json:"languages,omitempty"`
	// Level selects accurate (default) or fast recognition.
	Level Level `json:"level,omitempty"`
	// DisableLanguageCorrection turns off Vision's spelling correction. It is
	// on by default, as in the framework.
	DisableLanguageCorrection bool `json:"disable_language_correction,omitempty"`
	// MinimumTextHeight ignores text shorter than this fraction of the image
	// height. Zero keeps Vision's default.
	MinimumTextHeight float64 `json:"minimum_text_height,omitempty"`
	// Concurrency bounds simultaneous native recognitions. Zero uses
	// DefaultConcurrency; values above 16 are rejected.
	Concurrency int `json:"concurrency,omitempty"`
}

// Recognizer is the platform engine behind an Engine. Implementations receive
// normalized options and must be safe for concurrent calls.
type Recognizer interface {
	Recognize(ctx context.Context, img image.Image, opts Options) (Result, error)
}

// Engine is one configured text-recognition capability. Create it once and
// share it: it owns the concurrency bound and carries no per-request state.
type Engine struct {
	rec  Recognizer
	opts Options
	sem  chan struct{}
}

// New opens the host-native recognizer. On macOS it loads the Vision aware
// implementation; elsewhere, and when the framework is missing, it returns an
// error wrapping ErrUnsupported or ErrUnavailable.
func New(opts Options) (*Engine, error) {
	normalized, err := normalize(opts)
	if err != nil {
		return nil, err
	}
	rec, err := newNative(normalized)
	if err != nil {
		return nil, err
	}
	return &Engine{rec: rec, opts: normalized, sem: make(chan struct{}, normalized.Concurrency)}, nil
}

// NewWithRecognizer builds an Engine around a caller-supplied Recognizer. It
// is the injection point for tests on hosts without Vision; the fake is still
// subject to option normalization, validation and the concurrency bound.
func NewWithRecognizer(rec Recognizer, opts Options) (*Engine, error) {
	if rec == nil {
		return nil, errInvalidParam("nil recognizer")
	}
	normalized, err := normalize(opts)
	if err != nil {
		return nil, err
	}
	return &Engine{rec: rec, opts: normalized, sem: make(chan struct{}, normalized.Concurrency)}, nil
}

// Options returns a copy of the normalized configuration this Engine uses.
func (e *Engine) Options() Options {
	o := e.opts
	o.Languages = slices.Clone(e.opts.Languages)
	return o
}

// Recognize runs one image through the native recognizer. A canceled context
// returns its error; the native call already running is not interrupted but
// releases its concurrency slot when it finishes.
func (e *Engine) Recognize(ctx context.Context, img image.Image) (Result, error) {
	if ctx == nil {
		return Result{}, errInvalidParam("nil context")
	}
	if img == nil {
		return Result{}, errInvalidParam("nil image")
	}
	b := img.Bounds()
	if b.Dx() <= 0 || b.Dy() <= 0 {
		return Result{}, errInvalidParam("empty image %dx%d", b.Dx(), b.Dy())
	}
	if int64(b.Dx())*int64(b.Dy()) > MaxImagePixels {
		return Result{}, errInvalidParam("image %dx%d exceeds %d pixels", b.Dx(), b.Dy(), MaxImagePixels)
	}
	select {
	case e.sem <- struct{}{}:
	case <-ctx.Done():
		return Result{}, ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		<-e.sem
		return Result{}, err
	}
	type outcome struct {
		result Result
		err    error
	}
	opts := e.Options()
	done := make(chan outcome, 1)
	go func() {
		// The slot is held until the native call really returns, so a
		// canceled caller cannot start more work than the bound allows.
		defer func() { <-e.sem }()
		var out outcome
		func() {
			defer func() {
				if r := recover(); r != nil {
					out.err = fmt.Errorf("apple: native OCR panic: %v", r)
				}
			}()
			out.result, out.err = e.rec.Recognize(ctx, img, opts)
		}()
		done <- out
	}()
	select {
	case <-ctx.Done():
		return Result{}, ctx.Err()
	case out := <-done:
		return out.result, out.err
	}
}

// RecognizeBytes decodes PNG, JPEG or GIF bytes and recognizes the image. Use
// it when the caller already has an encoded file or request body.
func (e *Engine) RecognizeBytes(ctx context.Context, data []byte) (Result, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return Result{}, errInvalidParam("decode image: %v", err)
	}
	return e.Recognize(ctx, img)
}

// normalize validates and completes one Options value. It never looks at the
// host, so the same rules apply to the native recognizer and to test fakes.
func normalize(o Options) (Options, error) {
	switch o.Level {
	case "", LevelAccurate:
		o.Level = LevelAccurate
	case LevelFast:
	default:
		return o, errInvalidParam("unknown recognition level %q", o.Level)
	}
	if o.MinimumTextHeight < 0 || o.MinimumTextHeight > 1 {
		return o, errInvalidParam("minimum text height %v is outside [0,1]", o.MinimumTextHeight)
	}
	if o.Concurrency < 0 || o.Concurrency > 16 {
		return o, errInvalidParam("concurrency %d is outside [0,16]", o.Concurrency)
	}
	if o.Concurrency == 0 {
		o.Concurrency = DefaultConcurrency
	}
	if o.Languages != nil {
		seen := make(map[string]bool, len(o.Languages))
		langs := make([]string, 0, len(o.Languages))
		for _, lang := range o.Languages {
			lang = strings.TrimSpace(lang)
			if lang == "" {
				return o, errInvalidParam("empty recognition language")
			}
			if !utf8.ValidString(lang) {
				return o, errInvalidParam("recognition language is not valid UTF-8")
			}
			key := strings.ToLower(lang)
			if seen[key] {
				continue
			}
			seen[key] = true
			langs = append(langs, lang)
		}
		if len(langs) == 0 {
			return o, errInvalidParam("no recognition languages")
		}
		o.Languages = langs
	}
	return o, nil
}
