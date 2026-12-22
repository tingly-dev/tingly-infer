package infer

import "github.com/tingly-dev/tingly-infer/apple"

// NativeCapability describes a host-native feature that needs no model
// weights, such as Apple Vision text recognition. Tingly Box can publish it
// under its own protocol without Infer adding an HTTP route.
type NativeCapability = apple.Capability

// NativeOCR is one configured host-native text-recognition engine.
type NativeOCR = apple.Engine

// NativeRecognizer is the platform seam behind NativeOCR. A caller with its
// own implementation, or a test on a host without Vision, passes one to
// NewNativeOCRWithRecognizer.
type NativeRecognizer = apple.Recognizer

// NativeOCROptions configures a NativeOCR.
type NativeOCROptions = apple.Options

// NativeOCRLevel selects accurate or fast recognition.
type NativeOCRLevel = apple.Level

// NativeOCRResult and its parts mirror Vision's observations in normalized,
// bottom-left-origin coordinates.
type (
	NativeOCRResult = apple.Result
	NativeOCRLine   = apple.Line
	NativeOCRBox    = apple.Box
)

const (
	// NativeVisionOCR is the capability name reported for Apple Vision text
	// recognition.
	NativeVisionOCR = apple.VisionOCR
	// NativeOCRLevelAccurate and NativeOCRLevelFast select the recognition
	// level; the zero value is accurate.
	NativeOCRLevelAccurate = apple.LevelAccurate
	NativeOCRLevelFast     = apple.LevelFast
)

// Native capability errors. Use errors.Is: ErrNativeUnsupported means the
// build platform has no implementation, ErrNativeUnavailable means macOS is
// missing the framework, ErrNativeRecognition means the loaded framework
// rejected one request, and ErrNativeInvalidParam means the request was
// rejected before any framework call.
var (
	ErrNativeUnsupported  = apple.ErrUnsupported
	ErrNativeUnavailable  = apple.ErrUnavailable
	ErrNativeRecognition  = apple.ErrRecognition
	ErrNativeInvalidParam = apple.ErrInvalidParam
)

// NativeCapabilities reports host-native capabilities and whether this host
// can provide them. On platforms without Vision the entry is still listed as
// unavailable with a detail, so a caller can report a complete picture.
func NativeCapabilities() []NativeCapability { return apple.Capabilities() }

// NewNativeOCR opens the host-native OCR engine. On macOS it loads Vision
// through purego, so CGO_ENABLED stays 0 and no model or library is needed;
// anywhere else it returns an error wrapping ErrNativeUnsupported.
func NewNativeOCR(opts NativeOCROptions) (*NativeOCR, error) { return apple.New(opts) }

// NewNativeOCRWithRecognizer builds a NativeOCR around a caller-supplied
// recognizer, still applying option validation and the concurrency bound.
func NewNativeOCRWithRecognizer(rec NativeRecognizer, opts NativeOCROptions) (*NativeOCR, error) {
	return apple.NewWithRecognizer(rec, opts)
}
