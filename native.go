package infer

import "github.com/tingly-dev/tingly-infer/apple"

// NativeCapability describes a host-native feature that needs no model
// weights, such as Apple Vision text recognition or Apple speech synthesis.
// Tingly Box can publish it under its own protocol without Infer adding an
// HTTP route.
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

// NativeSpeech is one configured host-native text-to-speech engine.
type NativeSpeech = apple.SpeechEngine

// NativeSynthesizer is the platform seam behind NativeSpeech. A caller with
// its own implementation, or a test on a host without AVFoundation, passes one
// to NewNativeSpeechWithSynthesizer.
type NativeSynthesizer = apple.Synthesizer

// NativeSpeechOptions configures a NativeSpeech.
type NativeSpeechOptions = apple.SpeechOptions

// NativeSpeechResult is one synthesized utterance as interleaved 16-bit PCM.
// WAV and WriteWAV encode it as a RIFF/WAVE file. NativeVoice describes an
// installed system voice.
type (
	NativeSpeechResult = apple.SpeechResult
	NativeVoice        = apple.Voice
)

const (
	// NativeVisionOCR is the capability name reported for Apple Vision text
	// recognition.
	NativeVisionOCR = apple.VisionOCR
	// NativeSpeechTTS is the capability name reported for AVSpeechSynthesizer
	// text-to-speech.
	NativeSpeechTTS = apple.SpeechTTS
	// NativeOCRLevelAccurate and NativeOCRLevelFast select the recognition
	// level; the zero value is accurate.
	NativeOCRLevelAccurate = apple.LevelAccurate
	NativeOCRLevelFast     = apple.LevelFast
	// NativeSpeechMaxTextBytes is the per-utterance UTF-8 text limit; split
	// longer text into several calls. NativeSpeechDefaultTimeout and
	// NativeSpeechDefaultRate mirror the speech defaults.
	NativeSpeechMaxTextBytes   = apple.MaxSpeechBytes
	NativeSpeechDefaultTimeout = apple.DefaultSpeechTimeout
	NativeSpeechDefaultRate    = apple.DefaultSpeechRate
)

// Native capability errors. Use errors.Is: ErrNativeUnsupported means the
// build platform has no implementation, ErrNativeUnavailable means macOS is
// missing the framework, ErrNativeRecognition means the loaded Vision
// framework rejected one request, ErrNativeSynthesis means AVFoundation
// loaded but could not produce one utterance, and ErrNativeInvalidParam means
// the request was rejected before any framework call.
var (
	ErrNativeUnsupported  = apple.ErrUnsupported
	ErrNativeUnavailable  = apple.ErrUnavailable
	ErrNativeRecognition  = apple.ErrRecognition
	ErrNativeSynthesis    = apple.ErrSynthesis
	ErrNativeInvalidParam = apple.ErrInvalidParam
)

// NativeCapabilities reports host-native capabilities and whether this host
// can provide them. On platforms without Vision or AVFoundation the entries
// are still listed as unavailable with a detail, so a caller can report a
// complete picture.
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

// NewNativeSpeech opens the host-native text-to-speech engine. On macOS it
// loads AVFoundation through purego, so CGO_ENABLED stays 0 and no model or
// library is needed; anywhere else it returns an error wrapping
// ErrNativeUnsupported.
func NewNativeSpeech(opts NativeSpeechOptions) (*NativeSpeech, error) {
	return apple.NewSpeech(opts)
}

// NewNativeSpeechWithSynthesizer builds a NativeSpeech around a
// caller-supplied synthesizer, still applying option validation, text checks
// and the concurrency bound.
func NewNativeSpeechWithSynthesizer(syn NativeSynthesizer, opts NativeSpeechOptions) (*NativeSpeech, error) {
	return apple.NewSpeechWithSynthesizer(syn, opts)
}

// NativeMain runs fn and, on macOS when called from the main thread, services
// the main run loop until fn returns. AVSpeechSynthesizer delivers audio and
// completion on the main thread, so a program that calls NativeSpeech from
// other goroutines runs its entry point through NativeMain (with
// runtime.LockOSThread in an init function); see apple.Main.
func NativeMain(fn func() int) int { return apple.Main(fn) }
