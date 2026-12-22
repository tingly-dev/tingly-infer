//go:build !darwin

package apple

// newNativeSpeech reports that Apple speech synthesis is not implemented for
// this platform. The package still compiles and validates options, which keeps
// callers and tests portable.
func newNativeSpeech(SpeechOptions) (Synthesizer, error) {
	return nil, ErrUnsupported
}
