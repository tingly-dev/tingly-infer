//go:build !darwin

package apple

// newNative reports that host-native recognition is not implemented for this
// platform. The package still compiles and validates options, which keeps
// callers and tests portable.
func newNative(Options) (Recognizer, error) {
	return nil, ErrUnsupported
}

// Capabilities reports Apple Vision OCR as unavailable on this platform. The
// name is still listed so a service can show a complete picture of the
// capabilities it would offer on macOS.
func Capabilities() []Capability {
	return []Capability{{Name: VisionOCR, Available: false, Detail: "requires macOS"}}
}
