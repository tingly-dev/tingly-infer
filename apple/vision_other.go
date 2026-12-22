//go:build !darwin

package apple

// newNative reports that host-native recognition is not implemented for this
// platform. The package still compiles and validates options, which keeps
// callers and tests portable.
func newNative(Options) (Recognizer, error) {
	return nil, ErrUnsupported
}
