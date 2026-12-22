//go:build darwin

package apple

// Capabilities probes the host for native features this package can provide.
// It loads the frameworks lazily and performs no recognition; the result is
// safe to call at startup and on every health check.
func Capabilities() []Capability {
	if _, err := loadVision(); err != nil {
		return []Capability{{Name: VisionOCR, Available: false, Detail: err.Error()}}
	}
	return []Capability{{Name: VisionOCR, Available: true, Detail: "Apple Vision VNRecognizeTextRequest"}}
}
