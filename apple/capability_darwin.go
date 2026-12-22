//go:build darwin

package apple

// Capabilities probes the host for native features this package can provide.
// It loads the frameworks lazily and performs no recognition or synthesis; the
// result is safe to call at startup and on every health check. A missing
// Vision framework does not hide speech synthesis, and vice versa.
func Capabilities() []Capability {
	caps := make([]Capability, 0, 2)
	if _, err := loadVision(); err != nil {
		caps = append(caps, Capability{Name: VisionOCR, Available: false, Detail: err.Error()})
	} else {
		caps = append(caps, Capability{Name: VisionOCR, Available: true, Detail: "Apple Vision VNRecognizeTextRequest"})
	}
	if _, err := loadSpeech(); err != nil {
		caps = append(caps, Capability{Name: SpeechTTS, Available: false, Detail: err.Error()})
	} else {
		caps = append(caps, Capability{Name: SpeechTTS, Available: true, Detail: "AVSpeechSynthesizer writeUtterance:toBufferCallback:"})
	}
	return caps
}
