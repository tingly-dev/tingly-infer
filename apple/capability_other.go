//go:build !darwin

package apple

// Capabilities reports every native capability as unavailable on this
// platform. The names are still listed so a service can show a complete
// picture of what it would offer on macOS.
func Capabilities() []Capability {
	return []Capability{
		{Name: VisionOCR, Available: false, Detail: "requires macOS"},
		{Name: SpeechTTS, Available: false, Detail: "requires macOS"},
	}
}
