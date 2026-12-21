//go:build (linux || darwin || windows) && (amd64 || arm64)

package whisper

// platformSupported mirrors purego's support for C structs passed by value.
func platformSupported() error { return nil }
