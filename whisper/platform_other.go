//go:build !((linux || darwin || windows) && (amd64 || arm64))

package whisper

func platformSupported() error { return ErrUnsupportedPlatform }
