//go:build !(darwin || linux || windows)

package whisper

import "fmt"

func openLibrary(string) (uintptr, error) {
	return 0, ErrUnsupportedPlatform
}

func lookupSymbol(uintptr, string) (uintptr, error) {
	return 0, fmt.Errorf("whisper: dynamic loading is not supported on this platform")
}
