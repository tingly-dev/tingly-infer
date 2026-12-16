//go:build !((linux || darwin) && (amd64 || arm64))

package llama

import (
	"fmt"
	"runtime"
)

// purego cannot pass the by-value structs of this API on these platforms.
func platformSupported() error {
	return fmt.Errorf("%w: %s/%s (purego struct arguments require darwin or linux on amd64/arm64)",
		ErrUnsupportedPlatform, runtime.GOOS, runtime.GOARCH)
}

func openLibrary(string) (uintptr, error) { return 0, ErrUnsupportedPlatform }

func lookupSymbol(uintptr, string) (uintptr, error) { return 0, ErrUnsupportedPlatform }
