//go:build !(darwin || freebsd || linux || netbsd || windows)

package mlx

import (
	"fmt"
	"runtime"
)

func openLibrary(string) (uintptr, error) {
	return 0, fmt.Errorf("mlx: dynamic loading is not supported on %s", runtime.GOOS)
}

func lookupSymbol(uintptr, string) (uintptr, error) {
	return 0, fmt.Errorf("mlx: dynamic loading is not supported on %s", runtime.GOOS)
}
