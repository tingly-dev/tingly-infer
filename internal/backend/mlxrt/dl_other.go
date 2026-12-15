//go:build !(darwin || freebsd || linux || netbsd || windows)

package mlxrt

import (
	"fmt"
	"runtime"
)

func openLibrary(string) (uintptr, error) {
	return 0, fmt.Errorf("mlxrt: dynamic loading is not supported on %s", runtime.GOOS)
}

func lookupSymbol(uintptr, string) (uintptr, error) {
	return 0, fmt.Errorf("mlxrt: dynamic loading is not supported on %s", runtime.GOOS)
}
