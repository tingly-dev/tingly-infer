//go:build !(darwin || freebsd || linux || netbsd || windows)

package sdcpp

import (
	"fmt"
	"runtime"
)

func openNative(string) (api, error) {
	return nil, fmt.Errorf("sdcpp: dynamic loading is not supported on %s", runtime.GOOS)
}
