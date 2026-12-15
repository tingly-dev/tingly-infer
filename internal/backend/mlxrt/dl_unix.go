//go:build darwin || freebsd || linux || netbsd

package mlxrt

import "github.com/ebitengine/purego"

// openLibrary uses RTLD_LOCAL so MLX symbols do not leak into the global
// namespace. Dependencies such as libmlx.so are resolved through the library's
// own NEEDED entries.
func openLibrary(path string) (uintptr, error) {
	return purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
}

// lookupSymbol resolves name in the loaded library.
func lookupSymbol(h uintptr, name string) (uintptr, error) {
	return purego.Dlsym(h, name)
}
