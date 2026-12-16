//go:build (linux || darwin) && (amd64 || arm64)

package llama

import "github.com/ebitengine/purego"

// platformSupported mirrors purego's support for C structs passed by value.
func platformSupported() error { return nil }

// openLibrary dlopens exactly the path the caller supplied. The local scope
// keeps the bundled ggml symbols out of the process namespace.
func openLibrary(path string) (uintptr, error) {
	return purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
}

// lookupSymbol resolves a name in the library or, for a dlopen handle, in its
// dependencies, which is where the bundled libggml symbols live on Unix.
func lookupSymbol(h uintptr, name string) (uintptr, error) { return purego.Dlsym(h, name) }
