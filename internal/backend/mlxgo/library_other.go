//go:build !darwin

package mlxgo

// preloadCore is a no-op off macOS: a Linux CPU build finds libmlx.so through
// the library's RPATH or LD_LIBRARY_PATH.
func preloadCore(string) error { return nil }
