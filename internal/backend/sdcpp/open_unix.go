//go:build darwin || freebsd || linux || netbsd

package sdcpp

import "github.com/ebitengine/purego"

// openLibrary uses RTLD_LOCAL so the bundled ggml symbols do not leak into
// the global namespace. The dynamic linker still shares a library already
// loaded under the same SONAME (for example libggml.so from llama.cpp); see
// "进程内共存" in .design/image.md.
func openLibrary(path string) (uintptr, error) {
	return purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
}
