//go:build windows

package mlxrt

import "golang.org/x/sys/windows"

// openLibrary resolves dependent DLLs (MLX, its BLAS) from the library's own
// directory, the same policy internal/backend/sdcpp uses.
func openLibrary(path string) (uintptr, error) {
	h, err := windows.LoadLibraryEx(path, 0,
		windows.LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|windows.LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
	return uintptr(h), err
}

// lookupSymbol resolves name in the loaded module.
func lookupSymbol(h uintptr, name string) (uintptr, error) {
	return windows.GetProcAddress(windows.Handle(h), name)
}
