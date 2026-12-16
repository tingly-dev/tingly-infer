//go:build windows

package sdcpp

import "golang.org/x/sys/windows"

// openLibrary resolves the bundled ggml DLLs from the library's own directory.
func openLibrary(path string) (uintptr, error) {
	h, err := windows.LoadLibraryEx(path, 0,
		windows.LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|windows.LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
	return uintptr(h), err
}
