package llamacpp

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/tingly-dev/tingly-infer/ggml"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// ErrBindingRemoved reports a configuration that still selects a llama.cpp Go
// binding. The self-owned public llama package is the only implementation.
var ErrBindingRemoved = errors.New("removed: the self-owned llama binding is the only implementation")

// RejectBinding fails any non-empty binding selection with a message naming
// the settings an operator has to remove.
func RejectBinding(name string) error {
	if name == "" {
		return nil
	}
	return fmt.Errorf("%w (got %q; remove -llama-binding and spec.runtime.llamaBinding)", ErrBindingRemoved, name)
}

// nativeLibrary serializes the one-time load of llama.cpp. llama.cpp's backend
// initialization and plugin loading are process-wide: a second run registers
// duplicate devices and can trip the ggml build guard, so every caller joins
// the same library handle.
var nativeLibrary struct {
	sync.Mutex
	path string
	lib  *llamabind.Library
	err  error
}

// OpenLibrary loads and self-checks one trusted llama.cpp build. The same
// directory must be used for every model in the process; a different path is
// rejected because the native linker shares one ggml build by SONAME.
func OpenLibrary(dir string) (*llamabind.Library, error) {
	if dir == "" {
		return nil, errors.New("llama requires a trusted library directory")
	}
	path, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	if st, err := os.Stat(path); err != nil || !st.IsDir() {
		return nil, errors.New("invalid llama library directory")
	}
	nativeLibrary.Lock()
	defer nativeLibrary.Unlock()
	if nativeLibrary.path != "" && nativeLibrary.path != path {
		return nil, errors.New("cannot switch llama libraries in a running process")
	}
	nativeLibrary.path = path
	if nativeLibrary.lib != nil {
		return nativeLibrary.lib, nil
	}
	if nativeLibrary.err != nil {
		return nil, nativeLibrary.err
	}
	// Refuse a second, different ggml build in this process: the linker shares
	// it by SONAME with any engine already loaded. A failed load still maps
	// the library, so the guard records it.
	err = ggml.Guard("llama", path, func() error {
		lib, err := llamabind.New(llamabind.Options{LibraryPath: path})
		if err != nil {
			nativeLibrary.err = err
			return err
		}
		nativeLibrary.lib = lib
		return nil
	})
	if err != nil {
		return nil, err
	}
	return nativeLibrary.lib, nil
}

// SharedOwnLibrary is the historical entry point used by tests and the parity
// harness. It returns the process-wide library for dir.
func SharedOwnLibrary(dir string) (*llamabind.Library, error) {
	return OpenLibrary(dir)
}
