package llamacpp

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/hybridgroup/yzma/pkg/llama"
	"github.com/tingly-dev/tingly-infer/ggml"
	llamabind "github.com/tingly-dev/tingly-infer/llama"
)

// The Go binding that drives llama.cpp.
const (
	// BindingYZMA is the third-party yzma binding. It is the default and the
	// only binding with KV offload.
	BindingYZMA = "yzma"
	// BindingOwn is the self-owned purego binding in the public llama package.
	// It covers chat (prefill/decode, logits, native grammar, sessions, prefix
	// reuse and dynamic batching), device placement/offload from the same
	// resolved options as yzma, pooled embeddings, LoRA adapters, mtmd
	// vision/audio media and declared built-in chat templates.
	BindingOwn = "own"
)

// ValidateBinding accepts the empty default, yzma and own.
func ValidateBinding(name string) error {
	switch name {
	case "", BindingYZMA, BindingOwn:
		return nil
	}
	return fmt.Errorf("unknown llama binding %q (want yzma or own)", name)
}

// nativeLibraries serializes the one-time load of llama.cpp for both
// bindings. llama.cpp's backend initialization and plugin loading are
// process-wide: a second run registers duplicate devices and can trip the
// ggml build guard, so exactly one binding performs them and the other joins
// the already-initialized build. Both bindings may be used in one process for
// A/B runs; dlopen shares the same mapping.
var nativeLibraries struct {
	sync.Mutex
	path   string
	ready  bool // llama.cpp backend initialized once for this process
	yzma   bool // the yzma symbol table is loaded
	yzmaIn error
	own    *llamabind.Library
	ownErr error
}

// initNative loads the trusted llama.cpp build for one binding. yzma and the
// self-owned binding share the path and the backend initialization state.
func initNative(dir string, own bool) (*llamabind.Library, error) {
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
	nativeLibraries.Lock()
	defer nativeLibraries.Unlock()
	if nativeLibraries.path != "" && nativeLibraries.path != path {
		return nil, errors.New("cannot switch llama libraries in a running process")
	}
	nativeLibraries.path = path
	if own {
		if nativeLibraries.own != nil {
			return nativeLibraries.own, nil
		}
		if nativeLibraries.ownErr != nil {
			return nil, nativeLibraries.ownErr
		}
	} else if nativeLibraries.yzma {
		return nil, nativeLibraries.yzmaIn
	}

	// Refuse a second, different ggml build in this process: the linker shares
	// it by SONAME with any engine already loaded. A failed load still maps
	// the library, so the guard records it.
	err = ggml.Guard("llama", path, func() error {
		if own {
			lib, err := llamabind.New(llamabind.Options{
				LibraryPath: path,
				// Backend initialization is process-wide; join the build the
				// other binding already initialized instead of repeating it.
				SkipBackendInit: nativeLibraries.ready,
			})
			if err != nil {
				nativeLibraries.ownErr = err
				return err
			}
			nativeLibraries.own = lib
			nativeLibraries.ready = true
			return nil
		}
		if err := llama.Load(path); err != nil {
			nativeLibraries.yzmaIn = err
			return err
		}
		if !nativeLibraries.ready {
			if err := llama.Init(); err != nil {
				nativeLibraries.yzmaIn = err
				return err
			}
			nativeLibraries.ready = true
		}
		nativeLibraries.yzma = true
		return nil
	})
	if err != nil {
		return nil, err
	}
	if own {
		return nativeLibraries.own, nil
	}
	return nil, nil
}

// initOwnLlama returns the process-wide self-owned library for dir.
func initOwnLlama(dir string) (*llamabind.Library, error) {
	return initNative(dir, true)
}

// SharedOwnLibrary loads the self-owned binding for an internal adapter that
// may run after the yzma path. It shares one llama.cpp backend initialization
// and one library directory with initLlama, so an adapter must not run
// llama_backend_init itself. The parity engine uses this entry point.
func SharedOwnLibrary(dir string) (*llamabind.Library, error) {
	return initOwnLlama(dir)
}
