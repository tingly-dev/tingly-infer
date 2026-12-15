// Package ggml identifies the ggml core shared library behind a native engine
// and refuses to load two different builds into one process. llama.cpp and
// stable-diffusion.cpp each ship a ggml library, and the dynamic linker shares
// it by SONAME: once one build is mapped, a second, different build can be
// silently replaced by the first, which breaks the newcomer with ABI
// mismatches or crashes. Isolated instances load their engine in a worker
// process, where this registry is separate.
package ggml

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

// FileName is the bundled ggml core library of the host platform.
func FileName() string {
	switch runtime.GOOS {
	case "windows":
		return "ggml.dll"
	case "darwin", "ios":
		return "libggml.dylib"
	default:
		return "libggml.so"
	}
}

// build is one engine's ggml. digest is empty when the directory has no
// separate core library, which usually means ggml is linked into the engine.
type build struct {
	engine, dir, file, digest string
}

// Probe reads the ggml core library shipped next to an engine in dir. It
// follows symlinks, so an installed alias chain is hashed through its target.
// The directory is trusted: it holds native code the process will load.
func Probe(dir string) (file, digest string) {
	path := filepath.Join(dir, FileName())
	f, err := os.Open(path)
	if err != nil {
		return "", ""
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() {
		return "", ""
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", ""
	}
	return path, hex.EncodeToString(h.Sum(nil))
}

func (b build) describe() string {
	if b.digest == "" {
		return fmt.Sprintf("%s (%s has no separate ggml core, it may be linked in)", b.engine, b.dir)
	}
	return fmt.Sprintf("%s (%s SHA-256 %s)", b.engine, filepath.Base(b.file), b.digest[:12])
}

var (
	mu     sync.Mutex
	loaded []build
)

// Guard runs load and records the ggml build of the engine it loads, after
// checking that no different build is already mapped into this process. It
// returns a clear error instead of letting the linker share one build under
// another's expected ABI. load is serialized with other native engine loads.
//
// The build is recorded even when load fails: a load can map the library and
// then reject it (a missing symbol, a failed Init), and the mapping still
// satisfies later libraries by SONAME. Refusing the next engine is the safe
// side. The same engine directory may retry.
func Guard(engine, dir string, load func() error) error {
	mu.Lock()
	defer mu.Unlock()
	file, digest := Probe(dir)
	next := build{engine: engine, dir: dir, file: file, digest: digest}
	for _, prev := range loaded {
		if prev.engine == engine && prev.dir == dir {
			// The same engine directory is already loaded; dlopen would
			// return the same mapping.
			return load()
		}
		if prev.digest != "" && prev.digest == digest {
			continue // the same ggml build, safe to share
		}
		return fmt.Errorf("ggml: %s and %s would load different ggml builds into one process; "+
			"run the image model in a worker (isolation: worker) or install matching builds",
			prev.describe(), next.describe())
	}
	loaded = append(loaded, next)
	return load()
}

// Reset clears the registry. Tests use it; a process never unloads an engine.
func Reset() {
	mu.Lock()
	loaded = nil
	mu.Unlock()
}
