package llama

import (
	"errors"
	"fmt"
	"strings"
)

// Typed errors returned by this package. Callers can match them with
// errors.Is and use errors.As to read the details.
var (
	// ErrLoad reports an unusable library path or a failed dlopen.
	ErrLoad = errors.New("llama: cannot load library")
	// ErrMissingSymbols reports a library that does not export the whole
	// surface manifest. The error value lists every missing symbol.
	ErrMissingSymbols = errors.New("llama: library is missing required symbols")
	// ErrVersionMismatch reports a library whose llama_version() differs from
	// the version the manifest was generated and verified against.
	ErrVersionMismatch = errors.New("llama: library version mismatch")
	// ErrUnsupportedPlatform reports a platform on which purego cannot pass
	// C structs by value.
	ErrUnsupportedPlatform = errors.New("llama: unsupported platform")
	// ErrNotLoaded reports a zero or nil Library.
	ErrNotLoaded = errors.New("llama: library not loaded")
	// ErrClosed reports a handle used after Free or Close.
	ErrClosed = errors.New("llama: handle closed")
	// ErrModelLoad reports a failure to load a GGUF model.
	ErrModelLoad = errors.New("llama: cannot load model")
	// ErrBadParam reports an invalid parameter value.
	ErrBadParam = errors.New("llama: invalid parameter")
)

// MissingSymbolsError names every symbol the manifest requires but the loaded
// library does not export.
type MissingSymbolsError struct {
	Path    string
	Symbols []string
}

func (e *MissingSymbolsError) Error() string {
	return fmt.Sprintf("%v in %s: %s", ErrMissingSymbols, e.Path, strings.Join(e.Symbols, ", "))
}

func (e *MissingSymbolsError) Unwrap() error { return ErrMissingSymbols }

// VersionMismatchError reports the version the binding expects and the one the
// library reported.
type VersionMismatchError struct {
	Path     string
	Expected string
	Got      string
}

func (e *VersionMismatchError) Error() string {
	return fmt.Sprintf("%v in %s: expected llama_version()=%q, got %q", ErrVersionMismatch, e.Path, e.Expected, e.Got)
}

func (e *VersionMismatchError) Unwrap() error { return ErrVersionMismatch }
