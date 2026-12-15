// Package sdcpp binds the stable-diffusion.cpp C API (leejet/stable-diffusion.cpp,
// include/stable-diffusion.h) without cgo. The shared library is opened with
// purego at run time, the same approach yzma uses for llama.cpp, so Infer keeps
// building with CGO_ENABLED=0.
//
// The binding targets the opaque-option API introduced upstream in late 2026
// (sd_ctx_opt_create, sd_opt_set_*, sd_ctx_create, sd_generate_image,
// sd_result_*). It never mirrors a C struct layout except the read-only
// progress event, so new upstream keys do not break it. Older releases with
// new_sd_ctx/generate_image are rejected at load time by the missing symbols.
//
// This is the phase-1 spike from .design/image.md: one context per model
// instance, one generation at a time, cancellation through
// sd_cancel_generation and step progress through the progress callback.
// Lifecycle, admission, budgets and isolation belong to internal/runtime.
package sdcpp

import (
	"errors"
	"fmt"
)

// Status mirrors sd_status_t.
type Status int32

const (
	StatusOK               Status = 0
	StatusInvalidArgument  Status = 1
	StatusUnknownKey       Status = 2
	StatusTypeMismatch     Status = 3
	StatusOutOfRange       Status = 4
	StatusUnsupported      Status = 5
	StatusOutOfMemory      Status = 6
	StatusLoadFailed       Status = 7
	StatusGenerationFailed Status = 8
	StatusBusy             Status = 9
	StatusCancelled        Status = 10
)

var statusNames = [...]string{
	"ok", "invalid argument", "unknown key", "type mismatch", "out of range",
	"unsupported", "out of memory", "load failed", "generation failed", "busy", "cancelled",
}

func (s Status) String() string {
	if s >= 0 && int(s) < len(statusNames) {
		return statusNames[s]
	}
	return fmt.Sprintf("status %d", int32(s))
}

// cancel modes of sd_cancel_generation.
const (
	cancelAll   int32 = 0 // SD_CANCEL_ALL
	cancelReset int32 = 2 // SD_CANCEL_RESET
)

// SD_TENSOR_U8, the element type of image results.
const tensorU8 int32 = 1

var (
	// ErrCancelled matches a generation stopped by its context.
	ErrCancelled = errors.New("sdcpp: generation cancelled")
	// ErrBusy matches a call on a context that is already generating, and
	// the native SD_STATUS_BUSY.
	ErrBusy = errors.New("sdcpp: context busy")
	// ErrOutOfMemory matches SD_STATUS_OUT_OF_MEMORY.
	ErrOutOfMemory = errors.New("sdcpp: out of memory")
	// ErrClosed matches calls after Close.
	ErrClosed = errors.New("sdcpp: context closed")
	// ErrInvalidImage matches an init image or mask the caller supplied that
	// cannot be decoded, so the request is at fault rather than the backend.
	ErrInvalidImage = errors.New("sdcpp: invalid input image")
)

// Error carries a native status and the thread-local diagnostic
// sd_get_last_error returned right after the failing call.
type Error struct {
	Op     string
	Status Status
	Detail string
}

func (e *Error) Error() string {
	if e.Detail == "" {
		return fmt.Sprintf("sdcpp: %s: %s", e.Op, e.Status)
	}
	return fmt.Sprintf("sdcpp: %s: %s: %s", e.Op, e.Status, e.Detail)
}

func (e *Error) Is(target error) bool {
	switch target {
	case ErrCancelled:
		return e.Status == StatusCancelled
	case ErrBusy:
		return e.Status == StatusBusy
	case ErrOutOfMemory:
		return e.Status == StatusOutOfMemory
	}
	return false
}

// rawImage is one U8 [C,W,H] tensor copied out of a result.
type rawImage struct {
	typ           int32
	dims          []int64
	pix           []byte
	generationDGL string
}

// api is the native surface the binding uses. The purego implementation in
// lib.go calls the shared library; tests substitute a fake. Handles are
// opaque C pointers. Callers serialize calls per context, as upstream
// requires, except cancel, which may race with generateImage.
type api interface {
	ctxOptCreate() uintptr
	imgGenOptCreate() uintptr
	optFree(o uintptr)
	optSetBool(o uintptr, key string, v bool) Status
	optSetInt(o uintptr, key string, v int64) Status
	optSetFloat(o uintptr, key string, v float64) Status
	optSetString(o uintptr, key, v string) Status
	// optSetTensor sets an image (or other tensor) key. The option retains
	// the tensor after a successful set, so the caller may free its handle.
	optSetTensor(o uintptr, key string, tensor uintptr) Status
	// tensorCreate copies data into a new U8 tensor of type typ and shape.
	tensorCreate(typ int32, shape []int64, data []byte) uintptr
	tensorFree(t uintptr)

	ctxCreate(opt uintptr, out *uintptr) Status
	ctxFree(ctx uintptr)
	// setProgress registers fn for ctx, or clears it when fn is nil. fn
	// runs synchronously on the generating thread.
	setProgress(ctx uintptr, fn func(Progress)) Status
	// modelOptionsForGeneration probes a candidate model configuration and
	// keeps the current one on failure. SD_RESULT_IMAGE is 1.
	modelOptionsForGeneration(ctx, opt uintptr, kind int32) Status
	generateImage(ctx, opt uintptr, out *uintptr) Status
	cancel(ctx uintptr, mode int32)

	resultImages(r uintptr) []rawImage
	resultFree(r uintptr)

	lastError() string
	version() string
	commit() string
	systemInfo() string
	devices() string
	deviceMemory(name string) (free, total uint64, ok bool)
	setLog(fn func(level int, text string))
}
