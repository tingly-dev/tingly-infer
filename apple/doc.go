// Package apple exposes host-native macOS capabilities to Go callers without
// cgo and without model weights.
//
// The first capability is text recognition through the Vision framework
// (VNRecognizeTextRequest). It is an engine of its own: no GGUF, no llama.cpp
// library and no download. A native caller such as Tingly Box holds one Engine
// and calls Recognize with an image; a gateway protocol stays in the caller.
//
// # Platforms
//
// The package builds on every platform. New returns an error wrapping
// ErrUnsupported on anything other than macOS, and an error wrapping
// ErrUnavailable when the operating system is macOS but a required framework
// or class is missing. Capabilities reports the same decision without creating
// an Engine, so a service can advertise apple-vision.ocr only where it works.
//
// # Loading
//
// On macOS the implementation opens Foundation, CoreGraphics and Vision with
// purego, sends messages through the Objective-C runtime and reads the
// results back into Go values. CGO_ENABLED stays 0; the frameworks ship with
// macOS and are not redistributed with this project. Only public API is used,
// and no entitlement or usage-description key is required for still-image text
// recognition.
//
// # Concurrency and cancellation
//
// Vision performs a request synchronously and is documented to be happiest
// with a small number of concurrent requests, so an Engine limits concurrent
// calls (two by default) and serializes nothing else. Each call runs on a
// locked OS thread with its own autorelease pool, and a canceled context
// returns promptly; the native request already in flight is allowed to finish
// before its slot is reused. Vision work does not need a run loop.
package apple
