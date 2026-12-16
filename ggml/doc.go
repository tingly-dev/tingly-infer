// Package ggml identifies the ggml core shared library behind a native engine
// and refuses to load two different builds into one process. llama.cpp and
// stable-diffusion.cpp each ship a ggml library, and the dynamic linker
// shares it by SONAME: once one build is mapped, a second, different build
// can be silently replaced by the first, which breaks the newcomer with ABI
// mismatches or crashes. Isolated instances load their engine in a worker
// process, where this registry is separate.
//
// It is pure Go and works with CGO_ENABLED=0.
//
// # Basic use
//
//	err := ggml.Guard("sdcpp", "/opt/stable-diffusion", func() error {
//		return loadMyEngine()
//	})
//
// The same engine directory may retry; a second, different build is rejected
// with an error that names both engines and suggests running the model in an
// isolated worker.
package ggml
