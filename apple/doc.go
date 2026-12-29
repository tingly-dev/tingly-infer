// Package apple exposes host-native macOS capabilities to Go callers without
// cgo and without model weights.
//
// Two capabilities are provided:
//
//   - Text recognition through the Vision framework (VNRecognizeTextRequest),
//     reported as apple-vision.ocr. It returns recognized text, confidence and
//     normalized boxes.
//   - Speech synthesis through AVSpeechSynthesizer
//     (writeUtterance:toBufferCallback:), reported as apple-avspeech.tts. It
//     returns interleaved 16-bit PCM and WAV audio using installed system
//     voices.
//
// Both are engines of their own: no GGUF, no llama.cpp library and no
// download. A native caller such as Tingly Box holds one Engine or
// SpeechEngine and maps the result into its own protocol; Infer adds no HTTP
// route.
//
// # Platforms
//
// The package builds on every platform. New and NewSpeech return an error
// wrapping ErrUnsupported on anything other than macOS, and an error wrapping
// ErrUnavailable when the operating system is macOS but a required framework,
// class or selector is missing. Capabilities reports the same decisions
// without creating an engine, so a service can advertise apple-vision.ocr and
// apple-avspeech.tts only where they work. One capability being unavailable
// does not hide the other.
//
// # Loading
//
// On macOS the implementation opens Foundation, CoreFoundation, CoreGraphics,
// Vision and AVFoundation with purego, sends messages through the Objective-C
// runtime and reads the results back into Go values. CGO_ENABLED stays 0; the
// frameworks ship with macOS and are not redistributed with this project. Only
// public API is used, and no entitlement or usage-description key is required
// for still-image text recognition or system speech synthesis.
//
// # Concurrency, run loops and cancellation
//
// Vision performs a request synchronously and is documented to be happiest
// with a small number of concurrent requests, so an Engine limits concurrent
// calls (two by default). Each call runs on a locked OS thread with its own
// autorelease pool; Vision work does not need a run loop. A canceled context
// returns promptly, and the native request already in flight is allowed to
// finish before its slot is reused.
//
// AVSpeechSynthesizer is asynchronous and delivers its PCM buffers and the
// didFinish delegate event on the process main thread (measured on macOS
// 27.3), so a blocking wait never receives them and neither does a background
// thread pumping its own run loop. SpeechEngine calls the native synthesizer
// on the caller's goroutine; the native implementation locks that OS thread
// and pumps its CFRunLoop until AVSpeechSynthesizerDelegate reports
// completion or the context expires. That works when the caller is on the
// main thread (the applesay command pins main in an init function) or when
// the program runs its entry point through Main, which pumps the main run
// loop while the program runs on other goroutines. Otherwise Synthesize fails
// at once with ErrUnavailable instead of hanging until its timeout.
// Cancellation and the default two minute timeout stop the synthesizer and
// release the concurrency slot once it returns; a timeout error says how many
// buffers had arrived. Speech synthesis defaults to one
// concurrent call.
package apple
