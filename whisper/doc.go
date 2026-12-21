// Package whisper is a cgo-free binding to whisper.cpp's C API.
//
// The shared library is opened with purego at run time, so programs keep
// building with CGO_ENABLED=0 and the package compiles on a host with no
// whisper.cpp installed: Load is the entry point that needs one. The binding
// covers the whole-file transcription surface — library and context
// lifecycle, model information, language identification, segment text and
// centisecond timings, and the timing counters — for the pinned release
// b5907 (whisper.cpp v1.9.6). whisper_version() must report "1.9.6"; another
// build has to be pinned and its struct layouts re-checked first.
//
// # Basic use
//
//	lib, err := whisper.Load("/opt/whisper")
//	if err != nil {
//		return err
//	}
//	defer lib.Close()
//
//	ctx, err := lib.NewContext("/models/ggml-small.bin", whisper.ContextParams{})
//	if err != nil {
//		return err
//	}
//	defer ctx.Close()
//
//	res, err := ctx.Transcribe(samples, whisper.Params{Language: "en"})
//	if err != nil {
//		return err
//	}
//	fmt.Println(res.Text())
//
// # Audio
//
// whisper.cpp consumes mono float32 PCM at 16 kHz in [-1, 1]. Decoding WAV or
// MP3 and resampling to SampleRate is the caller's job; internal/media does
// both. Samples shorter than about 100 ms are accepted but transcribed weakly.
//
// # Loading and coexistence
//
// Load opens exactly the file or directory the caller names and never
// searches the system. The directory must be trusted: the library and the
// ggml backends next to it run with the privileges of the process, so Load
// refuses a second, different ggml build in the same process (llama.cpp and
// stable-diffusion.cpp ship their own). A service that transcribes alongside
// another engine must isolate whisper in its own process.
//
// On amd64 Linux and macOS the 304-byte whisper_full_params argument exceeds
// purego's stack-argument limit, so Transcribe enters the same runtime.cgocall
// path through a small assembly trampoline. arm64 and Windows pass an
// aggregate that large by reference, which purego already models; the other
// exported symbols use purego everywhere.
//
// # Concurrency and ownership
//
// A Context serializes Transcribe calls; whisper.cpp does not allow two
// transcriptions on one context at once. Separate contexts on one Library are
// independent. Models and contexts are freed explicitly with Close, and a
// closed context refuses further calls.
package whisper
