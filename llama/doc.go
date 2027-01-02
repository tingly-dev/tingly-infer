// Package llama is a cgo-free binding to llama.cpp's C API.
//
// The shared library is opened with purego at run time, so programs keep
// building with CGO_ENABLED=0. The package binds a declared subset of the
// llama.cpp text-inference surface — model/context lifecycle, tokenization,
// end-of-generation classification, batching, decoding, logits, pooled and
// per-token embeddings, KV cache types, the sampler chain, grammar samplers,
// KV sequence operations, LoRA adapters, backend device enumeration, device
// memory and model placement/offload parameters, chat template discovery and
// rendering — and the mtmd image/audio projector surface, generated from the
// pinned b13865 headers. The exact symbol list, signatures, header digests and
// C struct layouts live in surface.yaml and are compiled into the package
// through bindings_gen.go.
//
// # Self-check
//
// New resolves every required libllama symbol before returning, so no handle
// can be created against a partial library. It also requires llama_version()
// to equal the manifest's library_version. Failures name every missing symbol
// through *MissingSymbolsError; a version mismatch is reported as
// *VersionMismatchError. The llama library path is always explicit: the
// package does not consult environment variables or search system paths for
// libllama. (llama.cpp's own ggml backend loader may also read
// GGML_BACKEND_PATH after the explicit backend directory is loaded.)
//
// # Devices and offload
//
// Devices enumerates the registered GGML backends with their name, backend,
// type and a free/total memory snapshot; Device.Memory refreshes that
// snapshot. ModelParams carries the model-load placement controls:
// NGpuLayers, MainGPU, SplitMode, LoadMode (mmap, mlock, both or direct I/O)
// and the Devices + TensorSplit pair. Devices restricts offloading to an
// ordered NULL-terminated device list; TensorSplit gives the proportion per
// device and is padded to llama_max_devices() for the native call. With no
// devices and zero layers llama.cpp loads on the CPU; a positive layer count
// with no device list lets llama.cpp choose among every visible device, so
// callers that need a predictable placement should pass Devices explicitly.
// TensorOverrides maps tensor-name patterns to a device buffer
// (tensor_buft_overrides), for example MoE experts to the CPU device; the
// list is bounded by llama_max_tensor_buft_overrides().
// A device value from another Library or one without a native handle is
// rejected with ErrBadParam before the native loader runs.
//
// # Multimodal projector
//
// Images and audio need libmtmd, which llama.cpp ships next to libllama but
// keeps as a separate shared library. Library.MTMD opens
// libmtmd.so/.dylib from the same directory as the loaded libllama and
// resolves the whole mtmd surface up front. MTMD.LoadProjector binds one mmproj
// file to a Model; Projector.TokenizeParts builds ordered text/media chunks
// (Tokenize is the marker-based alternative), Projector.BitmapFromBytes decodes
// an image held in memory, and Projector.EvalChunks evaluates the chunks. A
// build without libmtmd still serves the text and embedding surface.
//
// # Example
//
//	lib, err := llama.New(llama.Options{LibraryPath: "/opt/llama"})
//	if err != nil {
//		return err
//	}
//	defer lib.Close()
//
//	params, _ := lib.DefaultModelParams()
//	model, err := lib.LoadModel("/models/qwen2.5-0.5b-q8_0.gguf", params)
//	if err != nil {
//		return err
//	}
//	defer model.Free()
//
//	cparams, _ := lib.DefaultContextParams()
//	cparams.NCtx = 2048
//	cparams.NBatch = 512
//	ctx, err := lib.NewContext(model, cparams)
//	if err != nil {
//		return err
//	}
//	defer ctx.Free()
//
//	tokens, err := model.Tokenize("Hello", true, false)
//	if err != nil {
//		return err
//	}
//	batch, _ := lib.NewBatch(len(tokens))
//	defer batch.Free()
//	for i, tok := range tokens {
//		_ = batch.Add(tok, int32(i), 0, i == len(tokens)-1)
//	}
//	if err := ctx.Decode(batch); err != nil {
//		return err
//	}
//	logits, err := ctx.Logits(-1)
//
// # Dependencies
//
// The package uses only the standard library and purego. It does not import
// this repository's internal packages, so an external Go module can depend on
// it directly. purego passes C structs by value only on linux/darwin
// amd64/arm64; New returns ErrUnsupportedPlatform elsewhere.
//
// Because only the standard library and purego are imported, this package does
// not call the repository's ggml.Guard. A process that also loads another
// native engine carrying a different ggml build (for example sdcpp) must
// serialize and guard that coexistence itself; llama.cpp's ggml is normally
// shared by SONAME.
//
// Two Go bindings can drive the same llama.cpp build in one process. Backend
// initialization and plugin loading are process-wide, so exactly one consumer
// should run them: a process that already initialized the build passes
// Options.SkipBackendInit to New. New still resolves every
// symbol and checks llama_version(), and dlopen returns the same mapping for
// the same library path.
//
// # Pinning a library
//
// The pinned release is b13865 (the llama.cpp v1.3.0 build) and llama_version()
// must report "1.3.0-dev".
// A deployment that ships another llama.cpp build must either use a b13865
// build or regenerate surface.yaml and bindings_gen.go from that build's
// headers with script/llamagen, then review the manifest diff. The header
// digests in surface.yaml let reviewers confirm the layouts came from the
// headers the library was compiled from.
//
// # Concurrency and ownership
//
// Library may be used from multiple goroutines for inference calls. Close must
// not run concurrently with other calls; call it after all handles are freed.
// Handles are not safe for concurrent use: one Model, Context, Batch, Memory
// or Sampler must not be used concurrently. A Context keeps its Model alive
// until Context.Free runs, even if Model.Free was called first. Batch and
// Sampler allocations are owned by the caller; a Sampler added to a chain is
// owned by that chain. Sample applies llama_sampler_accept internally; call
// Accept only for tokens that did not come from Sample. Logits are copied.
package llama
