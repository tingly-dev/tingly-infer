// Package mlxrt binds the MLX C API (ml-explore/mlx-c) without cgo.
//
// The shared library is opened with purego at run time, the same approach
// internal/backend/sdcpp uses for stable-diffusion.cpp. Infer therefore keeps
// building with CGO_ENABLED=0, and this package compiles and its tests pass on
// a host that has no MLX library: Open is the only entry point that needs one.
//
// The binding covers the ops the Go-side transformer graphs need (see
// .design/mlx.md): array creation, dtype conversion, reshape/slice/concat,
// quantized matmul, attention, RoPE, normalization, activation, sampling, KV
// buffer updates, streams and memory statistics. Points and blobs are typed
// (Array, Dtype, Dims, Stream); no native handle is exported.
//
// Two MLX rules shape the API:
//
//   - Streams are per OS thread. Go moves goroutines between threads, so an
//     executor must call runtime.LockOSThread on its goroutine and keep the
//     Stream it creates there. Evaluating on another thread fails with
//     "There is no Stream(cpu, 0) in current thread".
//   - Arrays are reference-counted values owned by one Go *Array. Release it
//     when done (a cleanup frees it if the Go value is collected first). Do
//     not use an Array after Release, and do not use one from several
//     goroutines at once.
//
// All native calls are serialized inside a Library because MLX reports errors
// through one process-wide handler; MLX still runs its own kernels in
// parallel. Errors returned by the ops carry the string MLX passed to that
// handler; the C buffer is copied into Go before the handler returns, and MLX
// frees it afterwards.
package mlxrt
