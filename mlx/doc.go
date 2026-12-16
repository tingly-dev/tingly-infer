// Package mlx binds the MLX C API (ml-explore/mlx-c) without cgo.
//
// The shared library is opened with purego at run time, the same approach
// sdcpp uses for stable-diffusion.cpp. Infer therefore keeps
// building with CGO_ENABLED=0, and this package compiles and its tests pass on
// a host that has no MLX library: Open is the only entry point that needs one.
//
// This is the module's generic mlx-c binding. The Go graph builder
// (internal/backend/mlxgo) is one consumer; other programs can import the
// package directly.
//
// # Basic use
//
//	runtime.LockOSThread()
//	defer runtime.UnlockOSThread()
//
//	lib, err := mlx.Open("/opt/mlx") // a file or a directory holding LibraryFile
//	if err != nil {
//		return err
//	}
//	s, err := lib.NewStream(mlx.GPU) // mlx.CPU on a CPU-only build
//	if err != nil {
//		return err
//	}
//	defer s.Release()
//
//	x, err := lib.NewFloat32([]float32{1, 2, 3, 4}, mlx.Dims{1, 2, 2})
//	if err != nil {
//		return err
//	}
//	defer x.Release()
//	if err := x.Eval(); err != nil {
//		return err
//	}
//
// Open takes an explicit path and never searches the system for a library.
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
package mlx
