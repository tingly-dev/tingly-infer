// Package gguf reads the header of a GGUF file: its metadata key-value pairs
// and its tensor table. It never reads or maps tensor data, so inspecting a
// multi-gigabyte checkpoint costs only its header (usually a few MiB, mostly
// the tokenizer vocabulary).
//
// It is pure Go, depends only on the standard library and works with
// CGO_ENABLED=0. Format reference:
// https://github.com/ggml-org/ggml/blob/master/docs/gguf.md, checked against
// llama.cpp b13865 (ggml/src/gguf.cpp).
//
// # Basic use
//
//	f, err := gguf.Open("/models/qwen.gguf", gguf.Options{})
//	if err != nil {
//		return err
//	}
//	arch, _ := f.String("general.architecture")
//	ctx, _ := f.Uint(arch + ".context_length")
//	if t, ok := f.Tensor("token_embd.weight"); ok {
//		size, _ := t.Bytes() // stored bytes, from the ggml type's block layout
//		fmt.Println(t.Type, t.Dims, size)
//	}
//
// Parse reads an in-memory header (for example the bounded prefix a caller
// already hashed); Read reads from any io.Reader whose total size is known.
//
// # Values
//
// Metadata holds every key with a Go value per GGUF type: uint8, int8,
// uint16, int16, uint32, int32, float32, bool, string, uint64, int64 and
// float64. An array of a scalar type is the matching slice ([]uint32,
// []string, []bool, ...); an array of arrays is []any whose elements are
// themselves such slices. The typed accessors (String, Uint, Int, Float,
// Bool, Strings) cover the common lookups.
//
// # Untrusted input
//
// The header is treated as hostile. Every count is checked against the bytes
// that remain before anything is allocated, so allocation stays linear in
// the bytes actually read; the header may not exceed Options.Limit (32 MiB by
// default); nested arrays are capped at 16 levels; duplicate keys or tensor
// names, a general.alignment that is not a power-of-two uint32, tensors with
// more than 4 dimensions and element counts beyond int64 are rejected, as in
// llama.cpp. Tensor types the package does not know are kept as their raw
// number: Type.Layout and TensorInfo.Bytes then report false.
//
// Split checkpoints (llama-gguf-split shards) parse shard by shard; each
// shard's split.no, split.count and split.tensors.count are ordinary metadata.
package gguf
