package backend

import (
	"context"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/generation"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// LoRA is one trusted adapter file pinned by digest. Adapters are loaded with
// the model instance and share its lifetime.
type LoRA struct {
	Name, Path, SHA256 string
}

// AdapterInfo is the load outcome of one configured LoRA adapter. Failed
// adapters never fail the model: requests that name them are rejected.
type AdapterInfo struct {
	Name  string `json:"name"`
	State string `json:"state"`
	Error string `json:"error,omitempty"`
	Bytes int64  `json:"bytes"`
}

// Config carries only the resolved execution settings. Queue, policy and
// cache lifetimes stay with the runtime.
type Config struct {
	DeviceWeightMiB                         uint64 // partial offload estimate, zero charges the entire file
	Backend, Quant, Library, Devices, Split string
	// Projector is the trusted mmproj GGUF that enables llama.cpp vision.
	Projector string
	SplitMode string // "", "layer", "row" or "tensor" for multiple devices
	// TensorOverrides place matching weights on a device buffer, first
	// match wins: Device is an engine device name or "CPU" (host memory).
	TensorOverrides []TensorOverride
	// KVOnHost keeps the KV cache and the attention (KQV) ops in host
	// memory while layers are offloaded (llama.cpp offload_kqv = false).
	KVOnHost                                      bool
	OffloadLayers, Parallel, Context, BatchTokens int
	Adapters                                      []LoRA
	Batch, PrefixCache                            bool
	// KVType selects the llama.cpp KV cache element type. The zero value is
	// f16.
	KVType model.KVType
	// Timing promotes lazy load-time stages (such as native context creation)
	// from debug to info, matching the runtime's -timing output.
	Timing       bool
	DeviceBudget *memory.DeviceBudget
}

// TensorOverride is one llama.cpp tensor_buft_overrides rule. Pattern is an
// ECMAScript regular expression searched in the GGUF tensor name.
type TensorOverride struct {
	Pattern string `json:"pattern"`
	Device  string `json:"device"`
}

// Engine is the result of loading a backend. The runtime drains requests and
// disposes every State before closing the engine. Embedder is nil unless the
// checkpoint declares a pooling type the backend can produce.
type Engine struct {
	Chat                   *generation.Model
	Embedder               Embedder
	NewState               func() cache.State
	Close                  func() error
	Backend, Quant, Device string
	Adapters               []AdapterInfo
	Resident               bool
	Account                *memory.Account
	BatchStats             func() *scheduler.BatchStats
	Memory                 []DeviceMemory // GGML free memory around loading, in device order
	// SplitMode is the llama split mode the engine applied over several
	// devices (layer, row or tensor), empty for one device or the CPU.
	SplitMode string
}

// Embedder is the optional native embedding contract, separate from chat so
// an encoder-only checkpoint without a chat template remains usable. Vectors
// are ordered like texts, one pooled and L2-normalised vector per text. Tokens
// is the number of input tokens encoded for usage reporting.
type Embedder interface {
	Embed(ctx context.Context, texts []string) (Embeddings, error)
}

// Embeddings is one embedding batch result.
type Embeddings struct {
	Vectors [][]float32
	Tokens  int
}

// DeviceMemory is a driver snapshot, not an allocation trace. Concurrent
// allocations by other processes or loads distort the difference.
type DeviceMemory struct {
	ID                                string // stable device ID, empty when unknown
	Name                              string
	FreeBefore, FreeAfter, TotalBytes uint64
}
