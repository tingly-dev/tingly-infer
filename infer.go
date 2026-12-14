// Package infer runs local language models through GoInfer or llama.cpp.
// Open a Runtime for native Chat calls or use its Handler for HTTP clients.
// Close it after use, outside generation callbacks.
package infer

import (
	"net/http"

	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/catalog"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/device"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/runtime"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
)

// Checkpoint identifiers are selected by file digest.
const (
	QwenSHA256 = catalog.QwenSHA256
	SmolID     = catalog.SmolID
	Qwen4BitID = catalog.Qwen4BitID
	InklingID  = catalog.InklingID
	QwenID     = catalog.QwenID
	Qwen3ID    = catalog.Qwen3ID
	Qwen35ID   = catalog.Qwen35ID
	ModelID    = runtime.ModelID
)

// Use errors.Is to distinguish admission, lifecycle and policy failures.
var (
	ErrBusy        = scheduler.ErrBusy
	ErrClosed      = runtime.ErrClosed
	ErrPolicy      = runtime.ErrPolicy
	ErrStale       = cache.ErrStale
	ErrUnsupported = runtime.ErrUnsupported
)

// Backend is the native chat contract implemented by Runtime and CPU.
type Backend = runtime.Backend

// Runtime shares admission and caches between native requests and its Handler.
type Runtime = runtime.Runtime

// Directory serves a reloadable snapshot of local models.
type Directory = runtime.Directory

// CPU runs a pinned checkpoint through GoInfer.
type CPU = runtime.CPU

// CPUOptions configures loading, devices and per-model resource limits.
type CPUOptions = runtime.CPUOptions

// Policy narrows the features available to requests.
type Policy = runtime.Policy

// Capabilities describes features available before policy restrictions.
type Capabilities = runtime.Capabilities

// Status is a snapshot of resource usage without prompts or credentials.
type Status = runtime.Status

type (
	ChatRequest = server.ChatRequest
	Message     = contracts.Message
	Tool        = contracts.Tool
	ToolCall    = contracts.ToolCall
	ChatOptions = contracts.ChatOptions
	Result      = contracts.Result
	PrefixKey   = cache.PrefixKey
	PrefixStats = cache.PrefixStats
	BatchStats  = scheduler.BatchStats
	LlamaGPU    = llamacpp.LlamaGPU
	VRAMBudget  = memory.VRAMBudget
	VRAMStatus  = memory.VRAMStatus
	Model       = runtime.Model
	Qwen        = runtime.Qwen
)

// Open verifies and loads a checkpoint with the selected backend.
func Open(path string, opts CPUOptions) (*Runtime, error) { return runtime.Open(path, opts) }
func OpenCPU(path string) (*CPU, error)                   { return runtime.OpenCPU(path) }
func OpenCPUWithOptions(path string, opts CPUOptions) (*CPU, error) {
	return runtime.OpenCPUWithOptions(path, opts)
}
func OpenDirectory(path string) (*Directory, error) { return runtime.OpenDirectory(path) }
func OpenDirectoryWithOptions(path string, opts CPUOptions) (*Directory, error) {
	return runtime.OpenDirectoryWithOptions(path, opts)
}

// Load accepts the pinned TinyStories reference assets.
func Load(weights, tokenizer string) (*Model, error) { return runtime.Load(weights, tokenizer) }

// LoadQwen keeps the original single-prompt llama.cpp entry point.
func LoadQwen(lib, path string) (*Qwen, error) { return runtime.LoadQwen(lib, path) }

// CompiledBackends reports linked GoInfer implementations, not device availability.
func CompiledBackends() []string { return device.CompiledBackends() }

// LlamaGPUs enumerates local GGML devices from a trusted library directory.
func LlamaGPUs(lib string) ([]LlamaGPU, error) { return llamacpp.LlamaGPUs(lib) }

// NewVRAMBudget creates a shared per-device admission ledger in MiB.
func NewVRAMBudget(limitMiB, contextMiB uint64) (*VRAMBudget, error) {
	return memory.NewVRAMBudget(limitMiB, contextMiB)
}
func RequireBearer(next http.Handler, key string) http.Handler {
	return server.RequireBearer(next, key)
}
