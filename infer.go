// Package infer runs local language models through GoInfer or llama.cpp.
// Open a Runtime for native Chat calls or use its Handler for HTTP clients.
// Close it after use, outside generation callbacks.
package infer

import (
	"context"
	"io"
	"net/http"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/goinfer"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	"github.com/tingly-dev/tingly-infer/internal/runtime"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
	vdev "github.com/tingly-dev/tingly-infer/internal/vdevice"
	"github.com/tingly-dev/tingly-infer/vdevice"
)

// AutoMetal selects the Metal device and plans layer offload and KV memory.
const AutoMetal = metal.Auto

// ErrBindingRemoved reports a configuration that still selects a llama.cpp Go
// binding. The self-owned llama package is the only implementation.
var ErrBindingRemoved = llamacpp.ErrBindingRemoved

// KVType selects the llama.cpp KV cache element type. Quantized caches trade
// numerical precision for memory and need flash attention on the backend.
type KVType = model.KVType

const (
	KVTypeF16  = model.KVTypeF16
	KVTypeQ8_0 = model.KVTypeQ8_0
	KVTypeQ4_0 = model.KVTypeQ4_0
)

// ParseKVType validates a configured KV cache type, mapping "" to f16.
func ParseKVType(s string) (KVType, error) { return model.ParseKVType(s) }

type MetalPlan = metal.Plan

// Checkpoint identifiers are selected by file digest.
const (
	QwenSHA256 = model.QwenSHA256
	SmolID     = model.SmolID
	Qwen4BitID = model.Qwen4BitID
	InklingID  = model.InklingID
	QwenID     = model.QwenID
	Qwen3ID    = model.Qwen3ID
	Qwen35ID   = model.Qwen35ID
	ModelID    = runtime.ModelID
)

// Use errors.Is to distinguish admission, lifecycle and policy failures.
var (
	ErrBusy        = scheduler.ErrBusy
	ErrClosed      = runtime.ErrClosed
	ErrPolicy      = runtime.ErrPolicy
	ErrStale       = cache.ErrStale
	ErrIdentity    = cache.ErrIdentity
	ErrUnsupported = runtime.ErrUnsupported
	// ErrWorker: the isolated worker serving the request crashed, hung or
	// is restarting. It wraps ErrBusy, so the request may be retried.
	ErrWorker = runtime.ErrWorker
	// ErrContextOverflow marks a prompt that does not fit the model window.
	ErrContextOverflow = contracts.ErrContextOverflow
)

// Context overflow policies for Policy.ContextOverflow.
const (
	OverflowError    = contracts.OverflowError
	OverflowTruncate = contracts.OverflowTruncate
)

// ContextOverflowError names the prompt, context and output budget of an
// over-long request; use errors.As to read them.
type ContextOverflowError = contracts.ContextOverflowError

// Backend is the native chat contract implemented by Runtime and CPU.
type Backend = runtime.Backend

// Runtime shares admission and caches between native requests and its Handler.
type Runtime = runtime.Runtime

// Directory serves a reloadable snapshot of local models.
type Directory = runtime.Directory

// CPU runs a trusted checkpoint through GoInfer.
type CPU = runtime.CPU

// CPUOptions configures loading, devices and per-model resource limits.
type CPUOptions = runtime.CPUOptions

// BackendMLX is CPUOptions.Backend for a Hugging Face MLX safetensors
// directory served by the Go MLX graph. Set ModelConfig.Path to the model
// directory and CPUOptions.Library to the mlx-c runtime (setup installs it);
// MLXDevice selects "gpu" (Metal, default) or "cpu". It runs on macOS arm64
// only: elsewhere loading fails with ErrUnsupported.
const BackendMLX = runtime.BackendMLX

// DigestCache reuses whole-file SHA-256 digests of files inside trusted
// directories (or every resolved path when built with NewModelDigestCache)
// across cold starts. The serving binary enables one by default; library
// callers leave CPUOptions without one unless they know every resolved path is
// operator-configured. Enable it with CPUOptions.SetDigestCache.
type DigestCache = model.DigestCache

// NewDigestCache enables digest reuse for the given trusted directories. Only
// files inside those directories are cached, and only while size, mtime, device
// and inode still match. Replacing a file by atomic rename invalidates its
// entry; an in-place rewrite that restores the original size and mtime does
// not, so directories must be controlled by the operator.
func NewDigestCache(dirs ...string) (*DigestCache, error) {
	return model.NewDigestCache(dirs)
}

// NewModelDigestCache enables digest reuse for every path the process resolves.
// Use it only when those paths come from operator configuration (the serving
// binary does, and enables this by default). The same size, mtime, device and
// inode checks apply, and -strict-digest turns the reuse off entirely.
func NewModelDigestCache() *DigestCache {
	return model.NewModelDigestCache()
}

// Isolation runs each llama.cpp instance in a supervised worker process.
// Set CPUOptions.Isolation per model, or on every ModelConfig for all.
type Isolation = runtime.Isolation

// WorkerStatus is Status.Worker of an isolated instance.
type WorkerStatus = runtime.WorkerStatus

// MaybeRunWorker turns this process into an isolated worker and exits when
// an Isolation supervisor started it; otherwise it returns at once and lets
// Isolation re-execute this binary. Call it first in main.
func MaybeRunWorker() { runtime.MaybeRunWorker() }

// Policy narrows the features available to requests.
type Policy = runtime.Policy

// Capabilities describes features available before policy restrictions.
type Capabilities = runtime.Capabilities

// Status is a snapshot of resource usage without prompts or credentials.
type Status = runtime.Status

// AdapterStatus reports one configured LoRA adapter.
type AdapterStatus = runtime.AdapterStatus

// LoRA is one pinned adapter file loaded with its model instance.
type LoRA = backend.LoRA

type (
	ChatRequest  = server.ChatRequest
	BatchBody    = server.BatchBody
	BatchItem    = server.BatchItem
	Message      = contracts.Message
	Tool         = contracts.Tool
	ToolCall     = contracts.ToolCall
	ChatOptions  = contracts.ChatOptions
	Result       = contracts.Result
	BatchRequest = contracts.BatchRequest
	BatchResult  = contracts.BatchResult
	BatchOptions = contracts.BatchOptions
	Block        = contracts.Block
	BlockEvent   = contracts.BlockEvent
	Usage        = contracts.Usage
	// CacheControl is an Anthropic cache_control breakpoint on a Block,
	// a Tool or ChatOptions.SystemBlocks.
	CacheControl       = contracts.CacheControl
	CacheCreation      = contracts.CacheCreation
	PrefixKey          = cache.PrefixKey
	Identity           = cache.Identity
	PrefixStats        = cache.PrefixStats
	SessionInfo        = cache.SessionInfo
	BatchStats         = scheduler.BatchStats
	DeviceBudget       = memory.DeviceBudget
	DeviceBudgetStatus = memory.DeviceBudgetStatus
	DeviceLedger       = memory.DeviceLedger
	KVStats            = runtime.KVStats
	HostBudget         = memory.HostBudget
	Model              = runtime.Model
	Qwen               = runtime.Qwen

	// CacheFlushOptions, CacheFlushReport, CacheForgetReport and
	// CacheSession describe the operator cache endpoints shared by Runtime,
	// Directory and Manager. See /admin/cache/flush and /admin/sessions.
	CacheFlushOptions = runtime.CacheFlushOptions
	CacheFlushReport  = runtime.CacheFlushReport
	CacheForgetReport = runtime.CacheForgetReport
	CacheSession      = runtime.CacheSession
	CacheAdminStats   = runtime.CacheAdminStats

	ImageModel     = runtime.ImageModel
	ImageDefaults  = runtime.ImageDefaults
	ImageSpec      = runtime.ImageSpec
	ImageFile      = runtime.ImageFile
	ImageRequest   = runtime.ImageRequest
	ImageProgress  = runtime.ImageProgress
	ImageResult    = runtime.ImageResult
	ImageUsage     = runtime.ImageUsage
	GeneratedImage = runtime.GeneratedImage
	ImageStatus    = runtime.ImageStatus

	SpeechModel   = runtime.SpeechModel
	SpeechSpec    = runtime.SpeechSpec
	SpeechRequest = runtime.SpeechRequest
	SpeechSegment = runtime.SpeechSegment
	SpeechResult  = runtime.SpeechResult
	SpeechStatus  = runtime.SpeechStatus
)

// Content block types and stream event kinds follow Anthropic Messages.
const (
	BlockText             = contracts.BlockText
	BlockThinking         = contracts.BlockThinking
	BlockRedactedThinking = contracts.BlockRedactedThinking
	BlockToolUse          = contracts.BlockToolUse
	BlockToolResult       = contracts.BlockToolResult
	BlockStart            = contracts.BlockStart
	BlockDelta            = contracts.BlockDelta
	BlockStop             = contracts.BlockStop
)

// Result.StopReason values. Result.FinishReason keeps the OpenAI values.
const (
	StopEndTurn   = contracts.StopEndTurn
	StopMaxTokens = contracts.StopMaxTokens
	StopSequence  = contracts.StopSequence
	StopToolUse   = contracts.StopToolUse
)

// Admission priority classes. Batch items are forced to PriorityBackground;
// their requested priority only orders them inside the batch.
const (
	PriorityBackground = contracts.PriorityBackground
	PriorityNormal     = contracts.PriorityNormal
)

// Open loads a trusted checkpoint, including compatible models outside the
// built-in catalog. Use OpenPinned for digest-only admission.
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
func CompiledBackends() []string { return goinfer.CompiledBackends() }

// Device is one provider-agnostic accelerator: llama.cpp enumeration, a
// pre-install system probe or a simulator can produce it. See
// .design/multi-gpu.md for the vocabulary.
type Device = placement.Device

// Placement is one instance's resolved device layout and fit tier.
type Placement = placement.Placement

// Partition splits an instance over an ordered device group; Kind is none,
// layer, row or tensor.
type Partition = placement.Partition

// Multi-device split modes for CPUOptions.SplitMode. They map to llama.cpp's
// split_mode; SplitAuto lets automatic placement choose tensor for similar
// cards on a fast link and layer otherwise (see .design/multi-gpu.md).
const (
	SplitLayer  = placement.SplitLayer
	SplitRow    = placement.SplitRow
	SplitTensor = placement.SplitTensor
	SplitAuto   = placement.SplitAuto
)

// TensorOverride pins GGUF tensors matching Pattern to Device ("CPU" for
// host memory), like llama.cpp -ot; see CPUOptions.TensorOverrides.
type TensorOverride = runtime.TensorOverride

// ParseTensorOverride parses the pattern=device form of -override-tensor.
func ParseTensorOverride(s string) (TensorOverride, error) { return runtime.ParseTensorOverride(s) }

// KV cache placements for CPUOptions.KVPlacement.
const (
	KVPlacementDevice = runtime.KVPlacementDevice
	KVPlacementHost   = runtime.KVPlacementHost
)

// ValidTensorOverrides checks tensor override rules as CPUOptions does.
func ValidTensorOverrides(rules []TensorOverride) error { return runtime.ValidTensorOverrides(rules) }

// ValidSplitMode reports whether mode is empty or a known split mode.
func ValidSplitMode(mode string) bool { return placement.ValidSplitMode(mode) }

// FitLevel is a placement tier, from best to worst.
type FitLevel = placement.Level

const (
	FitDevice       = placement.LevelDevice
	FitMultiDevice  = placement.LevelMultiDevice
	FitOffload      = placement.LevelOffload
	FitCPU          = placement.LevelCPU
	FitMultiNode    = placement.LevelMultiNode
	FitInsufficient = placement.LevelInsufficient
)

// RegisterVDevice makes sim the simulated hardware that models with
// CPUOptions.VDevice == name run on, so a Go caller (such as an Infer test)
// can build a scenario, keep the Sim to inject faults or read its trace, and
// share it between models. It fails if name is in use; the returned function forgets
// it. Without registration, VDevice names a built-in profile or a scenario
// file and the process creates the Sim on first use. Experimental.
func RegisterVDevice(name string, sim *vdevice.Sim) (unregister func(), err error) {
	return vdev.Register(name, sim)
}

// LlamaDevices enumerates the local GPU and integrated-GPU devices of a
// trusted llama.cpp library directory as provider-agnostic devices. The ID is
// local/ggml/<PCI bus id> when GGML reports one and local/ggml/<lower-case
// name> otherwise; one card registered by two backends (CUDA and Vulkan)
// appears twice with the same ID and PhysicalID.
func LlamaDevices(lib string) ([]Device, error) {
	devices, err := llamacpp.Devices(lib)
	if err != nil {
		return nil, err
	}
	out := make([]Device, len(devices))
	for i, g := range devices {
		out[i] = Device{
			ID: g.ID, PhysicalID: g.BusID, Name: g.Name, Backend: g.Backend, Kind: placement.KindGPU,
			Description: g.Description, TotalBytes: g.TotalBytes, FreeBytes: g.FreeBytes,
		}
	}
	return out, nil
}

// NewDeviceBudget creates a shared per-device admission ledger in MiB.
func NewDeviceBudget(limitMiB, contextMiB uint64) (*DeviceBudget, error) {
	return memory.NewDeviceBudget(limitMiB, contextMiB)
}

// NewHostBudget creates a process-level ledger for offloaded KV in host RAM.
// Share one pointer across models through CPUOptions.OffloadHost. Zero MiB
// only reports usage.
func NewHostBudget(limitMiB uint64) *HostBudget { return memory.NewHostBudget(limitMiB) }

func RequireBearer(next http.Handler, key string) http.Handler {
	return server.RequireBearer(next, key)
}

// Worker headers carrying a trusted end-user identity. See TrustIdentity.
const (
	TenantHeader      = server.TenantHeader
	UserHeader        = server.UserHeader
	UserSessionHeader = server.UserSessionHeader
)

// TrustIdentity is RequireBearer that also accepts TenantHeader, UserHeader
// and UserSessionHeader from the authenticated gateway. Without it the
// handlers reject those headers.
func TrustIdentity(next http.Handler, key string) http.Handler {
	return server.TrustIdentity(next, key)
}

// WithIdentity lets an embedding host that authenticates end users itself
// attach their identity to a request before calling a Handler.
func WithIdentity(ctx context.Context, id Identity) context.Context {
	return server.WithIdentity(ctx, id)
}

// Actor returns a short, non-reversible identifier of the authenticated
// caller (a hash of the bearer credential) for audit logs. It is empty when
// the request did not pass RequireBearer or TrustIdentity.
func Actor(ctx context.Context) string { return server.Actor(ctx) }

// ErrUnknownModel marks an operator request for a model this runtime does
// not serve.
var ErrUnknownModel = runtime.ErrUnknownModel

// ModelInfo describes a GGUF header and its inferred adapter before loading weights.
type ModelInfo = model.Info
type TemplateOptions = tpl.Options

// InspectWithTemplate uses the same source selection as Open.
func InspectWithTemplate(path string, opts TemplateOptions) (ModelInfo, error) {
	spec, err := model.ResolveWith(path, false, nil, opts)
	if err != nil {
		return spec.Info, err
	}
	// Resolution defers the Go tokenizer for a native llama.cpp renderer;
	// inspection validates it, so build it here.
	if err := model.AttachTokens(path, &spec); err != nil {
		return spec.Info, err
	}
	return spec.Info, nil
}

// Inspect fingerprints a trusted GGUF and validates its tokenizer and template.
// It does not load a native library or guarantee backend support for every tensor.
func Inspect(path string) (ModelInfo, error) {
	spec, err := model.Resolve(path, false)
	if err != nil {
		return spec.Info, err
	}
	if err := model.AttachTokens(path, &spec); err != nil {
		return spec.Info, err
	}
	return spec.Info, nil
}

// OpenPinned accepts only checkpoints whose SHA-256 is in the built-in catalog.
func OpenPinned(path string, opts CPUOptions) (*Runtime, error) {
	return runtime.OpenPinned(path, opts)
}

// OpenImage loads one trusted multi-file diffusion model for native
// Runtime.GenerateImage calls. Use NewManager with ModelConfig.Image and
// PinnedOnly for strict digest admission.
func OpenImage(cfg ImageModel, opts CPUOptions) (*Runtime, error) {
	return runtime.OpenImage(cfg, opts)
}

// ResolveImageModel hashes every component and derives the composite identity
// without loading the native library.
func ResolveImageModel(cfg ModelConfig) (ImageSpec, error) {
	return runtime.ResolveImageModel(cfg)
}

// ValidateModel fingerprints a managed model and validates the runtime options
// NewManager would apply, without opening a native library or backend. Use it
// to check a deployment before a reload; it returns the descriptor even when
// only the options are invalid.
func ValidateModel(cfg ModelConfig) (ModelInfo, error) {
	spec, err := runtime.ValidateModel(cfg)
	return spec.Info, err
}

// ValidateImageModel resolves an image model and validates its admission
// options without loading stable-diffusion.cpp.
func ValidateImageModel(cfg ModelConfig) (ImageSpec, error) {
	return runtime.ValidateImageModel(cfg)
}

// OpenSpeech loads one trusted whisper model for native Runtime.Transcribe
// calls. It always runs in a supervised worker, because whisper.cpp's ggml
// build cannot share an address space with llama.cpp.
func OpenSpeech(cfg SpeechModel, opts CPUOptions) (*Runtime, error) {
	return runtime.OpenSpeech(cfg, opts)
}

// ResolveSpeechModel hashes the ggml file and derives its identity without
// loading whisper.cpp.
func ResolveSpeechModel(cfg ModelConfig) (SpeechSpec, error) {
	return runtime.ResolveSpeechModel(cfg)
}

// DescribeSpeechModel resolves a speech model without hashing the file, for
// capacity planning and validate reports.
func DescribeSpeechModel(cfg ModelConfig) (SpeechSpec, error) {
	return runtime.DescribeSpeechModel(cfg)
}

// ValidateSpeechModel resolves a speech model and validates its admission
// options without loading whisper.cpp.
func ValidateSpeechModel(cfg ModelConfig) (SpeechSpec, error) {
	return runtime.ValidateSpeechModel(cfg)
}

// OpenPinnedDirectory applies the built-in digest check on every reload.
func OpenPinnedDirectory(path string, opts CPUOptions) (*Directory, error) {
	return runtime.OpenPinnedDirectory(path, opts)
}

// Sample contains request timings in milliseconds and actual token counts.
type Sample = observe.Sample
type Metrics = observe.Metrics

// WithObserver runs f once when an endpoint request finishes, after cache
// accounting. The callback runs synchronously and must not close the runtime.
// The Sample carries the request id, stage timings, routing and cache
// decisions, sizes and digest prefixes, never prompt or output text. TB uses
// this hook to collect the same records as GET /debug/requests.
func WithObserver(ctx context.Context, f func(Sample)) context.Context {
	return observe.WithObserver(ctx, f)
}

// WithRequestID attaches a caller-chosen request id to ctx. A generated one
// is used when absent.
func WithRequestID(ctx context.Context, id string) context.Context {
	return observe.WithRequestID(ctx, id)
}

// RequestID returns the correlation id of the request in ctx, or "".
func RequestID(ctx context.Context) string { return observe.RequestID(ctx) }

// SetRequestRing keeps the most recent n request records in a bounded,
// process-wide ring served at GET /debug/requests. Zero or a negative size
// disables the ring; cumulative counters are always kept. Records contain no
// prompt text, outputs, identity values or credentials.
func SetRequestRing(n int) { observe.EnableRing(n) }

// MetricsWriter is implemented by Runtime, CPU, Directory and Manager. It
// writes the Prometheus text exposition also served at GET /metrics.
type MetricsWriter interface{ WriteMetrics(io.Writer) error }

// MetricsContentType is the media type of WriteMetrics output.
const MetricsContentType = observe.ContentType

// MetricsHandler serves src for a scraper. Wrap it with the caller's
// authentication; labels carry only model IDs, replica indexes and devices.
func MetricsHandler(src MetricsWriter) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { observe.Serve(w, src.WriteMetrics) })
}

// Manager shares on-demand model instances between Chat and HTTP.
type Manager = runtime.Manager
type ModelConfig = runtime.ModelConfig
type ManagedStatus = runtime.ManagedStatus

// ReloadResult lists model IDs by how Manager.Reload treated them and the
// generation reported by /healthz.
type ReloadResult = runtime.ReloadResult

// ReloadPolicy bounds how long Manager.Reload waits for room and whether it
// may swap a busy model in place. See Manager.SetReloadPolicy.
type ReloadPolicy = runtime.ReloadPolicy

// DefaultReloadPolicy waits up to 30s and allows swap-in-place.
var DefaultReloadPolicy = runtime.DefaultReloadPolicy

// Replica overrides placement for one instance of a managed model.
type Replica = runtime.Replica

// RouteWeights tunes cache-locality routing between ready replicas. See
// Manager.SetRouteWeights.
type RouteWeights = runtime.RouteWeights

// DefaultRouteWeights keeps a prefix hit up to two leases busier than the
// least-loaded replica, or four while a cache_control pin is live.
func DefaultRouteWeights() RouteWeights { return runtime.DefaultRouteWeights() }

// RouteStatus counts a replica's routing decisions by reason.
type RouteStatus = runtime.RouteStatus

// MemoryPressurePolicy configures reaction to OS memory pressure. See
// Manager.SetMemoryPressure.
type MemoryPressurePolicy = runtime.MemoryPressurePolicy

// MemoryPressureStatus is the /healthz and /metrics view of the monitor.
type MemoryPressureStatus = runtime.MemoryPressureStatus

// DefaultMemoryPressurePolicy is the conservative local default: act below
// 10% available RAM, resume above 20%, and allow protected models to unload
// below 5%.
func DefaultMemoryPressurePolicy() MemoryPressurePolicy {
	return runtime.DefaultMemoryPressurePolicy()
}

// MaxReplicas bounds the instances of one managed model ID.
const MaxReplicas = runtime.MaxReplicas

// PlacementStatus compares estimated and GGML-measured device memory.
type PlacementStatus = runtime.PlacementStatus
type DevicePlacement = runtime.DevicePlacement

// NewManager verifies the catalog and opens only models marked Preload.
// Llama GPU models without Devices are placed on load from free memory.
// A zero maxLoaded disables the model count limit.
func NewManager(configs []ModelConfig, maxLoaded int) (*Manager, error) {
	return runtime.NewManager(configs, maxLoaded)
}
