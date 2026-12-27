package runtime

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/backend"
	"github.com/tingly-dev/tingly-infer/internal/backend/goinfer"
	"github.com/tingly-dev/tingly-infer/internal/backend/llamacpp"
	applog "github.com/tingly-dev/tingly-infer/internal/log"
	"github.com/tingly-dev/tingly-infer/internal/memory"
	"github.com/tingly-dev/tingly-infer/internal/metal"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/placement"
	tpl "github.com/tingly-dev/tingly-infer/internal/template"
)

// SetDigestCache enables reuse of whole-file digests for files inside the
// cache's trusted directories. A nil cache hashes every model on every open;
// the serving binary installs a cache by default, while library callers opt in.
// Pinned admission ignores the cache. It is process-local and is not sent to
// isolated workers.
func (o *CPUOptions) SetDigestCache(c *model.DigestCache) { o.digestCache = c }

// DigestCache returns the configured digest cache, or nil in strict mode.
func (o CPUOptions) DigestCache() *model.DigestCache { return o.digestCache }

// SetTiming promotes per-stage cold-start records from debug to info, so
// `-timing` shows them without lowering the level of every other record.
func (o *CPUOptions) SetTiming(on bool) { o.timing = on }

// Timing reports whether stage records are promoted to info.
func (o CPUOptions) Timing() bool { return o.timing }

// resolveOptions captures the process-local resolve settings: the template
// override, trusted digest reuse and stage tracing.
func (o CPUOptions) resolveOptions() model.ResolveOptions {
	return model.ResolveOptions{Template: o.Template, Cache: o.digestCache, Trace: o.resolveTrace()}
}

// resolveOptionsFor is resolveOptions for one file of a concurrent directory
// scan. The stage records name the file and the scan's worker bound, so
// overlapping digests stay attributable in the trace.
func (o CPUOptions) resolveOptionsFor(name string, workers int) model.ResolveOptions {
	return model.ResolveOptions{Template: o.Template, Cache: o.digestCache, Trace: func(s model.Stage) {
		o.stageFor(name, workers, s.Name, s.Duration, s.Cached)
	}}
}

// stage logs one cold-start stage. Records are debug by default and info when
// timing is enabled, so normal serving stays quiet.
func (o CPUOptions) stage(name string, d time.Duration, cached bool) {
	o.logStage("model_stage", "", 0, name, d, cached)
}

func (o CPUOptions) stageFor(model string, workers int, name string, d time.Duration, cached bool) {
	o.logStage("model_stage", model, workers, name, d, cached)
}

func (o CPUOptions) logStage(msg, model string, workers int, name string, d time.Duration, cached bool) {
	level := applog.LevelDebug
	if o.timing {
		level = applog.LevelInfo
	}
	args := []any{"stage", name, "duration_ms", roundMS(float64(d) / 1e6), "cached", cached}
	if model != "" {
		args = append([]any{"model", model}, args...)
	}
	if workers > 0 {
		args = append(args, "workers", workers)
	}
	applog.Log(context.Background(), level, msg, args...)
}

// scanRecord reports one directory scan: how many checkpoints it resolved, the
// concurrent worker bound and the total wall time, including sequential loads.
func (o CPUOptions) scanRecord(models, workers int, d time.Duration, err error) {
	level := applog.LevelDebug
	if o.timing {
		level = applog.LevelInfo
	}
	applog.Log(context.Background(), level, "model_scan", "models", models, "workers", workers,
		"duration_ms", roundMS(float64(d)/1e6), "ok", err == nil)
}

func (o CPUOptions) resolveTrace() model.Trace {
	return func(s model.Stage) { o.stage(s.Name, s.Duration, s.Cached) }
}

// DefaultBatchTokens bounds one shared llama step so a long prefill cannot
// stall the decode steps of other sequences for more than one chunk.
const DefaultBatchTokens = 256

// CPUOptions bounds in-flight work per model, independently of directory size.
// Zero values preserve single-request, non-queued operation.
type CPUOptions struct {
	Template      tpl.Options
	DeviceBudget  *memory.DeviceBudget
	Policy        Policy
	SessionTTL    time.Duration
	OffloadLayers int    // llama: -2 auto Metal, zero CPU, -1 all, positive number of layers
	Devices       string // comma-separated ordered device names; empty selects first GPU
	Split         string // optional positive layer weights, e.g. "3,2"
	// SplitMode selects the llama.cpp multi-device split: "" or "layer"
	// splits layers, "row" the CUDA/SYCL row split, "tensor" llama.cpp
	// tensor parallelism, and "auto" lets automatic placement pick tensor
	// for similar cards on a fast link (layer otherwise; layer with
	// explicit devices). See placement.ChooseSplit.
	SplitMode string
	// CPUExperts keeps the routed experts of a mixture-of-experts model in
	// host memory while every layer stays offloaded (llama.cpp --cpu-moe /
	// --n-cpu-moe): -1 every expert, N the experts of N evenly spread
	// blocks, 0 none. Automatic placement sets it for the expert tier.
	CPUExperts int
	// TensorOverrides pin GGUF tensors by name pattern to a device or the
	// host ("CPU"), like llama.cpp -ot. Host bytes are charged to the host,
	// not the device ledger.
	TensorOverrides []TensorOverride
	// KVPlacement is where the llama KV cache lives while layers are
	// offloaded: "" or "device" follows each layer's device (llama.cpp
	// default), "host" keeps the cache and the attention ops in host memory
	// (offload_kqv = false), freeing device memory at the cost of slower
	// attention. Automatic placement then plans devices without the KV.
	KVPlacement string
	Library     string // trusted llama.cpp directory for Backend="llama"
	// MMProj is a trusted llama.cpp multimodal projector GGUF. The llama
	// backend loads it next to the text model and exposes the image and/or
	// audio input its encoder declares.
	MMProj string
	// Adapters are pinned LoRA adapters loaded with this model instance.
	Adapters []backend.LoRA
	// Backend selects the engine: "" or "auto" (GoInfer CPU, or llama when
	// Library is set), "cpu", "llama", "cuda", "metal" or "mlx". The MLX
	// backend serves a Hugging Face safetensors directory (Path) through the
	// Go MLX graph and needs Library to name the mlx-c runtime; it runs on
	// macOS arm64 only.
	Backend string
	// AutoDevices restricts the automatic placement of a model opened
	// without a Manager (Open with OffloadLayers -1 and no Devices) to these
	// device names, such as a device profile's matches; empty allows every
	// device. Managed models use ModelConfig.AutoDevices.
	AutoDevices []string
	// VDevice runs the model on simulated hardware instead of a native
	// engine: a built-in vdevice profile, a scenario file, or a name given
	// to infer.RegisterVDevice. The instance behaves like llama.cpp
	// (automatic placement, device ledger, sessions, prefix cache) with
	// modelled timing and Engine "sim". Experimental; see .design/vdevice.md.
	VDevice string
	Quant   string // auto, w8a8, w4a8, or w4a8-head4
	// MLXDevice selects the MLX execution device: "gpu" (Metal, the
	// default) or "cpu". It requires Backend="mlx".
	MLXDevice string
	// digestCache is process-local and deliberately not exported: it must not
	// cross the isolated-worker wire, where the child re-hashes its own files.
	digestCache *model.DigestCache
	// timing reports every cold-start stage at info level instead of debug.
	timing bool
	// simWorker marks a simulated engine inside an isolated worker whose
	// host already charged the simulator (see loadIsolated).
	simWorker bool
	// KVType is the llama.cpp KV cache element type: f16, q8_0 or q4_0.
	// The empty value selects f16. Quantized caches need flash attention,
	// which llama.cpp enables automatically on capable backends.
	KVType          model.KVType
	Parallel        int
	Sessions        int
	PrefixSlots     int // independent caller-scoped automatic KV entries, disabled at zero
	MinPrefixTokens int // zero selects 16 when enabled
	// KV offload keeps prefix and session KV evicted for capacity or memory
	// pressure in host RAM, then optionally on disk, and restores it on the
	// next hit instead of recomputing prefill. Disabled at zero.
	OffloadMiB     int
	OffloadDiskMiB int    // optional disk tier, requires OffloadDir
	OffloadDir     string // absolute directory with mode 0700
	// OffloadHost is the process-level ledger for offloaded KV held in host
	// RAM, shared by every model given the same pointer. Nil charges a
	// package-wide unlimited ledger, which still reports the process total.
	OffloadHost  *memory.HostBudget
	Queue        int
	QueueTimeout time.Duration
	Context      int
	Batch        bool
	BatchTokens  int // llama dynamic batch: tokens per native step, zero selects 256
	// DisableToolGrammar decodes tool calls (forced and auto) through the
	// prompt parser instead of the grammar. It is a diagnostic and benchmark
	// switch: a deployment keeps it off and relies on the grammar.
	DisableToolGrammar bool
	// Isolation runs every instance in a supervised llama.cpp worker process
	// instead of loading llama.cpp into this one. Nil keeps it in-process.
	Isolation *Isolation
	// embedding is set by resolve from the model descriptor. It lets an
	// embedding-only model use BatchTokens without chat batching.
	embedding bool
}

func (o CPUOptions) normalized() (CPUOptions, error) {
	// A projector only exists on the llama.cpp path.
	if o.MMProj != "" {
		if o.Backend == BackendMLX {
			return o, fmt.Errorf("%w: the mlx backend has no multimodal projector", ErrUnsupported)
		}
		o.Backend = "llama"
	}
	o.Backend = o.backendName()
	if o.VDevice != "" {
		switch {
		case o.Backend != "llama":
			return o, fmt.Errorf("%w: a simulated device (vdevice) stands in for llama.cpp, not backend %q", ErrUnsupported, o.Backend)
		case o.MMProj != "" || len(o.Adapters) > 0:
			return o, fmt.Errorf("%w: vdevice does not simulate projectors or LoRA", ErrUnsupported)
		}
	}
	if err := o.validateOffload(); err != nil {
		return o, err
	}
	kv, err := model.ParseKVType(string(o.KVType))
	if err != nil {
		return o, err
	}
	o.KVType = kv
	if o.KVType != model.KVTypeF16 && o.Backend != "llama" {
		return o, fmt.Errorf("%w: KV cache quantization requires the llama backend", ErrUnsupported)
	}
	if o.Adapters, err = normalizeAdapters(o.Adapters); err != nil {
		return o, err
	}
	switch o.Quant {
	case "", "auto", "w8a8", "w4a8", "w4a8-head4":
	default:
		return o, fmt.Errorf("unsupported quantization %q", o.Quant)
	}
	if o.Parallel == 0 {
		o.Parallel = 1
	}
	if o.Context == 0 {
		o.Context = model.DefaultContext
	}
	if o.QueueTimeout == 0 {
		o.QueueTimeout = 10 * time.Second
	}
	if o.Batch && o.BatchTokens == 0 {
		o.BatchTokens = DefaultBatchTokens
	}
	if o.embedding && o.BatchTokens == 0 {
		o.BatchTokens = llamacpp.DefaultEmbedTokens
	}
	if o.PrefixSlots > 0 && o.MinPrefixTokens == 0 {
		o.MinPrefixTokens = 16
	}
	// Adapter requests bypass the shared batch with a private KV context, so
	// batched mode can hold both the batch context and parallel private ones.
	positions := o.Parallel + o.Sessions + o.PrefixSlots
	extra := 0
	if o.Batch && len(o.Adapters) > 0 {
		extra = o.Parallel
	}
	positions += extra
	if err := ValidateCapacity(o.Context, o.Parallel, o.Sessions, o.PrefixSlots, extra); err != nil {
		return o, err
	}
	switch {
	case o.MinPrefixTokens < 0 || o.MinPrefixTokens >= o.Context || o.PrefixSlots == 0 && o.MinPrefixTokens != 0:
		return o, errors.New("prefix cache requires 1..8 slots and a minimum below the context window")
	case o.Queue < 0 || o.Queue > 128 || o.QueueTimeout < 0 || o.QueueTimeout > time.Minute:
		return o, errors.New("queue must be 0..128 and timeout at most 1m")
	case o.Batch && o.Parallel < 2:
		return o, errors.New("batching requires parallel >= 2")
	case o.BatchTokens < 0 || o.BatchTokens > 8192 || o.Batch && o.BatchTokens > 2048:
		return o, errors.New("batch tokens must be 0..2048 for batching and at most 8192 for embeddings")
	case o.BatchTokens != 0 && !o.Batch && !o.embedding:
		return o, errors.New("batch tokens require batching")
	case o.Batch && o.BatchTokens < o.Parallel:
		return o, errors.New("batch tokens must cover every parallel slot")
	case o.OffloadMiB < 0 || o.OffloadMiB > 1<<20 || o.OffloadDiskMiB < 0 || o.OffloadDiskMiB > 1<<24:
		return o, errors.New("offload budgets must be 0..1048576 MiB host and 0..16777216 MiB disk")
	case o.OffloadMiB > 0 && o.Sessions == 0 && o.PrefixSlots == 0:
		return o, errors.New("KV offload requires sessions or prefix slots")
	case o.OffloadMiB == 0 && (o.OffloadDiskMiB != 0 || o.OffloadDir != ""):
		return o, errors.New("disk KV offload requires a host offload budget")
	case (o.OffloadDir == "") != (o.OffloadDiskMiB == 0) || o.OffloadDir != "" && !filepath.IsAbs(o.OffloadDir):
		return o, errors.New("disk KV offload requires an absolute directory and a budget")
	case o.OffloadLayers == metal.Auto && positions > 20:
		return o, errors.New("automatic Metal planning supports at most 20 sequences; set explicit offload layers")
	}
	// A per-model offload budget is only a share of the process-wide host
	// ledger. Clamp it after validating the configured value, so a typo still
	// fails; /healthz and the tier never advertise more than the process can
	// hold. The shared ledger still rejects concurrent claims.
	if o.OffloadHost != nil {
		if limit := o.OffloadHost.LimitBytes(); limit > 0 {
			if maxMiB := int(limit >> 20); o.OffloadMiB > maxMiB {
				o.OffloadMiB = maxMiB
			}
		}
	}
	return o, nil
}

func (o CPUOptions) validateDevice(spec model.Spec) error {
	if o.Backend == "cpu" {
		return nil
	}
	if spec.NativeExperts {
		return errors.New("native Inkling experts are currently CPU-only in tingly-infer")
	}
	if o.Backend != "cuda" && o.Backend != "metal" {
		return fmt.Errorf("unknown backend %q", o.Backend)
	}
	if o.Parallel != 1 || o.Sessions != 0 || o.Batch {
		return errors.New("GPU requires parallel=1, sessions=0 and batch disabled")
	}
	if o.Backend == "metal" && o.Quant == "w8a8" {
		return errors.New("Metal requires 4-bit projections")
	}
	if !slices.Contains(goinfer.CompiledBackends(), o.Backend) {
		return fmt.Errorf("%s unavailable in this build (compiled %v)", o.Backend, goinfer.CompiledBackends())
	}
	return nil
}

func (o CPUOptions) validateOffload() error {
	if _, err := llamacpp.LayerRatios(o.Devices, o.Split, o.OffloadLayers); err != nil {
		return err
	}
	if !placement.ValidSplitMode(o.SplitMode) {
		return fmt.Errorf("split mode must be layer, row, tensor or auto, got %q", o.SplitMode)
	}
	if o.SplitMode != "" && (o.OffloadLayers == 0 || o.OffloadLayers == metal.Auto) {
		return errors.New("split mode requires manual device offload")
	}
	if (o.SplitMode == placement.SplitRow || o.SplitMode == placement.SplitTensor) && o.Devices != "" && !strings.Contains(o.Devices, ",") {
		return fmt.Errorf("%s split requires multiple devices", o.SplitMode)
	}
	if o.CPUExperts < -1 || o.CPUExperts > 65535 {
		return errors.New("cpu experts must be -1, 0 or 1..65535")
	}
	if err := validTensorOverrides(o.TensorOverrides); err != nil {
		return err
	}
	if (o.CPUExperts != 0 || len(o.TensorOverrides) > 0) && (o.Backend != "llama" || o.OffloadLayers != -1) {
		// With a partial offload the host rules would overlap CPU layers,
		// which the ledger cannot tell apart.
		return errors.New("cpu experts and tensor overrides require the llama backend with offload-layers -1")
	}
	switch o.KVPlacement {
	case "", KVPlacementDevice:
	case KVPlacementHost:
		if o.Backend != "llama" || o.OffloadLayers == 0 || o.OffloadLayers == metal.Auto {
			return errors.New("kv placement host requires the llama backend with offload-layers -1 or N")
		}
	default:
		return fmt.Errorf("kv placement must be device or host, got %q", o.KVPlacement)
	}
	if o.DeviceBudget != nil && (o.OffloadLayers == 0 || !memory.Valid(o.DeviceBudget)) {
		return errors.New("device budget requires device offload and a valid budget")
	}
	if o.OffloadLayers == 0 && o.Devices == "" {
		return nil
	}
	if o.Backend != "llama" {
		return errors.New("offload-layers and devices require the llama backend")
	}
	if o.OffloadLayers == 0 {
		return errors.New("devices requires nonzero offload-layers")
	}
	if o.OffloadLayers == metal.Auto && o.DeviceBudget != nil {
		return errors.New("automatic Metal planning and manual device budgets are mutually exclusive")
	}
	if o.OffloadLayers < metal.Auto || o.OffloadLayers > 65535 {
		return errors.New("offload-layers must be -1, 0 or 1..65535")
	}
	if o.Parallel > 1 && !o.Batch {
		return errors.New("llama device offload requires parallel=1 or batching")
	}
	return nil
}

func (o CPUOptions) config() backend.Config {
	return backend.Config{
		Backend: o.Backend, Quant: o.Quant, Library: o.Library,
		Devices: o.Devices, Split: o.Split, SplitMode: o.backendSplitMode(), OffloadLayers: o.OffloadLayers, DeviceBudget: o.DeviceBudget,
		TensorOverrides: o.TensorOverrides, KVOnHost: o.KVPlacement == KVPlacementHost,
		Context: o.Context, Parallel: o.Parallel, Batch: o.Batch, BatchTokens: o.BatchTokens, Adapters: o.Adapters,
		PrefixCache: o.PrefixSlots > 0, KVType: o.KVType, Timing: o.timing,
	}
}

// KV placements for CPUOptions.KVPlacement.
const (
	KVPlacementDevice = "device"
	KVPlacementHost   = "host"
)

// backendSplitMode is the split mode handed to the engine. Automatic
// placement resolves "auto" to the partition kind; one left unresolved
// (explicit devices) splits layers.
func (o CPUOptions) backendSplitMode() string {
	if o.SplitMode == placement.SplitAuto {
		return placement.SplitLayer
	}
	return o.SplitMode
}

// normalizeAdapters validates operator-supplied descriptors. Adapter content
// and base-model metadata are checked when the model loads, so a missing or
// mismatched file fails only the requests that name it.
func normalizeAdapters(in []backend.LoRA) ([]backend.LoRA, error) {
	if len(in) == 0 {
		return nil, nil
	}
	out := make([]backend.LoRA, len(in))
	seen := make(map[string]bool, len(in))
	for i, a := range in {
		if !validAdapterName(a.Name) {
			return nil, fmt.Errorf("invalid LoRA adapter name %q", a.Name)
		}
		if seen[a.Name] {
			return nil, fmt.Errorf("duplicate LoRA adapter %q", a.Name)
		}
		seen[a.Name] = true
		if a.Path == "" {
			return nil, fmt.Errorf("LoRA adapter %q requires a path", a.Name)
		}
		digest, err := hex.DecodeString(strings.ToLower(a.SHA256))
		if err != nil || len(digest) != sha256.Size {
			return nil, fmt.Errorf("LoRA adapter %q requires a SHA-256 digest", a.Name)
		}
		a.SHA256 = strings.ToLower(a.SHA256)
		out[i] = a
	}
	return out, nil
}

// validAdapterName keeps names safe for cache-key namespacing and logs.
func validAdapterName(name string) bool {
	if name == "" || len(name) > 64 || strings.TrimSpace(name) != name {
		return false
	}
	for _, r := range name {
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || strings.ContainsRune("._:-", r) {
			continue
		}
		return false
	}
	return true
}

func (o CPUOptions) backendName() string {
	if o.Backend == "" || o.Backend == "auto" {
		if o.Library != "" || o.VDevice != "" {
			return "llama"
		}
		return "cpu"
	}
	return o.Backend
}
