package llama

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ebitengine/purego"
)

// Options configures New.
type Options struct {
	// LibraryPath is the llama.cpp shared library or the directory holding
	// it. A directory resolves to libllama.so on Linux and libllama.dylib on
	// macOS. The path is used as given; no environment variable or system
	// search is applied.
	LibraryPath string
	// Logger receives low-volume diagnostics (library version, backend
	// directory). It may be nil.
	Logger Logger
	// Progress, when non-nil, receives model-load progress from llama.cpp.
	Progress func(Progress)
	// SkipBackendInit loads and binds the library without calling
	// llama_backend_init and ggml_backend_load_all_from_path. Set it when
	// another consumer in the same process already initialized the same
	// native build: backend initialization and plugin
	// loading are process-wide, and repeating them registers duplicate
	// devices. A fresh process must leave it false.
	SkipBackendInit bool
}

// Logger receives diagnostics. The signature matches log.Logger's Printf.
type Logger interface {
	Printf(format string, args ...any)
}

// Progress reports model loading progress in [0, 1].
type Progress struct {
	Fraction float64
}

// Library is one loaded llama.cpp build with its resolved symbol table.
type Library struct {
	path       string
	handle     uintptr
	sym        symbols
	opt        Options
	progressCB uintptr
	closed     atomic.Bool
	mtmdMu     sync.Mutex
	mtmd       *MTMD
}

// Info describes a loaded library without creating model handles.
type Info struct {
	Path            string
	LlamaCPPVersion string
	LibraryVersion  string
	ReportedVersion string
	Symbols         []string
	Devices         []Device
}

// Device is one GGML backend device. Memory is a snapshot taken when the
// Device was enumerated; enumerate again to refresh it. RPC devices report
// zero memory because probing them is a network round trip.
type Device struct {
	Index       int
	Name        string
	Description string
	// Backend is the registered backend name, for example "CUDA", "Metal" or
	// "RPC".
	Backend    string
	Type       DeviceType
	FreeBytes  uint64
	TotalBytes uint64
	// BusID is ggml_backend_dev_props.device_id: the lower-case PCI bus id
	// ("0000:c1:00.0") for PCI devices, empty when the backend does not know
	// it. CUDA and Vulkan report the same id for the same card, which makes
	// it the stable physical identity of a device.
	BusID string

	lib    *Library
	handle backendDevHandle
}

// DeviceType mirrors enum ggml_backend_dev_type.
type DeviceType int32

const (
	DeviceTypeCPU   DeviceType = 0
	DeviceTypeGPU   DeviceType = 1
	DeviceTypeIGPU  DeviceType = 2
	DeviceTypeAccel DeviceType = 3
	DeviceTypeMeta  DeviceType = 4
)

func (t DeviceType) String() string {
	switch t {
	case DeviceTypeCPU:
		return "cpu"
	case DeviceTypeGPU:
		return "gpu"
	case DeviceTypeIGPU:
		return "igpu"
	case DeviceTypeAccel:
		return "accel"
	case DeviceTypeMeta:
		return "meta"
	}
	return fmt.Sprintf("device-type(%d)", int32(t))
}

// New loads and self-checks one llama.cpp build.
//
// The loaded dynamic library stays mapped for the process lifetime; llama.cpp
// has no safe unload while handles exist. Close releases the backend and
// invalidates the Library for further handle creation.
func New(opt Options) (*Library, error) {
	if strings.TrimSpace(opt.LibraryPath) == "" {
		return nil, fmt.Errorf("%w: LibraryPath is required", ErrLoad)
	}
	if err := platformSupported(); err != nil {
		return nil, err
	}
	path, err := resolveLibraryPath(opt.LibraryPath)
	if err != nil {
		return nil, err
	}
	h, err := openLibrary(path)
	if err != nil {
		return nil, fmt.Errorf("%w: %s: %v", ErrLoad, path, err)
	}
	l := &Library{path: path, handle: h, opt: opt}
	missing := l.sym.bind(h)
	if len(missing) > 0 {
		return nil, &MissingSymbolsError{Path: path, Symbols: missing}
	}
	got := strings.TrimSpace(l.sym.llamaVersion())
	if got != LibraryVersion {
		return nil, &VersionMismatchError{Path: path, Expected: LibraryVersion, Got: got}
	}
	if opt.Progress != nil {
		l.progressCB = purego.NewCallback(func(f float32, _ unsafe.Pointer) bool {
			l.opt.Progress(Progress{Fraction: float64(f)})
			return true
		})
	}
	if !opt.SkipBackendInit {
		l.sym.llamaBackendInit()
		l.sym.ggmlBackendLoadAllFromPath(filepath.Dir(path))
	}
	if opt.Logger != nil {
		opt.Logger.Printf("llama: loaded %s (%s, %s)", path, got, LlamaCPPVersion)
	}
	return l, nil
}

func resolveLibraryPath(p string) (string, error) {
	st, err := os.Stat(p)
	if err != nil {
		return "", fmt.Errorf("%w: %s: %v", ErrLoad, p, err)
	}
	if st.IsDir() {
		p = filepath.Join(p, libraryFileName())
		st, err = os.Stat(p)
		if err != nil {
			return "", fmt.Errorf("%w: %s: %v", ErrLoad, p, err)
		}
	}
	if st.IsDir() {
		return "", fmt.Errorf("%w: %s is a directory", ErrLoad, p)
	}
	return filepath.Abs(p)
}

func libraryFileName() string {
	switch runtime.GOOS {
	case "darwin":
		return "libllama.dylib"
	default:
		return "libllama.so"
	}
}

// Check loads a library, runs the self-check and returns its Info. It is the
// standalone entry point for deployment validation.
func Check(opt Options) (Info, error) {
	l, err := New(opt)
	if err != nil {
		return Info{}, err
	}
	defer l.Close()
	return l.Info()
}

// Info returns the library contract and the current device list.
func (l *Library) Info() (Info, error) {
	if err := l.ready(); err != nil {
		return Info{}, err
	}
	devices, err := l.Devices()
	if err != nil {
		return Info{}, err
	}
	return Info{
		Path:            l.path,
		LlamaCPPVersion: LlamaCPPVersion,
		LibraryVersion:  LibraryVersion,
		ReportedVersion: strings.TrimSpace(l.sym.llamaVersion()),
		Symbols:         append([]string(nil), symbolNames...),
		Devices:         devices,
	}, nil
}

// Close releases the process-wide llama backend. Free models and contexts
// first, and do not call Close concurrently with other Library or handle
// calls. Close is idempotent.
func (l *Library) Close() error {
	if l == nil || l.handle == 0 {
		return ErrNotLoaded
	}
	if l.closed.Swap(true) {
		return nil
	}
	l.sym.llamaBackendFree()
	return nil
}

// Path returns the resolved shared library path.
func (l *Library) Path() string { return l.path }

func (l *Library) ready() error {
	if l == nil || l.handle == 0 {
		return ErrNotLoaded
	}
	if l.closed.Load() {
		return ErrClosed
	}
	return nil
}

// Devices enumerates the GGML backend devices registered by this library.
// The returned values carry the native handle ModelParams.Devices needs.
func (l *Library) Devices() ([]Device, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	n := int(l.sym.ggmlBackendDevCount())
	out := make([]Device, 0, n)
	for i := 0; i < n; i++ {
		dev := l.sym.ggmlBackendDevGet(uintptr(i))
		if dev == 0 {
			continue
		}
		var backend string
		if reg := l.sym.ggmlBackendDevBackendReg(dev); reg != 0 {
			backend = l.sym.ggmlBackendRegName(reg)
		}
		// An RPC device's memory query is a synchronous round trip to the
		// server, so enumeration leaves its snapshot empty. Device.Memory
		// still probes on request.
		var free, total uintptr
		var busID string
		if !strings.EqualFold(backend, "RPC") {
			l.sym.ggmlBackendDevMemory(dev, &free, &total)
			var props ggmlBackendDevProps
			l.sym.ggmlBackendDevGetProps(dev, &props)
			busID = strings.ToLower(strings.TrimSpace(goCString(props.deviceId)))
		}
		out = append(out, Device{
			Index:       i,
			Name:        l.sym.ggmlBackendDevName(dev),
			Description: l.sym.ggmlBackendDevDescription(dev),
			Backend:     backend,
			Type:        DeviceType(l.sym.ggmlBackendDevType(dev)),
			FreeBytes:   uint64(free),
			TotalBytes:  uint64(total),
			BusID:       busID,
			lib:         l,
			handle:      dev,
		})
	}
	return out, nil
}

// Memory refreshes the device's free and total bytes. It is a driver
// snapshot, not an allocation trace.
func (d Device) Memory() (free, total uint64, err error) {
	if d.lib == nil || d.handle == 0 {
		return 0, 0, fmt.Errorf("%w: device %q has no native handle", ErrNotLoaded, d.Name)
	}
	if err := d.lib.ready(); err != nil {
		return 0, 0, err
	}
	var f, t uintptr
	d.lib.sym.ggmlBackendDevMemory(d.handle, &f, &t)
	return uint64(f), uint64(t), nil
}

// ModelParams controls model loading. Obtain it from DefaultModelParams so the
// library defaults for fields this package does not expose are preserved.
// The zero value also works and uses the library defaults.
type ModelParams struct {
	NGpuLayers int32
	// MainGPU is the device index, within Devices, that holds the whole model
	// when SplitMode is SplitModeNone.
	MainGPU   int32
	SplitMode SplitMode
	// LoadMode selects mmap, mlock, both, direct I/O or the library default.
	LoadMode LoadMode
	// Devices restricts offloading to these devices, in order. A nil or empty
	// list keeps llama.cpp's default (every visible device). Entries must come
	// from this Library's Devices; LoadModel rejects values from another
	// Library or ones without a native handle.
	Devices []Device
	// TensorSplit gives the relative proportion of the model to offload to
	// each device in Devices, in the same order. A nil slice lets llama.cpp
	// divide evenly. LoadModel validates the values and pads the native array
	// to llama_max_devices() for the duration of the load.
	TensorSplit []float32
	// TensorOverrides place the weights whose GGUF tensor names match a
	// pattern in a device's buffer, first match wins (llama.cpp's -ot and
	// --cpu-moe). Pattern is a std::regex (ECMAScript) searched in the
	// tensor name. Device must come from this Library's Devices; a CPU
	// device keeps the tensors in host memory. LoadModel builds the
	// NULL-terminated native array and keeps it alive for the load only:
	// llama.cpp reads the overrides while creating tensors.
	TensorOverrides []TensorOverride
	VocabOnly       bool
	CheckTensors    bool

	raw         modelParams
	initialized bool
}

// TensorOverride is one tensor_buft_overrides entry.
type TensorOverride struct {
	Pattern string
	Device  Device
}

// ContextParams controls context creation. Obtain it from
// DefaultContextParams; the zero value uses library defaults.
type ContextParams struct {
	NCtx          uint32
	NBatch        uint32
	NUbatch       uint32
	NSeqMax       uint32
	NThreads      int32
	NThreadsBatch int32
	FlashAttnType FlashAttnType
	PoolingType   PoolingType
	Embeddings    bool
	OffloadKQV    bool
	OpOffload     bool
	NoPerf        bool
	SWAFull       bool
	KVUnified     bool
	// TypeK and TypeV select the KV cache storage type. GgmlTypeF16 is the
	// llama.cpp default; a quantized V cache requires flash attention. Start
	// from DefaultContextParams to select a type: a zero-value ContextParams
	// keeps the library default.
	TypeK GgmlType
	TypeV GgmlType

	raw         contextParams
	initialized bool
}

// DefaultModelParams returns llama.cpp's defaults with the exposed fields
// populated.
func (l *Library) DefaultModelParams() (ModelParams, error) {
	if err := l.ready(); err != nil {
		return ModelParams{}, err
	}
	raw := l.sym.llamaModelDefaultParams()
	return ModelParams{
		NGpuLayers:   raw.nGpuLayers,
		MainGPU:      raw.mainGpu,
		SplitMode:    raw.splitMode,
		LoadMode:     raw.loadMode,
		VocabOnly:    raw.vocabOnly,
		CheckTensors: raw.checkTensors,
		raw:          raw,
		initialized:  true,
	}, nil
}

func (p ModelParams) native(l *Library) modelParams {
	raw := p.raw
	if !p.initialized {
		raw = l.sym.llamaModelDefaultParams()
	}
	apply := func(cond bool) bool { return p.initialized || cond }
	if apply(p.NGpuLayers != 0) {
		raw.nGpuLayers = p.NGpuLayers
	}
	if apply(p.MainGPU != 0) {
		raw.mainGpu = p.MainGPU
	}
	if apply(p.SplitMode != 0) {
		raw.splitMode = p.SplitMode
	}
	if apply(p.LoadMode != 0) {
		raw.loadMode = p.LoadMode
	}
	if apply(p.VocabOnly) {
		raw.vocabOnly = p.VocabOnly
	}
	if apply(p.CheckTensors) {
		raw.checkTensors = p.CheckTensors
	}
	if l.progressCB != 0 {
		raw.progressCallback = l.progressCB
		raw.progressCallbackUserData = nil
	}
	return raw
}

// DefaultContextParams returns llama.cpp's defaults with the exposed fields
// populated.
func (l *Library) DefaultContextParams() (ContextParams, error) {
	if err := l.ready(); err != nil {
		return ContextParams{}, err
	}
	raw := l.sym.llamaContextDefaultParams()
	return ContextParams{
		NCtx:          raw.nCtx,
		NBatch:        raw.nBatch,
		NUbatch:       raw.nUbatch,
		NSeqMax:       raw.nSeqMax,
		NThreads:      raw.nThreads,
		NThreadsBatch: raw.nThreadsBatch,
		FlashAttnType: raw.flashAttnType,
		PoolingType:   raw.poolingType,
		Embeddings:    raw.embeddings,
		OffloadKQV:    raw.offloadKqv,
		OpOffload:     raw.opOffload,
		NoPerf:        raw.noPerf,
		SWAFull:       raw.swaFull,
		KVUnified:     raw.kvUnified,
		TypeK:         raw.typeK,
		TypeV:         raw.typeV,
		raw:           raw,
		initialized:   true,
	}, nil
}

func (p ContextParams) native(l *Library) contextParams {
	raw := p.raw
	if !p.initialized {
		raw = l.sym.llamaContextDefaultParams()
	}
	apply := func(cond bool) bool { return p.initialized || cond }
	if apply(p.NCtx != 0) {
		raw.nCtx = p.NCtx
	}
	if apply(p.NBatch != 0) {
		raw.nBatch = p.NBatch
	}
	if apply(p.NUbatch != 0) {
		raw.nUbatch = p.NUbatch
	}
	if apply(p.NSeqMax != 0) {
		raw.nSeqMax = p.NSeqMax
	}
	if apply(p.NThreads != 0) {
		raw.nThreads = p.NThreads
	}
	if apply(p.NThreadsBatch != 0) {
		raw.nThreadsBatch = p.NThreadsBatch
	}
	if apply(p.FlashAttnType != 0) {
		raw.flashAttnType = p.FlashAttnType
	}
	if apply(p.PoolingType != 0) {
		raw.poolingType = p.PoolingType
	}
	if apply(p.Embeddings) {
		raw.embeddings = p.Embeddings
	}
	if apply(p.OffloadKQV) {
		raw.offloadKqv = p.OffloadKQV
	}
	if apply(p.OpOffload) {
		raw.opOffload = p.OpOffload
	}
	if apply(p.NoPerf) {
		raw.noPerf = p.NoPerf
	}
	if apply(p.SWAFull) {
		raw.swaFull = p.SWAFull
	}
	if apply(p.KVUnified) {
		raw.kvUnified = p.KVUnified
	}
	if apply(p.TypeK != 0) {
		raw.typeK = p.TypeK
	}
	if apply(p.TypeV != 0) {
		raw.typeV = p.TypeV
	}
	return raw
}

// Model is a loaded GGUF model. It owns a reference on the Library's symbols,
// not on the Library object; the dynamic library is never unloaded.
type Model struct {
	lib    *Library
	h      modelHandle
	vocab  vocabHandle
	nVocab int
	refs   int
	freed  bool
}

// LoadModel loads a GGUF model.
func (l *Library) LoadModel(path string, params ModelParams) (*Model, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	raw := params.native(l)
	// The native call reads these arrays during loading, and purego does not
	// keep a Go pointer alive across the FFI transition. Pin them for the
	// duration of the call.
	var pin runtime.Pinner
	defer pin.Unpin()
	if len(params.Devices) > 0 {
		list := make([]backendDevHandle, len(params.Devices)+1) // NULL-terminated
		for i, d := range params.Devices {
			if d.lib != l || d.handle == 0 {
				return nil, fmt.Errorf("%w: device %d (%q) did not come from this Library's Devices()", ErrBadParam, i, d.Name)
			}
			list[i] = d.handle
		}
		pin.Pin(&list[0])
		raw.devices = &list[0]
	}
	if len(params.TensorSplit) > 0 {
		slots := int(l.sym.llamaMaxDevices())
		if slots <= 0 {
			return nil, fmt.Errorf("%w: library reports no device slots for a tensor split", ErrBadParam)
		}
		if len(params.TensorSplit) > slots {
			return nil, fmt.Errorf("%w: tensor split has %d entries, the library supports %d", ErrBadParam, len(params.TensorSplit), slots)
		}
		split := make([]float32, slots)
		positive := false
		for i, v := range params.TensorSplit {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 {
				return nil, fmt.Errorf("%w: tensor split entry %d is %v", ErrBadParam, i, v)
			}
			positive = positive || v > 0
			split[i] = v
		}
		if !positive {
			return nil, fmt.Errorf("%w: tensor split has no positive entry", ErrBadParam)
		}
		pin.Pin(&split[0])
		raw.tensorSplit = &split[0]
	}
	if len(params.TensorOverrides) > 0 {
		limit := int(l.sym.llamaMaxTensorBuftOverrides())
		if len(params.TensorOverrides) > limit {
			return nil, fmt.Errorf("%w: %d tensor overrides, the library supports %d", ErrBadParam, len(params.TensorOverrides), limit)
		}
		list := make([]modelTensorBuftOverride, len(params.TensorOverrides)+1) // NULL-terminated
		for i, o := range params.TensorOverrides {
			if o.Pattern == "" || strings.IndexByte(o.Pattern, 0) >= 0 {
				return nil, fmt.Errorf("%w: tensor override %d has an empty pattern or a NUL byte", ErrBadParam, i)
			}
			if o.Device.lib != l || o.Device.handle == 0 {
				return nil, fmt.Errorf("%w: tensor override %d device %q did not come from this Library's Devices()", ErrBadParam, i, o.Device.Name)
			}
			buft := l.sym.ggmlBackendDevBufferType(o.Device.handle)
			if buft == 0 {
				return nil, fmt.Errorf("%w: device %q has no buffer type", ErrBadParam, o.Device.Name)
			}
			pattern := append([]byte(o.Pattern), 0)
			pin.Pin(&pattern[0])
			list[i] = modelTensorBuftOverride{pattern: &pattern[0], buft: buft}
		}
		pin.Pin(&list[0])
		raw.tensorBuftOverrides = &list[0]
	}
	h := l.sym.llamaModelLoadFromFile(path, raw)
	if h == 0 {
		return nil, fmt.Errorf("%w: %s", ErrModelLoad, path)
	}
	vocab := l.sym.llamaModelGetVocab(h)
	if vocab == 0 {
		l.sym.llamaModelFree(h)
		return nil, fmt.Errorf("%w: %s: model has no vocabulary", ErrModelLoad, path)
	}
	return &Model{lib: l, h: h, vocab: vocab, nVocab: int(l.sym.llamaVocabNTokens(vocab)), refs: 1}, nil
}

// Free releases the model's own reference. A live Context keeps the native
// model alive until that context is freed, even if Free runs first. Free is
// idempotent.
func (m *Model) Free() error {
	if m == nil {
		return ErrClosed
	}
	if m.freed {
		return nil
	}
	if m.h == 0 {
		return ErrClosed
	}
	m.freed = true
	m.release()
	return nil
}

func (m *Model) release() {
	if m.refs > 0 {
		m.refs--
	}
	if m.freed && m.refs == 0 && m.h != 0 {
		m.lib.sym.llamaModelFree(m.h)
		m.h = 0
		m.vocab = 0
	}
}

func (m *Model) usable() error {
	if m == nil || m.h == 0 || m.freed {
		return ErrClosed
	}
	return nil
}

// VocabSize returns the number of tokens in the model vocabulary.
func (m *Model) VocabSize() (int, error) {
	if err := m.usable(); err != nil {
		return 0, err
	}
	return m.nVocab, nil
}

// IsEOG reports whether token is an end-of-generation token in the model
// vocabulary. Ids outside the vocabulary are not EOG.
func (m *Model) IsEOG(token int32) (bool, error) {
	if err := m.usable(); err != nil {
		return false, err
	}
	if token < 0 || int(token) >= m.nVocab {
		return false, nil
	}
	return m.lib.sym.llamaVocabIsEog(m.vocab, token), nil
}

// NEmbdOut returns the width of the output embeddings. A pooled decoder
// checkpoint may report a width different from the GGUF embedding_length.
func (m *Model) NEmbdOut() (int, error) {
	if err := m.usable(); err != nil {
		return 0, err
	}
	n := int(m.lib.sym.llamaModelNEmbdOut(m.h))
	if n <= 0 {
		return 0, fmt.Errorf("%w: model reports output width %d", ErrBadParam, n)
	}
	return n, nil
}

// Adapter is a LoRA adapter loaded for one Model. The native adapter is valid
// until the model is freed, so an Adapter keeps the model alive; Free it
// before the model when possible.
type Adapter struct {
	lib   *Library
	h     adapterLoraHandle
	model *Model
	freed bool
}

// LoadAdapter loads a LoRA adapter GGUF for model.
func (l *Library) LoadAdapter(m *Model, path string) (*Adapter, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	if err := m.usable(); err != nil {
		return nil, err
	}
	if m.lib != l {
		return nil, fmt.Errorf("%w: model belongs to another library", ErrBadParam)
	}
	h := l.sym.llamaAdapterLoraInit(m.h, path)
	if h == 0 {
		return nil, fmt.Errorf("%w: %s", ErrModelLoad, path)
	}
	m.refs++
	return &Adapter{lib: l, h: h, model: m}, nil
}

// Free releases the adapter and drops its reference on the model. Free is
// idempotent.
func (a *Adapter) Free() error {
	if a == nil {
		return ErrClosed
	}
	if a.freed {
		return nil
	}
	if a.h == 0 {
		return ErrClosed
	}
	a.lib.sym.llamaAdapterLoraFree(a.h)
	a.h = 0
	a.freed = true
	a.model.release()
	return nil
}

func (a *Adapter) usable() error {
	if a == nil || a.h == 0 || a.freed {
		return ErrClosed
	}
	return nil
}

// adapterMeta reads one GGUF metadata string. The C call returns the length
// snprintf would write; a negative value means the key or index is absent.
func adapterMeta(read func(buf *byte, size uintptr) int32) (string, error) {
	n := read(nil, 0)
	if n < 0 {
		return "", fmt.Errorf("%w: adapter metadata entry not found", ErrBadParam)
	}
	buf := make([]byte, int(n)+1)
	if got := read(&buf[0], uintptr(len(buf))); got < 0 {
		return "", fmt.Errorf("%w: adapter metadata could not be read", ErrBadParam)
	}
	return string(buf[:n]), nil
}

// MetaCount returns the number of GGUF key/value pairs in the adapter.
func (a *Adapter) MetaCount() (int, error) {
	if err := a.usable(); err != nil {
		return 0, err
	}
	n := int(a.lib.sym.llamaAdapterMetaCount(a.h))
	if n < 0 {
		return 0, fmt.Errorf("%w: adapter metadata count %d", ErrBadParam, n)
	}
	return n, nil
}

// MetaKey returns the metadata key at index i.
func (a *Adapter) MetaKey(i int) (string, error) {
	if err := a.usable(); err != nil {
		return "", err
	}
	return adapterMeta(func(buf *byte, size uintptr) int32 {
		return a.lib.sym.llamaAdapterMetaKeyByIndex(a.h, int32(i), buf, size)
	})
}

// MetaValue returns the metadata value stored under key.
func (a *Adapter) MetaValue(key string) (string, error) {
	if err := a.usable(); err != nil {
		return "", err
	}
	return adapterMeta(func(buf *byte, size uintptr) int32 {
		return a.lib.sym.llamaAdapterMetaValStr(a.h, key, buf, size)
	})
}

// MetaValueAt returns the metadata value at index i.
func (a *Adapter) MetaValueAt(i int) (string, error) {
	if err := a.usable(); err != nil {
		return "", err
	}
	return adapterMeta(func(buf *byte, size uintptr) int32 {
		return a.lib.sym.llamaAdapterMetaValStrByIndex(a.h, int32(i), buf, size)
	})
}

// NewGrammarSampler creates a sampler that masks logits to a GBNF grammar.
// Apply it to the candidate logits and Accept the chosen token; see
// llama.cpp's grammar documentation for the root symbol.
func (m *Model) NewGrammarSampler(grammar, root string) (*Sampler, error) {
	if err := m.usable(); err != nil {
		return nil, err
	}
	h := m.lib.sym.llamaSamplerInitGrammar(m.vocab, grammar, root)
	if h == 0 {
		return nil, fmt.Errorf("%w: grammar sampler init failed", ErrBadParam)
	}
	return &Sampler{lib: m.lib, h: h}, nil
}

// NewGrammarSamplerLazy creates a grammar sampler that leaves decoding
// untouched until one of the trigger patterns appears in the generated text.
// The pattern strings are retained for the sampler's lifetime.
func (m *Model) NewGrammarSamplerLazy(grammar, root string, patterns []string) (*Sampler, error) {
	if err := m.usable(); err != nil {
		return nil, err
	}
	keep := make([][]byte, len(patterns))
	ptrs := make([]*byte, len(patterns))
	for i, pattern := range patterns {
		keep[i] = append([]byte(pattern), 0)
		ptrs[i] = &keep[i][0]
	}
	var ptr **byte
	if len(ptrs) > 0 {
		ptr = &ptrs[0]
	}
	h := m.lib.sym.llamaSamplerInitGrammarLazyPatterns(m.vocab, grammar, root, ptr, uintptr(len(ptrs)), nil, 0)
	runtime.KeepAlive(ptrs)
	if h == 0 {
		return nil, fmt.Errorf("%w: lazy grammar sampler init failed", ErrBadParam)
	}
	return &Sampler{lib: m.lib, h: h, keep: keep}, nil
}

// Tokenize encodes text with the model vocabulary.
func (m *Model) Tokenize(text string, addSpecial, parseSpecial bool) ([]int32, error) {
	if err := m.usable(); err != nil {
		return nil, err
	}
	buf := make([]int32, 64)
	for {
		n := m.lib.sym.llamaTokenize(m.vocab, text, int32(len(text)), &buf[0], int32(len(buf)), addSpecial, parseSpecial)
		if n >= 0 {
			return buf[:n], nil
		}
		need := int(-n)
		if need <= len(buf) {
			need = len(buf) * 2
		}
		buf = make([]int32, need)
	}
}

// TokenToPiece renders one token as text. special controls whether special
// tokens are rendered literally.
func (m *Model) TokenToPiece(token int32, special bool) (string, error) {
	if err := m.usable(); err != nil {
		return "", err
	}
	buf := make([]byte, 256)
	for {
		n := m.lib.sym.llamaTokenToPiece(m.vocab, token, &buf[0], int32(len(buf)), 0, special)
		if n >= 0 {
			return string(buf[:n]), nil
		}
		need := int(-n)
		if need <= len(buf) {
			need = len(buf) * 2
		}
		buf = make([]byte, need)
	}
}

// Context is one llama.cpp inference context.
type Context struct {
	lib        *Library
	h          contextHandle
	model      *Model
	embeddings bool
	freed      bool
}

// NewContext creates a context for a loaded model.
func (l *Library) NewContext(m *Model, params ContextParams) (*Context, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	if err := m.usable(); err != nil {
		return nil, err
	}
	if m.lib != l {
		return nil, fmt.Errorf("%w: model belongs to another library", ErrBadParam)
	}
	h := l.sym.llamaInitFromModel(m.h, params.native(l))
	if h == 0 {
		return nil, fmt.Errorf("%w: init context", ErrBadParam)
	}
	m.refs++
	return &Context{lib: l, h: h, model: m, embeddings: params.Embeddings}, nil
}

// Free releases the context and drops its reference on the model.
func (c *Context) Free() error {
	if c == nil {
		return ErrClosed
	}
	if c.freed {
		return nil
	}
	if c.h == 0 {
		return ErrClosed
	}
	c.lib.sym.llamaFree(c.h)
	c.h = 0
	c.freed = true
	c.model.release()
	return nil
}

func (c *Context) usable() error {
	if c == nil || c.h == 0 || c.freed {
		return ErrClosed
	}
	return nil
}

// VocabSize returns the number of tokens in the model vocabulary.
func (c *Context) VocabSize() int {
	if c == nil || c.model == nil || c.freed {
		return 0
	}
	return c.model.nVocab
}

// NSeqMax returns the number of sequences the context can actually hold.
func (c *Context) NSeqMax() uint32 {
	if c == nil || c.h == 0 || c.freed {
		return 0
	}
	return c.lib.sym.llamaNSeqMax(c.h)
}

// NCtxSeq returns the context positions available per sequence. llama.cpp may
// reduce it below the requested NCtx when device memory cannot hold the full
// cache, so callers that depend on a per-sequence window should check it.
func (c *Context) NCtxSeq() uint32 {
	if c == nil || c.h == 0 || c.freed {
		return 0
	}
	return c.lib.sym.llamaNCtxSeq(c.h)
}

// PoolingType reports how the context pools embeddings by sequence. It is
// llama.cpp's effective type for this context, which may differ from what the
// caller requested; an embeddings loader compares it with the checkpoint's
// declared pooling before reading vectors.
func (c *Context) PoolingType() PoolingType {
	if c == nil || c.h == 0 || c.freed {
		return PoolingTypeUnspecified
	}
	return c.lib.sym.llamaPoolingType(c.h)
}

// Memory returns the context's KV memory. The Memory is owned by the context;
// it must not be used after Context.Free.
func (c *Context) Memory() (*Memory, error) {
	if err := c.usable(); err != nil {
		return nil, err
	}
	h := c.lib.sym.llamaGetMemory(c.h)
	if h == 0 {
		return nil, fmt.Errorf("%w: context has no memory", ErrBadParam)
	}
	return &Memory{lib: c.lib, h: h, ctx: c}, nil
}

// StateSeqSize returns the number of bytes StateSeqGetData needs for seq.
// It is 0 when the sequence has nothing to save.
func (c *Context) StateSeqSize(seq int32) (int, error) {
	if err := c.usable(); err != nil {
		return 0, err
	}
	return int(c.lib.sym.llamaStateSeqGetSize(c.h, seq)), nil
}

// StateSeqGetData copies the KV state of seq into dst and returns the number
// of bytes written. dst must hold at least StateSeqSize(seq) bytes; a short
// result means the context changed size or the state was truncated.
func (c *Context) StateSeqGetData(seq int32, dst []byte) (int, error) {
	if err := c.usable(); err != nil {
		return 0, err
	}
	if len(dst) == 0 {
		return 0, fmt.Errorf("%w: empty state buffer", ErrBadParam)
	}
	n := c.lib.sym.llamaStateSeqGetData(c.h, &dst[0], uintptr(len(dst)), seq)
	runtime.KeepAlive(dst)
	return int(n), nil
}

// StateSeqSetData restores a state produced by StateSeqGetData into seq and
// returns the number of bytes read. Zero means llama.cpp rejected the payload;
// the caller must clear the sequence before running cold.
func (c *Context) StateSeqSetData(seq int32, src []byte) (int, error) {
	if err := c.usable(); err != nil {
		return 0, err
	}
	if len(src) == 0 {
		return 0, fmt.Errorf("%w: empty state payload", ErrBadParam)
	}
	n := c.lib.sym.llamaStateSeqSetData(c.h, &src[0], uintptr(len(src)), seq)
	runtime.KeepAlive(src)
	return int(n), nil
}

// Memory provides KV sequence operations.
type Memory struct {
	lib *Library
	h   memoryHandle
	ctx *Context
}

// SeqRm removes the tokens of seq in [p0, p1). A negative p0 means 0 and a
// negative p1 means infinity.
func (m *Memory) SeqRm(seq, p0, p1 int32) (bool, error) {
	if m == nil || m.ctx == nil {
		return false, ErrClosed
	}
	if err := m.ctx.usable(); err != nil {
		return false, err
	}
	return m.lib.sym.llamaMemorySeqRm(m.h, seq, p0, p1), nil
}

// SeqCp copies the tokens of src in [p0, p1) to dst.
func (m *Memory) SeqCp(src, dst, p0, p1 int32) error {
	if m == nil || m.ctx == nil {
		return ErrClosed
	}
	if err := m.ctx.usable(); err != nil {
		return err
	}
	m.lib.sym.llamaMemorySeqCp(m.h, src, dst, p0, p1)
	return nil
}

// Clear drops the memory contents. data also clears the underlying buffers;
// pass true when reusing the context for an unrelated prompt so no stale KV
// survives the reset.
func (m *Memory) Clear(data bool) error {
	if m == nil || m.ctx == nil {
		return ErrClosed
	}
	if err := m.ctx.usable(); err != nil {
		return err
	}
	m.lib.sym.llamaMemoryClear(m.h, data)
	return nil
}

// SeqPosMax returns the largest position present in seq, or -1 when the
// sequence is empty. A restored state is checked against it before its token
// history is trusted.
func (m *Memory) SeqPosMax(seq int32) (int32, error) {
	if m == nil || m.ctx == nil {
		return 0, ErrClosed
	}
	if err := m.ctx.usable(); err != nil {
		return 0, err
	}
	return m.lib.sym.llamaMemorySeqPosMax(m.h, seq), nil
}

// Batch is a reusable token batch allocated by llama_batch_init.
type Batch struct {
	lib   *Library
	b     batch
	cap   int
	freed bool
}

// NewBatch allocates a batch for at most nTokens entries with one sequence id
// per entry.
func (l *Library) NewBatch(nTokens int) (*Batch, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	if nTokens <= 0 || nTokens > math.MaxInt32 {
		return nil, fmt.Errorf("%w: batch size must be positive and fit int32", ErrBadParam)
	}
	b := l.sym.llamaBatchInit(int32(nTokens), 0, 1)
	if b.token == nil || b.pos == nil || b.nSeqId == nil || b.seqId == nil || b.logits == nil {
		return nil, fmt.Errorf("%w: llama_batch_init returned an empty batch", ErrBadParam)
	}
	// llama_batch_init leaves the members uninitialized.
	b.nTokens = 0
	return &Batch{lib: l, b: b, cap: nTokens}, nil
}

// Add appends one token. pos is the KV position and seq the sequence id.
// logits requests an output row for this entry.
func (b *Batch) Add(token, pos, seq int32, logits bool) error {
	if b == nil || b.freed || b.lib == nil || b.b.token == nil {
		return ErrClosed
	}
	if seq < 0 {
		return fmt.Errorf("%w: negative sequence id", ErrBadParam)
	}
	i := int(b.b.nTokens)
	if i >= b.cap {
		return fmt.Errorf("%w: batch is full (%d)", ErrBadParam, b.cap)
	}
	unsafe.Slice(b.b.token, b.cap)[i] = token
	unsafe.Slice(b.b.pos, b.cap)[i] = pos
	unsafe.Slice(b.b.nSeqId, b.cap)[i] = 1
	seqIDs := unsafe.Slice(b.b.seqId, b.cap)
	*(*int32)(unsafe.Pointer(seqIDs[i])) = seq
	var flag int8
	if logits {
		flag = 1
	}
	unsafe.Slice(b.b.logits, b.cap)[i] = flag
	b.b.nTokens++
	return nil
}

// Clear drops every entry without freeing the allocation.
func (b *Batch) Clear() error {
	if b == nil || b.freed || b.lib == nil {
		return ErrClosed
	}
	b.b.nTokens = 0
	return nil
}

// Len returns the number of entries added since NewBatch or Clear.
func (b *Batch) Len() int {
	if b == nil || b.freed {
		return 0
	}
	return int(b.b.nTokens)
}

// Free releases the batch. It is idempotent.
func (b *Batch) Free() error {
	if b == nil {
		return ErrClosed
	}
	if b.freed {
		return nil
	}
	if b.lib == nil {
		return ErrClosed
	}
	b.lib.sym.llamaBatchFree(b.b)
	b.b = batch{}
	b.freed = true
	return nil
}

// Decode processes a batch and returns llama_decode's status. A non-zero
// status is an error; callers can read it with errors.As on *DecodeError.
func (c *Context) Decode(b *Batch) error {
	if err := c.usable(); err != nil {
		return err
	}
	if b == nil || b.freed {
		return ErrClosed
	}
	if b.lib != c.lib {
		return fmt.Errorf("%w: batch belongs to another library", ErrBadParam)
	}
	if code := c.lib.sym.llamaDecode(c.h, b.b); code != 0 {
		return &DecodeError{Code: code}
	}
	return nil
}

// DecodeError reports a non-zero llama_decode status.
type DecodeError struct {
	Code int32
}

func (e *DecodeError) Error() string {
	return fmt.Sprintf("llama: decode failed with status %d", e.Code)
}

// EncodeError reports a non-zero llama_encode status.
type EncodeError struct {
	Code int32
}

func (e *EncodeError) Error() string {
	return fmt.Sprintf("llama: encode failed with status %d", e.Code)
}

// Encode processes a batch with the encoder of an encoder-decoder model. It
// returns llama_encode's status; a non-zero status is an error.
func (c *Context) Encode(b *Batch) error {
	if err := c.usable(); err != nil {
		return err
	}
	if b == nil || b.freed {
		return ErrClosed
	}
	if b.lib != c.lib {
		return fmt.Errorf("%w: batch belongs to another library", ErrBadParam)
	}
	if code := c.lib.sym.llamaEncode(c.h, b.b); code != 0 {
		return &EncodeError{Code: code}
	}
	return nil
}

// SetAdapters applies LoRA adapters to the context. adapters and scales must
// have the same length; an empty list clears the current adapters.
func (c *Context) SetAdapters(adapters []*Adapter, scales []float32) error {
	if err := c.usable(); err != nil {
		return err
	}
	if len(adapters) != len(scales) {
		return fmt.Errorf("%w: %d adapters for %d scales", ErrBadParam, len(adapters), len(scales))
	}
	handles := make([]adapterLoraHandle, len(adapters))
	for i, a := range adapters {
		if err := a.usable(); err != nil {
			return err
		}
		if a.lib != c.lib {
			return fmt.Errorf("%w: adapter belongs to another library", ErrBadParam)
		}
		if a.model != c.model {
			return fmt.Errorf("%w: adapter belongs to another model", ErrBadParam)
		}
		handles[i] = a.h
	}
	var hp *adapterLoraHandle
	var sp *float32
	if len(handles) > 0 {
		hp = &handles[0]
		sp = &scales[0]
	}
	code := c.lib.sym.llamaSetAdaptersLora(c.h, hp, uintptr(len(handles)), sp)
	runtime.KeepAlive(handles)
	runtime.KeepAlive(scales)
	if code != 0 {
		return fmt.Errorf("%w: llama_set_adapters_lora returned %d", ErrBadParam, code)
	}
	return nil
}

// Logits returns a copy of the nVocab logits of output row i. i == -1 selects
// the last output row.
func (c *Context) Logits(i int) ([]float32, error) {
	if err := c.usable(); err != nil {
		return nil, err
	}
	p := c.lib.sym.llamaGetLogitsIth(c.h, int32(i))
	if p == nil {
		return nil, fmt.Errorf("%w: no logits for row %d", ErrBadParam, i)
	}
	out := make([]float32, c.model.nVocab)
	copy(out, unsafe.Slice(p, len(out)))
	return out, nil
}

// EmbeddingsSeq returns a copy of the pooled embedding of seq. nEmbd is the
// width reported by Model.NEmbdOut. The call fails when pooling is disabled,
// because llama.cpp then stores no per-sequence vector.
func (c *Context) EmbeddingsSeq(seq int32, nEmbd int) ([]float32, error) {
	if err := c.usable(); err != nil {
		return nil, err
	}
	if nEmbd <= 0 {
		return nil, fmt.Errorf("%w: embedding width must be positive", ErrBadParam)
	}
	p := c.lib.sym.llamaGetEmbeddingsSeq(c.h, seq)
	if p == nil {
		return nil, fmt.Errorf("%w: no pooled embedding for sequence %d", ErrBadParam, seq)
	}
	out := make([]float32, nEmbd)
	copy(out, unsafe.Slice(p, nEmbd))
	return out, nil
}

// Embeddings returns a copy of the output-token embeddings produced by the last
// evaluation, nOutputs rows of nEmbd floats.
func (c *Context) Embeddings(nOutputs, nEmbd int) ([]float32, error) {
	if err := c.usable(); err != nil {
		return nil, err
	}
	if nOutputs <= 0 || nEmbd <= 0 {
		return nil, fmt.Errorf("%w: embedding shape must be positive", ErrBadParam)
	}
	if nOutputs > math.MaxInt/nEmbd {
		return nil, fmt.Errorf("%w: embedding shape overflows", ErrBadParam)
	}
	p := c.lib.sym.llamaGetEmbeddings(c.h)
	if p == nil {
		return nil, fmt.Errorf("%w: no token embeddings available", ErrBadParam)
	}
	out := make([]float32, nOutputs*nEmbd)
	copy(out, unsafe.Slice(p, len(out)))
	return out, nil
}

// Sampler is a llama.cpp sampler or sampler chain.
type Sampler struct {
	lib   *Library
	h     samplerHandle
	chain bool
	freed bool
	moved bool
	// keep retains C strings a lazy grammar sampler may reference.
	keep [][]byte
}

// TokenData is one candidate token and its logit, the shape sampler masking
// operates on.
type TokenData struct {
	ID    int32
	Logit float32
	P     float32
}

// NewSamplerChain creates an empty chain with default parameters.
func (l *Library) NewSamplerChain() (*Sampler, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	h := l.sym.llamaSamplerChainInit(l.sym.llamaSamplerChainDefaultParams())
	if h == 0 {
		return nil, fmt.Errorf("%w: sampler chain init failed", ErrBadParam)
	}
	return &Sampler{lib: l, h: h, chain: true}, nil
}

// NewGreedySampler creates a greedy sampler.
func (l *Library) NewGreedySampler() (*Sampler, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	h := l.sym.llamaSamplerInitGreedy()
	if h == 0 {
		return nil, fmt.Errorf("%w: greedy sampler init failed", ErrBadParam)
	}
	return &Sampler{lib: l, h: h}, nil
}

// Add appends child to the chain. The chain takes ownership of child; do not
// Free it separately. Add rejects samplers that are not chains and a chain
// added to itself, which would corrupt native state.
func (s *Sampler) Add(child *Sampler) error {
	if s == nil || s.freed || s.moved || s.lib == nil || !s.chain {
		return fmt.Errorf("%w: sampler is not a sampler chain", ErrBadParam)
	}
	if child == nil || child.freed || child.moved || child.lib == nil {
		return ErrClosed
	}
	if child == s {
		return fmt.Errorf("%w: cannot add a chain to itself", ErrBadParam)
	}
	if child.lib != s.lib {
		return fmt.Errorf("%w: sampler belongs to another library", ErrBadParam)
	}
	s.lib.sym.llamaSamplerChainAdd(s.h, child.h)
	child.moved = true
	return nil
}

// Sample chooses a token from the context's output row idx (-1 = last).
// llama_sampler_sample applies llama_sampler_accept internally, so callers do
// not need to call Accept after Sample.
func (c *Context) Sample(s *Sampler, idx int) (int32, error) {
	if err := c.usable(); err != nil {
		return 0, err
	}
	if s == nil || s.freed || s.moved || s.lib == nil {
		return 0, ErrClosed
	}
	if s.lib != c.lib {
		return 0, fmt.Errorf("%w: sampler belongs to another library", ErrBadParam)
	}
	return c.lib.sym.llamaSamplerSample(s.h, c.h, int32(idx)), nil
}

// Accept updates the sampler state with a token. It is only needed when the
// token did not come from Sample, which accepts internally.
func (s *Sampler) Accept(token int32) error {
	if s == nil || s.freed || s.moved || s.lib == nil {
		return ErrClosed
	}
	s.lib.sym.llamaSamplerAccept(s.h, token)
	return nil
}

// Apply runs the sampler over candidate tokens. It supports samplers that only
// mask logits (for example a grammar): the result is copied back into data, and
// a sampler that reorders or shrinks the candidates returns ErrBadParam. A
// sampler chain samples internally, so use Apply only with a standalone
// sampler whose result is then handed to another sampler.
func (s *Sampler) Apply(data []TokenData) error {
	if s == nil || s.freed || s.moved || s.lib == nil {
		return ErrClosed
	}
	if s.chain {
		return fmt.Errorf("%w: Apply needs a standalone sampler, not a chain", ErrBadParam)
	}
	if len(data) == 0 {
		return fmt.Errorf("%w: empty token data", ErrBadParam)
	}
	native := make([]tokenData, len(data))
	for i, d := range data {
		native[i] = tokenData{id: d.ID, logit: d.Logit, p: d.P}
	}
	arr := tokenDataArray{data: &native[0], size: uintptr(len(native)), selected: -1}
	s.lib.sym.llamaSamplerApply(s.h, &arr)
	runtime.KeepAlive(native)
	if arr.data != &native[0] || int(arr.size) != len(native) || arr.sorted || arr.selected >= 0 {
		return fmt.Errorf("%w: sampler reordered, shrank or selected candidates; Apply supports logit maskers only", ErrBadParam)
	}
	for i := range data {
		data[i] = TokenData{ID: native[i].id, Logit: native[i].logit, P: native[i].p}
	}
	return nil
}

// Free releases the sampler. A sampler owned by a chain is released with the
// chain; Free on it is a no-op.
func (s *Sampler) Free() error {
	if s == nil {
		return ErrClosed
	}
	if s.freed {
		return nil
	}
	if s.moved {
		return nil
	}
	if s.lib == nil {
		return ErrClosed
	}
	s.lib.sym.llamaSamplerFree(s.h)
	s.h = 0
	s.keep = nil
	s.freed = true
	return nil
}
