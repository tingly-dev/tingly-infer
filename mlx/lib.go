package mlx

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// MLXVersion is the MLX release this binding was developed and tested
// against. mlx-c serializes the MLX version into .mlxfn files and does not
// check it on import, so the runtime and the graph exporter must agree.
const MLXVersion = "0.33.0"

// MlxCCommit is the pinned mlx-c revision. script/mlxrt/build.sh builds it
// with script/mlxrt/patches/mlx-c-0.33.0.patch (from mlx-c PR #150), which
// adapts it to MLX v0.33.0 and bumps its CMakeLists to fetch v0.33.0.
const MlxCCommit = "3a6834635226a4c3d72135ade8a5cbc8fd2cfd76"

// handle is one mlx-c object handle. Every handle type (mlx_array,
// mlx_stream, ...) is a struct holding one pointer and is passed by value, so
// on amd64 and arm64 it is ABI-identical to a uintptr. It never leaves this
// package.
type handle = uintptr

// optionalInt mirrors mlx_optional_int: a C int plus a bool, padded to 8
// bytes and passed by value.
type optionalInt struct {
	Value    int32
	HasValue bool
}

// optionalFloat mirrors mlx_optional_float.
type optionalFloat struct {
	Value    float32
	HasValue bool
}

// optionalDtype mirrors mlx_optional_dtype: an mlx_dtype plus a bool.
type optionalDtype struct {
	Value    int32
	HasValue bool
}

// Error is one failed native call. Detail is the diagnostic MLX passed to the
// process-wide error handler; MLX owns and frees that buffer once the handler
// returns, so it is copied here first.
type Error struct {
	Op     string
	Detail string
}

func (e *Error) Error() string {
	if e.Detail == "" {
		return "mlx: " + e.Op + ": call failed"
	}
	return "mlx: " + e.Op + ": " + e.Detail
}

// Library is the process-wide loaded mlx-c library. MLX keeps global state
// (default device, allocator, error handler), so a process has at most one.
type Library struct {
	path    string
	version string
	m       *native
}

// native holds the resolved symbols of the loaded library.
type native struct {
	setErrorHandler func(cb, data, dtor uintptr)

	version    func(*handle) int32
	stringNew  func() handle
	stringData func(handle) *byte
	stringFree func(handle) int32

	dtypeSizeFn func(int32) uintptr

	arrNewData func(unsafe.Pointer, *int32, int32, int32) handle
	arrNewInt  func(int32) handle
	arrNewF32  func(float32) handle
	arrFree    func(handle) int32
	arrDtype   func(handle) int32
	arrNdim    func(handle) uintptr
	arrShape   func(handle) *int32
	arrSize    func(handle) uintptr
	arrNbytes  func(handle) uintptr
	arrEval    func(handle) int32
	arrF32     func(handle) *float32
	arrI32     func(handle) *int32
	arrU32     func(handle) *uint32
	arrBool    func(handle) *bool
	astype     func(*handle, handle, int32, handle) int32
	contiguous func(*handle, handle, bool, handle) int32

	zeros       func(*handle, *int32, uintptr, int32, handle) int32
	arange      func(*handle, float64, float64, float64, int32, handle) int32
	reshape     func(*handle, handle, *int32, uintptr, handle) int32
	transpose   func(*handle, handle, *int32, uintptr, handle) int32
	slice       func(*handle, handle, *int32, uintptr, *int32, uintptr, *int32, uintptr, handle) int32
	sliceUpdate func(*handle, handle, handle, *int32, uintptr, *int32, uintptr, *int32, uintptr, handle) int32
	sliceDyn    func(*handle, handle, handle, handle, *int32, uintptr, handle) int32
	concat      func(*handle, handle, int32, handle) int32
	broadcast   func(*handle, handle, *int32, uintptr, handle) int32
	takeAxis    func(*handle, handle, handle, int32, handle) int32
	putAxis     func(*handle, handle, handle, handle, int32, handle) int32
	where       func(*handle, handle, handle, handle, handle) int32

	add, sub, mul, div, max, matmul, pow func(*handle, handle, handle, handle) int32
	clip                                 func(*handle, handle, handle, handle, handle) int32
	exp, log, erf, sigmoid, tanh         func(*handle, handle, handle) int32
	cos, sin, negative                   func(*handle, handle, handle) int32

	softmaxAxis      func(*handle, handle, int32, bool, handle) int32
	argmaxAxis       func(*handle, handle, int32, bool, handle) int32
	argpartitionAxis func(*handle, handle, int32, int32, handle) int32
	topkAxis         func(*handle, handle, int32, int32, handle) int32
	sumAxis          func(*handle, handle, int32, bool, handle) int32

	quantize        func(*handle, handle, optionalInt, optionalInt, string, handle, handle) int32
	dequantize      func(*handle, handle, handle, handle, optionalInt, optionalInt, string, handle, optionalDtype, handle) int32
	quantizedMatmul func(*handle, handle, handle, handle, handle, bool, optionalInt, optionalInt, string, handle) int32

	fastRMSNorm   func(*handle, handle, handle, float32, handle) int32
	fastLayerNorm func(*handle, handle, handle, handle, float32, handle) int32
	fastRope      func(*handle, handle, int32, bool, optionalFloat, float32, int32, handle, handle) int32
	fastRopeDyn   func(*handle, handle, int32, bool, optionalFloat, float32, handle, handle, handle) int32
	fastSDPA      func(*handle, handle, handle, handle, float32, int32, string, handle, handle, bool, handle) int32

	vecNew    func() handle
	vecFree   func(handle) int32
	vecAppend func(handle, handle) int32
	vecSize   func(handle) uintptr
	vecGet    func(*handle, handle, uintptr) int32

	getDefaultDevice func(*handle) int32
	setDefaultDevice func(handle) int32
	deviceNewType    func(int32, int32) handle
	deviceFree       func(handle) int32
	deviceGetType    func(*int32, handle) int32
	deviceAvailable  func(*bool, handle) int32

	getDefaultStream func(*handle, handle) int32
	setDefaultStream func(handle) int32
	streamNewDevice  func(handle) handle
	streamFree       func(handle) int32
	streamGetDevice  func(*handle, handle) int32
	streamGetIndex   func(*int32, handle) int32

	eval      func(handle) int32
	asyncEval func(handle) int32

	getActiveMemory func(*uintptr) int32
	getPeakMemory   func(*uintptr) int32
	getCacheMemory  func(*uintptr) int32
	getMemoryLimit  func(*uintptr) int32
	setMemoryLimit  func(*uintptr, uintptr) int32
	setCacheLimit   func(*uintptr, uintptr) int32
	clearCache      func() int32
	resetPeakMemory func() int32
}

var (
	libMu  sync.Mutex
	loaded *Library

	// errMu guards errMsg. MLX invokes the error handler synchronously from
	// the failing call, but also from internal worker threads when an
	// asynchronously evaluated graph fails, so the slot needs its own lock.
	errMu  sync.Mutex
	errMsg string

	// callMu serializes entry into mlx-c. This keeps the error-handler slot
	// attributable to one call and is required by MLX's lazily allocated
	// per-stream GPU encoders. MLX still executes kernels in parallel.
	callMu sync.Mutex
)

func recordError(msg string) {
	errMu.Lock()
	errMsg = msg
	errMu.Unlock()
}

// takeError returns and clears the last recorded diagnostic.
func takeError() string {
	errMu.Lock()
	m := errMsg
	errMsg = ""
	errMu.Unlock()
	return m
}

// LibraryFile is the platform file name of the mlx-c shared library.
func LibraryFile() string {
	switch runtime.GOOS {
	case "darwin", "ios":
		return "libmlxc.dylib"
	case "windows":
		return "mlxc.dll"
	default:
		return "libmlxc.so"
	}
}

// Open loads the mlx-c shared library at path, a file or a directory holding
// LibraryFile. The directory must be trusted: the library runs with the
// privileges of the process. A process has at most one Library because MLX
// keeps process-wide state.
func Open(path string) (*Library, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, fmt.Errorf("mlx: %w", err)
	}
	if fi, err := os.Stat(abs); err != nil {
		return nil, fmt.Errorf("mlx: %w", err)
	} else if fi.IsDir() {
		abs = filepath.Join(abs, LibraryFile())
	}

	libMu.Lock()
	defer libMu.Unlock()
	if loaded != nil {
		if loaded.path == abs {
			return loaded, nil
		}
		return nil, fmt.Errorf("mlx: already loaded from %s; MLX is process-wide and only one library can be opened", loaded.path)
	}

	h, err := openLibrary(abs)
	if err != nil {
		return nil, fmt.Errorf("mlx: open %s: %w", abs, err)
	}
	m := &native{}
	l := &Library{path: abs, m: m}
	if err := l.register(h); err != nil {
		return nil, fmt.Errorf("mlx: %s: %w", abs, err)
	}

	// Record errors instead of letting the default handler print and exit.
	m.setErrorHandler(purego.NewCallback(func(msg *byte, _ uintptr) uintptr {
		recordError(cString(msg))
		return 0
	}), 0, 0)

	if l.version, err = l.readVersion(); err != nil {
		return nil, fmt.Errorf("mlx: %s: %w", abs, err)
	}
	loaded = l
	return l, nil
}

// Path returns the resolved library path.
func (l *Library) Path() string { return l.path }

// Version returns the MLX version string reported by mlx_version.
func (l *Library) Version() string { return l.version }

func (l *Library) readVersion() (string, error) {
	var out string
	err := l.call("mlx_version", func() int32 {
		s := l.m.stringNew() // an empty handle (nil ctx) is valid
		// Free through a closure: mlx_version replaces s, so a defer with
		// the argument evaluated now would free the old empty handle.
		defer func() { l.m.stringFree(s) }()
		if rc := l.m.version(&s); rc != 0 {
			return rc
		}
		out = cString(l.m.stringData(s))
		return 0
	})
	return out, err
}

func cString(p *byte) string {
	if p == nil {
		return ""
	}
	var b strings.Builder
	for {
		c := *p
		if c == 0 {
			return b.String()
		}
		b.WriteByte(c)
		p = (*byte)(unsafe.Add(unsafe.Pointer(p), 1))
	}
}

// call runs one native call under the process-wide MLX lock and turns a
// nonzero return code into an *Error carrying MLX's diagnostic.
func (l *Library) call(op string, fn func() int32) error {
	callMu.Lock()
	defer callMu.Unlock()
	takeError()
	if rc := fn(); rc != 0 {
		detail := takeError()
		if detail == "" {
			detail = fmt.Sprintf("native call returned %d", rc)
		}
		return &Error{Op: op, Detail: detail}
	}
	return nil
}

// callHandle covers constructors that return a handle instead of a status.
// On failure mlx-c returns an empty handle and reports through the handler.
func (l *Library) callHandle(op string, fn func() handle) (handle, error) {
	callMu.Lock()
	defer callMu.Unlock()
	takeError()
	h := fn()
	if h == 0 {
		if detail := takeError(); detail != "" {
			return 0, &Error{Op: op, Detail: detail}
		}
		return 0, &Error{Op: op, Detail: "constructor returned an empty handle"}
	}
	takeError()
	return h, nil
}

func (l *Library) freeArray(h handle) {
	if h == 0 {
		return
	}
	callMu.Lock()
	defer callMu.Unlock()
	l.m.arrFree(h)
}

func (l *Library) register(h uintptr) error {
	syms := map[string]any{
		"mlx_set_error_handler": &l.m.setErrorHandler,

		"mlx_version":     &l.m.version,
		"mlx_string_new":  &l.m.stringNew,
		"mlx_string_data": &l.m.stringData,
		"mlx_string_free": &l.m.stringFree,

		"mlx_dtype_size":         &l.m.dtypeSizeFn,
		"mlx_array_new_data":     &l.m.arrNewData,
		"mlx_array_new_int":      &l.m.arrNewInt,
		"mlx_array_new_float32":  &l.m.arrNewF32,
		"mlx_array_free":         &l.m.arrFree,
		"mlx_array_dtype":        &l.m.arrDtype,
		"mlx_array_ndim":         &l.m.arrNdim,
		"mlx_array_shape":        &l.m.arrShape,
		"mlx_array_size":         &l.m.arrSize,
		"mlx_array_nbytes":       &l.m.arrNbytes,
		"mlx_array_eval":         &l.m.arrEval,
		"mlx_array_data_float32": &l.m.arrF32,
		"mlx_array_data_int32":   &l.m.arrI32,
		"mlx_array_data_uint32":  &l.m.arrU32,
		"mlx_array_data_bool":    &l.m.arrBool,
		"mlx_astype":             &l.m.astype,
		"mlx_contiguous":         &l.m.contiguous,

		"mlx_zeros":                &l.m.zeros,
		"mlx_arange":               &l.m.arange,
		"mlx_reshape":              &l.m.reshape,
		"mlx_transpose_axes":       &l.m.transpose,
		"mlx_slice":                &l.m.slice,
		"mlx_slice_update":         &l.m.sliceUpdate,
		"mlx_slice_update_dynamic": &l.m.sliceDyn,
		"mlx_concatenate_axis":     &l.m.concat,
		"mlx_broadcast_to":         &l.m.broadcast,
		"mlx_take_axis":            &l.m.takeAxis,
		"mlx_put_along_axis":       &l.m.putAxis,
		"mlx_where":                &l.m.where,

		"mlx_add":      &l.m.add,
		"mlx_subtract": &l.m.sub,
		"mlx_multiply": &l.m.mul,
		"mlx_divide":   &l.m.div,
		"mlx_maximum":  &l.m.max,
		"mlx_matmul":   &l.m.matmul,
		"mlx_power":    &l.m.pow,
		"mlx_clip":     &l.m.clip,
		"mlx_exp":      &l.m.exp,
		"mlx_log":      &l.m.log,
		"mlx_erf":      &l.m.erf,
		"mlx_sigmoid":  &l.m.sigmoid,
		"mlx_tanh":     &l.m.tanh,
		"mlx_cos":      &l.m.cos,
		"mlx_sin":      &l.m.sin,
		"mlx_negative": &l.m.negative,

		"mlx_softmax_axis":      &l.m.softmaxAxis,
		"mlx_argmax_axis":       &l.m.argmaxAxis,
		"mlx_argpartition_axis": &l.m.argpartitionAxis,
		"mlx_topk_axis":         &l.m.topkAxis,
		"mlx_sum_axis":          &l.m.sumAxis,

		"mlx_quantize":         &l.m.quantize,
		"mlx_dequantize":       &l.m.dequantize,
		"mlx_quantized_matmul": &l.m.quantizedMatmul,

		"mlx_fast_rms_norm":                     &l.m.fastRMSNorm,
		"mlx_fast_layer_norm":                   &l.m.fastLayerNorm,
		"mlx_fast_rope":                         &l.m.fastRope,
		"mlx_fast_rope_dynamic":                 &l.m.fastRopeDyn,
		"mlx_fast_scaled_dot_product_attention": &l.m.fastSDPA,

		"mlx_vector_array_new":          &l.m.vecNew,
		"mlx_vector_array_free":         &l.m.vecFree,
		"mlx_vector_array_append_value": &l.m.vecAppend,
		"mlx_vector_array_size":         &l.m.vecSize,
		"mlx_vector_array_get":          &l.m.vecGet,

		"mlx_get_default_device":  &l.m.getDefaultDevice,
		"mlx_set_default_device":  &l.m.setDefaultDevice,
		"mlx_device_new_type":     &l.m.deviceNewType,
		"mlx_device_free":         &l.m.deviceFree,
		"mlx_device_get_type":     &l.m.deviceGetType,
		"mlx_device_is_available": &l.m.deviceAvailable,

		"mlx_get_default_stream": &l.m.getDefaultStream,
		"mlx_set_default_stream": &l.m.setDefaultStream,
		"mlx_stream_new_device":  &l.m.streamNewDevice,
		"mlx_stream_free":        &l.m.streamFree,
		"mlx_stream_get_device":  &l.m.streamGetDevice,
		"mlx_stream_get_index":   &l.m.streamGetIndex,

		"mlx_eval":       &l.m.eval,
		"mlx_async_eval": &l.m.asyncEval,

		"mlx_get_active_memory": &l.m.getActiveMemory,
		"mlx_get_peak_memory":   &l.m.getPeakMemory,
		"mlx_get_cache_memory":  &l.m.getCacheMemory,
		"mlx_get_memory_limit":  &l.m.getMemoryLimit,
		"mlx_set_memory_limit":  &l.m.setMemoryLimit,
		"mlx_set_cache_limit":   &l.m.setCacheLimit,
		"mlx_clear_cache":       &l.m.clearCache,
		"mlx_reset_peak_memory": &l.m.resetPeakMemory,
	}
	for name, fp := range syms {
		sym, err := lookupSymbol(h, name)
		if err != nil {
			return fmt.Errorf("missing symbol %s: %w", name, err)
		}
		purego.RegisterFunc(fp, sym)
	}
	return nil
}
