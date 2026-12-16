//go:build darwin || freebsd || linux || netbsd || windows

package sdcpp

import (
	"fmt"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ebitengine/purego"
)

// cProgress mirrors sd_generation_progress_t, the only struct the binding
// reads. Pointer fields stay *byte so the event is read in place.
type cProgress struct {
	stage, detail, unit *byte
	completed, total    int64
	stageData           unsafe.Pointer
}

// cSampling mirrors the head of sd_sampling_progress_t.
type cSampling struct {
	samplePass  int32
	stepSeconds float32
}

// native holds the resolved symbols of one loaded library.
type native struct {
	handle      uintptr
	progressIDs sync.Map // ctx -> progress id

	sdCtxOptCreate    func() uintptr
	sdImgGenOptCreate func() uintptr
	sdOptFree         func(uintptr)
	sdOptSetBool      func(uintptr, string, bool) int32
	sdOptSetInt       func(uintptr, string, int64) int32
	sdOptSetFloat     func(uintptr, string, float64) int32
	sdOptSetString    func(uintptr, string, string) int32
	sdOptSetTensor    func(uintptr, string, uintptr) int32
	sdTensorCreate    func(int32, uintptr, *int64, unsafe.Pointer, uintptr) uintptr
	sdTensorFree      func(uintptr)

	sdCtxCreate           func(uintptr, *uintptr) int32
	sdCtxFree             func(uintptr)
	sdCtxSetProgress      func(ctx, cb, userdata, options uintptr) int32
	sdModelOptionsForGen  func(uintptr, uintptr, int32) int32
	sdGenerateImage       func(uintptr, uintptr, *uintptr) int32
	sdCancelGeneration    func(uintptr, int32)
	sdResultGetImageCount func(uintptr) uintptr
	sdResultGetImage      func(uintptr, uintptr) uintptr
	sdResultGetGenInfo    func(uintptr, uintptr) string
	sdResultFree          func(uintptr)

	sdTensorType     func(uintptr) int32
	sdTensorRank     func(uintptr) uintptr
	sdTensorDim      func(uintptr, uintptr) int64
	sdTensorByteSize func(uintptr) uintptr
	sdTensorData     func(uintptr) *byte

	sdGetLastError   func() string
	sdVersion        func() string
	sdCommit         func() string
	sdGetSystemInfo  func() string
	sdListDevices    func([]byte, uintptr) uintptr
	sdDeviceMemory   func(string, *uintptr, *uintptr) bool
	sdSetLogCallback func(cb, data uintptr, outputThread bool)
}

// purego callback slots are never released, so every context shares one
// progress trampoline and one log trampoline, dispatched by userdata.
var (
	callbackOnce sync.Once
	progressCB   uintptr
	logCB        uintptr
	progressFns  sync.Map // uintptr id -> func(Progress)
	progressNext atomic.Uintptr
	logFn        atomic.Pointer[func(int, string)]
)

// backendDirs records directories whose ggml backends are registered.
var (
	backendMu   sync.Mutex
	backendDirs = map[string]bool{}
)

func initCallbacks() {
	progressCB = purego.NewCallback(func(p *cProgress, data uintptr) {
		v, ok := progressFns.Load(data)
		if !ok || p == nil {
			return
		}
		ev := Progress{
			Stage:     goString(p.stage),
			Detail:    goString(p.detail),
			Unit:      goString(p.unit),
			Completed: p.completed,
			Total:     p.total,
		}
		if ev.Stage == "sampling" && p.stageData != nil {
			s := (*cSampling)(p.stageData)
			ev.Pass, ev.StepSeconds = int(s.samplePass), float64(s.stepSeconds)
		}
		v.(func(Progress))(ev)
	})
	logCB = purego.NewCallback(func(level int32, text *byte, _ uintptr) {
		if f := logFn.Load(); f != nil {
			(*f)(int(level), goString(text))
		}
	})
}

// ggmlFile is the bundled ggml core library on Windows, where
// GetProcAddress does not search a module's dependencies.
const ggmlFile = "ggml.dll"

// loadBackends registers the ggml backends (libggml-cpu-*, -vulkan, -cuda)
// shipped next to the library. Release builds load them dynamically, and
// ggml otherwise searches only the executable's directory and the working
// directory. The symbol must come from the ggml instance libstable-diffusion
// itself links: on Unix dlsym on its handle searches its dependencies, so a
// second copy of libggml (for example a symlink extracted as a file) is
// never touched. A build with static backends lacks the symbol; then this is
// a no-op and the compiled-in backends are used.
func loadBackends(sd uintptr, dir string) {
	backendMu.Lock()
	defer backendMu.Unlock()
	if backendDirs[dir] {
		return // registering twice would list every device twice
	}
	h := sd
	if runtime.GOOS == "windows" {
		var err error
		if h, err = openLibrary(filepath.Join(dir, ggmlFile)); err != nil || h == 0 {
			return // static backends; retried on the next Load
		}
	}
	sym, err := lookup(h, "ggml_backend_load_all_from_path")
	if err != nil {
		return // static backends
	}
	var loadAll func(string)
	purego.RegisterFunc(&loadAll, sym)
	loadAll(dir)
	backendDirs[dir] = true
}

// goString copies a NUL-terminated C string.
func goString(p *byte) string {
	if p == nil {
		return ""
	}
	n := 0
	for *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) != 0 {
		n++
	}
	return string(unsafe.Slice(p, n))
}

func openNative(path string) (api, error) {
	n, err := loadNative(path)
	if err != nil {
		return nil, err
	}
	return n, nil
}

func loadNative(path string) (n *native, err error) {
	h, err := openLibrary(path)
	if err != nil {
		return nil, fmt.Errorf("sdcpp: open %s: %w", path, err)
	}
	n = &native{handle: h}
	defer func() {
		// RegisterLibFunc panics on a missing symbol, which means an
		// incompatible (pre opaque-option) release.
		if r := recover(); r != nil {
			n, err = nil, fmt.Errorf("sdcpp: %s is not a supported stable-diffusion.cpp build: %v", path, r)
		}
	}()
	reg := func(fptr any, name string) { purego.RegisterLibFunc(fptr, h, name) }
	loadBackends(h, filepath.Dir(path))
	reg(&n.sdCtxOptCreate, "sd_ctx_opt_create")
	reg(&n.sdImgGenOptCreate, "sd_img_gen_opt_create")
	reg(&n.sdOptFree, "sd_opt_free")
	reg(&n.sdOptSetBool, "sd_opt_set_bool")
	reg(&n.sdOptSetInt, "sd_opt_set_int")
	reg(&n.sdOptSetFloat, "sd_opt_set_float")
	reg(&n.sdOptSetString, "sd_opt_set_string")
	reg(&n.sdOptSetTensor, "sd_opt_set_tensor")
	reg(&n.sdTensorCreate, "sd_tensor_create")
	reg(&n.sdTensorFree, "sd_tensor_free")
	reg(&n.sdCtxCreate, "sd_ctx_create")
	reg(&n.sdCtxFree, "sd_ctx_free")
	reg(&n.sdCtxSetProgress, "sd_ctx_set_progress_callback")
	reg(&n.sdModelOptionsForGen, "sd_ctx_set_model_options_for_generation")
	reg(&n.sdGenerateImage, "sd_generate_image")
	reg(&n.sdCancelGeneration, "sd_cancel_generation")
	reg(&n.sdResultGetImageCount, "sd_result_get_image_count")
	reg(&n.sdResultGetImage, "sd_result_get_image")
	reg(&n.sdResultGetGenInfo, "sd_result_get_generation_info")
	reg(&n.sdResultFree, "sd_result_free")
	reg(&n.sdTensorType, "sd_tensor_type")
	reg(&n.sdTensorRank, "sd_tensor_rank")
	reg(&n.sdTensorDim, "sd_tensor_dim")
	reg(&n.sdTensorByteSize, "sd_tensor_byte_size")
	reg(&n.sdTensorData, "sd_tensor_data")
	reg(&n.sdGetLastError, "sd_get_last_error")
	reg(&n.sdVersion, "sd_version")
	reg(&n.sdCommit, "sd_commit")
	reg(&n.sdGetSystemInfo, "sd_get_system_info")
	reg(&n.sdListDevices, "sd_list_devices")
	reg(&n.sdDeviceMemory, "sd_device_memory")
	reg(&n.sdSetLogCallback, "sd_set_log_callback")
	callbackOnce.Do(initCallbacks)
	return n, nil
}

func (n *native) ctxOptCreate() uintptr    { return n.sdCtxOptCreate() }
func (n *native) imgGenOptCreate() uintptr { return n.sdImgGenOptCreate() }
func (n *native) optFree(o uintptr)        { n.sdOptFree(o) }
func (n *native) optSetBool(o uintptr, k string, v bool) Status {
	return Status(n.sdOptSetBool(o, k, v))
}
func (n *native) optSetInt(o uintptr, k string, v int64) Status {
	return Status(n.sdOptSetInt(o, k, v))
}
func (n *native) optSetFloat(o uintptr, k string, v float64) Status {
	return Status(n.sdOptSetFloat(o, k, v))
}
func (n *native) optSetString(o uintptr, k, v string) Status {
	return Status(n.sdOptSetString(o, k, v))
}
func (n *native) optSetTensor(o uintptr, k string, t uintptr) Status {
	return Status(n.sdOptSetTensor(o, k, t))
}

// tensorCreate copies data into a new tensor. The library also copies the
// bytes, so the Go slice may be released as soon as this returns.
func (n *native) tensorCreate(typ int32, shape []int64, data []byte) uintptr {
	var sz uintptr
	if len(data) > 0 {
		sz = uintptr(len(data))
	}
	return n.sdTensorCreate(typ, uintptr(len(shape)), unsafe.SliceData(shape), unsafe.Pointer(unsafe.SliceData(data)), sz)
}

func (n *native) tensorFree(t uintptr) { n.sdTensorFree(t) }
func (n *native) ctxCreate(opt uintptr, out *uintptr) Status {
	return Status(n.sdCtxCreate(opt, out))
}
func (n *native) ctxFree(ctx uintptr) { n.sdCtxFree(ctx) }

func (n *native) setProgress(ctx uintptr, fn func(Progress)) Status {
	if fn == nil {
		st := Status(n.sdCtxSetProgress(ctx, 0, 0, 0))
		if st == StatusOK {
			if id, ok := n.progressIDs.LoadAndDelete(ctx); ok {
				progressFns.Delete(id)
			}
		}
		return st
	}
	id := progressNext.Add(1)
	progressFns.Store(id, fn)
	st := Status(n.sdCtxSetProgress(ctx, progressCB, id, 0))
	if st != StatusOK {
		progressFns.Delete(id)
		return st
	}
	if old, ok := n.progressIDs.Swap(ctx, id); ok {
		progressFns.Delete(old)
	}
	return st
}

func (n *native) generateImage(ctx, opt uintptr, out *uintptr) Status {
	return Status(n.sdGenerateImage(ctx, opt, out))
}
func (n *native) modelOptionsForGeneration(ctx, opt uintptr, kind int32) Status {
	return Status(n.sdModelOptionsForGen(ctx, opt, kind))
}
func (n *native) cancel(ctx uintptr, mode int32) { n.sdCancelGeneration(ctx, mode) }

func (n *native) resultImages(r uintptr) []rawImage {
	count := int(n.sdResultGetImageCount(r))
	out := make([]rawImage, 0, count)
	for i := range count {
		t := n.sdResultGetImage(r, uintptr(i))
		if t == 0 {
			out = append(out, rawImage{}) // keeps indices; toImage rejects it
			continue
		}
		img := rawImage{typ: n.sdTensorType(t), generationDGL: n.sdResultGetGenInfo(r, uintptr(i))}
		rank := int(n.sdTensorRank(t))
		for a := range rank {
			img.dims = append(img.dims, n.sdTensorDim(t, uintptr(a)))
		}
		if size := int(n.sdTensorByteSize(t)); size > 0 {
			if p := n.sdTensorData(t); p != nil {
				img.pix = append([]byte(nil), unsafe.Slice(p, size)...)
			}
		}
		out = append(out, img)
	}
	return out
}

func (n *native) resultFree(r uintptr) { n.sdResultFree(r) }
func (n *native) lastError() string    { return n.sdGetLastError() }
func (n *native) version() string      { return n.sdVersion() }
func (n *native) commit() string       { return n.sdCommit() }
func (n *native) systemInfo() string   { return n.sdGetSystemInfo() }

func (n *native) devices() string {
	size := n.sdListDevices(nil, 0)
	if size == 0 {
		return ""
	}
	buf := make([]byte, size+1)
	n.sdListDevices(buf, uintptr(len(buf)))
	return string(buf[:size])
}

func (n *native) deviceMemory(name string) (free, total uint64, ok bool) {
	var f, t uintptr
	if !n.sdDeviceMemory(name, &f, &t) {
		return 0, 0, false
	}
	return uint64(f), uint64(t), true
}

// setLog installs a process-wide logger; nil restores console output.
func (n *native) setLog(fn func(int, string)) {
	if fn == nil {
		n.sdSetLogCallback(0, 0, false)
		logFn.Store(nil)
		return
	}
	logFn.Store(&fn)
	n.sdSetLogCallback(logCB, 0, false)
}
