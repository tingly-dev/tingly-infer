package whisper

import (
	"fmt"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// api is the native surface the binding uses. Handles are opaque C pointers;
// callers serialize calls per context, as whisper.cpp requires.
type api interface {
	version() string
	systemInfo() string
	defaultContextParams() contextParams
	newContext(path string, params contextParams) uintptr
	freeContext(ctx uintptr)
	defaultFullParams(strategy int32) fullParams
	full(ctx uintptr, params fullParams, samples []float32) int32
	nSegments(ctx uintptr) int32
	langID(ctx uintptr) int32
	langStr(id int32) string
	langFor(code string) int32
	segmentT0(ctx uintptr, i int32) int64
	segmentT1(ctx uintptr, i int32) int64
	segmentText(ctx uintptr, i int32) string
	isMultilingual(ctx uintptr) bool
	nVocab(ctx uintptr) int32
	nTextCtx(ctx uintptr) int32
	nAudioCtx(ctx uintptr) int32
	modelType(ctx uintptr) string
	timings(ctx uintptr) timings
}

// ggmlFile is the bundled ggml core library on Windows, where GetProcAddress
// does not search a module's dependencies.
const ggmlFile = "ggml.dll"

// native holds the resolved symbols of one loaded library.
type native struct {
	handle uintptr

	whisperVersion                   func() string
	whisperPrintSystemInfo           func() string
	whisperContextDefaultParamsByRef func() unsafe.Pointer
	whisperFreeContextParams         func(unsafe.Pointer)
	whisperInitFromFileWithParams    func(string, contextParams) uintptr
	whisperFree                      func(uintptr)
	whisperFullDefaultParamsByRef    func(int32) unsafe.Pointer
	whisperFreeParams                func(unsafe.Pointer)
	// whisperFull is registered on platforms whose C ABI passes a large
	// struct by reference. On amd64 System V, where purego's stack-argument
	// limit is below whisper_full_params, fullAddr is used through
	// full_sysv_amd64.s instead.
	whisperFull               func(uintptr, fullParams, *float32, int32) int32
	fullAddr                  uintptr
	whisperFullNSegments      func(uintptr) int32
	whisperFullLangID         func(uintptr) int32
	whisperFullGetSegmentT0   func(uintptr, int32) int64
	whisperFullGetSegmentT1   func(uintptr, int32) int64
	whisperFullGetSegmentText func(uintptr, int32) string
	whisperLangStr            func(int32) string
	whisperLangID             func(string) int32
	whisperIsMultilingual     func(uintptr) int32
	whisperNVocab             func(uintptr) int32
	whisperNTextCtx           func(uintptr) int32
	whisperNAudioCtx          func(uintptr) int32
	whisperModelTypeReadable  func(uintptr) string
	whisperGetTimings         func(uintptr) unsafe.Pointer
}

// backendDirs records directories whose ggml backends are registered.
var (
	backendMu   sync.Mutex
	backendDirs = map[string]bool{}
)

// loadBackends registers the ggml backends (libggml-cpu-*) shipped next to the
// library. Release builds load them dynamically, and ggml otherwise searches
// only the executable's directory, the working directory and GGML_BACKEND_PATH.
// The symbol must come from the ggml instance libwhisper itself links: on Unix
// dlsym on its handle searches its dependencies. A build with static backends
// lacks the symbol; then this is a no-op.
func loadBackends(whisperHandle uintptr, dir string) {
	backendMu.Lock()
	defer backendMu.Unlock()
	if backendDirs[dir] {
		return // registering twice would list every device twice
	}
	h := whisperHandle
	if runtime.GOOS == "windows" {
		var err error
		if h, err = openLibrary(filepath.Join(dir, ggmlFile)); err != nil || h == 0 {
			return // static backends; retried on the next Load
		}
	}
	sym, err := lookupSymbol(h, "ggml_backend_load_all_from_path")
	if err != nil {
		return // static backends
	}
	var loadAll func(string)
	purego.RegisterFunc(&loadAll, sym)
	loadAll(dir)
	backendDirs[dir] = true
}

func openNative(path string) (api, string, string, error) {
	n, err := loadNative(path)
	if err != nil {
		return nil, "", "", err
	}
	return n, n.whisperVersion(), n.whisperPrintSystemInfo(), nil
}

func loadNative(path string) (n *native, err error) {
	h, err := openLibrary(path)
	if err != nil {
		return nil, fmt.Errorf("whisper: open %s: %w", path, err)
	}
	n = &native{handle: h}
	symbol := ""
	defer func() {
		if r := recover(); r != nil {
			n = nil
			err = fmt.Errorf("whisper: %s is not a usable whisper.cpp build (symbol %q): %v", path, symbol, r)
		}
	}()
	reg := func(fptr any, name string) {
		symbol = name
		purego.RegisterLibFunc(fptr, h, name)
		symbol = ""
	}
	reg(&n.whisperVersion, "whisper_version")
	reg(&n.whisperPrintSystemInfo, "whisper_print_system_info")
	reg(&n.whisperContextDefaultParamsByRef, "whisper_context_default_params_by_ref")
	reg(&n.whisperFreeContextParams, "whisper_free_context_params")
	reg(&n.whisperInitFromFileWithParams, "whisper_init_from_file_with_params")
	reg(&n.whisperFree, "whisper_free")
	reg(&n.whisperFullDefaultParamsByRef, "whisper_full_default_params_by_ref")
	reg(&n.whisperFreeParams, "whisper_free_params")
	reg(&n.whisperFullNSegments, "whisper_full_n_segments")
	reg(&n.whisperFullLangID, "whisper_full_lang_id")
	reg(&n.whisperFullGetSegmentT0, "whisper_full_get_segment_t0")
	reg(&n.whisperFullGetSegmentT1, "whisper_full_get_segment_t1")
	reg(&n.whisperFullGetSegmentText, "whisper_full_get_segment_text")
	reg(&n.whisperLangStr, "whisper_lang_str")
	reg(&n.whisperLangID, "whisper_lang_id")
	reg(&n.whisperIsMultilingual, "whisper_is_multilingual")
	reg(&n.whisperNVocab, "whisper_n_vocab")
	reg(&n.whisperNTextCtx, "whisper_n_text_ctx")
	reg(&n.whisperNAudioCtx, "whisper_n_audio_ctx")
	reg(&n.whisperModelTypeReadable, "whisper_model_type_readable")
	reg(&n.whisperGetTimings, "whisper_get_timings")
	if err := registerFull(n, h); err != nil {
		return nil, fmt.Errorf("whisper: %s: %w", path, err)
	}
	loadBackends(h, filepath.Dir(path))
	return n, nil
}

func (n *native) version() string    { return n.whisperVersion() }
func (n *native) systemInfo() string { return n.whisperPrintSystemInfo() }

func (n *native) defaultContextParams() contextParams {
	p := n.whisperContextDefaultParamsByRef()
	if p == nil {
		return contextParams{}
	}
	v := *(*contextParams)(p)
	n.whisperFreeContextParams(p)
	return v
}

func (n *native) newContext(path string, params contextParams) uintptr {
	return n.whisperInitFromFileWithParams(path, params)
}

func (n *native) freeContext(ctx uintptr) { n.whisperFree(ctx) }

func (n *native) defaultFullParams(strategy int32) fullParams {
	p := n.whisperFullDefaultParamsByRef(strategy)
	if p == nil {
		return fullParams{strategy: strategy}
	}
	v := *(*fullParams)(p)
	n.whisperFreeParams(p)
	return v
}

func (n *native) full(ctx uintptr, params fullParams, samples []float32) int32 {
	return callFull(n, ctx, params, samples)
}

func (n *native) nSegments(ctx uintptr) int32          { return n.whisperFullNSegments(ctx) }
func (n *native) langID(ctx uintptr) int32             { return n.whisperFullLangID(ctx) }
func (n *native) langStr(id int32) string              { return n.whisperLangStr(id) }
func (n *native) langFor(code string) int32            { return n.whisperLangID(code) }
func (n *native) segmentT0(ctx uintptr, i int32) int64 { return n.whisperFullGetSegmentT0(ctx, i) }
func (n *native) segmentT1(ctx uintptr, i int32) int64 { return n.whisperFullGetSegmentT1(ctx, i) }
func (n *native) segmentText(ctx uintptr, i int32) string {
	return n.whisperFullGetSegmentText(ctx, i)
}
func (n *native) isMultilingual(ctx uintptr) bool { return n.whisperIsMultilingual(ctx) != 0 }
func (n *native) nVocab(ctx uintptr) int32        { return n.whisperNVocab(ctx) }
func (n *native) nTextCtx(ctx uintptr) int32      { return n.whisperNTextCtx(ctx) }
func (n *native) nAudioCtx(ctx uintptr) int32     { return n.whisperNAudioCtx(ctx) }
func (n *native) modelType(ctx uintptr) string    { return n.whisperModelTypeReadable(ctx) }

func (n *native) timings(ctx uintptr) timings {
	p := n.whisperGetTimings(ctx)
	if p == nil {
		return timings{}
	}
	return *(*timings)(p)
}
