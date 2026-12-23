package whisper

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tingly-dev/tingly-infer/ggml"
)

const (
	// WhisperCPPVersion is the whisper.cpp release whose C API this binding
	// mirrors.
	WhisperCPPVersion = "b5907"
	// LibraryVersion is the whisper_version() string the pinned release
	// reports.
	LibraryVersion = "1.9.6"
	// SampleRate is the mono float32 rate whisper.cpp requires.
	SampleRate = 16000
)

// Errors reported by the package. Native failures are wrapped, so test them
// with errors.Is.
var (
	// ErrUnsupportedPlatform means this package cannot bind libwhisper on
	// this operating system and architecture.
	ErrUnsupportedPlatform = errors.New("whisper: dynamic loading is not supported on this platform")
	// ErrNotLoaded means the Library is nil or was created without a mapping.
	ErrNotLoaded = errors.New("whisper: library not loaded")
	// ErrClosed means a call on a closed Library or Context.
	ErrClosed = errors.New("whisper: closed")
	// ErrModelLoad matches a model the native loader rejected.
	ErrModelLoad = errors.New("whisper: load model")
	// ErrTranscribe matches a failed whisper_full call.
	ErrTranscribe = errors.New("whisper: transcribe")
	// ErrInvalidParam matches a request this package refuses before the
	// native call.
	ErrInvalidParam = errors.New("whisper: invalid parameter")
)

func errInvalidParam(detail string) error {
	return fmt.Errorf("%w: %s", ErrInvalidParam, detail)
}

// VersionMismatchError reports a library that loaded but is not the pinned
// whisper.cpp release. The struct layouts are checked against that release, so
// another build must be pinned deliberately.
type VersionMismatchError struct {
	Want, Got string
}

func (e *VersionMismatchError) Error() string {
	return fmt.Sprintf("whisper: library reports version %q, want %q (pinned %s)", e.Got, e.Want, WhisperCPPVersion)
}

// LibraryFile is the platform file name of the whisper.cpp shared library.
func LibraryFile() string {
	switch runtime.GOOS {
	case "windows":
		return "whisper.dll"
	case "darwin", "ios":
		return "libwhisper.dylib"
	default:
		return "libwhisper.so"
	}
}

// Library is one loaded whisper.cpp shared library.
type Library struct {
	api        api
	version    string
	systemInfo string
	closed     atomic.Bool
}

// Load opens the library at path, a file or a directory holding LibraryFile.
// The directory must be trusted: the library and its bundled ggml backends run
// with the privileges of the process. Load resolves every symbol it needs and
// requires whisper_version() to be LibraryVersion.
func Load(path string) (*Library, error) {
	if err := platformSupported(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(path) == "" {
		return nil, errors.New("whisper: empty library path")
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, fmt.Errorf("whisper: %w", err)
	}
	fi, err := os.Stat(abs)
	if err != nil {
		return nil, fmt.Errorf("whisper: %w", err)
	}
	if fi.IsDir() {
		abs = filepath.Join(abs, LibraryFile())
	}
	var lib *Library
	// Refuse a second, different ggml build in one process. whisper.cpp ships
	// its own ggml next to llama.cpp's and stable-diffusion.cpp's, and the
	// linker would share one build by SONAME.
	err = ggml.Guard("whisper", filepath.Dir(abs), func() error {
		a, version, systemInfo, err := openNative(abs)
		if err != nil {
			return err
		}
		lib = &Library{api: a, version: version, systemInfo: systemInfo}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if lib.version != LibraryVersion {
		return nil, &VersionMismatchError{Want: LibraryVersion, Got: lib.version}
	}
	return lib, nil
}

func (l *Library) ready() error {
	if l == nil || l.api == nil {
		return ErrNotLoaded
	}
	if l.closed.Load() {
		return ErrClosed
	}
	return nil
}

// Version returns whisper_version().
func (l *Library) Version() string { return l.version }

// SystemInfo returns whisper_print_system_info(), the compiled backends.
func (l *Library) SystemInfo() string { return l.systemInfo }

// Close marks the library closed. The native mapping stays in the process, as
// purego does not unload it; contexts created before Close must be closed too.
func (l *Library) Close() error {
	if l == nil {
		return nil
	}
	l.closed.Store(true)
	return nil
}

// ContextParams selects how a model is loaded. The zero value runs on the CPU
// with flash attention off. DefaultContextParams returns the library's own
// defaults for fields this package does not expose.
type ContextParams struct {
	// UseGPU asks whisper.cpp to use an accelerated backend. The pinned CPU
	// builds fall back to the CPU, and a build without GPU support ignores it.
	UseGPU bool
	// FlashAttn enables the library's flash-attention path. It only applies
	// to an accelerated backend in the pinned release.
	FlashAttn bool
	// GPUDevice selects the CUDA device index; ignored on other backends.
	GPUDevice int32
}

// DefaultContextParams returns the library's defaults for the exposed fields.
func (l *Library) DefaultContextParams() (ContextParams, error) {
	if err := l.ready(); err != nil {
		return ContextParams{}, err
	}
	raw := l.api.defaultContextParams()
	return ContextParams{UseGPU: raw.useGPU, FlashAttn: raw.flashAttn, GPUDevice: raw.gpuDevice}, nil
}

// native starts from the library defaults so unexposed fields such as the DTW
// budget keep their values, then applies the caller's three choices.
func (p ContextParams) native(defaults contextParams) contextParams {
	defaults.useGPU = p.UseGPU
	defaults.flashAttn = p.FlashAttn
	defaults.gpuDevice = p.GPUDevice
	return defaults
}

// Context is one loaded model. Calls are serialized; Close frees it.
type Context struct {
	lib    *Library
	handle uintptr
	mu     sync.Mutex
	// id identifies the context to the abort callback registered in
	// TranscribeContext; abortCtx points at that call's context while it runs.
	id       uint64
	abortCtx atomic.Pointer[context.Context]
	// progress counts abort-callback polls made by whisper.cpp while a
	// transcription runs. The worker sends a progress frame to the host
	// supervisor only when this advances, so a wedged native call is still
	// detected by the hang watchdog.
	progress atomic.Uint64
}

// Progress returns the number of abort-callback polls observed by native
// transcription, a liveness signal for the worker supervisor.
func (c *Context) Progress() uint64 {
	if c == nil {
		return 0
	}
	return c.progress.Load()
}

// NewContext loads the whisper.cpp model at modelPath (a ggml .bin or .gguf
// file) with params.
func (l *Library) NewContext(modelPath string, params ContextParams) (*Context, error) {
	if err := l.ready(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(modelPath) == "" {
		return nil, fmt.Errorf("%w: empty model path", ErrModelLoad)
	}
	h := l.api.newContext(modelPath, params.native(l.api.defaultContextParams()))
	if h == 0 {
		return nil, fmt.Errorf("%w: %s", ErrModelLoad, modelPath)
	}
	c := &Context{lib: l, handle: h}
	c.registerAbort()
	return c, nil
}

// Close frees the native context. It is safe to call more than once.
func (c *Context) Close() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle != 0 {
		c.unregisterAbort()
		c.lib.api.freeContext(c.handle)
		c.handle = 0
	}
}

// Info describes the loaded model.
type Info struct {
	ModelType    string
	Multilingual bool
	Vocabulary   int
	TextContext  int
	AudioContext int
}

// Info reads the loaded model's metadata.
func (c *Context) Info() (Info, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle == 0 {
		return Info{}, ErrClosed
	}
	a := c.lib.api
	return Info{
		ModelType:    a.modelType(c.handle),
		Multilingual: a.isMultilingual(c.handle),
		Vocabulary:   int(a.nVocab(c.handle)),
		TextContext:  int(a.nTextCtx(c.handle)),
		AudioContext: int(a.nAudioCtx(c.handle)),
	}, nil
}

// Params controls one transcription. The zero value transcribes the audio with
// the model's language auto-detected, greedy sampling and the library's
// decoding defaults.
type Params struct {
	// Language is an ISO 639-1 code such as "en" or "zh". Empty detects the
	// language from the audio.
	Language string
	// Translate translates the speech to English instead of transcribing it.
	Translate bool
	// Threads is the decoder thread count; zero keeps the library default.
	Threads int
	// NoTimestamps suppresses timestamp tokens.
	NoTimestamps bool
	// SingleSegment forces one output segment instead of sentence-like ones.
	SingleSegment bool
	// CarryContext lets the decoder use the transcript of the previous call on
	// this Context as an initial prompt. The zero value transcribes every call
	// independently.
	CarryContext bool
	// TokenTimestamps computes per-token times (not exposed yet, but the
	// native pass fills them for callers that inspect the context).
	TokenTimestamps bool
	// InitialPrompt conditions the decoder, for example with names or
	// punctuation hints.
	InitialPrompt string
	// OffsetMS skips the first OffsetMS of audio.
	OffsetMS int
	// DurationMS limits processing to DurationMS of audio after OffsetMS.
	DurationMS int
	// Temperature overrides the initial sampling temperature when positive.
	Temperature float64
	// MaxTokens bounds tokens per segment when positive.
	MaxTokens int
	// BeamSize selects beam search when positive; zero uses greedy decoding.
	BeamSize int
}

// Segment is one transcribed span. Times come from whisper.cpp's
// centisecond timestamps.
type Segment struct {
	Text  string
	Start time.Duration
	End   time.Duration
}

// Result is the transcript of one Transcribe call.
type Result struct {
	// Language is the detected or requested language code.
	Language string
	Segments []Segment
}

// Text joins the segment texts, which whisper.cpp already pads and
// punctuates, and trims the outer whitespace.
func (r Result) Text() string {
	var b strings.Builder
	for _, s := range r.Segments {
		b.WriteString(s.Text)
	}
	return strings.TrimSpace(b.String())
}

// Transcribe runs the whole whisper.cpp pipeline on mono 16 kHz float32
// samples in [-1, 1]. A Context serializes calls.
func (c *Context) Transcribe(samples []float32, p Params) (Result, error) {
	if len(samples) == 0 {
		return Result{}, fmt.Errorf("%w: empty audio", ErrTranscribe)
	}
	if len(samples) > math.MaxInt32 {
		return Result{}, fmt.Errorf("%w: %d samples exceed the native int", ErrTranscribe, len(samples))
	}
	if err := p.validate(); err != nil {
		return Result{}, err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.transcribe(samples, p)
}

// transcribe is Transcribe with c.mu held.
func (c *Context) transcribe(samples []float32, p Params) (Result, error) {
	if c.handle == 0 {
		return Result{}, ErrClosed
	}
	// "auto" is whisper.cpp's explicit auto-detect marker.
	if strings.EqualFold(p.Language, "auto") {
		p.Language = ""
	}
	if p.Language != "" {
		// An unknown code makes whisper.cpp fall back to the SOT token and
		// emit a corrupt transcript, so reject it before the native call.
		if id := c.lib.api.langFor(p.Language); id < 0 {
			return Result{}, fmt.Errorf("%w: unknown language %q", ErrInvalidParam, p.Language)
		}
	}
	strategy := samplingGreedy
	if p.BeamSize > 0 {
		strategy = samplingBeamSearch
	}
	params, pinned := c.lib.api.defaultFullParams(strategy).apply(p, strategy)
	params.abortCallback, params.abortCallbackUserData = abortTarget(c)
	rc := c.lib.api.full(c.handle, params, samples)
	// The C call reads the strings and samples only during the call.
	runtime.KeepAlive(pinned)
	runtime.KeepAlive(samples)
	if rc != 0 {
		return Result{}, fmt.Errorf("%w: whisper_full returned %d", ErrTranscribe, rc)
	}
	a := c.lib.api
	n := a.nSegments(c.handle)
	if n < 0 {
		return Result{}, fmt.Errorf("%w: %d segments", ErrTranscribe, n)
	}
	res := Result{Language: a.langStr(a.langID(c.handle)), Segments: make([]Segment, 0, n)}
	for i := int32(0); i < n; i++ {
		res.Segments = append(res.Segments, Segment{
			Text:  a.segmentText(c.handle, i),
			Start: centiseconds(a.segmentT0(c.handle, i)),
			End:   centiseconds(a.segmentT1(c.handle, i)),
		})
	}
	return res, nil
}

// Timings are the native counters of the last Transcribe call.
type Timings struct {
	Sample time.Duration
	Encode time.Duration
	Decode time.Duration
	Batch  time.Duration
	Prompt time.Duration
}

// Timings returns whisper.cpp's per-phase counters for the last transcription.
func (c *Context) Timings() Timings {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle == 0 {
		return Timings{}
	}
	t := c.lib.api.timings(c.handle)
	return Timings{
		Sample: milliseconds(t.sampleMS),
		Encode: milliseconds(t.encodeMS),
		Decode: milliseconds(t.decodeMS),
		Batch:  milliseconds(t.batchdMS),
		Prompt: milliseconds(t.promptMS),
	}
}

func milliseconds(ms float32) time.Duration {
	return time.Duration(float64(ms) * float64(time.Millisecond))
}

func centiseconds(cs int64) time.Duration {
	return time.Duration(cs) * 10 * time.Millisecond
}
