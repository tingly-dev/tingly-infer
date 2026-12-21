package whisper

import (
	"errors"
	"strings"
	"testing"
	"time"
)

// fakeAPI implements api so the Go side (parameter application, result
// assembly, error mapping and lifecycle) is testable without a native
// library.
type fakeAPI struct {
	ver        string
	sysInfo    string
	newCtx     contextParams
	fullParams fullParams
	strategy   int32
	samplesLen int
	rc         int32
	segments   []Segment
	lang       string
	langCode   string
	timing     timings
	calls      int
}

func (f *fakeAPI) version() string    { return f.ver }
func (f *fakeAPI) systemInfo() string { return f.sysInfo }
func (f *fakeAPI) defaultContextParams() contextParams {
	return contextParams{useGPU: true, dtwMemSize: 1 << 20}
}
func (f *fakeAPI) newContext(_ string, p contextParams) uintptr {
	f.newCtx = p
	return 1
}
func (f *fakeAPI) freeContext(uintptr) {}
func (f *fakeAPI) defaultFullParams(strategy int32) fullParams {
	f.strategy = strategy
	// A non-zero language mimics the library default of "en"; apply must
	// clear it for auto-detection.
	return fullParams{strategy: strategy, language: 0xdead, nThreads: 4}
}
func (f *fakeAPI) full(_ uintptr, params fullParams, samples []float32) int32 {
	f.calls++
	f.fullParams = params
	f.samplesLen = len(samples)
	return f.rc
}
func (f *fakeAPI) nSegments(uintptr) int32 { return int32(len(f.segments)) }
func (f *fakeAPI) langID(uintptr) int32    { return 0 }
func (f *fakeAPI) langStr(int32) string    { return f.lang }
func (f *fakeAPI) langFor(code string) int32 {
	f.langCode = code
	if code == "en" {
		return 0
	}
	return -1
}
func (f *fakeAPI) segmentT0(_ uintptr, i int32) int64 {
	return int64(f.segments[i].Start / (10 * time.Millisecond))
}
func (f *fakeAPI) segmentT1(_ uintptr, i int32) int64 {
	return int64(f.segments[i].End / (10 * time.Millisecond))
}
func (f *fakeAPI) segmentText(_ uintptr, i int32) string { return f.segments[i].Text }
func (f *fakeAPI) isMultilingual(uintptr) bool           { return true }
func (f *fakeAPI) nVocab(uintptr) int32                  { return 51865 }
func (f *fakeAPI) nTextCtx(uintptr) int32                { return 448 }
func (f *fakeAPI) nAudioCtx(uintptr) int32               { return 1500 }
func (f *fakeAPI) modelType(uintptr) string              { return "small" }
func (f *fakeAPI) timings(uintptr) timings               { return f.timing }

func newFakeLibrary(f *fakeAPI) *Library {
	return &Library{api: f, version: LibraryVersion, systemInfo: f.sysInfo}
}

func TestTranscribe(t *testing.T) {
	f := &fakeAPI{
		segments: []Segment{
			{Text: " The quick brown fox", Start: 0, End: 1200 * time.Millisecond},
			{Text: " jumps over the lazy dog.", Start: 1200 * time.Millisecond, End: 2960 * time.Millisecond},
		},
		lang:   "en",
		timing: timings{sampleMS: 10, encodeMS: 200, decodeMS: 300, batchdMS: 1, promptMS: 2},
	}
	lib := newFakeLibrary(f)
	ctx, err := lib.NewContext("model.bin", ContextParams{UseGPU: true, FlashAttn: true, GPUDevice: 2})
	if err != nil {
		t.Fatal(err)
	}
	res, err := ctx.Transcribe([]float32{0, 0.5, -0.5}, Params{Language: "en", BeamSize: 3, Threads: 8})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := res.Text(), "The quick brown fox jumps over the lazy dog."; got != want {
		t.Errorf("Text() = %q, want %q", got, want)
	}
	if res.Language != "en" || len(res.Segments) != 2 {
		t.Errorf("result = %+v", res)
	}
	if !f.newCtx.useGPU || !f.newCtx.flashAttn || f.newCtx.gpuDevice != 2 || f.newCtx.dtwMemSize != 1<<20 {
		t.Errorf("context params = %+v", f.newCtx)
	}
	if res.Segments[1].Start != 1200*time.Millisecond || res.Segments[1].End != 2960*time.Millisecond {
		t.Errorf("segment times = %+v", res.Segments[1])
	}
	if f.strategy != samplingBeamSearch || f.fullParams.beamSearch.beamSize != 3 {
		t.Errorf("strategy/beam = %d/%d", f.strategy, f.fullParams.beamSearch.beamSize)
	}
	if f.fullParams.language == 0 || f.langCode != "en" {
		t.Errorf("language = %#x/%q, want a pointer for en", f.fullParams.language, f.langCode)
	}
	if f.fullParams.nThreads != 8 || f.samplesLen != 3 {
		t.Errorf("threads/samples = %d/%d", f.fullParams.nThreads, f.samplesLen)
	}
	tm := ctx.Timings()
	if tm.Encode != 200*time.Millisecond || tm.Decode != 300*time.Millisecond || tm.Sample != 10*time.Millisecond {
		t.Errorf("timings = %+v", tm)
	}
	info, err := ctx.Info()
	if err != nil {
		t.Fatal(err)
	}
	if info.ModelType != "small" || !info.Multilingual || info.Vocabulary != 51865 {
		t.Errorf("info = %+v", info)
	}
}

func TestUnknownLanguage(t *testing.T) {
	f := &fakeAPI{}
	ctx, err := newFakeLibrary(f).NewContext("model.bin", ContextParams{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ctx.Transcribe([]float32{0.1}, Params{Language: "englsh"}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("unknown language = %v", err)
	}
	if f.calls != 0 {
		t.Fatal("native call ran for an unknown language")
	}
	f.langCode = ""
	if _, err := ctx.Transcribe([]float32{0.1}, Params{Language: "auto"}); err != nil {
		t.Fatalf("auto language = %v", err)
	}
	if f.langCode != "" {
		t.Fatalf("auto language reached whisper_lang_id as %q", f.langCode)
	}
}

func TestTranscribeAutoLanguage(t *testing.T) {
	f := &fakeAPI{}
	ctx, err := newFakeLibrary(f).NewContext("model.bin", ContextParams{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ctx.Transcribe([]float32{0.1}, Params{}); err != nil {
		t.Fatal(err)
	}
	if f.strategy != samplingGreedy || f.fullParams.language != 0 {
		t.Errorf("strategy/language = %d/%#x", f.strategy, f.fullParams.language)
	}
}

func TestTranscribeErrors(t *testing.T) {
	f := &fakeAPI{rc: -1}
	ctx, err := newFakeLibrary(f).NewContext("model.bin", ContextParams{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ctx.Transcribe(nil, Params{}); !errors.Is(err, ErrTranscribe) {
		t.Fatalf("empty audio error = %v", err)
	}
	if f.calls != 0 {
		t.Fatal("native call ran on empty audio")
	}
	if _, err := ctx.Transcribe([]float32{0.1}, Params{}); !errors.Is(err, ErrTranscribe) {
		t.Fatalf("native failure = %v", err)
	}
	if _, err := ctx.Transcribe([]float32{0.1}, Params{Threads: -1}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("negative threads = %v", err)
	}
	ctx.Close()
	if _, err := ctx.Transcribe([]float32{0.1}, Params{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed context = %v", err)
	}
	if _, err := ctx.Info(); !errors.Is(err, ErrClosed) {
		t.Fatalf("info on closed context = %v", err)
	}
	ctx.Close() // idempotent
}

func TestClosedLibrary(t *testing.T) {
	lib := newFakeLibrary(&fakeAPI{})
	if _, err := lib.NewContext("model.bin", ContextParams{}); err != nil {
		t.Fatal(err)
	}
	if err := lib.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := lib.NewContext("model.bin", ContextParams{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed library = %v", err)
	}
	var nilLib *Library
	if _, err := nilLib.NewContext("model.bin", ContextParams{}); !errors.Is(err, ErrNotLoaded) {
		t.Fatalf("nil library = %v", err)
	}
	if _, err := nilLib.DefaultContextParams(); !errors.Is(err, ErrNotLoaded) {
		t.Fatalf("nil library defaults = %v", err)
	}
}

func TestLoadMissingPath(t *testing.T) {
	if _, err := Load(""); err == nil {
		t.Fatal("accepted an empty path")
	}
	if _, err := Load(t.TempDir() + "/absent"); err == nil || !strings.Contains(err.Error(), "whisper:") {
		t.Fatalf("missing path = %v", err)
	}
}

func TestVersionMismatchMessage(t *testing.T) {
	err := &VersionMismatchError{Want: LibraryVersion, Got: "1.8.0"}
	for _, want := range []string{"1.8.0", LibraryVersion, WhisperCPPVersion} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("%q does not mention %q", err, want)
		}
	}
}

func TestZeroContext(t *testing.T) {
	var ctx Context
	ctx.Close() // idempotent and safe without a library
	if _, err := ctx.Transcribe([]float32{0.1}, Params{Language: "en"}); !errors.Is(err, ErrClosed) {
		t.Fatalf("transcribe = %v", err)
	}
	if _, err := ctx.Info(); !errors.Is(err, ErrClosed) {
		t.Fatalf("info = %v", err)
	}
	if got := ctx.Timings(); got != (Timings{}) {
		t.Fatalf("timings = %+v", got)
	}
}
