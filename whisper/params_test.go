package whisper

import (
	"math"
	"reflect"
	"testing"
	"unsafe"
)

// The expected offsets and sizes were printed by a C program compiled with
// `offsetof` against the pinned b5907 headers (include/whisper.h). Go lays the
// mirrors out the same way; this test fails if a field moves.

type layoutField struct {
	name string
	off  uintptr
	size uintptr
}

func checkLayout(t *testing.T, value any, wantSize uintptr, fields []layoutField) {
	t.Helper()
	rt := reflect.TypeOf(value)
	if got := rt.Size(); got != wantSize {
		t.Fatalf("%s size = %d, want %d", rt.Name(), got, wantSize)
	}
	for _, f := range fields {
		sf, ok := rt.FieldByName(f.name)
		if !ok {
			t.Fatalf("%s: field %q missing", rt.Name(), f.name)
		}
		if uintptr(sf.Offset) != f.off {
			t.Errorf("%s.%s offset = %d, want %d", rt.Name(), f.name, sf.Offset, f.off)
		}
		if got := sf.Type.Size(); got != f.size {
			t.Errorf("%s.%s size = %d, want %d", rt.Name(), f.name, got, f.size)
		}
	}
}

func TestContextParamsLayout(t *testing.T) {
	checkLayout(t, contextParams{}, 48, []layoutField{
		{"useGPU", 0, 1},
		{"flashAttn", 1, 1},
		{"gpuDevice", 4, 4},
		{"dtwTokenTimestamps", 8, 1},
		{"dtwAheadsPreset", 12, 4},
		{"dtwNTop", 16, 4},
		{"dtwAheads", 24, 16},
		{"dtwMemSize", 40, 8},
	})
}

func TestFullParamsLayout(t *testing.T) {
	checkLayout(t, fullParams{}, 304, []layoutField{
		{"strategy", 0, 4},
		{"nThreads", 4, 4},
		{"nMaxTextCtx", 8, 4},
		{"offsetMS", 12, 4},
		{"durationMS", 16, 4},
		{"translate", 20, 1},
		{"noContext", 21, 1},
		{"noTimestamps", 22, 1},
		{"singleSegment", 23, 1},
		{"printSpecial", 24, 1},
		{"printProgress", 25, 1},
		{"printRealtime", 26, 1},
		{"printTimestamps", 27, 1},
		{"tokenTimestamps", 28, 1},
		{"tholdPT", 32, 4},
		{"tholdPTSum", 36, 4},
		{"maxLen", 40, 4},
		{"splitOnWord", 44, 1},
		{"maxTokens", 48, 4},
		{"debugMode", 52, 1},
		{"audioCtx", 56, 4},
		{"tdrzEnable", 60, 1},
		{"suppressRegex", 64, 8},
		{"initialPrompt", 72, 8},
		{"carryInitialPrompt", 80, 1},
		{"promptTokens", 88, 8},
		{"promptNTokens", 96, 4},
		{"language", 104, 8},
		{"detectLanguage", 112, 1},
		{"suppressBlank", 113, 1},
		{"suppressNST", 114, 1},
		{"temperature", 116, 4},
		{"maxInitialTS", 120, 4},
		{"lengthPenalty", 124, 4},
		{"temperatureInc", 128, 4},
		{"entropyThold", 132, 4},
		{"logprobThold", 136, 4},
		{"noSpeechThold", 140, 4},
		{"greedy", 144, 4},
		{"beamSearch", 148, 8},
		{"newSegmentCallback", 160, 8},
		{"newSegmentCallbackUserData", 168, 8},
		{"progressCallback", 176, 8},
		{"progressCallbackUserData", 184, 8},
		{"encoderBeginCallback", 192, 8},
		{"encoderBeginCallbackUserData", 200, 8},
		{"abortCallback", 208, 8},
		{"abortCallbackUserData", 216, 8},
		{"logitsFilterCallback", 224, 8},
		{"logitsFilterCallbackUserData", 232, 8},
		{"grammarRules", 240, 8},
		{"nGrammarRules", 248, 8},
		{"iStartRule", 256, 8},
		{"grammarPenalty", 264, 4},
		{"vad", 268, 1},
		{"vadModelPath", 272, 8},
		{"vadParams", 280, 24},
	})
}

func TestSupportingLayouts(t *testing.T) {
	checkLayout(t, vadParams{}, 24, []layoutField{
		{"threshold", 0, 4},
		{"minSpeechDurationMS", 4, 4},
		{"minSilenceDurationMS", 8, 4},
		{"maxSpeechDurationS", 12, 4},
		{"speechPadMS", 16, 4},
		{"samplesOverlap", 20, 4},
	})
	if got := unsafe.Sizeof(aheads{}); got != 16 {
		t.Errorf("aheads size = %d, want 16", got)
	}
	if got := unsafe.Sizeof(ahead{}); got != 8 {
		t.Errorf("ahead size = %d, want 8", got)
	}
	if got := unsafe.Sizeof(timings{}); got != 20 {
		t.Errorf("timings size = %d, want 20", got)
	}
	// full_sysv_amd64.s reads these offsets directly.
	checkLayout(t, fullCall{}, 48, []layoutField{
		{"fn", 0, 8},
		{"ctx", 8, 8},
		{"params", 16, 8},
		{"samples", 24, 8},
		{"n", 32, 4},
		{"rc", 40, 4},
	})
}

func TestApplyParams(t *testing.T) {
	def := fullParams{language: 1, nThreads: 4, temperature: 0}
	p, pinned := def.apply(Params{
		Language:        "zh",
		Translate:       true,
		Threads:         8,
		NoTimestamps:    true,
		SingleSegment:   true,
		CarryContext:    true,
		TokenTimestamps: true,
		InitialPrompt:   "你好",
		OffsetMS:        100,
		DurationMS:      2000,
		Temperature:     0.4,
		MaxTokens:       64,
		BeamSize:        3,
	}, samplingBeamSearch)

	if p.strategy != samplingBeamSearch || p.beamSearch.beamSize != 3 {
		t.Errorf("strategy/beam = %d/%d", p.strategy, p.beamSearch.beamSize)
	}
	if p.nThreads != 8 || !p.translate || !p.noTimestamps || !p.singleSegment || !p.tokenTimestamps {
		t.Errorf("flags = %+v", p)
	}
	if p.noContext {
		t.Error("CarryContext did not clear no_context")
	}
	if p.offsetMS != 100 || p.durationMS != 2000 || p.temperature != 0.4 || p.maxTokens != 64 {
		t.Errorf("decoding = %+v", p)
	}
	if p.printSpecial || p.printProgress || p.printRealtime || p.printTimestamps {
		t.Errorf("printing left enabled: %+v", p)
	}
	if got := len(pinned); got != 2 {
		t.Fatalf("pinned strings = %d, want 2", got)
	}
	if got := string(pinned[0]); got != "zh\x00" {
		t.Errorf("language buffer = %q", got)
	}
	if got := string(pinned[1]); got != "你好\x00" {
		t.Errorf("prompt buffer = %q", got)
	}
	if p.language == 0 || p.initialPrompt == 0 {
		t.Error("string pointers not set")
	}

	// An empty language clears the library default so whisper auto-detects,
	// and a fresh Params transcribes independently of the previous call.
	p, pinned = def.apply(Params{}, samplingGreedy)
	if p.language != 0 || len(pinned) != 0 {
		t.Errorf("auto language = %d, pinned %d", p.language, len(pinned))
	}
	if !p.noContext {
		t.Error("zero Params did not isolate the call")
	}
	if p.strategy != samplingGreedy {
		t.Errorf("strategy = %d", p.strategy)
	}
}

func TestValidateParams(t *testing.T) {
	for _, p := range []Params{
		{Threads: -1}, {OffsetMS: -1}, {DurationMS: -1}, {MaxTokens: -1}, {BeamSize: -1},
		{Temperature: -0.1}, {Temperature: math.NaN()}, {Temperature: math.Inf(1)},
		{Threads: math.MaxInt32 + 1},
	} {
		if err := p.validate(); err == nil {
			t.Errorf("accepted %+v", p)
		}
	}
	if err := (Params{}).validate(); err != nil {
		t.Fatal(err)
	}
}

// TestParamsRejectNUL keeps language/prompt C strings from silently
// truncating at an embedded NUL before reaching whisper.cpp.
func TestParamsRejectNUL(t *testing.T) {
	for _, p := range []Params{
		{Language: "en\x00fr"},
		{InitialPrompt: "hi\x00there"},
	} {
		if err := p.validate(); err == nil {
			t.Fatalf("NUL in %+v was accepted", p)
		}
	}
}
