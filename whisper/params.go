package whisper

import (
	"math"
	"strings"
	"unsafe"
)

// Sampling strategies, mirroring enum whisper_sampling_strategy.
const (
	samplingGreedy     int32 = 0 // WHISPER_SAMPLING_GREEDY
	samplingBeamSearch int32 = 1 // WHISPER_SAMPLING_BEAM_SEARCH
)

// The structs below mirror the whisper.cpp b5907 C layout field by field. Go
// pads and aligns the scalar fields exactly like the C compiler, but the
// explicit _ padding keeps that visible next to the header and lets the layout
// test name every gap. Offsets were taken from `offsetof` against the pinned
// headers; params_test.go checks the Go side.

type ahead struct {
	nTextLayer int32
	nHead      int32
}

type aheads struct {
	nHeads uintptr
	heads  uintptr
}

// contextParams mirrors struct whisper_context_params (48 bytes).
type contextParams struct {
	useGPU             bool
	flashAttn          bool
	_                  [2]byte // align gpuDevice to 4
	gpuDevice          int32
	dtwTokenTimestamps bool
	_                  [3]byte // align dtwAheadsPreset to 4
	dtwAheadsPreset    int32
	dtwNTop            int32
	_                  [4]byte // align dtwAheads to a pointer
	dtwAheads          aheads
	dtwMemSize         uintptr
}

// vadParams mirrors struct whisper_vad_params (24 bytes).
type vadParams struct {
	threshold            float32
	minSpeechDurationMS  int32
	minSilenceDurationMS int32
	maxSpeechDurationS   float32
	speechPadMS          int32
	samplesOverlap       float32
}

type greedyParams struct {
	bestOf int32
}

type beamSearchParams struct {
	beamSize int32
	patience float32
}

// fullParams mirrors struct whisper_full_params (304 bytes). Pointer fields
// are held as uintptr because they point into C memory; the Go strings they
// substitute for are pinned by the caller for the native call.
type fullParams struct {
	strategy                     int32
	nThreads                     int32
	nMaxTextCtx                  int32
	offsetMS                     int32
	durationMS                   int32
	translate                    bool
	noContext                    bool
	noTimestamps                 bool
	singleSegment                bool
	printSpecial                 bool
	printProgress                bool
	printRealtime                bool
	printTimestamps              bool
	tokenTimestamps              bool
	_                            [3]byte // align tholdPT to 4
	tholdPT                      float32
	tholdPTSum                   float32
	maxLen                       int32
	splitOnWord                  bool
	_                            [3]byte // align maxTokens to 4
	maxTokens                    int32
	debugMode                    bool
	_                            [3]byte // align audioCtx to 4
	audioCtx                     int32
	tdrzEnable                   bool
	_                            [3]byte // align suppressRegex to 8
	suppressRegex                uintptr
	initialPrompt                uintptr
	carryInitialPrompt           bool
	_                            [7]byte // align promptTokens to 8
	promptTokens                 uintptr
	promptNTokens                int32
	_                            [4]byte // align language to 8
	language                     uintptr
	detectLanguage               bool
	suppressBlank                bool
	suppressNST                  bool
	_                            [1]byte // align temperature to 4
	temperature                  float32
	maxInitialTS                 float32
	lengthPenalty                float32
	temperatureInc               float32
	entropyThold                 float32
	logprobThold                 float32
	noSpeechThold                float32
	greedy                       greedyParams
	beamSearch                   beamSearchParams
	_                            [4]byte // align callbacks to 8
	newSegmentCallback           uintptr
	newSegmentCallbackUserData   uintptr
	progressCallback             uintptr
	progressCallbackUserData     uintptr
	encoderBeginCallback         uintptr
	encoderBeginCallbackUserData uintptr
	abortCallback                uintptr
	abortCallbackUserData        uintptr
	logitsFilterCallback         uintptr
	logitsFilterCallbackUserData uintptr
	grammarRules                 uintptr
	nGrammarRules                uintptr
	iStartRule                   uintptr
	grammarPenalty               float32
	vad                          bool
	_                            [3]byte // align vadModelPath to 8
	vadModelPath                 uintptr
	vadParams                    vadParams
}

// timings mirrors struct whisper_timings (five float milliseconds).
type timings struct {
	sampleMS float32
	encodeMS float32
	decodeMS float32
	batchdMS float32
	promptMS float32
}

// apply fills the exposed fields on a copy of the library defaults. It returns
// the struct and the byte slices that keep the substituted C strings alive
// until after the native call.
func (f fullParams) apply(p Params, strategy int32) (fullParams, [][]byte) {
	var pinned [][]byte
	f.strategy = strategy
	// Never let the library print from inside the decoder; callers format
	// their own results.
	f.printSpecial = false
	f.printProgress = false
	f.printRealtime = false
	f.printTimestamps = false
	if p.Threads > 0 {
		f.nThreads = int32(p.Threads)
	}
	f.translate = p.Translate
	f.noContext = !p.CarryContext
	f.noTimestamps = p.NoTimestamps
	f.singleSegment = p.SingleSegment
	f.tokenTimestamps = p.TokenTimestamps
	if p.OffsetMS > 0 {
		f.offsetMS = int32(p.OffsetMS)
	}
	if p.DurationMS > 0 {
		f.durationMS = int32(p.DurationMS)
	}
	if p.Temperature > 0 {
		f.temperature = float32(p.Temperature)
	}
	if p.MaxTokens > 0 {
		f.maxTokens = int32(p.MaxTokens)
	}
	if p.BeamSize > 0 {
		f.beamSearch.beamSize = int32(p.BeamSize)
	}
	// An empty language means auto-detect. The library default is "en", so
	// clear the static pointer instead of leaving it in place.
	if p.Language == "" {
		f.language = 0
	} else {
		f.language = cStringPointer(p.Language, &pinned)
	}
	if p.InitialPrompt != "" {
		f.initialPrompt = cStringPointer(p.InitialPrompt, &pinned)
	}
	return f, pinned
}

// cStringPointer copies s into a NUL-terminated slice and returns its
// address. The slice is appended to pinned so the caller can keep it alive
// across the native call; the uintptr field itself is not GC-visible.
func cStringPointer(s string, pinned *[][]byte) uintptr {
	b := make([]byte, len(s)+1)
	copy(b, s)
	*pinned = append(*pinned, b)
	return uintptr(unsafe.Pointer(unsafe.SliceData(b)))
}

// validate rejects values that cannot be represented in the native int
// fields, so a caller never gets a silently wrapped request.
func (p Params) validate() error {
	if p.Threads < 0 || p.OffsetMS < 0 || p.DurationMS < 0 || p.MaxTokens < 0 || p.BeamSize < 0 {
		return errInvalidParam("negative count")
	}
	for _, v := range []int{p.Threads, p.OffsetMS, p.DurationMS, p.MaxTokens, p.BeamSize} {
		if v > math.MaxInt32 {
			return errInvalidParam("count exceeds the native int")
		}
	}
	if p.Temperature < 0 || math.IsNaN(p.Temperature) || math.IsInf(p.Temperature, 0) {
		return errInvalidParam("temperature must be a finite non-negative number")
	}
	if strings.IndexByte(p.Language, 0) >= 0 || strings.IndexByte(p.InitialPrompt, 0) >= 0 {
		return errInvalidParam("language and initial prompt must not contain NUL")
	}
	return nil
}
