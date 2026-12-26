package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"sync"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/cache"
	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/isolate"
	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/model"
	"github.com/tingly-dev/tingly-infer/internal/observe"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
	"github.com/tingly-dev/tingly-infer/internal/server"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
	"github.com/tingly-dev/tingly-infer/whisper"
)

// Speech types are shared with the thin HTTP surface.
type (
	SpeechRequest = server.SpeechRequest
	SpeechSegment = server.SpeechSegment
	SpeechResult  = server.SpeechResult
)

// SpeechModel describes one whisper.cpp ggml model. Whisper always runs in a
// supervised worker: whisper.cpp ships its own ggml build and cannot share an
// address space with llama.cpp or stable-diffusion.cpp. Path and Library are
// operator-controlled local files and are re-hashed on every cold start.
type SpeechModel struct {
	Path string `json:"path"`
	// Library is the trusted directory (or file) holding libwhisper and its
	// bundled ggml backends, or an empty value for the Task-managed
	// lib/whisper/<version>/<target> directory.
	Library string `json:"library,omitempty"`
	// Threads is the decoder thread count; zero keeps the library default.
	Threads int `json:"threads,omitempty"`
	// Offload asks whisper.cpp for an accelerated backend. The pinned CPU
	// builds fall back to the CPU.
	Offload bool `json:"offload,omitempty"`
	// Language is the default ISO 639-1 code; empty detects the language.
	Language string `json:"language,omitempty"`
	// Translate translates speech to English by default.
	Translate bool `json:"translate,omitempty"`
	// BeamSize selects beam search when positive.
	BeamSize int `json:"beam_size,omitempty"`
	// MaxTokens bounds decoder tokens per segment when positive.
	MaxTokens int `json:"max_tokens,omitempty"`
	// MaxBytes bounds one encoded WAV or MP3 input before decoding.
	MaxBytes int64 `json:"max_bytes,omitempty"`
	// MaxSeconds bounds the decoded audio duration.
	MaxSeconds int `json:"max_seconds,omitempty"`
}

// SpeechDefaults are the admission limits of one speech model.
const (
	DefaultSpeechMaxBytes   = 25 << 20
	DefaultSpeechMaxSeconds = 30 * 60
)

// SpeechSpec is a resolved speech model: content identity, path and decoding
// settings.
type SpeechSpec struct {
	ID, Digest, Path, Library string
	Size                      int64
	Threads                   int
	Offload                   bool
	Language                  string
	Translate                 bool
	BeamSize, MaxTokens       int
	MaxBytes                  int64
	MaxSeconds                int
}

// speechLibrary returns the configured library directory or the Task-managed
// installation for this platform.
func speechLibrary(configured string) string {
	if configured != "" {
		return configured
	}
	return whisperpack.Dir(goruntime.GOOS + "-" + goruntime.GOARCH + "-cpu")
}

// pinnedSpeech is the built-in digest allowlist for strict admission. Populate
// it when a release pins speech checkpoints; an empty entry rejects that model
// under PinnedOnly, as the text and image catalogs do.
var pinnedSpeech = map[string]bool{}

// ResolveSpeechModel hashes the ggml file and derives its identity.
func ResolveSpeechModel(cfg ModelConfig) (SpeechSpec, error) { return speechModel(cfg, true) }

// DescribeSpeechModel resolves a speech model without hashing the file.
func DescribeSpeechModel(cfg ModelConfig) (SpeechSpec, error) { return speechModel(cfg, false) }

func speechModel(cfg ModelConfig, hash bool) (SpeechSpec, error) {
	m := cfg.Speech
	if m == nil {
		return SpeechSpec{}, errors.New("missing speech model")
	}
	if cfg.Path != "" || cfg.Image != nil {
		return SpeechSpec{}, errors.New("a speech model must not also set a text path or image block")
	}
	if strings.TrimSpace(m.Path) == "" {
		return SpeechSpec{}, errors.New("speech model requires a model path")
	}
	path, err := filepath.Abs(m.Path)
	if err != nil {
		return SpeechSpec{}, err
	}
	// Resolve the library directory to an absolute path before it is stored
	// and handed to the worker: load errors from the worker name the absolute
	// path, and the runtime's /healthz redaction can only strip it when the
	// same absolute form (and its parent) is known here.
	library := speechLibrary(m.Library)
	if abs, err := filepath.Abs(library); err == nil {
		library = abs
	}
	spec := SpeechSpec{
		Path: path, Library: library, Threads: m.Threads, Offload: m.Offload,
		Language: strings.TrimSpace(m.Language), Translate: m.Translate,
		BeamSize: m.BeamSize, MaxTokens: m.MaxTokens,
		MaxBytes: m.MaxBytes, MaxSeconds: m.MaxSeconds,
	}
	if spec.Threads < 0 || spec.BeamSize < 0 || spec.MaxTokens < 0 {
		return SpeechSpec{}, errors.New("speech thread, beam and max-token counts must not be negative")
	}
	if spec.MaxBytes < 0 || spec.MaxSeconds < 0 {
		return SpeechSpec{}, errors.New("speech size and duration limits must not be negative")
	}
	if spec.MaxBytes == 0 {
		spec.MaxBytes = DefaultSpeechMaxBytes
	}
	if spec.MaxSeconds == 0 {
		spec.MaxSeconds = DefaultSpeechMaxSeconds
	}
	f, err := os.Open(path)
	if err != nil {
		return SpeechSpec{}, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return SpeechSpec{}, err
	}
	if !st.Mode().IsRegular() {
		f.Close()
		return SpeechSpec{}, fmt.Errorf("speech model is not a regular file: %s", path)
	}
	spec.Size = st.Size()
	var sum string
	if hash && !cfg.PinnedOnly {
		sum, _ = cfg.Options.digestCache.Lookup(path, st)
	}
	if hash && sum == "" {
		sum, err = model.HashStream(f, nil)
		if err != nil {
			f.Close()
			return SpeechSpec{}, err
		}
		cfg.Options.digestCache.Store(path, st, sum)
	}
	f.Close()
	if hash {
		spec.Digest = sum
		if cfg.PinnedOnly && !pinnedSpeech[spec.Digest] {
			return SpeechSpec{}, fmt.Errorf("unrecognized speech model SHA-256 %s", spec.Digest)
		}
	}
	spec.ID = cfg.ID
	if spec.ID == "" {
		if hash {
			spec.ID = "whisper-" + spec.Digest[:12]
		} else {
			spec.ID = "whisper-" + strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		}
	}
	return spec, nil
}

// VerifySpeechSpec re-hashes the model a worker was told to load, so a file
// swapped after registration is refused. It never trusts a digest cache.
func VerifySpeechSpec(spec SpeechSpec) error {
	f, err := os.Open(spec.Path)
	if err != nil {
		return err
	}
	defer f.Close()
	sum, err := model.HashStream(f, nil)
	if err != nil {
		return err
	}
	if sum != spec.Digest {
		return errors.New("speech model changed since it was registered")
	}
	return nil
}

// SpeechBackendStatus is one speech context as reported to the host.
type SpeechStatus struct {
	Version      string      `json:"version,omitempty"`
	ModelType    string      `json:"model_type,omitempty"`
	Multilingual bool        `json:"multilingual"`
	MaxBytes     int64       `json:"max_bytes"`
	MaxSeconds   int         `json:"max_seconds"`
	Stats        SpeechStats `json:"stats"`
}

// SpeechStats meters one speech endpoint. Audio text and prompts never enter
// it.
type SpeechStats struct {
	Requests     uint64            `json:"requests"`
	OK           uint64            `json:"ok"`
	Failed       uint64            `json:"failed"`
	Busy         uint64            `json:"busy"`
	Canceled     uint64            `json:"canceled"`
	AudioSeconds float64           `json:"audio_seconds"`
	Segments     uint64            `json:"segments"`
	QueueWait    observe.Histogram `json:"queue_wait_seconds"`
	LoadWait     observe.Histogram `json:"load_wait_seconds"`
	Transcribe   observe.Histogram `json:"transcribe_seconds"`
	Duration     observe.Histogram `json:"duration_seconds"`
}

type speechStatsState struct {
	mu sync.Mutex
	s  SpeechStats
}

var (
	speechDurationBuckets = []float64{.1, .25, .5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600}
	speechQueueBuckets    = []float64{.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60}
)

func newSpeechStatsState() *speechStatsState {
	return &speechStatsState{s: SpeechStats{
		QueueWait:  observe.NewHistogram(speechQueueBuckets...),
		LoadWait:   observe.NewHistogram(speechDurationBuckets...),
		Transcribe: observe.NewHistogram(speechDurationBuckets...),
		Duration:   observe.NewHistogram(speechDurationBuckets...),
	}}
}

func (s *speechStatsState) record(x observe.Sample, audio time.Duration, segments int, transcribe time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.s.Requests++
	switch x.Outcome {
	case "ok":
		s.s.OK++
		s.s.AudioSeconds += audio.Seconds()
		s.s.Segments += uint64(segments)
	case "busy":
		s.s.Busy++
	case "canceled":
		s.s.Canceled++
	default:
		s.s.Failed++
	}
	s.s.QueueWait.Observe(x.Queue / 1000)
	s.s.LoadWait.Observe(x.Load / 1000)
	if transcribe > 0 {
		s.s.Transcribe.Observe(transcribe.Seconds())
	}
	s.s.Duration.Observe(x.Total / 1000)
}

func (s *speechStatsState) snapshot() SpeechStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := s.s
	out.QueueWait = s.s.QueueWait.Clone()
	out.LoadWait = s.s.LoadWait.Clone()
	out.Transcribe = s.s.Transcribe.Clone()
	out.Duration = s.s.Duration.Clone()
	return out
}

// speechBackend owns one whisper context. transcribe is the child-side native
// call; remoteTranscribe sends the same request to the supervised worker. The
// host never loads whisper.cpp itself.
type speechBackend struct {
	spec             SpeechSpec
	version          string
	info             whisper.Info
	transcribe       func(context.Context, SpeechRequest) (SpeechResult, error)
	remoteTranscribe func(context.Context, SpeechRequest) (SpeechResult, error)
	// progress reports native abort-callback polls (liveness); nil when the
	// backend has no native context.
	progress func() uint64
	closeFn  func() error
	stats    *speechStatsState
}

func newSpeechEndpoint(spec SpeechSpec, o CPUOptions, b *speechBackend) *endpoint {
	b.stats = newSpeechStatsState()
	ep := &endpoint{
		spec:         model.Spec{Info: model.Info{ID: spec.ID, SHA256: spec.Digest, Architecture: "whisper"}},
		caps:         Capabilities{Speech: true},
		backend:      "whisper",
		speech:       b,
		digests:      o.digestCache,
		admission:    scheduler.NewAdmission(1, o.Queue, o.QueueTimeout),
		observations: new(observe.Recorder),
	}
	ep.close = func() error {
		if b.closeFn != nil {
			return b.closeFn()
		}
		return nil
	}
	return ep
}

// openSpeechWorker loads the model inside the worker process.
func openSpeechWorker(spec SpeechSpec, o CPUOptions) (*endpoint, error) {
	lib, err := whisper.Load(spec.Library)
	if err != nil {
		return nil, err
	}
	ctx, err := lib.NewContext(spec.Path, whisper.ContextParams{UseGPU: spec.Offload})
	if err != nil {
		lib.Close()
		return nil, err
	}
	info, err := ctx.Info()
	if err != nil {
		ctx.Close()
		lib.Close()
		return nil, err
	}
	b := &speechBackend{
		spec: spec, version: lib.Version(), info: info, progress: ctx.Progress,
	}
	b.transcribe = func(run context.Context, req SpeechRequest) (SpeechResult, error) {
		return transcribeNative(run, ctx, spec, req)
	}
	b.closeFn = func() error {
		ctx.Close()
		return lib.Close()
	}
	return newSpeechEndpoint(spec, o, b), nil
}

// transcribeNative decodes, resamples, applies the model limits and calls
// whisper. It runs in the worker.
func transcribeNative(ctx context.Context, w *whisper.Context, spec SpeechSpec, req SpeechRequest) (SpeechResult, error) {
	samples, audio, err := decodeSpeechAudio(req.Audio, spec.MaxBytes, spec.MaxSeconds)
	if err != nil {
		return SpeechResult{}, err
	}
	translate, task := speechTranslate(spec, req)
	params := whisper.Params{
		Language:      cmpOr(req.Language, spec.Language),
		Translate:     translate,
		Threads:       spec.Threads,
		BeamSize:      spec.BeamSize,
		MaxTokens:     spec.MaxTokens,
		InitialPrompt: req.Prompt,
		Temperature:   req.Temperature,
	}
	res, err := w.TranscribeContext(ctx, samples, params)
	if err != nil {
		return SpeechResult{}, err
	}
	out := SpeechResult{Text: res.Text(), Language: res.Language, Task: task, Audio: audio}
	for _, s := range res.Segments {
		out.Segments = append(out.Segments, SpeechSegment{Text: s.Text, Start: s.Start, End: s.End})
	}
	return out, nil
}

// speechTranslate resolves the model default against the request's optional
// override and names the effective task.
func speechTranslate(spec SpeechSpec, req SpeechRequest) (translate bool, task string) {
	translate = spec.Translate
	if req.Translate != nil {
		translate = *req.Translate
	}
	if translate {
		return true, "translate"
	}
	return false, "transcribe"
}

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// decodeSpeechAudio validates the encoded size, decodes WAV or MP3, resamples
// to 16 kHz mono and enforces the duration limit. Limit failures wrap
// ErrPolicy so HTTP answers 400 instead of a backend error.
func decodeSpeechAudio(data []byte, maxBytes int64, maxSeconds int) ([]float32, time.Duration, error) {
	if len(data) == 0 {
		return nil, 0, fmt.Errorf("%w: audio is required", ErrPolicy)
	}
	if int64(len(data)) > maxBytes {
		return nil, 0, fmt.Errorf("%w: audio exceeds %d bytes", ErrPolicy, maxBytes)
	}
	if maxSeconds <= 0 {
		maxSeconds = DefaultSpeechMaxSeconds
	}
	maxSamples := maxSeconds * whisper.SampleRate
	var (
		samples []float32
		rate    int
		err     error
	)
	switch {
	case len(data) >= 12 && string(data[0:4]) == "RIFF" && string(data[8:12]) == "WAVE":
		samples, rate, err = media.DecodeWAVResampled(data, whisper.SampleRate, maxSamples)
	case len(data) >= 4 && isMP3Header(data):
		// Cap by the stream's real sample rate after the header scan: a
		// low-rate source cannot expand to a multiple of the output budget.
		samples, rate, err = media.DecodeMP3Resampled(data, whisper.SampleRate, maxSamples)
	default:
		return nil, 0, fmt.Errorf("%w: audio must be WAV or MP3", ErrPolicy)
	}
	if err != nil {
		return nil, 0, fmt.Errorf("%w: %v", ErrPolicy, err)
	}
	if rate != whisper.SampleRate {
		samples = media.ResampleN(samples, rate, whisper.SampleRate, maxSamples)
		if len(samples) == 0 {
			return nil, 0, fmt.Errorf("%w: audio cannot be resampled to %d Hz within %d seconds",
				ErrPolicy, whisper.SampleRate, maxSeconds)
		}
	}
	if len(samples) > maxSamples {
		return nil, 0, fmt.Errorf("%w: audio exceeds %d seconds", ErrPolicy, maxSeconds)
	}
	if len(samples) == 0 {
		return nil, 0, fmt.Errorf("%w: audio has no samples", ErrPolicy)
	}
	return samples, time.Duration(float64(len(samples)) / whisper.SampleRate * float64(time.Second)), nil
}

// isMP3Header recognizes an MPEG audio frame or an ID3 tag. media.DecodeMP3
// reports malformed bytes, so this only routes the input.
func isMP3Header(data []byte) bool {
	if len(data) >= 3 && string(data[0:3]) == "ID3" {
		return true
	}
	return len(data) >= 2 && data[0] == 0xff && data[1]&0xe0 == 0xe0
}

// speechOptions applies speech-specific admission defaults. One native
// context runs one transcription at a time; concurrency comes from replicas.
func speechOptions(o CPUOptions) (CPUOptions, error) {
	if len(o.Adapters) > 0 {
		return o, fmt.Errorf("%w: LoRA adapters are for a text model, not a speech model", ErrUnsupported)
	}
	o.Parallel = 1
	if o.Queue == 0 {
		o.Queue = 4
	}
	if o.Queue < 0 || o.Queue > 128 {
		return o, errors.New("speech queue must be 0..128")
	}
	if o.QueueTimeout <= 0 {
		o.QueueTimeout = 10 * time.Second
	}
	if o.QueueTimeout > time.Minute {
		return o, errors.New("speech queue timeout must be at most 1m")
	}
	return o, nil
}

// loadSpeech always starts a supervised worker, whatever the service
// isolation default says.
func loadSpeech(spec SpeechSpec, o CPUOptions) (*endpoint, error) {
	o, err := speechOptions(o)
	if err != nil {
		return nil, err
	}
	return loadSpeechIsolated(spec, o)
}

// loadSpeechIsolated starts the whisper worker and loads the model in it. The
// host reserves no llama.cpp budget: whisper is the only engine in the child.
func loadSpeechIsolated(spec SpeechSpec, o CPUOptions) (*endpoint, error) {
	iso := Isolation{}
	if o.Isolation != nil {
		iso = *o.Isolation
	}
	cmd, err := iso.command()
	if err != nil {
		return nil, err
	}
	child := o
	child.Isolation = nil
	body, err := json.Marshal(workerLoad{Speech: &workerSpeechLoad{Spec: spec, Options: child}})
	if err != nil {
		return nil, err
	}
	r := &remote{hang: iso.HangTimeout}
	var first *Status
	cfg := iso.config(cmd)
	cfg.Status = r.setStatus
	cfg.Init = func(ctx context.Context, c *isolate.Client) error {
		untrack := trackWorker(o.Isolation, c.Kill)
		defer untrack()
		f, err := c.Call(ctx, &isolate.Frame{Method: "load", Body: body}, false, nil)
		if err != nil {
			return err
		}
		if f.Err != nil {
			return wireError(f.Err)
		}
		st := new(Status)
		if err := json.Unmarshal(f.Body, st); err != nil {
			return err
		}
		if first == nil {
			first = st
		}
		r.setStatus(f.Body)
		return nil
	}
	w, err := isolate.Start(cfg)
	if err != nil {
		return nil, err
	}
	untrack := trackWorker(o.Isolation, w.Kill)
	r.worker = w
	b := &speechBackend{spec: spec, remoteTranscribe: r.transcribe}
	if first != nil && first.Speech != nil {
		b.version, b.info.ModelType, b.info.Multilingual = first.Speech.Version, first.Speech.ModelType, first.Speech.Multilingual
	}
	ep := newSpeechEndpoint(spec, o, b)
	ep.remote = r
	ep.close = func() error {
		err := w.Close()
		untrack()
		return err
	}
	return ep, nil
}

// transcribe runs one request on the worker's native context. The worker
// wrapper chooses it over runSpeech, which also traces and accounts admission.
func (e *endpoint) transcribe(ctx context.Context, req SpeechRequest) (SpeechResult, error) {
	if e.speech == nil || e.speech.transcribe == nil {
		return SpeechResult{}, fmt.Errorf("%w: worker has no speech model", ErrClosed)
	}
	return e.speech.transcribe(ctx, req)
}

// runSpeech is the admission point. It validates before reserving a slot and
// records one sample for every outcome, including validation, queue
// rejection, cancellation and a worker failure.
func (e *endpoint) runSpeech(ctx context.Context, req SpeechRequest) (result SpeechResult, err error) {
	if e.speech == nil {
		return SpeechResult{}, fmt.Errorf("%w: model does not transcribe audio", ErrUnsupported)
	}
	b := e.speech
	ctx, trace := observe.Start(ctx)
	ctx = withRequestLog(ctx, trace.ID())
	var transcribe time.Duration
	defer func() {
		sample := trace.Finish(speechOutcome(err, ctx), 0, 0)
		sample.Model, sample.Backend = e.spec.ID, e.backend
		b.stats.record(sample, result.Audio, len(result.Segments), transcribe)
		observe.Emit(ctx, sample)
		logRequest(ctx, "speech", sample, err)
	}()
	if len(req.Audio) == 0 {
		return SpeechResult{}, fmt.Errorf("%w: audio is required", ErrPolicy)
	}
	if int64(len(req.Audio)) > b.spec.MaxBytes {
		return SpeechResult{}, fmt.Errorf("%w: %w: audio exceeds %d bytes", server.ErrAudioTooLarge, ErrPolicy, b.spec.MaxBytes)
	}
	if err = ctx.Err(); err != nil {
		return SpeechResult{}, err
	}
	trace.Queue()
	if err = e.admission.Acquire(ctx); err != nil {
		return SpeechResult{}, err
	}
	defer e.admission.Release()
	trace.Admit()
	begin := time.Now()
	if b.remoteTranscribe != nil {
		result, err = b.remoteTranscribe(ctx, req)
	} else {
		result, err = b.transcribe(ctx, req)
	}
	transcribe = time.Since(begin)
	if err != nil {
		if ctx.Err() != nil {
			return SpeechResult{}, errors.Join(err, ctx.Err())
		}
		switch {
		case errors.Is(err, ErrWorker), errors.Is(err, ErrClosed), errors.Is(err, ErrPolicy),
			errors.Is(err, ErrUnsupported), errors.Is(err, scheduler.ErrBusy),
			errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		case errors.Is(err, whisper.ErrInvalidParam):
			err = fmt.Errorf("%w: %v", ErrPolicy, err)
		default:
			err = fmt.Errorf("%w: %v", contracts.ErrBackend, err)
		}
		return SpeechResult{}, err
	}
	return result, nil
}

// speechOutcome classifies a finished speech request for counters.
func speechOutcome(err error, ctx context.Context) string {
	switch {
	case err == nil:
		return "ok"
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded), ctx.Err() != nil:
		return "canceled"
	case errors.Is(err, ErrWorker):
		return "error"
	case errors.Is(err, scheduler.ErrBusy), errors.Is(err, ErrBusy):
		return "busy"
	default:
		return "error"
	}
}

func (b *speechBackend) status(e *endpoint) Status {
	s := Status{
		Backend: "whisper", Resident: true, Parallel: 1,
		Active: e.admission.Active(), Queue: e.admission.Queue(), Waiting: e.admission.Waiting(),
		Capabilities: e.caps, Admission: e.admission.Stats(),
		Speech: &SpeechStatus{
			Version: b.version, ModelType: b.info.ModelType, Multilingual: b.info.Multilingual,
			MaxBytes: b.spec.MaxBytes, MaxSeconds: b.spec.MaxSeconds, Stats: b.stats.snapshot(),
		},
	}
	if e.remote != nil {
		e.remote.fill(&s)
		if s.Speech == nil {
			s.Speech = &SpeechStatus{
				Version: b.version, ModelType: b.info.ModelType, Multilingual: b.info.Multilingual,
				MaxBytes: b.spec.MaxBytes, MaxSeconds: b.spec.MaxSeconds,
			}
		}
		// Request counters live on the host so they survive an idle unload.
		s.Speech.Stats = b.stats.snapshot()
	}
	return s
}

// Transcribe runs one speech request on a single-model runtime.
func (r *Runtime) Transcribe(ctx context.Context, req SpeechRequest) (SpeechResult, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.closed {
		return SpeechResult{}, ErrClosed
	}
	return r.ep.runSpeech(ctx, req)
}

// beginSpeechTrace starts the request trace before routing, so a replica
// choice, cold-load wait and pre-admission rejection share one record.
func beginSpeechTrace(ctx context.Context) context.Context {
	ctx, _ = observe.Begin(ctx, "")
	return withRequestLog(ctx, "")
}

// emitSpeechFailure finishes a trace that never reached a speech endpoint.
func emitSpeechFailure(ctx context.Context, id string, err error) {
	t := observe.Pending(ctx)
	if t == nil {
		return
	}
	sample := t.Finish(speechOutcome(err, ctx), 0, 0)
	sample.Model, sample.Backend = id, "whisper"
	observe.Emit(ctx, sample)
	logRequest(ctx, "speech", sample, err)
}

// GenerateTranscription routes one request to a speech model replica. A text
// or image model returns ErrUnsupported.
func (m *Manager) GenerateTranscription(ctx context.Context, id string, req SpeechRequest) (SpeechResult, error) {
	ctx = beginSpeechTrace(ctx)
	for attempt := 0; ; attempt++ {
		m.mu.Lock()
		svc := m.models[id]
		m.mu.Unlock()
		if svc == nil {
			err := fmt.Errorf("unknown model %q", id)
			emitSpeechFailure(ctx, id, err)
			return SpeechResult{}, err
		}
		if svc.speech == nil {
			err := fmt.Errorf("%w: model %q does not transcribe audio", ErrUnsupported, id)
			emitSpeechFailure(ctx, id, err)
			return SpeechResult{}, err
		}
		res, err := m.serveSpeech(ctx, svc, req)
		if !errors.Is(err, errRetired) || attempt == 3 {
			if errors.Is(err, errRetired) {
				// serveSpeech leaves a retryable rejection unrecorded; the
				// final attempt still has to appear in the ring.
				emitSpeechFailure(ctx, svc.config.ID, err)
			}
			return res, err
		}
	}
}

func (m *Manager) serveSpeech(ctx context.Context, svc *service, req SpeechRequest) (SpeechResult, error) {
	e, ep, err := m.acquireRoute(ctx, svc, -1, cache.PrefixKey{}, cache.Identity{}, "")
	if err != nil {
		if !errors.Is(err, errRetired) {
			emitSpeechFailure(ctx, svc.config.ID, err)
		}
		if !errors.Is(err, ErrBusy) && !errors.Is(err, ErrClosed) && ctx.Err() == nil {
			err = fmt.Errorf("%w: %w", contracts.ErrBackend, err)
		}
		return SpeechResult{}, err
	}
	defer m.release(e)
	return ep.runSpeech(ctx, req)
}

func (m *Manager) speechRoute(id string) server.SpeechRun {
	return func(ctx context.Context, req SpeechRequest) (SpeechResult, error) {
		return m.GenerateTranscription(ctx, id, req)
	}
}

// OpenSpeech loads one trusted whisper model for native Transcribe calls. It
// always runs in a worker.
func OpenSpeech(cfg SpeechModel, opts CPUOptions) (*Runtime, error) {
	spec, err := ResolveSpeechModel(ModelConfig{Speech: &cfg, Options: opts})
	if err != nil {
		return nil, err
	}
	opts, err = speechOptions(opts)
	if err != nil {
		return nil, err
	}
	ep, err := loadSpeechModel(spec, opts)
	if err != nil {
		return nil, err
	}
	return &Runtime{id: spec.ID, ep: ep}, nil
}

// loadSpeechModel is the seam tests replace with a fake worker connector.
var loadSpeechModel = loadSpeech
