package apple

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
)

// SpeechTTS is the capability name reported by Capabilities for Apple
// AVSpeechSynthesizer text-to-speech.
const SpeechTTS = "apple-avspeech.tts"

// MaxSpeechBytes bounds one utterance at 16 KiB of UTF-8 text. Longer text
// should be split by the caller: a single native utterance holds the entire
// result in memory and cannot be streamed from this API.
const MaxSpeechBytes = 16 << 10

// Speech defaults. The zero value of SpeechOptions selects all of them.
const (
	// DefaultSpeechRate is AVSpeechUtteranceDefaultSpeechRate.
	DefaultSpeechRate float32 = 0.5
	// DefaultSpeechPitch is the utterance's baseline pitch multiplier.
	DefaultSpeechPitch float32 = 1
	// DefaultSpeechVolume is full volume.
	DefaultSpeechVolume float32 = 1
	// DefaultSpeechConcurrency allows one native synthesis at a time.
	// AVSpeechSynthesizer is a system service and each call owns an OS
	// thread and a run loop, so serial execution is the safe default.
	DefaultSpeechConcurrency = 1
	// MaxSpeechConcurrency caps SpeechOptions.Concurrency.
	MaxSpeechConcurrency = 4
	// DefaultSpeechTimeout bounds one Synthesize or Voices call when
	// SpeechOptions.Timeout is zero. A call that never receives a buffer or
	// a delegate completion fails with the context deadline instead of
	// holding its concurrency slot forever.
	DefaultSpeechTimeout = 2 * time.Minute
	// MinSpeechPitch and MaxSpeechPitch bound the pitch multiplier.
	MinSpeechPitch float32 = 0.5
	MaxSpeechPitch float32 = 2
)

// ErrSynthesis means AVFoundation loaded but one utterance could not be
// produced: the framework rejected it, returned an unsupported buffer or no
// audio at all. The capability stays usable.
var ErrSynthesis = errors.New("apple: speech synthesis failed")

// SpeechOptions configures one SpeechEngine. The zero value selects the
// system default voice, rate 0.5, pitch 1, full volume, one concurrent call
// and a two minute timeout.
type SpeechOptions struct {
	// Voice is an installed voice identifier such as
	// "com.apple.voice.compact.en-US.Samantha". It is mutually exclusive
	// with Language. Use SpeechEngine.Voices to list identifiers.
	Voice string `json:"voice,omitempty"`
	// Language is a BCP-47 language such as "en-US". AVFoundation picks the
	// best installed voice for it; an unavailable language is rejected
	// instead of silently using another voice.
	Language string `json:"language,omitempty"`
	// Rate is the speaking rate in [0,1]. Zero selects DefaultSpeechRate.
	Rate float32 `json:"rate,omitempty"`
	// Pitch is the pitch multiplier in [MinSpeechPitch,MaxSpeechPitch].
	// Zero selects DefaultSpeechPitch.
	Pitch float32 `json:"pitch,omitempty"`
	// Volume is the output volume in [0,1]. Zero selects
	// DefaultSpeechVolume.
	Volume float32 `json:"volume,omitempty"`
	// Timeout bounds one Synthesize or Voices call, including time spent
	// waiting for a concurrency slot. Zero selects DefaultSpeechTimeout; the
	// caller's context deadline still wins when it is earlier.
	Timeout time.Duration `json:"timeout,omitempty"`
	// Concurrency bounds simultaneous native syntheses. Zero uses
	// DefaultSpeechConcurrency; values above MaxSpeechConcurrency are
	// rejected.
	Concurrency int `json:"concurrency,omitempty"`
}

// Voice describes one installed system voice. The zero value means the
// system default voice was used and the framework did not report one.
type Voice struct {
	Identifier string `json:"identifier,omitempty"`
	Name       string `json:"name,omitempty"`
	Language   string `json:"language,omitempty"`
	// Quality is "default", "enhanced" or "premium".
	Quality string `json:"quality,omitempty"`
	// Gender is "unspecified", "male" or "female".
	Gender string `json:"gender,omitempty"`
}

// SpeechResult is one synthesized utterance as interleaved 16-bit PCM.
// Samples is excluded from JSON because a result can hold minutes of audio;
// write it with WAV or WriteWAV instead.
type SpeechResult struct {
	SampleRate int     `json:"sample_rate"`
	Channels   int     `json:"channels"`
	Samples    []int16 `json:"-"`
	// Voice is the voice AVFoundation used. It is zero when the system
	// default voice was selected.
	Voice Voice `json:"voice,omitzero"`
}

// Frames returns the number of sample frames in the result.
func (r SpeechResult) Frames() int {
	if r.Channels <= 0 {
		return 0
	}
	return len(r.Samples) / r.Channels
}

// Duration returns the playback length of the result.
func (r SpeechResult) Duration() time.Duration {
	if r.SampleRate <= 0 || r.Channels <= 0 {
		return 0
	}
	return time.Duration(float64(r.Frames()) / float64(r.SampleRate) * float64(time.Second))
}

// WAV encodes the result as a 16-bit PCM RIFF/WAVE file. It returns nil when
// the result is too large for WAV's 32-bit size fields or its format is
// invalid; use WriteWAV to see the error.
func (r SpeechResult) WAV() []byte {
	var buf bytes.Buffer
	if err := r.WriteWAV(&buf); err != nil {
		return nil
	}
	return buf.Bytes()
}

// WriteWAV writes the result as a 16-bit PCM RIFF/WAVE file.
func (r SpeechResult) WriteWAV(w io.Writer) error {
	if w == nil {
		return errors.New("apple: nil WAV writer")
	}
	if r.SampleRate <= 0 {
		return fmt.Errorf("apple: invalid WAV sample rate %d", r.SampleRate)
	}
	if r.Channels <= 0 || r.Channels > math.MaxUint16 {
		return fmt.Errorf("apple: invalid WAV channel count %d", r.Channels)
	}
	dataLen := int64(len(r.Samples)) * 2
	if dataLen > math.MaxUint32-36 {
		return fmt.Errorf("apple: %d bytes of audio do not fit a WAV file", dataLen)
	}
	var header [44]byte
	copy(header[0:], "RIFF")
	binary.LittleEndian.PutUint32(header[4:], uint32(36+dataLen))
	copy(header[8:], "WAVE")
	copy(header[12:], "fmt ")
	binary.LittleEndian.PutUint32(header[16:], 16) // PCM chunk size
	binary.LittleEndian.PutUint16(header[20:], 1)  // PCM
	binary.LittleEndian.PutUint16(header[22:], uint16(r.Channels))
	binary.LittleEndian.PutUint32(header[24:], uint32(r.SampleRate))
	binary.LittleEndian.PutUint32(header[28:], uint32(r.SampleRate*r.Channels*2))
	binary.LittleEndian.PutUint16(header[32:], uint16(r.Channels*2))
	binary.LittleEndian.PutUint16(header[34:], 16)
	copy(header[36:], "data")
	binary.LittleEndian.PutUint32(header[40:], uint32(dataLen))
	if _, err := w.Write(header[:]); err != nil {
		return err
	}
	const chunk = 16 << 10 // bytes per write
	out := make([]byte, 0, chunk)
	for _, sample := range r.Samples {
		out = append(out, byte(sample), byte(sample>>8))
		if len(out) == cap(out) {
			if _, err := w.Write(out); err != nil {
				return err
			}
			out = out[:0]
		}
	}
	if len(out) > 0 {
		_, err := w.Write(out)
		return err
	}
	return nil
}

// Synthesizer is the platform engine behind a SpeechEngine. Implementations
// receive normalized options, must honor ctx and must be safe for concurrent
// calls when the engine's concurrency bound allows them.
type Synthesizer interface {
	// Synthesize renders text into PCM. A canceled or timed out context
	// stops the native work and returns its error.
	Synthesize(ctx context.Context, text string, opts SpeechOptions) (SpeechResult, error)
	// Voices lists the voices installed on the host.
	Voices(ctx context.Context) ([]Voice, error)
}

// SpeechEngine is one configured text-to-speech capability. Create it once
// and share it: it owns the concurrency bound and carries no per-request
// state.
type SpeechEngine struct {
	syn  Synthesizer
	opts SpeechOptions
	sem  chan struct{}
}

// NewSpeech opens the host-native synthesizer. On macOS it loads
// AVFoundation through purego; elsewhere, and when the framework or class is
// missing, it returns an error wrapping ErrUnsupported or ErrUnavailable.
func NewSpeech(opts SpeechOptions) (*SpeechEngine, error) {
	normalized, err := normalizeSpeech(opts)
	if err != nil {
		return nil, err
	}
	syn, err := newNativeSpeech(normalized)
	if err != nil {
		return nil, err
	}
	return &SpeechEngine{syn: syn, opts: normalized, sem: make(chan struct{}, normalized.Concurrency)}, nil
}

// NewSpeechWithSynthesizer builds a SpeechEngine around a caller-supplied
// Synthesizer. It is the injection point for tests on hosts without
// AVFoundation; the fake is still subject to option normalization, text
// validation and the concurrency bound.
func NewSpeechWithSynthesizer(syn Synthesizer, opts SpeechOptions) (*SpeechEngine, error) {
	if syn == nil {
		return nil, errInvalidParam("nil synthesizer")
	}
	normalized, err := normalizeSpeech(opts)
	if err != nil {
		return nil, err
	}
	return &SpeechEngine{syn: syn, opts: normalized, sem: make(chan struct{}, normalized.Concurrency)}, nil
}

// Options returns a copy of the normalized configuration this engine uses.
func (e *SpeechEngine) Options() SpeechOptions { return e.opts }

// Synthesize renders one text into 16-bit PCM. Empty or oversized text is
// rejected before any native call. The native call runs on the caller's
// goroutine, so a caller that pins its OS thread (for example the CLI, or a
// TB main-thread dispatcher) lets AVFoundation deliver buffers to that
// thread's run loop. A canceled or timed out context is observed by the
// synthesizer, which stops and then returns its context error; the
// concurrency slot is held until it really returns.
func (e *SpeechEngine) Synthesize(ctx context.Context, text string) (result SpeechResult, err error) {
	if ctx == nil {
		return SpeechResult{}, errInvalidParam("nil context")
	}
	if strings.TrimSpace(text) == "" {
		return SpeechResult{}, errInvalidParam("empty text")
	}
	if len(text) > MaxSpeechBytes {
		return SpeechResult{}, errInvalidParam("text is %d bytes, above the %d byte limit", len(text), MaxSpeechBytes)
	}
	if strings.IndexByte(text, 0) >= 0 {
		return SpeechResult{}, errInvalidParam("text contains a NUL byte")
	}
	if !utf8.ValidString(text) {
		return SpeechResult{}, errInvalidParam("text is not valid UTF-8")
	}
	runCtx := ctx
	if e.opts.Timeout > 0 {
		var cancel context.CancelFunc
		runCtx, cancel = context.WithTimeout(ctx, e.opts.Timeout)
		defer cancel()
	}
	select {
	case e.sem <- struct{}{}:
	case <-runCtx.Done():
		return SpeechResult{}, runCtx.Err()
	}
	defer func() { <-e.sem }()
	if err := runCtx.Err(); err != nil {
		return SpeechResult{}, err
	}
	defer func() {
		if r := recover(); r != nil {
			result = SpeechResult{}
			err = fmt.Errorf("%w: native panic: %v", ErrSynthesis, r)
		}
	}()
	return e.syn.Synthesize(runCtx, text, e.opts)
}

// Voices lists installed system voices sorted by language, then name. The
// native framework decides which voices are installed. The native call runs in
// a goroutine so a wedged speech service cannot block the caller past its
// context; the returned slice is a clone, so an implementation may keep and
// reuse its own list.
func (e *SpeechEngine) Voices(ctx context.Context) ([]Voice, error) {
	if ctx == nil {
		return nil, errInvalidParam("nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	runCtx := ctx
	if e.opts.Timeout > 0 {
		var cancel context.CancelFunc
		runCtx, cancel = context.WithTimeout(ctx, e.opts.Timeout)
		defer cancel()
	}
	type outcome struct {
		voices []Voice
		err    error
	}
	// Voices shares the synthesis concurrency semaphore: a native call can
	// outlive a timed-out caller, and without a bound repeated timeouts would
	// accumulate locked OS threads and autorelease pools.
	select {
	case e.sem <- struct{}{}:
	case <-runCtx.Done():
		return nil, runCtx.Err()
	}
	done := make(chan outcome, 1)
	go func() {
		defer func() { <-e.sem }()
		var out outcome
		func() {
			defer func() {
				if r := recover(); r != nil {
					out.voices = nil
					out.err = fmt.Errorf("%w: native panic: %v", ErrSynthesis, r)
				}
			}()
			out.voices, out.err = e.syn.Voices(runCtx)
		}()
		done <- out
	}()
	select {
	case out := <-done:
		if out.err != nil {
			return nil, out.err
		}
		voices := slices.Clone(out.voices)
		sort.SliceStable(voices, func(i, j int) bool {
			if voices[i].Language != voices[j].Language {
				return voices[i].Language < voices[j].Language
			}
			if voices[i].Name != voices[j].Name {
				return voices[i].Name < voices[j].Name
			}
			return voices[i].Identifier < voices[j].Identifier
		})
		return voices, nil
	case <-runCtx.Done():
		return nil, runCtx.Err()
	}
}

// floatToPCM16 converts one normalized float sample to 16-bit PCM. Values
// outside [-1,1] are clipped and NaN becomes silence.
func floatToPCM16(v float32) int16 {
	switch {
	case v >= 1:
		return math.MaxInt16
	case v <= -1:
		return math.MinInt16
	case v != v: // NaN
		return 0
	default:
		return int16(math.Round(float64(v) * math.MaxInt16))
	}
}

// normalizeSpeech validates and completes one SpeechOptions value. It never
// looks at the host, so the same rules apply to the native synthesizer and to
// test fakes.
func normalizeSpeech(o SpeechOptions) (SpeechOptions, error) {
	var err error
	o.Voice, err = normalizeSpeechName("voice", o.Voice)
	if err != nil {
		return o, err
	}
	o.Language, err = normalizeSpeechName("language", o.Language)
	if err != nil {
		return o, err
	}
	if o.Voice != "" && o.Language != "" {
		return o, errInvalidParam("voice and language are mutually exclusive")
	}
	if math.IsNaN(float64(o.Rate)) || o.Rate < 0 || o.Rate > 1 {
		return o, errInvalidParam("rate %v is outside [0,1]", o.Rate)
	}
	if o.Rate == 0 {
		o.Rate = DefaultSpeechRate
	}
	if math.IsNaN(float64(o.Pitch)) || (o.Pitch != 0 && (o.Pitch < MinSpeechPitch || o.Pitch > MaxSpeechPitch)) {
		return o, errInvalidParam("pitch %v is outside [%v,%v]", o.Pitch, MinSpeechPitch, MaxSpeechPitch)
	}
	if o.Pitch == 0 {
		o.Pitch = DefaultSpeechPitch
	}
	if math.IsNaN(float64(o.Volume)) || o.Volume < 0 || o.Volume > 1 {
		return o, errInvalidParam("volume %v is outside [0,1]", o.Volume)
	}
	if o.Volume == 0 {
		o.Volume = DefaultSpeechVolume
	}
	if o.Timeout < 0 {
		return o, errInvalidParam("negative timeout %v", o.Timeout)
	}
	if o.Timeout == 0 {
		o.Timeout = DefaultSpeechTimeout
	}
	if o.Concurrency < 0 || o.Concurrency > MaxSpeechConcurrency {
		return o, errInvalidParam("concurrency %d is outside [0,%d]", o.Concurrency, MaxSpeechConcurrency)
	}
	if o.Concurrency == 0 {
		o.Concurrency = DefaultSpeechConcurrency
	}
	return o, nil
}

// normalizeSpeechName trims one voice or language selector. An explicitly
// blank value is a mistake rather than a request for the default.
func normalizeSpeechName(field, value string) (string, error) {
	if value == "" {
		return "", nil
	}
	trimmed := strings.TrimSpace(value)
	if trimmed == "" {
		return "", errInvalidParam("blank %s", field)
	}
	if !utf8.ValidString(trimmed) {
		return "", errInvalidParam("%s is not valid UTF-8", field)
	}
	if strings.IndexByte(trimmed, 0) >= 0 {
		return "", errInvalidParam("%s contains a NUL byte", field)
	}
	return trimmed, nil
}
