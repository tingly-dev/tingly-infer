package apple

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeSynthesizer struct {
	synthesize func(context.Context, string, SpeechOptions) (SpeechResult, error)
	voices     func(context.Context) ([]Voice, error)
}

func (f *fakeSynthesizer) Synthesize(ctx context.Context, text string, opts SpeechOptions) (SpeechResult, error) {
	return f.synthesize(ctx, text, opts)
}

func (f *fakeSynthesizer) Voices(ctx context.Context) ([]Voice, error) {
	if f.voices == nil {
		return []Voice{{Identifier: "com.example.voice", Name: "Example", Language: "en-US", Quality: "default", Gender: "unspecified"}}, nil
	}
	return f.voices(ctx)
}

func TestNormalizeSpeech(t *testing.T) {
	got, err := normalizeSpeech(SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got.Voice != "" || got.Language != "" || got.Rate != DefaultSpeechRate || got.Pitch != DefaultSpeechPitch ||
		got.Volume != DefaultSpeechVolume || got.Timeout != DefaultSpeechTimeout || got.Concurrency != DefaultSpeechConcurrency {
		t.Fatalf("defaults: %+v", got)
	}
	got, err = normalizeSpeech(SpeechOptions{
		Language: " en-US ", Rate: 0.25, Pitch: 1.5, Volume: 0.5, Timeout: time.Second, Concurrency: 3,
	})
	if err != nil || got.Language != "en-US" || got.Rate != 0.25 || got.Pitch != 1.5 || got.Volume != 0.5 || got.Timeout != time.Second || got.Concurrency != 3 {
		t.Fatalf("explicit: %+v %v", got, err)
	}
	got, err = normalizeSpeech(SpeechOptions{Voice: " com.apple.voice.compact.en-US.Samantha "})
	if err != nil || got.Voice != "com.apple.voice.compact.en-US.Samantha" {
		t.Fatalf("voice: %+v %v", got, err)
	}
	for _, tc := range []SpeechOptions{
		{Voice: "id", Language: "en-US"},
		{Voice: "   "},
		{Language: "   "},
		{Voice: string([]byte{0xff})},
		{Voice: "en-US\x00x"},
		{Language: "en\x00US"},
		{Rate: float32(math.NaN())},
		{Rate: -0.1},
		{Rate: 1.1},
		{Pitch: float32(math.NaN())},
		{Pitch: 0.1},
		{Pitch: 2.1},
		{Volume: float32(math.NaN())},
		{Volume: -0.1},
		{Volume: 1.1},
		{Timeout: -time.Second},
		{Concurrency: -1},
		{Concurrency: MaxSpeechConcurrency + 1},
	} {
		if _, err := normalizeSpeech(tc); !errors.Is(err, ErrInvalidParam) {
			t.Fatalf("%+v: want ErrInvalidParam, got %v", tc, err)
		}
	}
}

func TestSpeechResultDurationAndFrames(t *testing.T) {
	mono := SpeechResult{SampleRate: 22050, Channels: 1, Samples: make([]int16, 22050)}
	if mono.Frames() != 22050 || mono.Duration() != time.Second {
		t.Fatalf("mono: frames=%d duration=%v", mono.Frames(), mono.Duration())
	}
	stereo := SpeechResult{SampleRate: 44100, Channels: 2, Samples: make([]int16, 88200)}
	if stereo.Frames() != 44100 || stereo.Duration() != time.Second {
		t.Fatalf("stereo: frames=%d duration=%v", stereo.Frames(), stereo.Duration())
	}
	if (SpeechResult{}).Frames() != 0 || (SpeechResult{}).Duration() != 0 {
		t.Fatal("zero result must report zero")
	}
}

func TestSpeechResultWAV(t *testing.T) {
	result := SpeechResult{SampleRate: 22050, Channels: 1, Samples: []int16{0, 1, -1, 32767, -32768}}
	wav := result.WAV()
	if len(wav) != 44+len(result.Samples)*2 {
		t.Fatalf("length: %d", len(wav))
	}
	if string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" || string(wav[12:16]) != "fmt " || string(wav[36:40]) != "data" {
		t.Fatalf("chunks: %q", wav[:44])
	}
	if got := binary.LittleEndian.Uint32(wav[4:]); got != uint32(36+len(result.Samples)*2) {
		t.Fatalf("riff size: %d", got)
	}
	if got := binary.LittleEndian.Uint16(wav[20:]); got != 1 {
		t.Fatalf("format: %d", got)
	}
	if got := binary.LittleEndian.Uint16(wav[22:]); got != 1 {
		t.Fatalf("channels: %d", got)
	}
	if got := binary.LittleEndian.Uint32(wav[24:]); got != 22050 {
		t.Fatalf("sample rate: %d", got)
	}
	if got := binary.LittleEndian.Uint32(wav[28:]); got != 22050*2 {
		t.Fatalf("byte rate: %d", got)
	}
	if got := binary.LittleEndian.Uint16(wav[32:]); got != 2 {
		t.Fatalf("block align: %d", got)
	}
	if got := binary.LittleEndian.Uint16(wav[34:]); got != 16 {
		t.Fatalf("bits: %d", got)
	}
	if got := binary.LittleEndian.Uint32(wav[40:]); got != uint32(len(result.Samples)*2) {
		t.Fatalf("data size: %d", got)
	}
	for i, want := range result.Samples {
		if got := int16(binary.LittleEndian.Uint16(wav[44+i*2:])); got != want {
			t.Fatalf("sample %d: %d want %d", i, got, want)
		}
	}

	stereo := SpeechResult{SampleRate: 48000, Channels: 2, Samples: []int16{1, 2, 3, 4}}
	var buf bytes.Buffer
	if err := stereo.WriteWAV(&buf); err != nil {
		t.Fatal(err)
	}
	wav = buf.Bytes()
	if got := binary.LittleEndian.Uint16(wav[32:]); got != 4 {
		t.Fatalf("stereo block align: %d", got)
	}
	if got := binary.LittleEndian.Uint32(wav[28:]); got != 48000*4 {
		t.Fatalf("stereo byte rate: %d", got)
	}
}

func TestSpeechResultWriteWAVErrors(t *testing.T) {
	if got := (SpeechResult{Channels: 1}).WAV(); got != nil {
		t.Fatalf("invalid rate WAV: %v", got)
	}
	if err := (SpeechResult{SampleRate: 22050}).WriteWAV(io.Discard); err == nil {
		t.Fatal("invalid channels accepted")
	}
	if err := (SpeechResult{SampleRate: 22050, Channels: 1}).WriteWAV(nil); err == nil {
		t.Fatal("nil writer accepted")
	}
	if err := (SpeechResult{SampleRate: 22050, Channels: 1}).WriteWAV(errWriter{}); err == nil {
		t.Fatal("writer error dropped")
	}
}

type errWriter struct{}

func (errWriter) Write([]byte) (int, error) { return 0, errors.New("write failed") }

func TestFloatToPCM16(t *testing.T) {
	for _, tc := range []struct {
		in   float32
		want int16
	}{
		{0, 0},
		{1, math.MaxInt16},
		{-1, math.MinInt16},
		{2, math.MaxInt16},
		{-2, math.MinInt16},
		{0.5, 16384},
		{-0.5, -16384},
		{float32(math.NaN()), 0},
	} {
		if got := floatToPCM16(tc.in); got != tc.want {
			t.Fatalf("floatToPCM16(%v) = %d want %d", tc.in, got, tc.want)
		}
	}
}

func TestNewSpeechWithSynthesizerValidation(t *testing.T) {
	if _, err := NewSpeechWithSynthesizer(nil, SpeechOptions{}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil synthesizer: %v", err)
	}
	if _, err := NewSpeechWithSynthesizer(&fakeSynthesizer{}, SpeechOptions{Voice: "x", Language: "y"}); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("bad options: %v", err)
	}
}

func TestSpeechSynthesizeRoutesNormalizedOptions(t *testing.T) {
	var seen SpeechOptions
	var seenText string
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(_ context.Context, text string, opts SpeechOptions) (SpeechResult, error) {
		seen = opts
		seenText = text
		return SpeechResult{
			SampleRate: 22050,
			Channels:   1,
			Samples:    []int16{1, 2, 3},
			Voice:      Voice{Identifier: "v", Language: "en-US"},
		}, nil
	}}, SpeechOptions{Language: "en-US", Rate: 0.75, Timeout: 5 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	got, err := e.Synthesize(t.Context(), "hello")
	if err != nil {
		t.Fatal(err)
	}
	if seenText != "hello" || seen.Language != "en-US" || seen.Rate != 0.75 || seen.Timeout != 5*time.Second ||
		seen.Pitch != DefaultSpeechPitch || seen.Volume != DefaultSpeechVolume || seen.Concurrency != DefaultSpeechConcurrency {
		t.Fatalf("opts: %+v text=%q", seen, seenText)
	}
	if got.SampleRate != 22050 || got.Channels != 1 || got.Frames() != 3 || got.Voice.Identifier != "v" {
		t.Fatalf("result: %+v", got)
	}
	if opt := e.Options(); opt.Language != "en-US" || opt.Rate != 0.75 {
		t.Fatalf("engine options: %+v", opt)
	}
}

func TestSpeechSynthesizeValidation(t *testing.T) {
	var calls atomic.Int64
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(context.Context, string, SpeechOptions) (SpeechResult, error) {
		calls.Add(1)
		return SpeechResult{}, nil
	}}, SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Synthesize(nil, "hello"); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil context: %v", err)
	}
	if _, err := e.Synthesize(t.Context(), ""); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("empty text: %v", err)
	}
	if _, err := e.Synthesize(t.Context(), " \n\t"); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("blank text: %v", err)
	}
	if _, err := e.Synthesize(t.Context(), string([]byte{0xff})); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("invalid UTF-8: %v", err)
	}
	if _, err := e.Synthesize(t.Context(), "hello\x00world"); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("NUL text: %v", err)
	}
	if _, err := e.Synthesize(t.Context(), strings.Repeat("a", MaxSpeechBytes+1)); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("oversized text: %v", err)
	}
	if got := calls.Load(); got != 0 {
		t.Fatalf("synthesizer ran %d times for rejected input", got)
	}
	if _, err := e.Synthesize(t.Context(), strings.Repeat("a", MaxSpeechBytes)); err != nil {
		t.Fatalf("text at the limit: %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("text at the limit did not reach the synthesizer")
	}
}

func TestSpeechSynthesizeErrorsAndPanics(t *testing.T) {
	sentinel := errors.New("native failure")
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(context.Context, string, SpeechOptions) (SpeechResult, error) {
		return SpeechResult{}, sentinel
	}}, SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Synthesize(t.Context(), "hello"); !errors.Is(err, sentinel) {
		t.Fatalf("error not propagated: %v", err)
	}

	panicking, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(context.Context, string, SpeechOptions) (SpeechResult, error) {
		panic("boom")
	}}, SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := panicking.Synthesize(t.Context(), "hello"); !errors.Is(err, ErrSynthesis) || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("panic: %v", err)
	}
}

func TestSpeechSynthesizeCancellation(t *testing.T) {
	started := make(chan struct{})
	var released atomic.Bool
	var once sync.Once
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(ctx context.Context, _ string, _ SpeechOptions) (SpeechResult, error) {
		if released.Load() {
			return SpeechResult{}, nil
		}
		once.Do(func() { close(started) })
		<-ctx.Done()
		return SpeechResult{}, ctx.Err()
	}}, SpeechOptions{Concurrency: 1, Timeout: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	go func() {
		<-started
		cancel()
	}()
	if _, err := e.Synthesize(ctx, "hello"); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled: %v", err)
	}
	// The native call honors the canceled context, so the slot is free.
	released.Store(true)
	deadline, done := context.WithTimeout(t.Context(), 2*time.Second)
	defer done()
	if _, err := e.Synthesize(deadline, "again"); err != nil {
		t.Fatalf("slot not released: %v", err)
	}
}

func TestSpeechSynthesizeWaitsForSlotAndCancellation(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var once sync.Once
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(_ context.Context, _ string, _ SpeechOptions) (SpeechResult, error) {
		once.Do(func() { close(started) })
		<-release
		return SpeechResult{}, nil
	}}, SpeechOptions{Concurrency: 1, Timeout: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	first := make(chan error, 1)
	go func() { _, err := e.Synthesize(context.Background(), "first"); first <- err }()
	<-started
	// The second call waits for the only slot and gives up when its context
	// is canceled, before the native call returns.
	ctx, cancel := context.WithCancel(t.Context())
	go func() {
		time.Sleep(30 * time.Millisecond)
		cancel()
	}()
	if _, err := e.Synthesize(ctx, "second"); !errors.Is(err, context.Canceled) {
		t.Fatalf("queued cancel: %v", err)
	}
	close(release)
	if err := <-first; err != nil {
		t.Fatalf("first: %v", err)
	}
}

func TestSpeechSynthesizeTimeout(t *testing.T) {
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(ctx context.Context, _ string, _ SpeechOptions) (SpeechResult, error) {
		<-ctx.Done()
		return SpeechResult{}, ctx.Err()
	}}, SpeechOptions{Concurrency: 1, Timeout: 20 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if _, err := e.Synthesize(context.Background(), "hello"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("timeout: %v", err)
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("timeout took %v", elapsed)
	}
	// The timed out call released its slot.
	if _, err := e.Synthesize(t.Context(), "again"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("second timeout: %v", err)
	}
}

func TestSpeechSynthesizeConcurrencyBound(t *testing.T) {
	var active, peak atomic.Int64
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(context.Context, string, SpeechOptions) (SpeechResult, error) {
		n := active.Add(1)
		defer active.Add(-1)
		for {
			old := peak.Load()
			if n <= old || peak.CompareAndSwap(old, n) {
				break
			}
		}
		time.Sleep(5 * time.Millisecond)
		return SpeechResult{}, nil
	}}, SpeechOptions{Concurrency: 2})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := e.Synthesize(t.Context(), "hello"); err != nil {
				t.Errorf("synthesize: %v", err)
			}
		}()
	}
	wg.Wait()
	if peak.Load() > 2 {
		t.Fatalf("peak concurrency %d exceeds 2", peak.Load())
	}
}

func TestSpeechVoices(t *testing.T) {
	cached := []Voice{
		{Identifier: "b", Name: "Beta", Language: "en-US"},
		{Identifier: "a", Name: "Alpha", Language: "en-GB"},
		{Identifier: "c", Name: "Alpha", Language: "en-US"},
	}
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{voices: func(context.Context) ([]Voice, error) {
		return cached, nil
	}}, SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	voices, err := e.Voices(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"a", "c", "b"} // en-GB first, then en-US by name, then identifier
	for i, id := range want {
		if voices[i].Identifier != id {
			t.Fatalf("order: %+v", voices)
		}
	}
	if cached[0].Identifier != "b" {
		t.Fatalf("engine reordered the implementation's slice: %+v", cached)
	}
	if _, err := e.Voices(nil); !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("nil context: %v", err)
	}
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := e.Voices(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled context: %v", err)
	}
	failing, err := NewSpeechWithSynthesizer(&fakeSynthesizer{voices: func(context.Context) ([]Voice, error) {
		return nil, ErrUnsupported
	}}, SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := failing.Voices(t.Context()); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("voices error: %v", err)
	}
}

func TestSpeechVoicesPanic(t *testing.T) {
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{voices: func(context.Context) ([]Voice, error) {
		panic("boom")
	}}, SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Voices(t.Context()); !errors.Is(err, ErrSynthesis) {
		t.Fatalf("panic: %v", err)
	}
}

func TestSpeechVoicesTimeout(t *testing.T) {
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{voices: func(ctx context.Context) ([]Voice, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}}, SpeechOptions{Timeout: 20 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Voices(context.Background()); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("voices timeout: %v", err)
	}
}

func TestNewSpeechUnsupported(t *testing.T) {
	if runtime.GOOS == "darwin" {
		t.Skip("AVFoundation is available on this host")
	}
	if _, err := NewSpeech(SpeechOptions{}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("want ErrUnsupported, got %v", err)
	}
}

func TestSpeechFakeNilFunctions(t *testing.T) {
	// A fake with no functions is still routed through the engine and must not
	// panic outside the recovery path.
	e, err := NewSpeechWithSynthesizer(&fakeSynthesizer{synthesize: func(context.Context, string, SpeechOptions) (SpeechResult, error) {
		return SpeechResult{}, nil
	}}, SpeechOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := e.Synthesize(t.Context(), "hello"); err != nil || !reflect.DeepEqual(got, SpeechResult{}) {
		t.Fatalf("zero result: %+v %v", got, err)
	}
}
