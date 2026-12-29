//go:build darwin

package apple

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestSpeechVoices Darwin lists the installed system voices. A Mac always
// ships at least one compact voice; an empty list means AVFoundation itself
// is misconfigured and the test should say so rather than skip silently.
func TestSpeechVoicesDarwin(t *testing.T) {
	engine, err := NewSpeech(SpeechOptions{})
	if err != nil {
		t.Fatalf("NewSpeech: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	voices, err := engine.Voices(ctx)
	if err != nil {
		t.Fatalf("Voices: %v", err)
	}
	if len(voices) == 0 {
		t.Fatal("no installed voices; install one in System Settings > Accessibility > Spoken Content")
	}
	var english bool
	for _, voice := range voices {
		if voice.Identifier == "" || voice.Language == "" {
			t.Errorf("incomplete voice: %+v", voice)
		}
		if voice.Language == "en-US" {
			english = true
		}
	}
	if !english {
		t.Logf("no en-US voice among %d installed voices; tests using en-US may fail", len(voices))
	}
	t.Logf("%d voices, first: %+v", len(voices), voices[0])
}

// TestSpeechSynthesize renders real audio on a Mac and checks that it is
// plausible speech: the format is sane, the duration matches a sentence, the
// waveform is not silent and the WAV header is well formed.
//
// AVSpeechSynthesizer renders a sentence in well under a second once its
// main-thread callbacks are serviced (TestMain runs the tests through Main),
// so 20 s is a generous bound; a timeout error says how many buffers arrived.
func TestSpeechSynthesizeDarwin(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	probe, err := NewSpeech(SpeechOptions{})
	if err != nil {
		t.Fatalf("NewSpeech: %v", err)
	}
	voices, err := probe.Voices(ctx)
	if err != nil {
		t.Fatalf("Voices: %v", err)
	}
	if len(voices) == 0 {
		t.Skip("no installed voices; install one in System Settings > Accessibility > Spoken Content")
	}
	voice := voices[0]
	for _, candidate := range voices {
		if strings.HasPrefix(candidate.Language, "en") {
			voice = candidate
			break
		}
	}
	if voice.Identifier == "" {
		t.Skip("installed voice has no identifier")
	}
	engine, err := NewSpeech(SpeechOptions{Voice: voice.Identifier, Rate: 0.5, Timeout: 20 * time.Second})
	if err != nil {
		t.Fatalf("NewSpeech: %v", err)
	}
	result, err := engine.Synthesize(ctx, "Hello from Tingly Infer. This is Apple speech synthesis running on this Mac.")
	if err != nil {
		t.Fatalf("Synthesize: %v", err)
	}
	if result.SampleRate < 8000 || result.SampleRate > 192000 {
		t.Fatalf("sample rate: %d", result.SampleRate)
	}
	if result.Channels < 1 || result.Channels > 8 {
		t.Fatalf("channels: %d", result.Channels)
	}
	if len(result.Samples) == 0 {
		t.Fatal("no samples")
	}
	if frames := result.Frames(); frames < result.SampleRate/2 {
		t.Fatalf("only %d frames: %v", frames, result.Duration())
	}
	var loud int
	for _, sample := range result.Samples {
		if sample > 200 || sample < -200 {
			loud++
		}
	}
	if loud < len(result.Samples)/100 {
		t.Fatalf("audio looks silent: %d of %d samples above the threshold", loud, len(result.Samples))
	}
	wav := result.WAV()
	if len(wav) != 44+len(result.Samples)*2 {
		t.Fatalf("WAV length %d for %d samples", len(wav), len(result.Samples))
	}
	if string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
		t.Fatalf("WAV header: %q", wav[:12])
	}
	path := filepath.Join(t.TempDir(), "speech.wav")
	if err := os.WriteFile(path, wav, 0o644); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil || info.Size() != int64(len(wav)) {
		t.Fatalf("written WAV: %v %v", info, err)
	}
	t.Logf("wrote %s: %.2fs, %d Hz, %d ch, voice=%+v", path, result.Duration().Seconds(), result.SampleRate, result.Channels, result.Voice)
}

// TestSpeechRejectsUnavailableVoice proves a typo is reported instead of
// falling back silently to another voice.
func TestSpeechRejectsUnavailableVoiceDarwin(t *testing.T) {
	_, err := NewSpeech(SpeechOptions{Voice: "com.tingly.infer.does-not-exist"})
	if !errors.Is(err, ErrInvalidParam) {
		t.Fatalf("want ErrInvalidParam, got %v", err)
	}
}

// TestSpeechDeadline checks that an already expired context is reported
// without starting native work.
func TestSpeechDeadlineDarwin(t *testing.T) {
	engine, err := NewSpeech(SpeechOptions{})
	if err != nil {
		t.Fatalf("NewSpeech: %v", err)
	}
	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	if _, err := engine.Synthesize(ctx, "hello"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expired context: %v", err)
	}
}
