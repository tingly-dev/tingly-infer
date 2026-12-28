package runtime

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
)

// TestRealSpeechTranscription loads the real whisper.cpp runtime and a pinned
// ggml model in a supervised worker and transcribes the committed fixture:
//
//	WHISPER_LIB=lib/whisper/b5907/linux-amd64-cpu \
//	WHISPER_MODEL=~/.tingly-infer/models/whisper-small/model.bin \
//	CGO_ENABLED=0 go test ./internal/runtime -run TestRealSpeechTranscription -v
func TestRealSpeechTranscription(t *testing.T) {
	lib, model := testassets.Getenv("WHISPER_LIB"), testassets.Getenv("WHISPER_MODEL")
	if lib == "" || model == "" {
		testassets.Skip(t, "set WHISPER_LIB and WHISPER_MODEL to run the live transcription")
	}
	data, err := os.ReadFile(filepath.Join("..", "..", "benchmark", "media", "audio-quick-brown-fox.wav"))
	if err != nil {
		t.Fatal(err)
	}
	r, err := OpenSpeech(SpeechModel{Path: model, Library: lib, Threads: 2, MaxSeconds: 300}, CPUOptions{Isolation: &Isolation{HangTimeout: 5 * time.Minute}})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	start := time.Now()
	res, err := r.Transcribe(t.Context(), SpeechRequest{Audio: data, Language: "en"})
	if err != nil {
		t.Fatal(err)
	}
	elapsed := time.Since(start)
	if !strings.Contains(strings.ToLower(res.Text), "quick brown fox") {
		t.Fatalf("transcript %q does not contain the fixture sentence", res.Text)
	}
	if len(res.Segments) == 0 || res.Audio <= 0 {
		t.Fatalf("result %+v", res)
	}
	st := r.Status()
	if st.Speech == nil || st.Speech.Version == "" || st.Worker == nil || st.Worker.State != "ready" {
		t.Fatalf("status %+v", st)
	}
	t.Logf("transcript %q; language %q; %d segment(s); audio %s; latency %s; whisper %s; worker pid %d",
		res.Text, res.Language, len(res.Segments), res.Audio, elapsed.Round(time.Millisecond), st.Speech.Version, st.Worker.PID)
}

// TestRealSpeechCancel proves the native abort callback stops a long encode.
func TestRealSpeechCancel(t *testing.T) {
	lib, model := testassets.Getenv("WHISPER_LIB"), testassets.Getenv("WHISPER_MODEL")
	if lib == "" || model == "" {
		testassets.Skip(t, "set WHISPER_LIB and WHISPER_MODEL to run the live cancellation")
	}
	data, err := os.ReadFile(filepath.Join("..", "..", "benchmark", "media", "audio-quick-brown-fox.wav"))
	if err != nil {
		t.Fatal(err)
	}
	samples, rate, err := media.DecodeWAV(data)
	if err != nil {
		t.Fatal(err)
	}
	// Repeat the clip so the encoder runs long enough to observe the abort.
	long := make([]float32, 0, len(samples)*8)
	for range 8 {
		long = append(long, samples...)
	}
	audio := encodeSpeechWAV(long, rate)

	r, err := OpenSpeech(SpeechModel{Path: model, Library: lib, Threads: 4, MaxSeconds: 300},
		CPUOptions{Isolation: &Isolation{HangTimeout: 5 * time.Minute}})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 300*time.Millisecond)
	defer cancel()
	start := time.Now()
	if _, err := r.Transcribe(ctx, SpeechRequest{Audio: audio, Language: "en"}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want deadline exceeded", err)
	}
	// The abort must return the call without killing the worker.
	if took := time.Since(start); took > 10*time.Second {
		t.Fatalf("cancel took %s", took)
	}
	if _, err := r.Transcribe(t.Context(), SpeechRequest{Audio: data, Language: "en"}); err != nil {
		t.Fatalf("follow-up: %v", err)
	}
	if st := r.Status(); st.Speech.Stats.Canceled != 1 || st.Worker == nil || st.Worker.State != "ready" {
		t.Fatalf("status %+v", st)
	}
	t.Logf("cancel and follow-up took %s; worker still ready", time.Since(start).Round(time.Millisecond))
}

// encodeSpeechWAV writes mono 16-bit PCM.
func encodeSpeechWAV(samples []float32, rate int) []byte {
	data := make([]byte, len(samples)*2)
	for i, v := range samples {
		if v > 1 {
			v = 1
		} else if v < -1 {
			v = -1
		}
		binary.LittleEndian.PutUint16(data[i*2:], uint16(int16(v*32767)))
	}
	var b bytes.Buffer
	b.WriteString("RIFF")
	binary.Write(&b, binary.LittleEndian, uint32(36+len(data)))
	b.WriteString("WAVEfmt ")
	binary.Write(&b, binary.LittleEndian, uint32(16))
	binary.Write(&b, binary.LittleEndian, uint16(1))
	binary.Write(&b, binary.LittleEndian, uint16(1))
	binary.Write(&b, binary.LittleEndian, uint32(rate))
	binary.Write(&b, binary.LittleEndian, uint32(rate*2))
	binary.Write(&b, binary.LittleEndian, uint16(2))
	binary.Write(&b, binary.LittleEndian, uint16(16))
	b.WriteString("data")
	binary.Write(&b, binary.LittleEndian, uint32(len(data)))
	b.Write(data)
	return b.Bytes()
}
