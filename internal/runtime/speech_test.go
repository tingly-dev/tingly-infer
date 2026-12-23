package runtime

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
	"github.com/tingly-dev/tingly-infer/internal/scheduler"
)

// testSpeechWAV builds a mono 16-bit PCM WAV of silence.
func testSpeechWAV(seconds float64, rate int) []byte {
	n := int(float64(rate) * seconds)
	data := make([]byte, n*2)
	var b bytes.Buffer
	b.WriteString("RIFF")
	binary.Write(&b, binary.LittleEndian, uint32(36+len(data)))
	b.WriteString("WAVE")
	b.WriteString("fmt ")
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

// testSpeechModel writes a dummy ggml file. The fake worker decodes the
// request, so the file content itself is never loaded.
func testSpeechModel(t *testing.T, m SpeechModel) SpeechModel {
	t.Helper()
	m.Path = filepath.Join(t.TempDir(), "ggml-fake.bin")
	if err := os.WriteFile(m.Path, []byte("fake whisper ggml weights"), 0644); err != nil {
		t.Fatal(err)
	}
	if m.Library == "" {
		m.Library = "unused"
	}
	return m
}

func speechIsolation() *Isolation {
	return &Isolation{HangTimeout: time.Minute, MaxBackoff: 200 * time.Millisecond}
}

func openFakeSpeech(t *testing.T, m SpeechModel) *Runtime {
	t.Helper()
	t.Setenv(fakeWorkerEnv, "1")
	r, err := OpenSpeech(testSpeechModel(t, m), CPUOptions{Isolation: speechIsolation()})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

func TestSpeechTranscribe(t *testing.T) {
	r := openFakeSpeech(t, SpeechModel{MaxSeconds: 10})
	res, err := r.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(1, 16000)})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "fake transcript" || res.Language != "en" || res.Task != "transcribe" || res.Audio != time.Second || len(res.Segments) != 2 {
		t.Fatalf("result %+v", res)
	}
	if res.Segments[0].End != 500*time.Millisecond || res.Segments[1].End != time.Second {
		t.Fatalf("segments %+v", res.Segments)
	}
	st := r.Status()
	if st.Speech == nil || st.Speech.Version != "fake-1.9.6" || st.Speech.ModelType != "fake" || !st.Speech.Multilingual {
		t.Fatalf("speech status %+v", st.Speech)
	}
	if st.Speech.Stats.OK != 1 || st.Speech.Stats.AudioSeconds != 1 || st.Speech.Stats.Segments != 2 {
		t.Fatalf("speech stats %+v", st.Speech.Stats)
	}
	if st.Worker == nil || st.Worker.State != "ready" {
		t.Fatalf("worker status %+v", st.Worker)
	}
	caps := st.ModelCapabilities()
	if caps.Chat || !caps.Transcriptions {
		t.Fatalf("capabilities %+v", caps)
	}
}

func boolPtr(b bool) *bool { return &b }

func TestSpeechTranslateOverride(t *testing.T) {
	r := openFakeSpeech(t, SpeechModel{MaxSeconds: 10, Translate: true})
	audio := testSpeechWAV(1, 16000)
	res, err := r.Transcribe(t.Context(), SpeechRequest{Audio: audio})
	if err != nil || res.Task != "translate" {
		t.Fatalf("model default: %+v %v", res, err)
	}
	res, err = r.Transcribe(t.Context(), SpeechRequest{Audio: audio, Translate: boolPtr(false)})
	if err != nil || res.Task != "transcribe" {
		t.Fatalf("explicit false: %+v %v", res, err)
	}
	res, err = r.Transcribe(t.Context(), SpeechRequest{Audio: audio, Translate: boolPtr(true)})
	if err != nil || res.Task != "translate" {
		t.Fatalf("explicit true: %+v %v", res, err)
	}
}

func TestSpeechHTTP(t *testing.T) {
	r := openFakeSpeech(t, SpeechModel{MaxSeconds: 10})
	h := r.Handler()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	mw.WriteField("model", r.ID())
	mw.WriteField("language", "zh")
	mw.WriteField("response_format", "verbose_json")
	fw, err := mw.CreateFormFile("file", "a.wav")
	if err != nil {
		t.Fatal(err)
	}
	fw.Write(testSpeechWAV(1, 16000))
	mw.Close()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
	var out struct {
		Task     string `json:"task"`
		Language string `json:"language"`
		Segments []struct {
			Text string `json:"text"`
		} `json:"segments"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if out.Task != "transcribe" || out.Language != "zh" || len(out.Segments) != 2 {
		t.Fatalf("body %s", w.Body)
	}
}

func TestSpeechCancel(t *testing.T) {
	r := openFakeSpeech(t, SpeechModel{MaxSeconds: 10})
	ctx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
	defer cancel()
	if _, err := r.Transcribe(ctx, SpeechRequest{Audio: testSpeechWAV(1, 16000), Prompt: "cancel"}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want deadline exceeded", err)
	}
	// The cancel aborts the native call instead of killing the worker.
	if _, err := r.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(1, 16000)}); err != nil {
		t.Fatalf("follow-up request: %v", err)
	}
	if st := r.Status(); st.Speech.Stats.Canceled != 1 || st.Speech.Stats.OK != 1 {
		t.Fatalf("stats %+v", st.Speech.Stats)
	}
}

func TestSpeechCrashRestart(t *testing.T) {
	r := openFakeSpeech(t, SpeechModel{MaxSeconds: 10})
	if _, err := r.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(1, 16000), Prompt: "crash"}); !errors.Is(err, ErrWorker) {
		t.Fatalf("err = %v, want ErrWorker", err)
	}
	res, err := r.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(1, 16000)})
	if err != nil || res.Text != "fake transcript" {
		t.Fatalf("after restart: %+v %v", res, err)
	}
	st := r.Status()
	if st.Worker == nil || st.Worker.Restarts < 1 || st.Worker.Crashes < 1 {
		t.Fatalf("worker status %+v", st.Worker)
	}
}

func TestSpeechLimits(t *testing.T) {
	// Encoded size is checked on the host before any worker call.
	r := openFakeSpeech(t, SpeechModel{MaxBytes: 100, MaxSeconds: 10})
	if _, err := r.Transcribe(t.Context(), SpeechRequest{Audio: bytes.Repeat([]byte{0xff}, 200)}); !errors.Is(err, ErrPolicy) {
		t.Fatalf("size err = %v, want ErrPolicy", err)
	}
	if st := r.Status(); st.Speech.Stats.OK != 0 || st.Speech.Stats.Failed != 1 {
		t.Fatalf("stats %+v", st.Speech.Stats)
	}
	// Duration is checked after decoding to 16 kHz mono.
	r2 := openFakeSpeech(t, SpeechModel{MaxSeconds: 1})
	if _, err := r2.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(2, 8000)}); !errors.Is(err, ErrPolicy) {
		t.Fatalf("duration err = %v, want ErrPolicy", err)
	}
	// A malformed container is a request error, not a worker failure.
	if _, err := r2.Transcribe(t.Context(), SpeechRequest{Audio: []byte("not audio at all")}); !errors.Is(err, ErrPolicy) {
		t.Fatalf("format err = %v, want ErrPolicy", err)
	}
}

func TestSpeechErrorMapping(t *testing.T) {
	r := openFakeSpeech(t, SpeechModel{MaxSeconds: 10})
	if _, err := r.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(1, 16000), Prompt: "policy"}); !errors.Is(err, ErrPolicy) {
		t.Fatalf("policy err = %v", err)
	}
	if _, err := r.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(1, 16000), Prompt: "busy"}); !errors.Is(err, scheduler.ErrBusy) {
		t.Fatalf("busy err = %v", err)
	}
	if _, err := r.Transcribe(t.Context(), SpeechRequest{Audio: testSpeechWAV(1, 16000), Prompt: "backend"}); !errors.Is(err, contracts.ErrBackend) {
		t.Fatalf("backend err = %v", err)
	}
}

func TestSpeechManagerHTTP(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	m := testSpeechModel(t, SpeechModel{MaxSeconds: 10})
	mg, err := NewManager([]ModelConfig{{ID: "whisper-small", Speech: &m}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mg.Close() })

	caps := mg.Status()["whisper-small"].ModelCapabilities()
	if !caps.Transcriptions || caps.Chat {
		t.Fatalf("capabilities %+v", caps)
	}
	if _, err := mg.Chat(t.Context(), "whisper-small", nil, contracts.ChatOptions{}, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("chat err = %v", err)
	}

	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	mw.WriteField("model", "whisper-small")
	fw, _ := mw.CreateFormFile("file", "a.wav")
	fw.Write(testSpeechWAV(1, 16000))
	mw.Close()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	w := httptest.NewRecorder()
	mg.ServeHTTP(w, req)
	if w.Code != 200 || !strings.Contains(w.Body.String(), "fake transcript") {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
	if st := mg.Status()["whisper-small"].Runtime; st == nil || st.Speech == nil || st.Speech.Stats.OK != 1 {
		t.Fatalf("status %+v", st)
	}
}

func TestSpeechManagerTooLarge(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	m := testSpeechModel(t, SpeechModel{MaxBytes: 100, MaxSeconds: 10})
	mg, err := NewManager([]ModelConfig{{ID: "whisper-small", Speech: &m}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer mg.Close()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	mw.WriteField("model", "whisper-small")
	fw, _ := mw.CreateFormFile("file", "a.wav")
	fw.Write(bytes.Repeat([]byte{0xff}, 200))
	mw.Close()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	w := httptest.NewRecorder()
	mg.ServeHTTP(w, req)
	if w.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
}

func TestSpeechRejectsOtherKinds(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	m := testSpeechModel(t, SpeechModel{MaxSeconds: 10})
	mg, err := NewManager([]ModelConfig{{ID: "speech", Speech: &m}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer mg.Close()
	if _, _, err := mg.Embed(t.Context(), "speech", []string{"x"}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("embed err = %v", err)
	}
	if _, err := mg.BatchChat(t.Context(), "speech", []contracts.BatchRequest{{Messages: []contracts.Message{{Role: "user", Content: "x"}}}}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("batch err = %v", err)
	}
	if _, err := mg.GenerateImage(t.Context(), "speech", ImageRequest{Prompt: "x"}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("image err = %v", err)
	}
}

// TestSpeechLibraryAbsoluteRedaction keeps a relative speech library path from
// leaking its absolute parent directory through /healthz: speechModel resolves
// the library to an absolute path so localPaths can redact the whole prefix.
func TestSpeechLibraryAbsoluteRedaction(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	if err := os.WriteFile("model.bin", []byte("weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := ModelConfig{ID: "sp", Speech: &SpeechModel{Path: "model.bin", Library: "rel/whisper"}}
	spec, err := ResolveSpeechModel(cfg)
	if err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(dir, "rel", "whisper")
	if spec.Library != want {
		t.Fatalf("library = %q, want %q", spec.Library, want)
	}
	svc := &service{config: cfg, speech: &spec}
	msg := redactPaths("load failed: whisper: stat "+want+": no such file", svc.localPaths())
	if strings.Contains(msg, dir) || !strings.Contains(msg, "<path>") {
		t.Fatalf("redacted message leaked path: %q", msg)
	}
}

// TestSpeechHangWatchdog kills a speech worker whose native call stalls without
// polling its abort callback. Synthetic unconditional progress used to keep
// this request alive forever.
func TestSpeechHangWatchdog(t *testing.T) {
	t.Setenv(fakeWorkerEnv, "1")
	m := testSpeechModel(t, SpeechModel{})
	r, err := OpenSpeech(m, CPUOptions{Isolation: &Isolation{HangTimeout: 300 * time.Millisecond, MaxBackoff: 100 * time.Millisecond}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	start := time.Now()
	_, err = r.Transcribe(ctx, SpeechRequest{Audio: testSpeechWAV(0.1, 16000), Prompt: "hang"})
	if err == nil || !errors.Is(err, ErrWorker) || !strings.Contains(err.Error(), "hung") {
		t.Fatalf("hang error = %v, want hung worker error", err)
	}
	if elapsed := time.Since(start); elapsed > 10*time.Second {
		t.Fatalf("hung speech worker took %v to be killed", elapsed)
	}
}
