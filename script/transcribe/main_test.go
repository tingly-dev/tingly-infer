package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDecodeAudioFixture(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", "benchmark", "media", "audio-quick-brown-fox.wav"))
	if err != nil {
		t.Fatal(err)
	}
	samples, rate, err := decodeAudio(data)
	if err != nil {
		t.Fatal(err)
	}
	if rate != 16000 || len(samples) != 47440 {
		t.Fatalf("decoded %d samples at %d Hz", len(samples), rate)
	}
}

func TestDecodeAudioMP3(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", "internal", "media", "testdata", "fox-16k-mono.mp3"))
	if err != nil {
		t.Fatal(err)
	}
	samples, rate, err := decodeAudio(data)
	if err != nil {
		t.Fatal(err)
	}
	if rate != 16000 || len(samples) == 0 {
		t.Fatalf("decoded %d samples at %d Hz", len(samples), rate)
	}
}

func TestDecodeAudioRejectsOtherContainers(t *testing.T) {
	for _, data := range [][]byte{
		[]byte("fLaC\x00\x00\x00\x22"),
		[]byte("OggS\x00\x02\x00\x00"),
		[]byte("not audio at all"),
	} {
		if _, _, err := decodeAudio(data); err == nil {
			t.Fatalf("accepted %q", data)
		}
	}
}

func TestFormatTimestamp(t *testing.T) {
	for _, tc := range []struct {
		d    time.Duration
		want string
	}{
		{0, "00:00:00.000"},
		{1234 * time.Millisecond, "00:00:01.234"},
		{time.Hour + 2*time.Minute + 3*time.Second + 4*time.Millisecond, "01:02:03.004"},
		{-time.Second, "00:00:00.000"},
	} {
		if got := formatTimestamp(tc.d); got != tc.want {
			t.Errorf("formatTimestamp(%v) = %q, want %q", tc.d, got, tc.want)
		}
	}
}

func TestResolveModel(t *testing.T) {
	dir := t.TempDir()
	direct := filepath.Join(dir, "model.bin")
	if err := os.WriteFile(direct, []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}
	if got := resolveModel(direct); got != direct {
		t.Fatalf("existing path = %q", got)
	}
	t.Setenv("TINGLY_INFER_DIR", dir)
	named := filepath.Join(dir, "models", "whisper-small")
	if err := os.MkdirAll(named, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(named, "model.bin"), []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}
	if got := resolveModel("whisper-small"); got != filepath.Join(named, "model.bin") {
		t.Fatalf("catalog name = %q", got)
	}
	if got := resolveModel("missing-model"); got != "missing-model" {
		t.Fatalf("missing name = %q", got)
	}
	if got := resolveModel(""); got != "" {
		t.Fatalf("empty = %q", got)
	}
}

func TestRunArgumentErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{"no audio", nil, "exactly one audio file"},
		{"two audio", []string{"a.wav", "b.wav"}, "exactly one audio file"},
		{"plain and json", []string{"-plain", "-json", "-model", "m", "a.wav"}, "mutually exclusive"},
		{"no model", []string{"-lib", "lib", "a.wav"}, "no model"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out, errOut bytes.Buffer
			err := run(tc.args, &out, &errOut)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}
