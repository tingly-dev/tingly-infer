package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/asrbench"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

func TestWhisperQuant(t *testing.T) {
	cases := map[string]string{
		"ggml-small.bin":               "F16",
		"ggml-large-v3-turbo-q5_0.bin": "Q5_0",
		"ggml-model-q8_0.bin":          "Q8_0",
	}
	for name, want := range cases {
		if got := whisperQuant(name); got != want {
			t.Errorf("whisperQuant(%q) = %q, want %q", name, got, want)
		}
	}
}

func TestResolveLibrary(t *testing.T) {
	t.Setenv("WHISPER_LIB", "/custom/whisper")
	if got := resolveLibrary(""); got != "/custom/whisper" {
		t.Fatalf("resolveLibrary env = %q", got)
	}
	if got := resolveLibrary("/flag/whisper"); got != "/flag/whisper" {
		t.Fatalf("resolveLibrary flag = %q", got)
	}
	t.Setenv("WHISPER_LIB", "")
	got := resolveLibrary("")
	if !strings.HasPrefix(got, filepath.Join("lib", "whisper", whisperpack.Version)) {
		t.Fatalf("resolveLibrary default = %q, want the managed lib/whisper path", got)
	}
}

func TestResolveModelPath(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "tiny.bin")
	content := []byte("not really a model")
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatal(err)
	}
	gotPath, model, err := resolveModel(context.Background(), path, false, func(string, ...any) {})
	if err != nil {
		t.Fatal(err)
	}
	if gotPath != path {
		t.Fatalf("path = %q, want %q", gotPath, path)
	}
	if model.Name != "tiny" || model.File != "tiny.bin" || model.Quantization != "F16" {
		t.Fatalf("model = %+v", model)
	}
	sum := sha256.Sum256(content)
	if model.SHA256 != hex.EncodeToString(sum[:]) {
		t.Fatalf("sha256 = %q, want the file digest", model.SHA256)
	}
	if model.FileBytes != int64(len(content)) {
		t.Fatalf("file bytes = %d, want %d", model.FileBytes, len(content))
	}
}

func TestRunRejectsPositionalArguments(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run([]string{"extra"}, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "unexpected positional arguments") {
		t.Fatalf("run = %v, want a positional-argument error", err)
	}
}

func TestQualityFailureDetail(t *testing.T) {
	both := asrbench.FixtureResult{Name: "pangram", Quality: asrbench.Quality{
		LanguageMatch: false, DetectedLanguage: "zh", ExpectedLanguage: "en",
		TextMatch: false, MissingWords: []string{"lazy"},
	}}
	got, ok := qualityFailure(both)
	if !ok || !strings.Contains(got, "language zh, want en") || !strings.Contains(got, "missing words: lazy") {
		t.Fatalf("qualityFailure = %q, %t", got, ok)
	}
	order := asrbench.FixtureResult{Name: "pangram", Quality: asrbench.Quality{TextMatch: false}}
	got, ok = qualityFailure(order)
	if !ok || !strings.Contains(got, "text mismatch") {
		t.Fatalf("non-contiguous failure = %q, %t", got, ok)
	}
	if _, ok := qualityFailure(asrbench.FixtureResult{Quality: asrbench.Quality{Passed: true}}); ok {
		t.Fatal("passing quality reported a failure")
	}
}

func TestFormatTable(t *testing.T) {
	stat := func(v float64) bench.Stat { return bench.Stat{Median: v, Min: v, Max: v, N: 1} }
	r := asrbench.Report{
		Model:   artifact.Model{Name: "whisper-small", File: "ggml-small.bin", Quantization: "F16"},
		Library: asrbench.Library{Release: "b5907", Version: "1.9.6", LoadMS: 11},
		Fixtures: []asrbench.FixtureResult{{
			Name: "pangram", AudioSeconds: 2.965, Reps: make([]asrbench.Rep, 1),
			LoadMS: stat(440), TranscribeMS: stat(7000), RealTimeFactor: stat(2.36),
			TotalRealTimeFactor: stat(2.51), WordsPerSecond: stat(1.3),
			Quality: asrbench.Quality{DetectedLanguage: "en", Passed: true, TextMatch: true, LanguageMatch: true},
		}},
		Process: asrbench.Process{PeakRSSBytes: 512 << 20, PeakRSSMiB: 512},
	}
	r.Fingerprint.Config = map[string]any{"threads": 8}
	r.Fingerprint.Hardware.CPUModel = "Test CPU"
	r.Fingerprint.Hardware.LoadAvgStart = []float64{1, 2, 3}
	r.Fingerprint.Hardware.LoadAvgEnd = []float64{1.5, 2, 3}
	got := formatTable(r, "eval/perf/x.json")
	for _, want := range []string{"whisper-small", "whisper.cpp 1.9.6 (b5907)", "pangram", "2.96s", "pass", "512.0 MiB", "eval/perf/x.json"} {
		if !strings.Contains(got, want) {
			t.Errorf("table missing %q:\n%s", want, got)
		}
	}
}
