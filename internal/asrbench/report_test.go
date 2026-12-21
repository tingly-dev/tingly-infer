package asrbench

import (
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/bench"
)

func testReport() Report {
	model := artifact.Model{
		Name: "whisper-small", ID: "whisper-small", Architecture: "whisper", Family: "whisper",
		SHA256: strings.Repeat("a", 64), Quantization: "F16",
		FileBytes: 487601967, FileMiB: 465.0,
		Repo: "ggerganov/whisper.cpp", Revision: strings.Repeat("b", 40), File: "ggml-small.bin",
	}
	date := time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
	host := &artifact.Host{OS: "linux", Arch: "amd64", CPUModel: "Test CPU", Cores: 8, RAMBytes: 1 << 30, LoadAvg: []float64{1, 2, 3}}
	fp := artifact.Build(artifact.BuildInput{
		Model: model, Engine: Engine, EngineVersion: EngineRelease,
		RuntimeVersion: "whisper.cpp 1.9.6 (b5907)",
		Config:         map[string]any{"threads": 8, "reps": 2, "warmups": 1},
		GPU:            "none", SharedHost: true, Date: date, Host: host,
	})
	reps := []Rep{
		{
			LoadMS: 440, TranscribeMS: 7000, TotalMS: 7440,
			RealTimeFactor: 2.36, TotalRealTimeFactor: 2.51, AudioSeconds: 2.965,
			Words: 9, WordsPerSecond: 1.29, Language: "en", Segments: 1,
			Text: "The quick brown fox jumps over the lazy dog.", TextSHA256: strings.Repeat("c", 64),
			Native: NativeTiming{SampleMS: 10, EncodeMS: 3350, DecodeMS: 15, BatchMS: 25},
		},
		{
			LoadMS: 450, TranscribeMS: 6980, TotalMS: 7430,
			RealTimeFactor: 2.35, TotalRealTimeFactor: 2.51, AudioSeconds: 2.965,
			Words: 9, WordsPerSecond: 1.29, Language: "en", Segments: 1,
			Text: "The quick brown fox jumps over the lazy dog.", TextSHA256: strings.Repeat("c", 64),
			Native: NativeTiming{SampleMS: 10, EncodeMS: 3352, DecodeMS: 15, BatchMS: 25},
		},
	}
	f := FixtureResult{
		Name: "pangram", Path: DefaultFixtures[0].Path, SHA256: DefaultFixtures[0].SHA256,
		AudioSeconds: 2.965, Reps: reps,
		LoadMS: bench.StatOf([]float64{440, 450}), TranscribeMS: bench.StatOf([]float64{7000, 6980}),
		TotalMS: bench.StatOf([]float64{7440, 7430}), RealTimeFactor: bench.StatOf([]float64{2.36, 2.35}),
		TotalRealTimeFactor: bench.StatOf([]float64{2.51, 2.51}), WordsPerSecond: bench.StatOf([]float64{1.29, 1.29}),
		Quality: CheckQuality(DefaultFixtures[0], reps[1].Text, "en"),
	}
	return Report{
		Schema: Schema, GeneratedAt: date.Format(time.RFC3339), Fingerprint: fp, Model: model,
		Library:  Library{Release: EngineRelease, Version: "1.9.6", LoadMS: 11},
		Fixtures: []FixtureResult{f},
		Process:  Process{PeakRSSBytes: 512 << 20, PeakRSSMiB: 512},
		Notes:    []string{"test note"},
	}
}

func TestReportRoundTrip(t *testing.T) {
	r := testReport()
	if err := r.Validate(); err != nil {
		t.Fatalf("test report is invalid: %v", err)
	}
	data, err := MarshalReport(r)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := ParseReport(data)
	if err != nil {
		t.Fatalf("ParseReport: %v", err)
	}
	again, err := MarshalReport(parsed)
	if err != nil {
		t.Fatal(err)
	}
	if string(again) != string(data) {
		t.Fatalf("round trip changed the report:\n%s\n---\n%s", data, again)
	}
	if parsed.Fingerprint.Config["threads"] != float64(8) {
		t.Fatalf("threads after JSON round trip = %v", parsed.Fingerprint.Config["threads"])
	}
}

func TestReportValidateErrors(t *testing.T) {
	base := testReport()
	cases := []struct {
		name   string
		mutate func(*Report)
		want   string
	}{
		{"schema", func(r *Report) { r.Schema = "other" }, "unsupported ASR benchmark schema"},
		{"model", func(r *Report) { r.Model = artifact.Model{} }, "missing model description"},
		{"generated", func(r *Report) { r.GeneratedAt = "" }, "missing generated_at"},
		{"library", func(r *Report) { r.Library.Version = "" }, "missing library identity"},
		{"no fixtures", func(r *Report) { r.Fixtures = nil }, "no fixtures"},
		{"duplicate fixture", func(r *Report) {
			r.Fixtures = append(r.Fixtures, r.Fixtures[0])
		}, "duplicate fixture"},
		{"fixture sha", func(r *Report) { r.Fixtures[0].SHA256 = "abc" }, "sha256 is not 64 hex"},
		{"zero audio", func(r *Report) { r.Fixtures[0].AudioSeconds = 0 }, "no audio duration"},
		{"no reps", func(r *Report) { r.Fixtures[0].Reps = nil }, "no repetitions"},
		{"stat count", func(r *Report) { r.Fixtures[0].TranscribeMS.N = 1 }, "want 2"},
		{"bad rtf", func(r *Report) { r.Fixtures[0].Reps[0].RealTimeFactor = 0 }, "invalid real-time factor"},
		{"empty text", func(r *Report) { r.Fixtures[0].Reps[0].Text = " " }, "no transcript"},
		{"text sha", func(r *Report) { r.Fixtures[0].Reps[0].TextSHA256 = "xyz" }, "text sha256 is not 64 hex"},
		{"quality lang", func(r *Report) { r.Fixtures[0].Quality.DetectedLanguage = "" }, "no quality language"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := base
			r.Fixtures = append([]FixtureResult(nil), base.Fixtures...)
			r.Fixtures[0].Reps = append([]Rep(nil), base.Fixtures[0].Reps...)
			tc.mutate(&r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Validate = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestDefaultOutputPath(t *testing.T) {
	r := testReport()
	got := DefaultOutputPath(r)
	want := "eval/perf/whisper-small.test-whisper-b5907-8t.json"
	if got != want {
		t.Fatalf("DefaultOutputPath = %q, want %q", got, want)
	}
}

func TestMetrics(t *testing.T) {
	r := testReport()
	got := map[string]Metric{}
	for _, m := range r.Metrics() {
		got[m.Name] = m
	}
	for _, name := range []string{
		"asr.pangram.load_ms", "asr.pangram.transcribe_ms", "asr.pangram.real_time_factor",
		"asr.pangram.total_real_time_factor", "asr.pangram.words_per_second", "asr.peak_rss_mib",
	} {
		if _, ok := got[name]; !ok {
			t.Errorf("missing metric %q (have %v)", name, got)
		}
	}
	if got["asr.pangram.real_time_factor"].Direction != "lower" {
		t.Errorf("real_time_factor direction = %q, want lower", got["asr.pangram.real_time_factor"].Direction)
	}
	if got["asr.pangram.words_per_second"].Direction != "higher" {
		t.Errorf("words_per_second direction = %q, want higher", got["asr.pangram.words_per_second"].Direction)
	}
	if got["asr.peak_rss_mib"].Value.Median != 512 {
		t.Errorf("peak RSS = %v, want 512", got["asr.peak_rss_mib"].Value.Median)
	}
}

func TestMeasureConfigNormalize(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Root = repoRoot(t)
	cfg.ModelPath = "not-a-file"
	cfg.Model = artifact.Model{Name: "x", SHA256: strings.Repeat("a", 64), Quantization: "F16"}
	cfg.LibraryPath = "lib"
	if err := cfg.normalize(); err == nil {
		t.Fatal("normalize accepted a missing model")
	}
	cfg.ModelPath = "/dev/null"
	if err := cfg.normalize(); err == nil {
		t.Fatal("normalize accepted a non-regular model")
	}
}
