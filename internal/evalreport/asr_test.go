package evalreport

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/asrbench"
	"github.com/tingly-dev/tingly-infer/internal/bench"
)

func asrReportFixture() asrbench.Report {
	model := artifact.Model{
		Name: "whisper-small", ID: "whisper-small", Architecture: "whisper", Family: "whisper",
		SHA256: strings.Repeat("a", 64), Quantization: "F16",
		Repo: "ggerganov/whisper.cpp", Revision: strings.Repeat("b", 40), File: "ggml-small.bin",
	}
	date := time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
	fp := artifact.Build(artifact.BuildInput{
		Model: model, Engine: asrbench.Engine, EngineVersion: asrbench.EngineRelease,
		RuntimeVersion: "whisper.cpp 1.9.6 (b5907)",
		Config:         map[string]any{"threads": 8},
		GPU:            "none", SharedHost: true, Date: date,
		Host: &artifact.Host{OS: "linux", Arch: "amd64", CPUModel: "Test CPU", Cores: 8, RAMBytes: 1 << 30, LoadAvg: []float64{1, 2, 3}},
	})
	rep := asrbench.Rep{
		LoadMS: 440, TranscribeMS: 7000, TotalMS: 7440, RealTimeFactor: 2.36, TotalRealTimeFactor: 2.51,
		AudioSeconds: 2.965, Words: 9, WordsPerSecond: 1.29, Language: "en", Segments: 1,
		Text: "The quick brown fox jumps over the lazy dog.", TextSHA256: strings.Repeat("c", 64),
	}
	return asrbench.Report{
		Schema: asrbench.Schema, GeneratedAt: date.Format(time.RFC3339), Fingerprint: fp, Model: model,
		Library: asrbench.Library{Release: asrbench.EngineRelease, Version: "1.9.6", LoadMS: 11},
		Fixtures: []asrbench.FixtureResult{{
			Name: "pangram", Path: "benchmark/media/audio-quick-brown-fox.wav",
			SHA256: asrbench.DefaultFixtures[0].SHA256, AudioSeconds: 2.965, Reps: []asrbench.Rep{rep},
			LoadMS: bench.StatOf([]float64{440}), TranscribeMS: bench.StatOf([]float64{7000}),
			TotalMS: bench.StatOf([]float64{7440}), RealTimeFactor: bench.StatOf([]float64{2.36}),
			TotalRealTimeFactor: bench.StatOf([]float64{2.51}), WordsPerSecond: bench.StatOf([]float64{1.29}),
			Quality: asrbench.CheckQuality(asrbench.DefaultFixtures[0], rep.Text, "en"),
		}},
		Process: asrbench.Process{PeakRSSBytes: 512 << 20, PeakRSSMiB: 512},
		Notes:   []string{"test note"},
	}
}

func writeASRFixture(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "whisper.json")
	if err := asrbench.WriteReport(path, asrReportFixture()); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestASRLoadAndRender(t *testing.T) {
	path := writeASRFixture(t)
	c, err := Load([]LabeledFile{{Label: "current", Path: path}})
	if err != nil {
		t.Fatal(err)
	}
	if len(c.ASR) != 1 || c.ASR[0].Column != "current" {
		t.Fatalf("ASR collection = %+v", c.ASR)
	}

	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"## ASR benchmarks",
		"library: whisper.cpp 1.9.6 (b5907)",
		"fixtures: pangram 2.96s en pass",
		"peak_rss: 512.0 MiB",
		"asr.pangram.real_time_factor",
		"asr.peak_rss_mib",
	} {
		if !strings.Contains(string(md), want) {
			t.Errorf("markdown missing %q:\n%s", want, md)
		}
	}

	table, err := Render(c, RenderOptions{Format: FormatTable})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(table), "ASR benchmarks") || !strings.Contains(string(table), "asr.pangram.transcribe_ms") {
		t.Errorf("table missing the ASR section:\n%s", table)
	}

	csvOut, err := Render(c, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(csvOut), "metric,unit,current") {
		t.Errorf("csv header = %q", strings.SplitN(string(csvOut), "\n", 2)[0])
	}

	jsonOut, err := Render(c, RenderOptions{Format: FormatJSON})
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		ASR []struct {
			Label   string `json:"label"`
			Model   string `json:"model"`
			Library struct {
				Release string `json:"release"`
			} `json:"library"`
			Fixtures []struct {
				Name string `json:"name"`
			} `json:"fixtures"`
			Metrics []struct {
				Name string `json:"name"`
			} `json:"metrics"`
		} `json:"asr"`
	}
	if err := json.Unmarshal(jsonOut, &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.ASR) != 1 || doc.ASR[0].Label != "current" || doc.ASR[0].Model != "whisper-small" {
		t.Fatalf("json asr = %+v", doc.ASR)
	}
	if doc.ASR[0].Library.Release != asrbench.EngineRelease || len(doc.ASR[0].Fixtures) != 1 || len(doc.ASR[0].Metrics) == 0 {
		t.Fatalf("json asr detail = %+v", doc.ASR[0])
	}
}

func TestASRCSVMixedKindRejected(t *testing.T) {
	path := writeASRFixture(t)
	c, err := Load([]LabeledFile{{Label: "current", Path: path}, {Label: "perf-a", Path: "testdata/perf.a.json"}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Render(c, RenderOptions{Format: FormatCSV}); err == nil || !strings.Contains(err.Error(), "asr") {
		t.Fatalf("mixed CSV = %v, want an error naming asr", err)
	}
}
