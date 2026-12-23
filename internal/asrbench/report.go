package asrbench

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/atomicfile"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/limitread"
)

// Schema identifies the Whisper transcription benchmark artifact format.
const Schema = artifact.ASRBenchSchema

// Engine identifiers recorded in the shared fingerprint.
const (
	Engine        = "whisper"
	EngineRelease = "b5907"
)

// Default per-metric tolerances, mirroring the shared performance-report
// rules: timing and throughput vary with host load, memory is steadier.
const (
	ToleranceLatency    = 15.0
	ToleranceThroughput = 10.0
	ToleranceMemory     = 10.0
)

// NativeTiming is whisper.cpp's per-phase counter for one transcription, in
// milliseconds.
type NativeTiming struct {
	SampleMS float64 `json:"sample_ms"`
	EncodeMS float64 `json:"encode_ms"`
	DecodeMS float64 `json:"decode_ms"`
	BatchMS  float64 `json:"batch_ms"`
	PromptMS float64 `json:"prompt_ms"`
}

// Rep is one recorded repetition of loading a model context and transcribing a
// fixture.
type Rep struct {
	LoadMS              float64      `json:"load_ms"`
	TranscribeMS        float64      `json:"transcribe_ms"`
	TotalMS             float64      `json:"total_ms"`
	RealTimeFactor      float64      `json:"real_time_factor"`
	TotalRealTimeFactor float64      `json:"total_real_time_factor"`
	AudioSeconds        float64      `json:"audio_seconds"`
	Words               int          `json:"words"`
	WordsPerSecond      float64      `json:"words_per_second"`
	Language            string       `json:"language"`
	Segments            int          `json:"segments"`
	Text                string       `json:"text"`
	TextSHA256          string       `json:"text_sha256"`
	Native              NativeTiming `json:"native"`
}

// FixtureResult is one fixture's repetitions, summaries and quality checks.
type FixtureResult struct {
	Name                string     `json:"name"`
	Path                string     `json:"path"`
	SHA256              string     `json:"sha256"`
	AudioSeconds        float64    `json:"audio_seconds"`
	Reps                []Rep      `json:"reps"`
	LoadMS              bench.Stat `json:"load_ms"`
	TranscribeMS        bench.Stat `json:"transcribe_ms"`
	TotalMS             bench.Stat `json:"total_ms"`
	RealTimeFactor      bench.Stat `json:"real_time_factor"`
	TotalRealTimeFactor bench.Stat `json:"total_real_time_factor"`
	WordsPerSecond      bench.Stat `json:"words_per_second"`
	Quality             Quality    `json:"quality"`
}

// Library describes the loaded whisper.cpp runtime. The install path is
// omitted because it varies per machine; the pinned release and the version
// the library reports identify the build.
type Library struct {
	Release string  `json:"release"`
	Version string  `json:"version"`
	LoadMS  float64 `json:"load_ms"`
}

// Process is the benchmark process's resource high-water mark. It includes the
// native whisper.cpp allocations that the model load and compute buffers make.
type Process struct {
	PeakRSSBytes uint64  `json:"peak_rss_bytes"`
	PeakRSSMiB   float64 `json:"peak_rss_mib"`
}

// Report is the committed transcription benchmark artifact: the shared
// fingerprint, model and library identity, per-fixture measurements and the
// quality checks.
type Report struct {
	Schema      string               `json:"schema"`
	GeneratedAt string               `json:"generated_at"`
	Fingerprint artifact.Fingerprint `json:"fingerprint"`
	Model       artifact.Model       `json:"model"`
	Library     Library              `json:"library"`
	Fixtures    []FixtureResult      `json:"fixtures"`
	Process     Process              `json:"process"`
	Notes       []string             `json:"notes,omitempty"`
}

// Validate checks the report structure and the shared fingerprint.
func (r Report) Validate() error {
	if r.Schema != Schema {
		return fmt.Errorf("unsupported ASR benchmark schema %q (want %q)", r.Schema, Schema)
	}
	if err := r.Fingerprint.Validate(); err != nil {
		return fmt.Errorf("ASR benchmark report: %w", err)
	}
	if r.Model.Name == "" && r.Model.ID == "" {
		return errors.New("ASR benchmark report: missing model description")
	}
	if r.GeneratedAt == "" {
		return errors.New("ASR benchmark report: missing generated_at")
	}
	if r.Library.Version == "" || r.Library.Release == "" {
		return errors.New("ASR benchmark report: missing library identity")
	}
	if len(r.Fixtures) == 0 {
		return errors.New("ASR benchmark report: no fixtures recorded")
	}
	seen := map[string]bool{}
	for _, f := range r.Fixtures {
		if f.Name == "" || f.Path == "" {
			return errors.New("ASR benchmark report: fixture with empty name or path")
		}
		if seen[f.Name] {
			return fmt.Errorf("ASR benchmark report: duplicate fixture %q", f.Name)
		}
		seen[f.Name] = true
		if len(f.SHA256) != 64 || !isHex(f.SHA256) {
			return fmt.Errorf("ASR benchmark report: fixture %q sha256 is not 64 hex characters", f.Name)
		}
		if f.AudioSeconds <= 0 {
			return fmt.Errorf("ASR benchmark report: fixture %q has no audio duration", f.Name)
		}
		if len(f.Reps) == 0 {
			return fmt.Errorf("ASR benchmark report: fixture %q has no repetitions", f.Name)
		}
		n := len(f.Reps)
		for name, st := range map[string]bench.Stat{
			"load_ms": f.LoadMS, "transcribe_ms": f.TranscribeMS, "total_ms": f.TotalMS,
			"real_time_factor": f.RealTimeFactor, "total_real_time_factor": f.TotalRealTimeFactor,
			"words_per_second": f.WordsPerSecond,
		} {
			if st.N != n {
				return fmt.Errorf("ASR benchmark report: fixture %q %s has %d samples, want %d", f.Name, name, st.N, n)
			}
		}
		for i, rep := range f.Reps {
			if rep.AudioSeconds <= 0 || rep.TranscribeMS <= 0 {
				return fmt.Errorf("ASR benchmark report: fixture %q rep %d has no timing", f.Name, i)
			}
			if rep.RealTimeFactor <= 0 || rep.TotalRealTimeFactor <= 0 {
				return fmt.Errorf("ASR benchmark report: fixture %q rep %d has an invalid real-time factor", f.Name, i)
			}
			if strings.TrimSpace(rep.Text) == "" || rep.Language == "" {
				return fmt.Errorf("ASR benchmark report: fixture %q rep %d has no transcript", f.Name, i)
			}
			if len(rep.TextSHA256) != 64 || !isHex(rep.TextSHA256) {
				return fmt.Errorf("ASR benchmark report: fixture %q rep %d text sha256 is not 64 hex characters", f.Name, i)
			}
		}
		if f.Quality.DetectedLanguage == "" {
			return fmt.Errorf("ASR benchmark report: fixture %q has no quality language", f.Name)
		}
	}
	return nil
}

func isHex(s string) bool {
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f' || r >= 'A' && r <= 'F') {
			return false
		}
	}
	return true
}

// Metric is one comparable scalar summary flattened from the report.
type Metric struct {
	Name      string
	Unit      string
	Direction string
	Tolerance float64
	Value     bench.Stat
}

// Metrics flattens the report into comparable metric rows: per-fixture load,
// transcription, real-time factor and words per second, plus the process peak
// RSS.
func (r Report) Metrics() []Metric {
	var out []Metric
	add := func(name, unit, dir string, tol float64, st bench.Stat) {
		if st.N == 0 {
			return
		}
		out = append(out, Metric{Name: name, Unit: unit, Direction: dir, Tolerance: tol, Value: st})
	}
	for _, f := range r.Fixtures {
		prefix := "asr." + f.Name + "."
		add(prefix+"load_ms", "ms", "lower", ToleranceLatency, f.LoadMS)
		add(prefix+"transcribe_ms", "ms", "lower", ToleranceLatency, f.TranscribeMS)
		add(prefix+"real_time_factor", "", "lower", ToleranceThroughput, f.RealTimeFactor)
		add(prefix+"total_real_time_factor", "", "lower", ToleranceThroughput, f.TotalRealTimeFactor)
		add(prefix+"words_per_second", "words/s", "higher", ToleranceThroughput, f.WordsPerSecond)
	}
	if r.Process.PeakRSSMiB > 0 {
		add("asr.peak_rss_mib", "MiB", "lower", ToleranceMemory, bench.Stat{
			Median: r.Process.PeakRSSMiB, Min: r.Process.PeakRSSMiB, Max: r.Process.PeakRSSMiB, N: 1,
		})
	}
	return out
}

// MarshalReport returns the indented JSON document with a trailing newline.
func MarshalReport(r Report) ([]byte, error) {
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// ParseReport decodes and validates a transcription benchmark report.
func ParseReport(data []byte) (Report, error) {
	var r Report
	if err := json.Unmarshal(data, &r); err != nil {
		return Report{}, fmt.Errorf("parse ASR benchmark report: %w", err)
	}
	if err := r.Validate(); err != nil {
		return Report{}, err
	}
	return r, nil
}

// ReadReport reads and parses one report file.
func ReadReport(path string) (Report, error) {
	data, err := limitread.File(path, 64<<20)
	if err != nil {
		return Report{}, err
	}
	return ParseReport(data)
}

// WriteReport validates and writes the report JSON, creating parent
// directories.
func WriteReport(path string, r Report) error {
	if err := r.Validate(); err != nil {
		return err
	}
	data, err := MarshalReport(r)
	if err != nil {
		return err
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return atomicfile.WriteFile(path, data, 0o644)
}

// ConfigInt reads an integer configuration value stored in a fingerprint
// config map (also after a JSON round trip).
func ConfigInt(cfg map[string]any, key string) int {
	v, ok := cfg[key]
	if !ok || v == nil {
		return 0
	}
	switch t := v.(type) {
	case int:
		return t
	case int64:
		return int(t)
	case float64:
		return int(t)
	case json.Number:
		n, err := t.Int64()
		if err == nil {
			return int(n)
		}
	}
	return 0
}

// DefaultOutputPath returns the versioned eval/perf path for a report:
// eval/perf/<model>.<hardware>-whisper-<release>-<threads>t.json.
func DefaultOutputPath(r Report) string {
	threads := ConfigInt(r.Fingerprint.Config, "threads")
	if threads <= 0 {
		threads = 1
	}
	return artifact.PerfOutputPath(r.Model.Name, r.Fingerprint, threads)
}
