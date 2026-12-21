package asrbench

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/whisper"
)

// Config controls one transcription benchmark run.
type Config struct {
	// Root is the repository root the fixture paths are relative to.
	Root string
	// ModelPath is the local ggml weights file.
	ModelPath string
	// Model describes the weights for the artifact provenance.
	Model artifact.Model
	// LibraryPath is the whisper.cpp library file or directory.
	LibraryPath string
	// Fixtures are the committed clips to transcribe.
	Fixtures []Fixture
	// Threads is whisper.cpp's decoder thread count.
	Threads int
	// Warmups are unrecorded repetitions run before the measured ones.
	Warmups int
	// Reps are the recorded repetitions per fixture.
	Reps int
	// SharedHost records that the host is shared with other work.
	SharedHost bool
	// Date overrides the run timestamp; tests use it for determinism.
	Date time.Time
	// Host overrides the live machine probe; tests use it for determinism.
	Host *artifact.Host
}

// DefaultConfig returns the benchmark defaults: a 3-second pangram and a
// 10-second news clip, whisper.cpp using 8 threads, one warmup and three
// recorded repetitions.
func DefaultConfig() Config {
	return Config{
		Fixtures:   DefaultFixtures,
		Threads:    8,
		Warmups:    1,
		Reps:       3,
		SharedHost: true,
	}
}

func (c *Config) normalize() error {
	if c.Threads == 0 {
		c.Threads = 8
	}
	if c.Reps == 0 {
		c.Reps = 3
	}
	if c.Warmups < 0 {
		return errors.New("warmups must not be negative")
	}
	if c.Threads < 1 || c.Threads > 256 {
		return fmt.Errorf("threads must be 1..256, got %d", c.Threads)
	}
	if c.Reps < 1 {
		return errors.New("reps must be at least 1")
	}
	if strings.TrimSpace(c.Root) == "" {
		return errors.New("root directory is required")
	}
	if strings.TrimSpace(c.ModelPath) == "" {
		return errors.New("model path is required")
	}
	if info, err := os.Stat(c.ModelPath); err != nil {
		return fmt.Errorf("model %s: %w", c.ModelPath, err)
	} else if !info.Mode().IsRegular() {
		return fmt.Errorf("model %s is not a regular file", c.ModelPath)
	}
	if strings.TrimSpace(c.LibraryPath) == "" {
		return errors.New("whisper.cpp library path is required")
	}
	if len(c.Fixtures) == 0 {
		return errors.New("at least one fixture is required")
	}
	if c.Model.Name == "" && c.Model.ID == "" {
		return errors.New("model description is required")
	}
	if len(c.Model.SHA256) != 64 || !isHex(c.Model.SHA256) {
		return errors.New("model sha256 must be 64 hex characters")
	}
	if strings.TrimSpace(c.Model.Quantization) == "" {
		return errors.New("model quantization is required")
	}
	for _, f := range c.Fixtures {
		if f.Name == "" || f.Path == "" {
			return errors.New("fixture name and path are required")
		}
	}
	return nil
}

// Measure loads the pinned whisper.cpp library and model, transcribes every
// fixture, and returns the self-describing report. Each recorded repetition
// creates a fresh model context so the load time is measured every time.
func Measure(cfg Config) (Report, error) {
	if err := cfg.normalize(); err != nil {
		return Report{}, err
	}
	startLoad := artifact.LoadAvg()

	libStart := time.Now()
	lib, err := whisper.Load(cfg.LibraryPath)
	if err != nil {
		return Report{}, fmt.Errorf("load whisper.cpp library: %w\nrun `task whisper:fetch` to install the pinned runtime, or pass -lib", err)
	}
	defer lib.Close()
	libLoadMS := durationMS(time.Since(libStart))

	report := Report{
		Schema:  Schema,
		Model:   cfg.Model,
		Library: Library{Release: EngineRelease, Version: lib.Version(), LoadMS: libLoadMS},
	}
	for _, fixture := range cfg.Fixtures {
		samples, audioSeconds, err := Decode(cfg.Root, fixture)
		if err != nil {
			return Report{}, err
		}
		result, err := measureFixture(lib, cfg, fixture, samples, audioSeconds)
		if err != nil {
			return Report{}, err
		}
		report.Fixtures = append(report.Fixtures, result)
	}

	peak := artifact.ProcessPeakRSS()
	report.Process = Process{PeakRSSBytes: peak, PeakRSSMiB: bytesToMiB(peak)}

	endLoad := artifact.LoadAvg()
	date := cfg.Date
	if date.IsZero() {
		date = time.Now()
	}
	report.GeneratedAt = date.UTC().Format(time.RFC3339)
	report.Fingerprint = artifact.Build(artifact.BuildInput{
		Model:          cfg.Model,
		Engine:         Engine,
		EngineVersion:  EngineRelease,
		RuntimeVersion: fmt.Sprintf("whisper.cpp %s (%s)", lib.Version(), EngineRelease),
		Config:         measureConfig(cfg, report.Fixtures, lib),
		GPU:            "none",
		SharedHost:     cfg.SharedHost,
		Date:           date,
		LoadAvgStart:   startLoad,
		LoadAvgEnd:     endLoad,
		Host:           cfg.Host,
	})
	report.Notes = appendUnique(report.Notes,
		"whisper.cpp decodes a 30-second window per pass, so the short clip pays the fixed encode cost; real_time_factor is meaningful for longer audio and total_real_time_factor adds the per-context model load",
		"the binding exposes native sample/encode/decode counters but not generated-token counts, so words_per_second is recorded instead of tokens_per_second",
	)
	if cfg.SharedHost {
		report.Notes = appendUnique(report.Notes, "host is shared: load average is recorded in fingerprint.hardware and varies with other work; timings drift with host load")
	}
	if err := report.Validate(); err != nil {
		return Report{}, err
	}
	return report, nil
}

func measureFixture(lib *whisper.Library, cfg Config, fixture Fixture, samples []float32, audioSeconds float64) (FixtureResult, error) {
	result := FixtureResult{Name: fixture.Name, Path: fixture.Path, SHA256: fixture.SHA256, AudioSeconds: audioSeconds}
	var loadMS, transcribeMS, totalMS, rtf, totalRTF, wps []float64
	for i := 0; i < cfg.Warmups+cfg.Reps; i++ {
		loadStart := time.Now()
		ctx, err := lib.NewContext(cfg.ModelPath, whisper.ContextParams{})
		if err != nil {
			return FixtureResult{}, fmt.Errorf("%s: open model context: %w", fixture.Name, err)
		}
		load := durationMS(time.Since(loadStart))
		start := time.Now()
		res, err := ctx.Transcribe(samples, whisper.Params{Threads: cfg.Threads})
		elapsed := durationMS(time.Since(start))
		timings := ctx.Timings()
		ctx.Close()
		if err != nil {
			return FixtureResult{}, fmt.Errorf("%s: transcribe: %w", fixture.Name, err)
		}
		if i < cfg.Warmups {
			continue
		}
		text := res.Text()
		words := Words(text)
		transcribeSeconds := elapsed / 1000
		rep := Rep{
			LoadMS:              load,
			TranscribeMS:        elapsed,
			TotalMS:             load + elapsed,
			RealTimeFactor:      transcribeSeconds / audioSeconds,
			TotalRealTimeFactor: (load + elapsed) / 1000 / audioSeconds,
			AudioSeconds:        audioSeconds,
			Words:               len(words),
			WordsPerSecond:      float64(len(words)) / transcribeSeconds,
			Language:            res.Language,
			Segments:            len(res.Segments),
			Text:                text,
			TextSHA256:          textSHA(text),
			Native: NativeTiming{
				SampleMS: durationMS(timings.Sample),
				EncodeMS: durationMS(timings.Encode),
				DecodeMS: durationMS(timings.Decode),
				BatchMS:  durationMS(timings.Batch),
				PromptMS: durationMS(timings.Prompt),
			},
		}
		result.Reps = append(result.Reps, rep)
		loadMS = append(loadMS, rep.LoadMS)
		transcribeMS = append(transcribeMS, rep.TranscribeMS)
		totalMS = append(totalMS, rep.TotalMS)
		rtf = append(rtf, rep.RealTimeFactor)
		totalRTF = append(totalRTF, rep.TotalRealTimeFactor)
		wps = append(wps, rep.WordsPerSecond)
	}
	result.LoadMS = bench.StatOf(loadMS)
	result.TranscribeMS = bench.StatOf(transcribeMS)
	result.TotalMS = bench.StatOf(totalMS)
	result.RealTimeFactor = bench.StatOf(rtf)
	result.TotalRealTimeFactor = bench.StatOf(totalRTF)
	result.WordsPerSecond = bench.StatOf(wps)
	last := result.Reps[len(result.Reps)-1]
	result.Quality = CheckQuality(fixture, last.Text, last.Language)
	return result, nil
}

func measureConfig(cfg Config, fixtures []FixtureResult, lib *whisper.Library) map[string]any {
	names := make([]string, 0, len(cfg.Fixtures))
	totalSeconds := 0.0
	for _, f := range cfg.Fixtures {
		names = append(names, f.Name)
	}
	for _, f := range fixtures {
		totalSeconds += f.AudioSeconds
	}
	return map[string]any{
		"threads":         cfg.Threads,
		"warmups":         cfg.Warmups,
		"reps":            cfg.Reps,
		"language":        "auto",
		"beam_size":       0,
		"translate":       false,
		"gpu":             false,
		"whisper_cpp":     EngineRelease,
		"library_version": lib.Version(),
		"fixtures":        names,
		"audio_seconds":   totalSeconds,
	}
}

func textSHA(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

func durationMS(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}

func bytesToMiB(b uint64) float64 {
	return float64(b) / (1 << 20)
}

func appendUnique(list []string, values ...string) []string {
	for _, v := range values {
		found := false
		for _, existing := range list {
			if existing == v {
				found = true
				break
			}
		}
		if !found {
			list = append(list, v)
		}
	}
	return list
}
