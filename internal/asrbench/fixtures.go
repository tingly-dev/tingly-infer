// Package asrbench measures Whisper automatic speech recognition on the
// committed audio fixtures and writes one self-describing artifact per model,
// hardware and thread configuration under eval/perf/.
//
// The measurement is pure Go and needs no CGO: it opens the pinned whisper.cpp
// library through the whisper package, decodes the WAV fixtures with
// internal/media, and records load time, transcription wall time, the
// real-time factor, transcript words per second, peak process RSS and the
// native per-phase counters. The committed results are read by
// `tingly-infer eval-report` alongside the other benchmark artifacts.
package asrbench

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tingly-dev/tingly-infer/internal/media"
	"github.com/tingly-dev/tingly-infer/limitread"
	"github.com/tingly-dev/tingly-infer/whisper"
)

// Fixture is one committed audio clip the benchmark transcribes. Path is
// repository-relative; SHA256 pins the exact bytes so a changed fixture is
// reported instead of silently shifting the baseline.
type Fixture struct {
	Name             string `json:"name"`
	Path             string `json:"path"`
	SHA256           string `json:"sha256"`
	ExpectedText     string `json:"expected_text,omitempty"`
	ExpectedLanguage string `json:"expected_language,omitempty"`
}

// DefaultFixtures are the committed short and 10-second WAVs. The first is the
// English pangram ("the quick brown fox jumps over the lazy dog") used by the
// audio eval suite; the second is a longer English news clip that exercises
// the real-time factor away from the fixed 30-second decoding window.
var DefaultFixtures = []Fixture{
	{
		Name:             "pangram",
		Path:             "benchmark/media/audio-quick-brown-fox.wav",
		SHA256:           "337f5582c55ebf0e21014207e191e0869b18aebdff19521c3d1576bdee6d0885",
		ExpectedText:     "The quick brown fox jumps over the lazy dog.",
		ExpectedLanguage: "en",
	},
	{
		Name:             "newspaper-10s",
		Path:             "internal/runtime/testdata/audio/newspaper-10s.wav",
		SHA256:           "18382817537341712ee8ae3f58e9ce2c0685d0732e9ba510faff291294d5575b",
		ExpectedLanguage: "en",
	},
}

// SelectFixtures resolves a comma-separated fixture selection. An empty value
// or "all" selects every committed fixture.
func SelectFixtures(spec string) ([]Fixture, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" || strings.EqualFold(spec, "all") {
		out := make([]Fixture, len(DefaultFixtures))
		copy(out, DefaultFixtures)
		return out, nil
	}
	byName := make(map[string]Fixture, len(DefaultFixtures))
	names := make([]string, 0, len(DefaultFixtures))
	for _, f := range DefaultFixtures {
		byName[f.Name] = f
		names = append(names, f.Name)
	}
	var out []Fixture
	seen := map[string]bool{}
	for _, raw := range strings.Split(spec, ",") {
		name := strings.TrimSpace(raw)
		if name == "" {
			continue
		}
		f, ok := byName[name]
		if !ok {
			return nil, fmt.Errorf("unknown fixture %q (available: %s)", name, strings.Join(names, ", "))
		}
		if seen[name] {
			continue
		}
		seen[name] = true
		out = append(out, f)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no fixtures selected (available: %s)", strings.Join(names, ", "))
	}
	return out, nil
}

// Decode reads, verifies, decodes and resamples one fixture to the mono
// 16 kHz PCM whisper.cpp consumes. It returns the samples and the audio
// duration in seconds.
func Decode(root string, f Fixture) ([]float32, float64, error) {
	path := f.Path
	if !filepath.IsAbs(path) {
		path = filepath.Join(root, filepath.FromSlash(f.Path))
	}
	data, err := limitread.File(path, 256<<20)
	if err != nil {
		return nil, 0, fmt.Errorf("%s: %w", f.Path, err)
	}
	if f.SHA256 != "" {
		sum := sha256.Sum256(data)
		if got := hex.EncodeToString(sum[:]); got != f.SHA256 {
			return nil, 0, fmt.Errorf("%s: sha256 %s does not match the pinned %s", f.Path, got, f.SHA256)
		}
	}
	samples, rate, err := media.DecodeWAV(data)
	if err != nil {
		return nil, 0, fmt.Errorf("%s: %w", f.Path, err)
	}
	if rate != whisper.SampleRate {
		samples = media.ResampleN(samples, rate, whisper.SampleRate, 0)
		if len(samples) == 0 {
			return nil, 0, fmt.Errorf("%s: cannot resample %d Hz audio to %d Hz", f.Path, rate, whisper.SampleRate)
		}
	}
	if len(samples) == 0 {
		return nil, 0, fmt.Errorf("%s: no audio samples", f.Path)
	}
	return samples, float64(len(samples)) / float64(whisper.SampleRate), nil
}

// RepoRoot walks up from the current directory to the module root, so the
// command and tests resolve the committed fixture paths from any package
// directory.
func RepoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("cannot find the repository root (go.mod) above %s", dir)
		}
		dir = parent
	}
}
