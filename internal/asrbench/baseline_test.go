package asrbench

import (
	"path/filepath"
	"testing"
)

// TestCommittedASRBaselines keeps the committed eval/perf Whisper baselines
// parseable and pinned to the committed fixtures, model and runtime identity.
func TestCommittedASRBaselines(t *testing.T) {
	paths, err := filepath.Glob(filepath.Join("..", "..", "eval", "perf", "*-whisper-*.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) == 0 {
		t.Fatal("no committed Whisper baselines found")
	}
	byName := map[string]Fixture{}
	for _, f := range DefaultFixtures {
		byName[f.Name] = f
	}
	for _, path := range paths {
		r, err := ReadReport(path)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		if r.Schema != Schema {
			t.Errorf("%s: schema = %q", path, r.Schema)
		}
		if r.Model.Name != "whisper-small" || r.Model.Quantization != "F16" {
			t.Errorf("%s: model = %q/%q, want whisper-small/F16", path, r.Model.Name, r.Model.Quantization)
		}
		if len(r.Model.SHA256) != 64 {
			t.Errorf("%s: model sha256 = %q", path, r.Model.SHA256)
		}
		if r.Library.Release != EngineRelease || r.Library.Version != "1.9.6" {
			t.Errorf("%s: library = %+v", path, r.Library)
		}
		if ConfigInt(r.Fingerprint.Config, "threads") != 8 {
			t.Errorf("%s: threads = %d, want 8", path, ConfigInt(r.Fingerprint.Config, "threads"))
		}
		if r.Fingerprint.Hardware.SharedHost != true {
			t.Errorf("%s: shared_host = false", path)
		}
		if len(r.Fixtures) != len(DefaultFixtures) {
			t.Fatalf("%s: %d fixtures, want %d", path, len(r.Fixtures), len(DefaultFixtures))
		}
		for _, f := range r.Fixtures {
			want, ok := byName[f.Name]
			if !ok {
				t.Errorf("%s: unknown fixture %q", path, f.Name)
				continue
			}
			if f.SHA256 != want.SHA256 || f.Path != want.Path {
				t.Errorf("%s: fixture %q is not the committed one", path, f.Name)
			}
			if !f.Quality.Passed || !f.Quality.TextMatch || !f.Quality.LanguageMatch {
				t.Errorf("%s: fixture %q quality = %+v", path, f.Name, f.Quality)
			}
			if f.RealTimeFactor.N != len(f.Reps) || f.TranscribeMS.N != len(f.Reps) {
				t.Errorf("%s: fixture %q stats N do not match %d reps", path, f.Name, len(f.Reps))
			}
			for _, rep := range f.Reps {
				if rep.AudioSeconds <= 0 || rep.RealTimeFactor <= 0 || rep.Text == "" {
					t.Errorf("%s: fixture %q has an incomplete rep", path, f.Name)
				}
			}
		}
		if r.Process.PeakRSSMiB <= 0 {
			t.Errorf("%s: peak RSS = %v", path, r.Process.PeakRSSMiB)
		}
	}
}
