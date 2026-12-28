package asrbench

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/eval"
	"github.com/tingly-dev/tingly-infer/internal/testassets"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

// TestLiveASRBench runs one short transcription with the installed pinned
// runtime and model. It is opt-in (TINGLY_ASR_LIVE=1) and skips cleanly when
// the model or whisper.cpp library is missing, so the default test run stays
// pure Go.
func TestLiveASRBench(t *testing.T) {
	if os.Getenv("TINGLY_ASR_LIVE") != "1" {
		t.Skip("set TINGLY_ASR_LIVE=1 with an installed whisper.cpp runtime and model to run the live benchmark")
	}
	root, err := RepoRoot()
	if err != nil {
		t.Fatal(err)
	}
	modelPath, model := liveModel(t, root)
	libPath := strings.TrimSpace(testassets.Getenv("WHISPER_LIB"))
	if libPath == "" {
		libPath = filepath.Join(root, whisperpack.Dir(runtime.GOOS+"-"+runtime.GOARCH+"-cpu"))
	}
	if _, err := os.Stat(libPath); err != nil {
		t.Skipf("whisper.cpp runtime not installed at %s: run `task whisper:fetch` (%v)", libPath, err)
	}

	cfg := DefaultConfig()
	cfg.Root = root
	cfg.ModelPath = modelPath
	cfg.Model = model
	cfg.LibraryPath = libPath
	cfg.Fixtures = DefaultFixtures[:1]
	cfg.Reps = 1
	cfg.Warmups = 0
	report, err := Measure(cfg)
	if err != nil {
		t.Fatalf("Measure: %v", err)
	}
	if err := report.Validate(); err != nil {
		t.Fatalf("report: %v", err)
	}
	f := report.Fixtures[0]
	if !f.Quality.Passed {
		t.Fatalf("quality = %+v, text %q", f.Quality, f.Reps[0].Text)
	}
	if f.RealTimeFactor.Median <= 0 {
		t.Fatalf("real-time factor = %v", f.RealTimeFactor.Median)
	}
	t.Logf("live: %.2fs audio in %.0f ms (RTF %.2f), %.1f words/s, %q",
		f.AudioSeconds, f.TranscribeMS.Median, f.RealTimeFactor.Median, f.WordsPerSecond.Median, f.Reps[0].Text)
}

func liveModel(t *testing.T, root string) (string, artifact.Model) {
	t.Helper()
	input := strings.TrimSpace(os.Getenv("TINGLY_WHISPER_MODEL"))
	if input == "" {
		input = strings.TrimSpace(os.Getenv("WHISPER_MODEL"))
	}
	if input == "" {
		input = "whisper-small"
	}
	ref, err := eval.ResolveModelWithOptions(context.Background(), input, nil, eval.ResolveOptions{Offline: true})
	if err != nil {
		t.Skipf("model unavailable: %v", err)
	}
	if ref.Catalog != "" {
		cat, err := catalog.Load()
		if err != nil {
			t.Fatal(err)
		}
		entry, ok := cat.Get(ref.Catalog)
		if !ok {
			t.Fatalf("catalog model %q disappeared", ref.Catalog)
		}
		primary, ok := entry.Primary()
		if !ok {
			t.Fatalf("catalog model %q has no weights", ref.Catalog)
		}
		return ref.Path, artifact.Model{
			Name: entry.Name, ID: entry.Name, Architecture: "whisper", Family: "whisper",
			SHA256: primary.SHA256, Quantization: whisperQuantForTest(primary.Path),
			FileBytes: primary.Size, FileMiB: float64(primary.Size) / (1 << 20),
			Repo: primary.Repo, Revision: primary.Revision, File: filepath.Base(primary.Path),
		}
	}
	data, err := os.ReadFile(ref.Path)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	return ref.Path, artifact.Model{
		Name: ref.Name, ID: ref.Name, Architecture: "whisper", Family: "whisper",
		SHA256: hex.EncodeToString(sum[:]), Quantization: whisperQuantForTest(ref.Path),
		FileBytes: int64(len(data)), FileMiB: float64(len(data)) / (1 << 20),
		File: filepath.Base(ref.Path),
	}
}

func whisperQuantForTest(name string) string {
	if strings.Contains(strings.ToLower(name), "q5_0") {
		return "Q5_0"
	}
	return "F16"
}
