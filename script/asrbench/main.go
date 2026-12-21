// Command asrbench measures Whisper transcription performance and quality on
// the committed audio fixtures without CGO.
//
// From the repository root (the pinned model and runtime are prepared by
// `tingly-infer setup whisper-small` and `task whisper:fetch`):
//
//	go run ./script/asrbench -model whisper-small -threads 8
//
// It writes a self-describing artifact under eval/perf/ whose path encodes the
// model, hardware, whisper.cpp release and thread count, and prints the same
// numbers as a table. `tingly-infer eval-report` renders committed ASR
// baselines next to the other benchmark sections.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"text/tabwriter"

	"github.com/tingly-dev/tingly-infer/catalog"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/asrbench"
	"github.com/tingly-dev/tingly-infer/internal/eval"
	"github.com/tingly-dev/tingly-infer/internal/whisperpack"
)

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "asrbench:", err)
		os.Exit(1)
	}
}

type flags struct {
	model      string
	lib        string
	name       string
	fixtures   string
	out        string
	threads    int
	reps       int
	warmups    int
	check      bool
	pull       bool
	sharedHost bool
}

func run(args []string, stdout, stderr io.Writer) error {
	var f flags
	fs := flag.NewFlagSet("asrbench", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&f.model, "model", envOr("WHISPER_MODEL", "whisper-small"), "ggml model file or catalog name (default $WHISPER_MODEL or whisper-small)")
	fs.StringVar(&f.lib, "lib", "", "whisper.cpp library file or directory (default $WHISPER_LIB or lib/whisper/<release>/<host>-cpu)")
	fs.StringVar(&f.name, "name", "", "override the model name in the report and output filename")
	fs.StringVar(&f.fixtures, "fixtures", "all", "comma-separated fixture names or all")
	fs.StringVar(&f.out, "out", "", "report path (default eval/perf/<model>.<hardware>-whisper-<release>-<threads>t.json; - prints JSON without writing)")
	fs.IntVar(&f.threads, "threads", 8, "whisper.cpp decoder threads (1..256)")
	fs.IntVar(&f.reps, "reps", 3, "recorded repetitions per fixture")
	fs.IntVar(&f.warmups, "warmups", 1, "unrecorded warmup repetitions per fixture")
	fs.BoolVar(&f.check, "check", true, "fail when the expected transcript words or language do not match")
	fs.BoolVar(&f.pull, "pull", false, "allow downloading the pinned catalog model when it is not installed or cached")
	fs.BoolVar(&f.sharedHost, "shared-host", true, "record in the fingerprint that the host is shared with other work")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: asrbench [flags]")
		fmt.Fprintln(stderr, "measure Whisper transcription (load time, real-time factor, words/s, peak RSS) on committed WAV fixtures")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected positional arguments: %s (asrbench takes flags only)", strings.Join(fs.Args(), " "))
	}
	root, err := asrbench.RepoRoot()
	if err != nil {
		return err
	}
	fixtures, err := asrbench.SelectFixtures(f.fixtures)
	if err != nil {
		return err
	}
	logf := func(format string, args ...any) {
		fmt.Fprintf(stderr, "asrbench: "+format+"\n", args...)
	}
	modelPath, model, err := resolveModel(context.Background(), f.model, f.pull, logf)
	if err != nil {
		return err
	}
	if f.name != "" {
		model.Name = f.name
	}
	libPath := resolveLibrary(f.lib)
	if !filepath.IsAbs(libPath) {
		libPath = filepath.Join(root, libPath)
	}

	cfg := asrbench.DefaultConfig()
	cfg.Root = root
	cfg.ModelPath = modelPath
	cfg.Model = model
	cfg.LibraryPath = libPath
	cfg.Fixtures = fixtures
	cfg.Threads = f.threads
	cfg.Reps = f.reps
	cfg.Warmups = f.warmups
	cfg.SharedHost = f.sharedHost

	report, err := asrbench.Measure(cfg)
	if err != nil {
		return err
	}
	fmt.Fprintf(stderr, "asrbench: %s on %d threads (%d reps + %d warmup) via %s\n",
		modelDesc(report.Model), asrbench.ConfigInt(report.Fingerprint.Config, "threads"),
		len(report.Fixtures[0].Reps), asrbench.ConfigInt(report.Fingerprint.Config, "warmups"), libPath)

	out := f.out
	if out == "" {
		out = asrbench.DefaultOutputPath(report)
	}
	if out == "-" {
		if err := writeJSON(stdout, report); err != nil {
			return err
		}
	} else {
		if err := asrbench.WriteReport(out, report); err != nil {
			return err
		}
		fmt.Fprint(stdout, formatTable(report, out))
	}

	if f.check {
		var failed []string
		for _, fixture := range report.Fixtures {
			if detail, ok := qualityFailure(fixture); ok {
				failed = append(failed, detail)
			}
		}
		if len(failed) > 0 {
			return fmt.Errorf("transcript quality check failed: %s", strings.Join(failed, "; "))
		}
	}
	return nil
}

// qualityFailure formats every failed transcript dimension for one fixture.
func qualityFailure(f asrbench.FixtureResult) (string, bool) {
	if f.Quality.Passed {
		return "", false
	}
	var detail []string
	if !f.Quality.LanguageMatch {
		detail = append(detail, fmt.Sprintf("language %s, want %s", f.Quality.DetectedLanguage, f.Quality.ExpectedLanguage))
	}
	if !f.Quality.TextMatch {
		if len(f.Quality.MissingWords) > 0 {
			detail = append(detail, "missing words: "+strings.Join(f.Quality.MissingWords, ", "))
		} else {
			detail = append(detail, "text mismatch (expected words are not contiguous)")
		}
	}
	return fmt.Sprintf("%s (%s)", f.Name, strings.Join(detail, "; ")), true
}

// resolveModel resolves a catalog name, path or env reference through the
// shared eval resolver (offline by default, pulling only when asked), then
// pins the exact bytes in an artifact.Model block.
func resolveModel(ctx context.Context, input string, pull bool, logf func(string, ...any)) (string, artifact.Model, error) {
	ref, err := eval.ResolveModelWithOptions(ctx, input, nil, eval.ResolveOptions{
		Pull:    pull,
		Offline: !pull,
		Logf:    logf,
	})
	if err != nil {
		return "", artifact.Model{}, err
	}
	if ref.Catalog != "" {
		cat, err := catalog.Load()
		if err != nil {
			return "", artifact.Model{}, err
		}
		entry, ok := cat.Get(ref.Catalog)
		if !ok {
			return "", artifact.Model{}, fmt.Errorf("catalog entry %q disappeared", ref.Catalog)
		}
		if entry.Hardware != catalog.HardwareSpeech {
			return "", artifact.Model{}, fmt.Errorf("catalog model %q is a %s model, not a speech model (use whisper-base, whisper-small or whisper-large-v3-turbo, or pass a ggml .bin path)", ref.Catalog, entry.Hardware)
		}
		primary, ok := entry.Primary()
		if !ok {
			return "", artifact.Model{}, fmt.Errorf("catalog model %q has no weights file", ref.Catalog)
		}
		model := artifact.Model{
			Name:         entry.Name,
			ID:           entry.Name,
			Architecture: "whisper",
			Family:       "whisper",
			SHA256:       primary.SHA256,
			Quantization: whisperQuant(primary.Path),
			FileBytes:    primary.Size,
			FileMiB:      float64(primary.Size) / (1 << 20),
			Repo:         primary.Repo,
			Revision:     primary.Revision,
			File:         filepath.Base(primary.Path),
		}
		actual, size, err := hashFile(ref.Path)
		if err != nil {
			return "", artifact.Model{}, err
		}
		if !strings.EqualFold(actual, primary.SHA256) {
			return "", artifact.Model{}, fmt.Errorf("model %s sha256 %s does not match the catalog pin %s", ref.Path, actual, primary.SHA256)
		}
		model.SHA256, model.FileBytes, model.FileMiB = actual, size, float64(size)/(1<<20)
		return ref.Path, model, nil
	}
	actual, size, err := hashFile(ref.Path)
	if err != nil {
		return "", artifact.Model{}, err
	}
	model := artifact.Model{
		Name:         ref.Name,
		ID:           ref.Name,
		Architecture: "whisper",
		Family:       "whisper",
		SHA256:       actual,
		Quantization: whisperQuant(ref.Path),
		FileBytes:    size,
		FileMiB:      float64(size) / (1 << 20),
		File:         filepath.Base(ref.Path),
	}
	return ref.Path, model, nil
}

// whisperQuant infers the ggml weight type from the file name. whisper.cpp's
// pinned base and small files are F16; only the turbo model is quantized.
func whisperQuant(name string) string {
	lower := strings.ToLower(name)
	for _, q := range []string{"q5_0", "q5_1", "q8_0", "q4_0", "q4_1"} {
		if strings.Contains(lower, q) {
			return strings.ToUpper(q)
		}
	}
	return "F16"
}

func hashFile(path string) (string, int64, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return "", 0, err
	}
	h := sha256.New()
	if _, err := io.Copy(h, file); err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), info.Size(), nil
}

func resolveLibrary(flagVal string) string {
	if v := firstNonEmpty(flagVal, os.Getenv("WHISPER_LIB")); v != "" {
		return v
	}
	return whisperpack.Dir(runtime.GOOS + "-" + runtime.GOARCH + "-cpu")
}

func modelDesc(m artifact.Model) string {
	name := m.Name
	if name == "" {
		name = m.ID
	}
	parts := []string{name}
	if m.File != "" {
		parts = append(parts, m.File)
	}
	if m.Quantization != "" {
		parts = append(parts, m.Quantization)
	}
	return strings.Join(parts, " ")
}

func formatTable(r asrbench.Report, out string) string {
	var b strings.Builder
	w := tabwriter.NewWriter(&b, 0, 4, 2, ' ', 0)
	fmt.Fprintf(w, "model:\t%s\n", modelDesc(r.Model))
	fmt.Fprintf(w, "library:\twhisper.cpp %s (%s), load %.0f ms\n", r.Library.Version, r.Library.Release, r.Library.LoadMS)
	fmt.Fprintf(w, "run:\t%d threads, %d reps, shared_host=%t\n", asrbench.ConfigInt(r.Fingerprint.Config, "threads"), len(r.Fixtures[0].Reps), r.Fingerprint.Hardware.SharedHost)
	fmt.Fprintf(w, "host:\t%s, loadavg %s\n", r.Fingerprint.Hardware.CPUModel, loadAvg(r.Fingerprint.Hardware.LoadAvgStart, r.Fingerprint.Hardware.LoadAvgEnd))
	fmt.Fprintln(w, "\t")
	fmt.Fprintf(w, "fixture\taudio\tload\ttranscribe\tRTF\ttotal RTF\twords/s\tlang\tquality\n")
	for _, f := range r.Fixtures {
		fmt.Fprintf(w, "%s\t%.2fs\t%.0f ms\t%.0f ms\t%.2f\t%.2f\t%.1f\t%s\t%s\n",
			f.Name, f.AudioSeconds, f.LoadMS.Median, f.TranscribeMS.Median,
			f.RealTimeFactor.Median, f.TotalRealTimeFactor.Median, f.WordsPerSecond.Median,
			f.Quality.DetectedLanguage, qualityLabel(f.Quality))
	}
	w.Flush()
	fmt.Fprintf(&b, "\npeak RSS:\t%.1f MiB\n", r.Process.PeakRSSMiB)
	fmt.Fprintf(&b, "written:\t%s\n", out)
	return b.String()
}

func qualityLabel(q asrbench.Quality) string {
	if q.Passed {
		return "pass"
	}
	if !q.LanguageMatch {
		return fmt.Sprintf("FAIL lang %s", q.DetectedLanguage)
	}
	if len(q.MissingWords) > 0 {
		return "FAIL missing " + strings.Join(q.MissingWords, ",")
	}
	return "FAIL"
}

func loadAvg(start, end []float64) string {
	format := func(v []float64) string {
		if len(v) == 0 {
			return "-"
		}
		parts := make([]string, len(v))
		for i, x := range v {
			parts[i] = fmt.Sprintf("%.1f", x)
		}
		return strings.Join(parts, "/")
	}
	return format(start) + " -> " + format(end)
}

func writeJSON(w io.Writer, r asrbench.Report) error {
	data, err := asrbench.MarshalReport(r)
	if err != nil {
		return err
	}
	_, err = w.Write(data)
	return err
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}
