package benchmlx

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

func goldenHost() artifact.Host {
	return artifact.Host{
		OS:        "darwin",
		OSVersion: "macOS 15.5 (24F74)",
		Arch:      "arm64",
		CPUModel:  "Apple M2 Max",
		Cores:     12,
		RAMBytes:  68719476736,
		LoadAvg:   []float64{1.25, 2.5, 3.75},
		GPU:       "Apple M2 Max",
	}
}

func goldenReport() Report {
	host := goldenHost()
	model := artifact.Model{
		Name:         "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		ID:           "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		Repo:         "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		Revision:     "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
		Architecture: "qwen2",
		Family:       "qwen2",
		Quantization: "4-bit group 64 affine",
		FileBytes:    281161472,
		FileMiB:      268.137,
	}
	at := time.Date(2026, 12, 19, 2, 21, 0, 0, time.UTC)
	fp := artifact.Build(artifact.BuildInput{
		Model:          model,
		Engine:         "mlx",
		EngineVersion:  "0.32.5",
		ModuleVersion:  "0.32.5",
		RuntimeVersion: "go1.27.4 mlx=0.32.5",
		GoVersion:      "go1.27.4",
		Config: map[string]any{
			"device":           "gpu",
			"threads":          12,
			"executor_threads": 1,
			"blas_threads":     "unset (library default)",
			"prompts":          []int{128, 1024},
			"steps":            16,
			"mlx_c_commit":     "3a6834635226a4c3d72135ade8a5cbc8fd2cfd76",
		},
		GPU:          "Apple M2 Max",
		SharedHost:   true,
		Date:         at,
		LoadAvgStart: []float64{1.25, 2.5, 3.75},
		LoadAvgEnd:   []float64{1.5, 2.6, 3.8},
		Host:         &host,
	})
	return Report{
		Schema:                  Schema,
		GeneratedAt:             "2026-12-19T02:21:00Z",
		Fingerprint:             fp,
		Model:                   model,
		LoadSeconds:             0.066154542,
		WarmupSeconds:           0.038487542,
		MLXActiveBytesAfterLoad: 281161472,
		Cases: []Case{
			{PromptTokens: 128, Load1: 1.25, PrefillSeconds: 0.020276167, PrefillTokensPerSecond: 6312.830230684132, TTFTSeconds: 0.026873125, DecodeSteps: 16, DecodeSeconds: 0.095207333, DecodeTokensPerSecond: 168.05428212131517, MLXPeakBytes: 499183606, RSSBytes: 300000000, RSSPeakBytes: 400000000},
			{PromptTokens: 1024, Load1: 1.3, PrefillSeconds: 0.111348792, PrefillTokensPerSecond: 9196.327877539974, TTFTSeconds: 0.118011042, DecodeSteps: 16, DecodeSeconds: 0.090162584, DecodeTokensPerSecond: 177.4572033117418, MLXPeakBytes: 1299328944, RSSBytes: 350000000, RSSPeakBytes: 500000000},
		},
	}
}

func TestGoldenReportJSON(t *testing.T) {
	r := goldenReport()
	if err := r.Validate(); err != nil {
		t.Fatalf("golden report invalid: %v", err)
	}
	data, err := MarshalReport(r)
	if err != nil {
		t.Fatal(err)
	}
	goldenPath := filepath.Join("testdata", "golden", "report.json")
	if os.Getenv("UPDATE_GOLDEN") == "1" {
		if err := os.MkdirAll(filepath.Dir(goldenPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(goldenPath, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if string(data) != string(want) {
		t.Fatalf("golden mismatch:\ngot:\n%s\nwant:\n%s", data, want)
	}
	// Round trip through the parser.
	back, err := ParseReport(data)
	if err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	if back.Legacy || back.Fingerprint.Engine != "mlx" || back.Fingerprint.EngineVersion != "0.32.5" ||
		back.Fingerprint.OSVersion != "macOS 15.5 (24F74)" || back.Fingerprint.Hardware.RAMBytes != 68719476736 ||
		back.Model.Repo != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" || len(back.Cases) != 2 {
		t.Fatalf("round-trip lost metadata: %+v", back)
	}
}

func TestParseLegacyM2MaxSample(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "legacy-m2max.json"))
	if err != nil {
		t.Fatal(err)
	}
	r, err := ParseReport(data)
	if err != nil {
		t.Fatalf("parse legacy sample: %v", err)
	}
	if !r.Legacy {
		t.Fatal("legacy sample not marked Legacy")
	}
	if r.Schema != Schema {
		t.Fatalf("schema = %q", r.Schema)
	}
	if r.Model.Name != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" || r.Model.Revision != "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3" ||
		r.Model.Family != "qwen2" || r.Model.Quantization != "4-bit group 64 affine" {
		t.Fatalf("model = %+v", r.Model)
	}
	fp := r.Fingerprint
	if fp.Engine != "mlx" || fp.EngineVersion != "0.32.5" || fp.Quant != "4-bit group 64 affine" ||
		fp.ModelRevision != "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3" || fp.OS != "darwin/arm64" || fp.Arch != "arm64" {
		t.Fatalf("fingerprint = %+v", fp)
	}
	if fp.Hardware.Cores != 12 || fp.Hardware.GPU != "metal" || fp.Config["device"] != "gpu" {
		t.Fatalf("hardware/config = %+v / %+v", fp.Hardware, fp.Config)
	}
	if len(r.Cases) != 2 || r.Cases[1].PromptTokens != 1024 || r.Cases[1].DecodeSteps != 16 {
		t.Fatalf("cases = %+v", r.Cases)
	}
	if r.LoadSeconds != 0.066154542 || r.WarmupSeconds != 0.038487542 || r.MLXActiveBytesAfterLoad != 281161472 {
		t.Fatalf("report metrics = %+v", r)
	}
}

func TestParseReportRejectsUnknownAndMalformed(t *testing.T) {
	for _, bad := range [][]byte{
		[]byte("{"),
		[]byte(`{"schema":"tingly-infer/other-v1"}`),
		[]byte(`{"suite":"x"}`),
		[]byte(`{"schema":"tingly-infer/bench-mlx-v1","model":{"name":"m"}}`),
		// A schema-less non-MLX document (for example a quality baseline
		// missing its schema) must not be misclassified as a legacy benchmark.
		[]byte(`{"model":"qwen2.5-0.5b","cases":[{"id":"c1","status":"pass"}]}`),
		[]byte(`{"model":"qwen2.5-0.5b","machine":{"os":"linux"},"cases":[{"id":"c1"}]}`),
	} {
		if _, err := ParseReport(bad); err == nil {
			t.Fatalf("accepted malformed report: %s", bad)
		}
	}
}

func TestWriteReportCreatesDirectoriesAndValidates(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nested", "bench.json")
	r := goldenReport()
	if err := WriteReport(path, r); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"schema": "tingly-infer/bench-mlx-v1"`) {
		t.Fatalf("written file missing schema:\n%s", data)
	}
	bad := r
	bad.Schema = "other"
	if err := WriteReport(filepath.Join(dir, "bad.json"), bad); err == nil {
		t.Fatal("WriteReport accepted unknown schema")
	}
	legacy, err := ParseReport([]byte(`{"model":"m","revision":"r","quantization":"q","device":"cpu","machine":{"os":"darwin","arch":"arm64","logical_cpus":4,"mlx":"0.32.5"},"cases":[{"prompt_tokens":16,"decode_steps":2,"prefill_seconds":1}]}`))
	if err != nil {
		t.Fatalf("legacy fixture: %v", err)
	}
	if err := WriteReport(filepath.Join(dir, "legacy.json"), legacy); err == nil {
		t.Fatal("WriteReport wrote a legacy-converted report")
	}
}

func TestDirBytesAndRepoRoot(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.bin"), make([]byte, 100), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "sub", "b.bin"), make([]byte, 50), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := DirBytes(dir); got != 150 {
		t.Fatalf("DirBytes = %d, want 150", got)
	}
	link := filepath.Join(t.TempDir(), "linked")
	if err := os.Symlink(dir, link); err == nil {
		if got := DirBytes(link); got != 150 {
			t.Fatalf("DirBytes symlink root = %d, want 150", got)
		}
	}
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte("module github.com/tingly-dev/tingly-infer\n\ngo 1.27\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	nested := filepath.Join(root, "a", "b")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	if got := FindRepoRoot(nested); got != root {
		t.Fatalf("FindRepoRoot = %q, want %q", got, root)
	}
	if got := FindRepoRoot("."); got == "" {
		t.Fatal("FindRepoRoot from package dir found nothing")
	}
}

func TestDefaultOutputPath(t *testing.T) {
	r := goldenReport()
	if got := DefaultOutputPath(r.Model.Name, r.Fingerprint, 12); got != "eval/perf/qwen2.5-0.5b-instruct-4bit.apple-m2-max-mlx-0.32.5-12t.json" {
		t.Fatalf("DefaultOutputPath = %q", got)
	}
}

func TestStampUpdatesVolatileFields(t *testing.T) {
	r := goldenReport()
	at := time.Date(2026, 12, 20, 3, 4, 5, 0, time.UTC)
	r.Stamp(at)
	if r.GeneratedAt != "2026-12-20T03:04:05Z" || r.Fingerprint.Date != r.GeneratedAt {
		t.Fatalf("stamp date = %q / %q", r.GeneratedAt, r.Fingerprint.Date)
	}
	// Ensure JSON still round trips after stamping.
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ParseReport(data); err != nil {
		t.Fatalf("stamped report rejected: %v", err)
	}
}
