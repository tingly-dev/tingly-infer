package evalreport

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func loadBenchFixtures(t *testing.T) Collection {
	t.Helper()
	c, err := Load([]LabeledFile{
		{Label: "m2max-legacy", Path: "testdata/bench-mlx-legacy-m2max.json"},
		{Label: "mlx-new", Path: filepath.Join("..", "benchmlx", "testdata", "golden", "report.json")},
	})
	if err != nil {
		t.Fatalf("Load bench fixtures: %v", err)
	}
	if len(c.Bench) != 2 || len(c.Perf) != 0 || len(c.Quality) != 0 {
		t.Fatalf("unexpected collection: %d bench, %d perf, %d quality", len(c.Bench), len(c.Perf), len(c.Quality))
	}
	return c
}

func TestBenchMarkdownAndTableIncludeProvenance(t *testing.T) {
	c := loadBenchFixtures(t)
	for _, format := range []string{FormatMarkdown, FormatTable} {
		out, err := Render(c, RenderOptions{Format: format})
		if err != nil {
			t.Fatalf("%s: %v", format, err)
		}
		text := string(out)
		for _, want := range []string{
			"MLX benchmarks",
			"mlx-community/Qwen2.5-0.5B-Instruct-4bit",
			"engine_version=0.32.5",
			"Apple M2 Max",
			"macOS 15.5 (24F74)",
			"mlx.128.prefill_tokens_per_second",
			"mlx.1024.decode_tokens_per_second",
			"converted from legacy bench-mlx JSON",
		} {
			if !strings.Contains(text, want) {
				t.Errorf("%s output missing %q:\n%s", format, want, text)
			}
		}
	}
}

func TestBenchCSVAndJSON(t *testing.T) {
	c := loadBenchFixtures(t)
	csvOut, err := Render(c, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatalf("bench CSV: %v", err)
	}
	recs, err := csv.NewReader(bytes.NewReader(csvOut)).ReadAll()
	if err != nil || len(recs) < 2 || recs[0][0] != "metric" || recs[0][2] != "m2max-legacy" || recs[0][3] != "mlx-new" {
		t.Fatalf("bench CSV invalid: %v\n%s", err, csvOut)
	}
	jsonOut, err := Render(c, RenderOptions{Format: FormatJSON})
	if err != nil {
		t.Fatalf("bench JSON: %v", err)
	}
	var doc struct {
		Schema string `json:"schema"`
		Bench  []struct {
			Label       string `json:"label"`
			Legacy      bool   `json:"legacy"`
			Model       string `json:"model"`
			Fingerprint struct {
				Engine        string `json:"engine"`
				EngineVersion string `json:"engine_version"`
				OSVersion     string `json:"os_version"`
				Hardware      struct {
					GPU string `json:"gpu"`
				} `json:"hardware"`
			} `json:"fingerprint"`
			Metrics []struct {
				Name string `json:"name"`
			} `json:"metrics"`
		} `json:"bench"`
	}
	if err := json.Unmarshal(jsonOut, &doc); err != nil {
		t.Fatal(err)
	}
	if doc.Schema != ReportSchema || len(doc.Bench) != 2 {
		t.Fatalf("bench JSON doc = %+v", doc)
	}
	byLabel := map[string]int{}
	for i, b := range doc.Bench {
		byLabel[b.Label] = i
	}
	legacy := doc.Bench[byLabel["m2max-legacy"]]
	if !legacy.Legacy || legacy.Fingerprint.Engine != "mlx" || legacy.Fingerprint.EngineVersion != "0.32.5" ||
		legacy.Fingerprint.Hardware.GPU != "metal" || legacy.Model != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" || len(legacy.Metrics) == 0 {
		t.Fatalf("legacy bench JSON = %+v", legacy)
	}
	unified := doc.Bench[byLabel["mlx-new"]]
	if unified.Legacy || unified.Fingerprint.OSVersion != "macOS 15.5 (24F74)" || unified.Fingerprint.Hardware.GPU != "Apple M2 Max" {
		t.Fatalf("unified bench JSON = %+v", unified)
	}
}

func TestMixedKindsWithBenchRejectCSV(t *testing.T) {
	c := loadBenchFixtures(t)
	c.Quality = loadFixtures(t).Quality
	if _, err := Render(c, RenderOptions{Format: FormatCSV}); err == nil || !strings.Contains(err.Error(), "one baseline kind") || !strings.Contains(err.Error(), "--format md/json") {
		t.Fatalf("mixed bench CSV error = %v", err)
	}
	// md/json still render every section.
	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	for _, heading := range []string{"## Quality baselines", "## MLX benchmarks"} {
		if !strings.Contains(string(md), heading) {
			t.Errorf("mixed render missing %q:\n%s", heading, md)
		}
	}
}

func TestUnknownSchemaStillRejectedWithBenchWording(t *testing.T) {
	p := filepath.Join(t.TempDir(), "unknown.json")
	if err := os.WriteFile(p, []byte(`{"schema":"tingly-infer/something-v9"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := Load([]LabeledFile{{Label: "x", Path: p}})
	if err == nil || !strings.Contains(err.Error(), "unknown baseline schema") {
		t.Fatalf("unknown schema error = %v", err)
	}
}

func TestCommittedArtifactsStillLoad(t *testing.T) {
	patterns := []string{
		filepath.Join("..", "..", "eval", "baselines", "*.json"),
		filepath.Join("..", "..", "eval", "perf", "*.json"),
	}
	files, err := Expand(patterns, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatal("no committed eval artifacts found")
	}
	labeled := make([]LabeledFile, len(files))
	for i, f := range files {
		labeled[i] = LabeledFile{Label: filepath.Base(f), Path: f}
	}
	c, err := Load(labeled)
	if err != nil {
		t.Fatalf("committed artifacts failed to load: %v", err)
	}
	if len(c.Quality)+len(c.Perf)+len(c.Bench)+len(c.Tokenizer)+len(c.ASR) != len(files) {
		t.Fatalf("loaded %d of %d committed artifacts (%d quality, %d perf, %d bench, %d tokenizer, %d asr)",
			len(c.Quality)+len(c.Perf)+len(c.Bench)+len(c.Tokenizer)+len(c.ASR), len(files),
			len(c.Quality), len(c.Perf), len(c.Bench), len(c.Tokenizer), len(c.ASR))
	}
	for _, format := range []string{FormatMarkdown, FormatTable, FormatJSON} {
		if _, err := Render(c, RenderOptions{Format: format}); err != nil {
			t.Fatalf("render committed artifacts as %s: %v", format, err)
		}
	}
}
