package evalreport

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
)

func loadTokenizerFixture(t *testing.T) Collection {
	t.Helper()
	path := filepath.Join("..", "tokenizerbench", "testdata", "report.golden.json")
	c, err := Load([]LabeledFile{
		{Label: "tok-a", Path: path},
		{Label: "tok-b", Path: path},
	})
	if err != nil {
		t.Fatalf("Load tokenizer fixture: %v", err)
	}
	if len(c.Tokenizer) != 2 || len(c.Perf) != 0 || len(c.Bench) != 0 || len(c.Quality) != 0 {
		t.Fatalf("unexpected collection: %d tokenizer, %d perf, %d bench, %d quality",
			len(c.Tokenizer), len(c.Perf), len(c.Bench), len(c.Quality))
	}
	return c
}

func TestTokenizerMarkdownAndTableIncludeProvenance(t *testing.T) {
	c := loadTokenizerFixture(t)
	// Only one distinct column label is compared per metric row when both
	// fixtures carry identical labels; duplicate labels are de-duplicated.
	for _, format := range []string{FormatMarkdown, FormatTable} {
		out, err := Render(c, RenderOptions{Format: format})
		if err != nil {
			t.Fatalf("%s: %v", format, err)
		}
		text := string(out)
		for _, want := range []string{
			"Tokenizer benchmarks",
			"benchmark/tokenizer/corpus.json",
			"qwen2.5-0.5b",
			"engine_version=v1",
			"tokenizer.tokenizer.encode_tokens_per_second",
			"tokenizer.tokenizer.decode_ns_per_token",
			"backends:",
			"goinfer=v0.27.0 declined",
			"corpus_sha256",
		} {
			if !strings.Contains(text, want) {
				t.Errorf("%s output missing %q:\n%s", format, want, text)
			}
		}
	}
}

func TestTokenizerCSVAndJSON(t *testing.T) {
	c := loadTokenizerFixture(t)
	csvOut, err := Render(c, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatalf("tokenizer CSV: %v", err)
	}
	recs, err := csv.NewReader(bytes.NewReader(csvOut)).ReadAll()
	if err != nil || len(recs) < 2 || recs[0][0] != "metric" || recs[0][1] != "unit" || recs[0][2] != "tok-a" || recs[0][3] != "tok-b" {
		t.Fatalf("tokenizer CSV invalid: %v\n%s", err, csvOut)
	}
	jsonOut, err := Render(c, RenderOptions{Format: FormatJSON})
	if err != nil {
		t.Fatalf("tokenizer JSON: %v", err)
	}
	var doc struct {
		Schema    string `json:"schema"`
		Tokenizer []struct {
			Label  string `json:"label"`
			Model  string `json:"model"`
			Corpus struct {
				Cases int `json:"cases"`
			} `json:"corpus"`
			Fingerprint struct {
				Engine        string `json:"engine"`
				EngineVersion string `json:"engine_version"`
			} `json:"fingerprint"`
			Backends []struct {
				Name   string `json:"name"`
				Status string `json:"status"`
			} `json:"backends"`
			Metrics []struct {
				Name string `json:"name"`
			} `json:"metrics"`
		} `json:"tokenizer"`
	}
	if err := json.Unmarshal(jsonOut, &doc); err != nil {
		t.Fatal(err)
	}
	if doc.Schema != ReportSchema || len(doc.Tokenizer) != 2 {
		t.Fatalf("tokenizer JSON doc = %+v", doc)
	}
	first := doc.Tokenizer[0]
	if first.Model != "qwen2.5-0.5b" || first.Corpus.Cases != 3 || first.Fingerprint.Engine != "tokenizer" || first.Fingerprint.EngineVersion != "v1" {
		t.Fatalf("tokenizer JSON entry = %+v", first)
	}
	if len(first.Backends) != 2 || first.Backends[0].Name != "tokenizer" || first.Backends[1].Status != "declined" || len(first.Metrics) == 0 {
		t.Fatalf("tokenizer JSON backends/metrics = %+v", first)
	}
}

func TestTokenizerMixedCSVRejected(t *testing.T) {
	c := loadTokenizerFixture(t)
	c.Quality = loadFixtures(t).Quality
	_, err := Render(c, RenderOptions{Format: FormatCSV})
	if err == nil || !strings.Contains(err.Error(), "one baseline kind") || !strings.Contains(err.Error(), "tokenizer") {
		t.Fatalf("mixed tokenizer CSV error = %v", err)
	}
	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	for _, heading := range []string{"## Quality baselines", "## Tokenizer benchmarks"} {
		if !strings.Contains(string(md), heading) {
			t.Errorf("mixed render missing %q:\n%s", heading, md)
		}
	}
}
