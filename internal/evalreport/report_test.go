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

func fixtureFiles() []LabeledFile {
	return []LabeledFile{
		{Label: "before", Path: "testdata/quality.before.json"},
		{Label: "after", Path: "testdata/quality.after.json"},
		{Label: "perf-a", Path: "testdata/perf.a.json"},
		{Label: "perf-b", Path: "testdata/perf.b.json"},
	}
}

func loadFixtures(t *testing.T) Collection {
	t.Helper()
	c, err := Load(fixtureFiles())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	return c
}

func checkGolden(t *testing.T, name string, got []byte) {
	t.Helper()
	if os.Getenv("UPDATE_GOLDEN") == "1" {
		if err := os.WriteFile(filepath.Join("testdata", "golden", name), got, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(filepath.Join("testdata", "golden", name))
	if err != nil {
		t.Fatalf("read golden %s: %v", name, err)
	}
	if !bytes.Equal(got, want) {
		t.Errorf("output does not match testdata/golden/%s\ngot:\n%s\nwant:\n%s", name, got, want)
	}
}

func TestSnapshotQualitySummaryMarkdown(t *testing.T) {
	c, err := Load([]LabeledFile{
		{Label: "after", Path: "testdata/quality.after.json"},
		{Label: "before", Path: "testdata/quality.before.json"},
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "quality-summary.md", got)
}

func TestSnapshotQualitySummaryCSV(t *testing.T) {
	c := loadFixtures(t)
	c.Perf = nil
	got, err := Render(c, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "quality-summary.csv", got)
}

func TestSnapshotQualityCasesMarkdown(t *testing.T) {
	c := loadFixtures(t)
	c.Perf = nil
	got, err := Render(c, RenderOptions{Format: FormatMarkdown, Cases: true})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "quality-cases.md", got)
}

func TestSnapshotQualityCasesCSV(t *testing.T) {
	c := loadFixtures(t)
	c.Perf = nil
	got, err := Render(c, RenderOptions{Format: FormatCSV, Cases: true})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "quality-cases.csv", got)
}

func TestSnapshotPerfMarkdown(t *testing.T) {
	c := loadFixtures(t)
	c.Quality = nil
	got, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "perf.md", got)
}

func TestSnapshotPerfCSV(t *testing.T) {
	c := loadFixtures(t)
	c.Quality = nil
	got, err := Render(c, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "perf.csv", got)
}

func TestSnapshotCombinedJSON(t *testing.T) {
	c := loadFixtures(t)
	got, err := Render(c, RenderOptions{Format: FormatJSON})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "combined.json", got)
}

func TestSnapshotQualityTable(t *testing.T) {
	c, err := Load([]LabeledFile{
		{Label: "after", Path: "testdata/quality.after.json"},
		{Label: "before", Path: "testdata/quality.before.json"},
	})
	if err != nil {
		t.Fatal(err)
	}
	c.Perf = nil
	got, err := Render(c, RenderOptions{Format: FormatTable})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "quality-table.txt", got)
}

func TestSnapshotQualityCasesTable(t *testing.T) {
	c := loadFixtures(t)
	c.Perf = nil
	got, err := Render(c, RenderOptions{Format: FormatTable, Cases: true})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "quality-cases-table.txt", got)
}

func TestSnapshotPerfTable(t *testing.T) {
	c := loadFixtures(t)
	c.Quality = nil
	got, err := Render(c, RenderOptions{Format: FormatTable})
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "perf-table.txt", got)
}

func TestQualityTableFieldsAndSortedTags(t *testing.T) {
	c := loadFixtures(t)
	c.Perf = nil
	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	text := string(md)
	afterLine := lineContaining(t, text, "| after |")
	for _, want := range []string{
		"testdata/quality.after.json", "demo", "model-a", "linux/amd64", "Example CPU, 8 cores, 16.0 GiB, gpu=none",
		"llama", "b13171", "Q4_K_M", "4096", "1/3", "33.3%", "1/2", "en=1/3; math=0/1",
	} {
		if !strings.Contains(afterLine, want) {
			t.Errorf("quality row missing %q:\n%s", want, afterLine)
		}
	}
	// Tags are sorted alphabetically (en before math).
	if strings.Index(afterLine, "en=1/3") > strings.Index(afterLine, "math=0/1") {
		t.Errorf("tags are not sorted in row: %s", afterLine)
	}
}

func lineContaining(t *testing.T, text, needle string) string {
	t.Helper()
	for _, line := range strings.Split(text, "\n") {
		if strings.Contains(line, needle) {
			return line
		}
	}
	t.Fatalf("no line containing %q in:\n%s", needle, text)
	return ""
}

func TestCaseMatrixUnionAndMissingMarkers(t *testing.T) {
	c := loadFixtures(t)
	c.Perf = nil
	md, err := Render(c, RenderOptions{Format: FormatMarkdown, Cases: true})
	if err != nil {
		t.Fatal(err)
	}
	text := string(md)
	if !strings.Contains(text, "| case | after | before |") {
		t.Fatalf("case matrix header missing:\n%s", text)
	}
	checks := map[string]string{
		"| alpha | pass | pass |": "common pass case",
		"| beta | fail | fail |":  "common fail case",
		"| delta | fail | - |":    "case only in after",
		"| gamma | - | pass |":    "case only in before",
	}
	for want, desc := range checks {
		if !strings.Contains(text, want) {
			t.Errorf("missing %s row %q in:\n%s", desc, want, text)
		}
	}

	// The CSV case matrix is a single valid CSV document with the same union.
	csvData, err := Render(c, RenderOptions{Format: FormatCSV, Cases: true})
	if err != nil {
		t.Fatal(err)
	}
	records, err := csv.NewReader(bytes.NewReader(csvData)).ReadAll()
	if err != nil {
		t.Fatalf("case CSV is not valid: %v", err)
	}
	if len(records) != 5 {
		t.Fatalf("case CSV has %d records, want 5:\n%s", len(records), csvData)
	}
	wantHeader := []string{"suite", "case", "after", "before"}
	for i, h := range wantHeader {
		if records[0][i] != h {
			t.Errorf("header[%d] = %q, want %q", i, records[0][i], h)
		}
	}
	// Rows are sorted by suite then case: alpha, beta, delta, gamma.
	wantRows := [][]string{
		{"demo", "alpha", "pass", "pass"},
		{"demo", "beta", "fail", "fail"},
		{"demo", "delta", "fail", "-"},
		{"demo", "gamma", "-", "pass"},
	}
	for i, want := range wantRows {
		got := records[i+1]
		if strings.Join(got, ",") != strings.Join(want, ",") {
			t.Errorf("row %d = %v, want %v", i+1, got, want)
		}
	}
}

func TestQualityCasesJSONStructure(t *testing.T) {
	c := loadFixtures(t)
	c.Perf = nil
	data, err := Render(c, RenderOptions{Format: FormatJSON, Cases: true})
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Schema  string `json:"schema"`
		Quality []struct {
			Label  string `json:"label"`
			Passed int    `json:"passed"`
			Total  int    `json:"total"`
		} `json:"quality"`
		Cases []struct {
			Suite     string   `json:"suite"`
			Baselines []string `json:"baselines"`
			Rows      []struct {
				Case   string            `json:"case"`
				Status map[string]string `json:"status"`
			} `json:"rows"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("JSON output invalid: %v\n%s", err, data)
	}
	if doc.Schema != ReportSchema {
		t.Errorf("schema = %q, want %q", doc.Schema, ReportSchema)
	}
	if len(doc.Quality) != 2 || doc.Quality[0].Label != "after" || doc.Quality[1].Label != "before" {
		t.Errorf("quality entries not sorted: %+v", doc.Quality)
	}
	if len(doc.Cases) != 1 || doc.Cases[0].Suite != "demo" {
		t.Fatalf("cases = %+v", doc.Cases)
	}
	if got := strings.Join(doc.Cases[0].Baselines, ","); got != "after,before" {
		t.Errorf("baselines = %s", got)
	}
	sawDelta := false
	for _, r := range doc.Cases[0].Rows {
		if r.Case == "delta" {
			sawDelta = true
			if r.Status["after"] != "fail" || r.Status["before"] != "-" {
				t.Errorf("delta status = %v", r.Status)
			}
		}
	}
	if !sawDelta {
		t.Error("delta case missing from JSON matrix")
	}
}

func TestPerfTableAcrossTwoRuns(t *testing.T) {
	c := loadFixtures(t)
	c.Quality = nil
	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	text := string(md)
	for _, want := range []string{
		"label: perf-a (testdata/perf.a.json)",
		"label: perf-b (testdata/perf.b.json)",
		"engine=llama engine_version=b13368", "engine=llama engine_version=b13171",
		"hardware: Example CPU, 8 cores, 16.0 GiB, gpu=none",
		"loadavg: 1.00/2.00/3.00 -> 1.50/2.00/3.00 shared_host=true",
		"loadavg: 4.00/5.00/6.00 -> 4.50/5.00/6.00 shared_host=true",
		"| metric | unit | perf-a | perf-b |",
		"| cold_start.order_to_ready_ms | s | 3.050 (3.000-3.100) s | 2.745 (2.700-2.790) s |",
		"| ttft.16.ttft_ms | ms | 120.0 (115.0-125.0) ms | 108.0 (103.5-112.5) ms |",
		"| ttft.128.ttft_ms | ms | 700.0 (690.0-710.0) ms | 630.0 (621.0-639.0) ms |",
		"| ttft.1024.ttft_ms | s | 5.900 (5.800-6.000) s | 5.310 (5.220-5.400) s |",
		"| decode.tokens_per_second | tok/s | 50.00 (49.00-51.00) tok/s | 45.00 (44.10-45.90) tok/s |",
		"| concurrency.2.ttft_degradation_percent | % | 85.70% | 77.13% |",
		"| cache_hit.same_prompt.ttft_reduction_percent | % | 97.00% | 97.00% |",
		"| stability.errors | count | 0 | 0 |",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("perf markdown missing %q:\n%s", want, text)
		}
	}
}

func TestPerfTableUnionMarksMissingMetric(t *testing.T) {
	dir := t.TempDir()
	a := "testdata/perf.a.json"
	b := "testdata/perf.b.json"
	raw, err := os.ReadFile(b)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	dims := doc["dimensions"].(map[string]any)
	dims["memory"] = map[string]any{"rss_mib": nil}
	// Remove the memory block entirely so perf-b lacks memory metrics.
	delete(dims, "memory")
	// Remove stability as well to keep the fixture valid for ParseReport.
	modPath := filepath.Join(dir, "perf-b-mod.json")
	out, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(modPath, out, 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := Load([]LabeledFile{{Label: "a", Path: a}, {Label: "b", Path: modPath}})
	if err != nil {
		t.Fatal(err)
	}
	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	line := lineContaining(t, string(md), "| memory.rss_mib |")
	if !strings.HasSuffix(strings.TrimSpace(line), "| - |") {
		t.Errorf("missing metric cell not marked '-': %s", line)
	}
}

func TestRenderCSVValidWithQuoting(t *testing.T) {
	c := loadFixtures(t)
	c.Quality = nil
	data, err := Render(c, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatal(err)
	}
	records, err := csv.NewReader(bytes.NewReader(data)).ReadAll()
	if err != nil {
		t.Fatalf("perf CSV invalid: %v\n%s", err, data)
	}
	if len(records) < 10 {
		t.Fatalf("perf CSV too short: %d rows", len(records))
	}
	if got := strings.Join(records[0], ","); got != "metric,unit,perf-a,perf-b" {
		t.Errorf("perf CSV header = %q", got)
	}
	for _, r := range records {
		if len(r) != 4 {
			t.Fatalf("row has %d columns, want 4: %v", len(r), r)
		}
	}
}

func TestMixedKindsSplitIntoSections(t *testing.T) {
	c := loadFixtures(t)
	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	text := string(md)
	q := strings.Index(text, "## Quality baselines")
	p := strings.Index(text, "## Performance baselines")
	if q < 0 || p < 0 || q > p {
		t.Fatalf("expected quality then performance sections:\n%s", text)
	}
	if strings.Count(text, "## Quality baselines") != 1 || strings.Count(text, "## Performance baselines") != 1 {
		t.Errorf("sections duplicated:\n%s", text)
	}

	// CSV cannot represent two differently-shaped tables in one valid
	// document, so mixed kinds are rejected with guidance.
	if _, err := Render(c, RenderOptions{Format: FormatCSV}); err == nil {
		t.Fatal("mixed-kind CSV was accepted")
	} else if !strings.Contains(err.Error(), "one baseline kind") || !strings.Contains(err.Error(), "--format md/json") {
		t.Fatalf("mixed-kind CSV error = %v", err)
	}

	// Each kind alone remains a single valid CSV with a header row.
	qOnly := c
	qOnly.Perf = nil
	qCSV, err := Render(qOnly, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatalf("quality CSV: %v", err)
	}
	if recs, err := csv.NewReader(bytes.NewReader(qCSV)).ReadAll(); err != nil || len(recs) < 2 || !strings.HasPrefix(recs[0][0], "label") {
		t.Fatalf("quality CSV invalid: %v\n%s", err, qCSV)
	}
	pOnly := c
	pOnly.Quality = nil
	pCSV, err := Render(pOnly, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatalf("perf CSV: %v", err)
	}
	if recs, err := csv.NewReader(bytes.NewReader(pCSV)).ReadAll(); err != nil || len(recs) < 2 || !strings.HasPrefix(recs[0][0], "metric") {
		t.Fatalf("perf CSV invalid: %v\n%s", err, pCSV)
	}
}

func TestDeterministicOrderIndependentOfInputOrder(t *testing.T) {
	files := fixtureFiles()
	// Reverse the input order.
	rev := make([]LabeledFile, len(files))
	for i := range files {
		rev[len(files)-1-i] = files[i]
	}
	c1, err := Load(files)
	if err != nil {
		t.Fatal(err)
	}
	c2, err := Load(rev)
	if err != nil {
		t.Fatal(err)
	}
	for _, format := range []string{FormatMarkdown, FormatJSON} {
		a, err := Render(c1, RenderOptions{Format: format})
		if err != nil {
			t.Fatal(err)
		}
		b, err := Render(c2, RenderOptions{Format: format})
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a, b) {
			t.Errorf("format %s output depends on input order", format)
		}
	}
	for _, dropPerf := range []bool{true, false} {
		x, y := c1, c2
		if dropPerf {
			x.Perf = nil
			y.Perf = nil
		} else {
			x.Quality = nil
			y.Quality = nil
		}
		a, err := Render(x, RenderOptions{Format: FormatCSV})
		if err != nil {
			t.Fatal(err)
		}
		b, err := Render(y, RenderOptions{Format: FormatCSV})
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a, b) {
			t.Errorf("CSV output depends on input order (dropPerf=%t)", dropPerf)
		}
	}
}

func TestDuplicateLabelsGetUniqueColumns(t *testing.T) {
	c, err := Load([]LabeledFile{
		{Label: "run", Path: "testdata/quality.before.json"},
		{Label: "run", Path: "testdata/quality.after.json"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if c.Quality[0].Column != "run" || c.Quality[1].Column != "run#2" {
		t.Fatalf("columns = %q, %q", c.Quality[0].Column, c.Quality[1].Column)
	}
	md, err := Render(c, RenderOptions{Format: FormatMarkdown})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(md), "| run#2 |") {
		t.Errorf("quality markdown does not show disambiguated label:\n%s", md)
	}
	csvData, err := Render(c, RenderOptions{Format: FormatCSV})
	if err != nil {
		t.Fatal(err)
	}
	recs, err := csv.NewReader(bytes.NewReader(csvData)).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(recs) != 3 || recs[1][0] != "run" || recs[2][0] != "run#2" {
		t.Errorf("quality CSV labels = %v", recs)
	}
}

func TestDuplicatePerfLabelsUseDisambiguatedColumnInMetadata(t *testing.T) {
	c, err := Load([]LabeledFile{
		{Label: "run", Path: "testdata/perf.a.json"},
		{Label: "run", Path: "testdata/perf.b.json"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if c.Perf[0].Column != "run" || c.Perf[1].Column != "run#2" {
		t.Fatalf("perf columns = %q, %q", c.Perf[0].Column, c.Perf[1].Column)
	}
	for _, format := range []string{FormatMarkdown, FormatTable, FormatCSV} {
		out, err := Render(c, RenderOptions{Format: format})
		if err != nil {
			t.Fatalf("%s render: %v", format, err)
		}
		text := string(out)
		if !strings.Contains(text, "run#2") {
			t.Errorf("%s output does not show disambiguated perf label:\n%s", format, text)
		}
		if format != FormatCSV && !strings.Contains(text, "label: run#2 (testdata/perf.b.json)") {
			t.Errorf("%s perf metadata does not use column label:\n%s", format, text)
		}
	}
}

func TestColumnNameCollisionWithExistingSuffixLabel(t *testing.T) {
	// "run", "run" and an existing "run#2" must all receive distinct columns.
	c, err := Load([]LabeledFile{
		{Label: "run#2", Path: "testdata/quality.before.json"},
		{Label: "run", Path: "testdata/quality.before.json"},
		{Label: "run", Path: "testdata/quality.after.json"},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Sorted order is "run", "run", "run#2": the third must skip run#2.
	got := []string{c.Quality[0].Column, c.Quality[1].Column, c.Quality[2].Column}
	want := []string{"run", "run#2", "run#2#2"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("columns = %v, want %v", got, want)
		}
	}
}

func TestExpandGlobsLiteralsAndErrors(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"a.json", "b.json"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	sub := filepath.Join(dir, "sub")
	if err := os.Mkdir(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "c.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}

	got, err := Expand([]string{filepath.Join(dir, "*.json"), filepath.Join(sub, "*.json")}, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 {
		t.Fatalf("Expand glob = %v, want 3 files", got)
	}
	// Duplicates are removed.
	got, err = Expand([]string{filepath.Join(dir, "a.json"), filepath.Join(dir, "*.json")}, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("Expand duplicate = %v, want 2 files", got)
	}
	// The same file spelled relatively and absolutely is also deduplicated.
	aAbs := filepath.Join(dir, "a.json")
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	relA, err := filepath.Rel(origWD, aAbs)
	if err != nil {
		t.Fatal(err)
	}
	if relA != aAbs {
		got, err = Expand([]string{aAbs, relA}, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 1 {
			t.Fatalf("Expand abs+rel duplicate = %v, want 1 file", got)
		}
	}
	// Missing literal fails naming the path.
	if _, err := Expand([]string{filepath.Join(dir, "missing.json")}, true); err == nil || !strings.Contains(err.Error(), "missing.json") {
		t.Fatalf("missing literal error = %v", err)
	}
	// Unmatched explicit glob fails.
	if _, err := Expand([]string{filepath.Join(dir, "*.yaml")}, true); err == nil || !strings.Contains(err.Error(), "*.yaml") {
		t.Fatalf("unmatched glob error = %v", err)
	}
	// Default/optional expansion skips unmatched patterns.
	got, err = Expand([]string{filepath.Join(dir, "*.yaml"), filepath.Join(dir, "*.json")}, false)
	if err != nil || len(got) != 2 {
		t.Fatalf("optional Expand = %v, %v", got, err)
	}
	// A directory is rejected.
	if _, err := Expand([]string{sub}, true); err == nil || !strings.Contains(err.Error(), "directory") {
		t.Fatalf("directory error = %v", err)
	}
	// Invalid glob pattern is rejected.
	if _, err := Expand([]string{filepath.Join(dir, "[")}, true); err == nil {
		t.Fatal("invalid glob pattern accepted")
	}
}

func TestAssignLabelsExplicitPositionalAndDefault(t *testing.T) {
	dir := t.TempDir()
	one, two, three := filepath.Join(dir, "one.json"), filepath.Join(dir, "two.json"), filepath.Join(dir, "three.json")
	for _, p := range []string{one, two, three} {
		if err := os.WriteFile(p, []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	files := []string{one, two, three}
	got, err := AssignLabels(files, []string{"a=" + one, "c=" + three, "pos"})
	if err != nil {
		t.Fatal(err)
	}
	// "pos" fills the remaining unlabelled file while three is labelled.
	want := []string{"a", "pos", "c"}
	for i, w := range want {
		if got[i].Label != w {
			t.Errorf("file %d label = %q, want %q", i, got[i].Label, w)
		}
	}

	// Plain positional labels are applied in order; the rest use file stems.
	got, err = AssignLabels(files, []string{"first"})
	if err != nil {
		t.Fatal(err)
	}
	want = []string{"first", "two", "three"}
	for i, w := range want {
		if got[i].Label != w {
			t.Errorf("positional file %d label = %q, want %q", i, got[i].Label, w)
		}
	}

	// Too many positional labels.
	if _, err := AssignLabels(files, []string{"a", "b", "c", "d"}); err == nil || !strings.Contains(err.Error(), "positional labels") {
		t.Fatalf("too many labels error = %v", err)
	}

	// Explicit label must match a selected file.
	if _, err := AssignLabels(files[:1], []string{"a=" + three}); err == nil || !strings.Contains(err.Error(), "does not match any selected") {
		t.Fatalf("unselected label error = %v", err)
	}

	// Malformed spec.
	if _, err := AssignLabels(files, []string{"=" + one}); err == nil {
		t.Fatal("empty label name accepted")
	}
}

func TestAssignLabelsWithRealFilesAndGlob(t *testing.T) {
	dir := t.TempDir()
	for _, n := range []string{"one.json", "two.json"} {
		if err := os.WriteFile(filepath.Join(dir, n), []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	files, err := Expand([]string{filepath.Join(dir, "*.json")}, true)
	if err != nil {
		t.Fatal(err)
	}
	got, err := AssignLabels(files, []string{"first=" + filepath.Join(dir, "one.json")})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Label != "first" || got[1].Label != "two" {
		t.Fatalf("labels = %q, %q", got[0].Label, got[1].Label)
	}
}

func TestLoadRejectsMalformedAndUnknownFiles(t *testing.T) {
	dir := t.TempDir()
	cases := []struct {
		name    string
		content string
		wantSub string
	}{
		{"invalid.json", "{not json", "invalid JSON"},
		{"missing-schema.json", `{"suite":"x"}`, "missing schema"},
		{"unknown-schema.json", `{"schema":"tingly-infer/something-v9"}`, "unknown baseline schema"},
		{"bad-perf.json", `{"schema":"tingly-infer/eval-perf-v1"}`, "missing"},
		{"bad-quality.json", `{"schema":"tingly-infer/eval-baseline-v1"}`, "suite"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(dir, tc.name)
			if err := os.WriteFile(p, []byte(tc.content), 0o644); err != nil {
				t.Fatal(err)
			}
			_, err := Load([]LabeledFile{{Label: "x", Path: p}})
			if err == nil {
				t.Fatal("Load accepted malformed file")
			}
			if !strings.Contains(err.Error(), p) {
				t.Errorf("error %q does not name file %q", err, p)
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.wantSub)) {
				t.Errorf("error %q does not mention %q", err, tc.wantSub)
			}
		})
	}
}

func TestDefaultFilesRequiresBaselines(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	if _, err := DefaultFiles(); err == nil || !strings.Contains(err.Error(), "no baseline files") {
		t.Fatalf("DefaultFiles empty error = %v", err)
	}
	for _, d := range []string{filepath.Join("eval", "baselines"), filepath.Join("eval", "perf")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join("eval", "baselines", "q.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join("eval", "perf", "p.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	files, err := DefaultFiles()
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 2 {
		t.Fatalf("DefaultFiles = %v, want 2 files", files)
	}
}

func TestPerfJSONModelFallsBackToID(t *testing.T) {
	c := loadFixtures(t)
	c.Quality = nil
	c.Perf = c.Perf[:1]
	c.Perf[0].Report.Model.Name = ""
	c.Perf[0].Report.Model.ID = "fallback-id"
	data, err := Render(c, RenderOptions{Format: FormatJSON})
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Perf []struct {
			Model string `json:"model"`
		} `json:"perf"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.Perf) != 1 || doc.Perf[0].Model != "fallback-id" {
		t.Fatalf("JSON perf model = %+v", doc.Perf)
	}
}

func TestRenderRejectsUnknownFormat(t *testing.T) {
	c := loadFixtures(t)
	if _, err := Render(c, RenderOptions{Format: "xml"}); err == nil || !strings.Contains(err.Error(), "xml") {
		t.Fatalf("unknown format error = %v", err)
	}
}
