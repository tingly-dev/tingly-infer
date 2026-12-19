package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func evalReportFixture(t *testing.T, name string) string {
	t.Helper()
	return filepath.Join("..", "..", "internal", "evalreport", "testdata", name)
}

func TestRunEvalReportDefaultDiscovery(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "eval", "baselines"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "eval", "perf"), 0o755); err != nil {
		t.Fatal(err)
	}
	copyFile := func(src, dst string) {
		data, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(dst, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	copyFile(evalReportFixture(t, "quality.before.json"), filepath.Join(dir, "eval", "baselines", "demo.model-a.goinfer-cpu-v0.27.0.json"))
	copyFile(evalReportFixture(t, "perf.a.json"), filepath.Join(dir, "eval", "perf", "perf.a.json"))
	t.Chdir(dir)

	var out bytes.Buffer
	if err := runEvalReport(nil, &out); err != nil {
		t.Fatalf("runEvalReport: %v", err)
	}
	text := out.String()
	if !strings.Contains(text, "## Quality baselines") || !strings.Contains(text, "## Performance baselines") {
		t.Fatalf("default output missing sections:\n%s", text)
	}
	if !strings.Contains(text, "eval/baselines/demo.model-a.goinfer-cpu-v0.27.0.json") || !strings.Contains(text, "eval/perf/perf.a.json") {
		t.Fatalf("default output missing discovered paths:\n%s", text)
	}
	if !strings.Contains(text, "v0.27.0") || !strings.Contains(text, "engine version") {
		t.Fatalf("default output missing engine version:\n%s", text)
	}
}

func TestRunEvalReportFlagsFormatsAndOut(t *testing.T) {
	qBefore := evalReportFixture(t, "quality.before.json")
	qAfter := evalReportFixture(t, "quality.after.json")
	pA := evalReportFixture(t, "perf.a.json")
	outFile := filepath.Join(t.TempDir(), "nested", "report.csv")

	args := []string{
		"--files", qBefore + "," + qAfter,
		"--label", "before=" + qBefore,
		"--label", "after=" + qAfter,
		"--format", "csv",
		"--out", outFile,
	}
	var stdout bytes.Buffer
	if err := runEvalReport(args, &stdout); err != nil {
		t.Fatalf("runEvalReport csv: %v", err)
	}
	if stdout.Len() != 0 {
		t.Errorf("--out wrote to stdout too: %q", stdout.String())
	}
	data, err := os.ReadFile(outFile)
	if err != nil {
		t.Fatalf("read --out: %v", err)
	}
	if !strings.Contains(string(data), "label,file,suite,model,") {
		t.Fatalf("csv output missing quality table:\n%s", data)
	}
	// Mixed quality+perf CSV is rejected instead of emitting an invalid file.
	stdout.Reset()
	err = runEvalReport([]string{
		"--files", qBefore, "--files", pA, "--format", "csv",
	}, &stdout)
	var mixedErr *evalReportExitError
	if !errors.As(err, &mixedErr) || mixedErr.code != 1 || !strings.Contains(mixedErr.msg, "one baseline kind") {
		t.Fatalf("mixed CSV err = %v", err)
	}
	// Perf-only CSV remains valid.
	if err := runEvalReport([]string{"--files", pA, "--format", "csv"}, &stdout); err != nil {
		t.Fatalf("perf csv: %v", err)
	}
	if !strings.Contains(stdout.String(), "metric,unit,perf.a") {
		t.Fatalf("perf csv output = %q", stdout.String())
	}

	// JSON via --format json to stdout.
	var buf bytes.Buffer
	if err := runEvalReport([]string{
		"--files", qBefore, "--files", qAfter,
		"--format", "json",
	}, &buf); err != nil {
		t.Fatalf("runEvalReport json: %v", err)
	}
	var doc struct {
		Schema  string `json:"schema"`
		Quality []struct {
			Label string `json:"label"`
		} `json:"quality"`
	}
	if err := json.Unmarshal(buf.Bytes(), &doc); err != nil {
		t.Fatalf("invalid json stdout: %v", err)
	}
	if doc.Schema != "tingly-infer/eval-comparison-v1" || len(doc.Quality) != 2 {
		t.Fatalf("unexpected JSON doc: %+v", doc)
	}

	// --cases switches quality output to case matrices.
	buf.Reset()
	if err := runEvalReport([]string{
		"--files", qBefore + "," + qAfter,
		"--label", "before=" + qBefore + ",never", // comma stays inside explicit spec, so reject below
		"--cases",
	}, &buf); err == nil {
		// The label value contains a comma but "=" makes it a single spec with a
		// pattern that matches nothing; it must be rejected.
		t.Fatal("malformed label spec accepted")
	}
	buf.Reset()
	if err := runEvalReport([]string{
		"--files", qBefore + "," + qAfter,
		"--label", "before=" + qBefore,
		"--label", "after=" + qAfter,
		"--cases",
	}, &buf); err != nil {
		t.Fatalf("runEvalReport cases: %v", err)
	}
	if !strings.Contains(buf.String(), "### Suite: demo") || !strings.Contains(buf.String(), "| delta | fail | - |") {
		t.Fatalf("cases output unexpected:\n%s", buf.String())
	}

	// Positional labels applied in --files discovery order.
	buf.Reset()
	if err := runEvalReport([]string{
		"--files", qBefore + "," + qAfter,
		"--label", "first,second",
	}, &buf); err != nil {
		t.Fatalf("positional labels: %v", err)
	}
	if !strings.Contains(buf.String(), "| first |") || !strings.Contains(buf.String(), "| second |") {
		t.Fatalf("positional labels missing:\n%s", buf.String())
	}
}

func TestRunEvalReportErrors(t *testing.T) {
	qBefore := evalReportFixture(t, "quality.before.json")
	bad := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(bad, []byte(`{"schema":"nope"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	var err error
	var buf bytes.Buffer
	err = runEvalReport([]string{"--format", "xml"}, &buf)
	var exitErr *evalReportExitError
	if !errors.As(err, &exitErr) || exitErr.code != 2 || !strings.Contains(exitErr.msg, "xml") {
		t.Fatalf("bad format = %v", err)
	}

	buf.Reset()
	err = runEvalReport([]string{"stray"}, &buf)
	exitErr = nil
	if !errors.As(err, &exitErr) || exitErr.code != 2 || !strings.Contains(exitErr.msg, "unexpected arguments") {
		t.Fatalf("positional arg = %v", err)
	}

	buf.Reset()
	err = runEvalReport([]string{"--files", bad}, &buf)
	exitErr = nil
	if !errors.As(err, &exitErr) || exitErr.code != 1 || !strings.Contains(exitErr.msg, bad) || !strings.Contains(exitErr.msg, "unknown baseline schema") {
		t.Fatalf("malformed file = %v", err)
	}

	buf.Reset()
	err = runEvalReport([]string{"--files", "no/such/*.json"}, &buf)
	exitErr = nil
	if !errors.As(err, &exitErr) || exitErr.code != 1 || !strings.Contains(exitErr.msg, "no/such/*.json") {
		t.Fatalf("unmatched glob = %v", err)
	}

	buf.Reset()
	err = runEvalReport([]string{"--files", qBefore, "--label", "a,b"}, &buf)
	exitErr = nil
	if !errors.As(err, &exitErr) || exitErr.code != 2 || !strings.Contains(exitErr.msg, "positional labels") {
		t.Fatalf("too many labels = %v", err)
	}

	buf.Reset()
	if err := runEvalReport([]string{"--help"}, &buf); err != nil {
		t.Fatalf("--help = %v", err)
	}
	if !strings.Contains(buf.String(), "usage: tingly-infer eval-report") {
		t.Fatalf("help output = %q", buf.String())
	}
}

func TestRunEvalReportTableFormatAndAutoPiped(t *testing.T) {
	qBefore := evalReportFixture(t, "quality.before.json")
	qAfter := evalReportFixture(t, "quality.after.json")

	var tableBuf bytes.Buffer
	if err := runEvalReport([]string{
		"--files", qBefore + "," + qAfter,
		"--format", "table",
	}, &tableBuf); err != nil {
		t.Fatalf("table format: %v", err)
	}
	if !strings.HasPrefix(tableBuf.String(), "Quality baselines\n====") {
		t.Fatalf("table output = %q", tableBuf.String())
	}

	// Auto falls back to Markdown when output is not a terminal (a pipe or
	// redirected file), so scripts and snapshots stay unchanged.
	var autoBuf bytes.Buffer
	if err := runEvalReport([]string{"--files", qBefore}, &autoBuf); err != nil {
		t.Fatalf("auto format: %v", err)
	}
	if !strings.HasPrefix(autoBuf.String(), "## Quality baselines") {
		t.Fatalf("auto non-terminal output = %q", autoBuf.String())
	}
}

func TestRunEvalReportRefusesToOverwriteInput(t *testing.T) {
	src, err := os.ReadFile(evalReportFixture(t, "quality.before.json"))
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "baseline.json")
	if err := os.WriteFile(p, src, 0o644); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	err = runEvalReport([]string{"--files", p, "--out", p}, &buf)
	var exitErr *evalReportExitError
	if !errors.As(err, &exitErr) || exitErr.code != 2 || !strings.Contains(exitErr.msg, "refusing to overwrite") {
		t.Fatalf("overwrite guard err = %v", err)
	}
	after, rerr := os.ReadFile(p)
	if rerr != nil {
		t.Fatal(rerr)
	}
	if !bytes.Equal(after, src) {
		t.Fatal("input baseline was modified")
	}
}

func TestRunEvalReportFilesPathContainingComma(t *testing.T) {
	dir := t.TempDir()
	src, err := os.ReadFile(evalReportFixture(t, "quality.before.json"))
	if err != nil {
		t.Fatal(err)
	}
	commaPath := filepath.Join(dir, "a,b.json")
	if err := os.WriteFile(commaPath, src, 0o644); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := runEvalReport([]string{"--files", commaPath, "--format", "md"}, &buf); err != nil {
		t.Fatalf("comma path: %v", err)
	}
	if !strings.Contains(buf.String(), "a,b.json") {
		t.Fatalf("comma path missing from output:\n%s", buf.String())
	}

	// Comma-separated lists still work when the whole value is not a path.
	other := filepath.Join(dir, "b.json")
	if err := os.WriteFile(other, src, 0o644); err != nil {
		t.Fatal(err)
	}
	buf.Reset()
	if err := runEvalReport([]string{"--files", commaPath + "," + other, "--format", "md"}, &buf); err != nil {
		t.Fatalf("comma list: %v", err)
	}
	if !strings.Contains(buf.String(), "a,b.json") || !strings.Contains(buf.String(), "b.json") {
		t.Fatalf("comma list missing files:\n%s", buf.String())
	}
}

func TestIsTerminalWriterRejectsNonTTYCharacterDevice(t *testing.T) {
	devNull, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
	if err != nil {
		t.Fatalf("open %s: %v", os.DevNull, err)
	}
	defer devNull.Close()
	if isTerminalWriter(devNull) {
		t.Fatalf("%s was treated as an interactive terminal", os.DevNull)
	}
	if isTerminalWriter(&bytes.Buffer{}) {
		t.Fatal("bytes.Buffer was treated as an interactive terminal")
	}
	f, err := os.CreateTemp(t.TempDir(), "report-*")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if isTerminalWriter(f) {
		t.Fatal("regular file was treated as an interactive terminal")
	}
}

func TestRunEvalReportUnknownFlagWritesNoStdout(t *testing.T) {
	var buf bytes.Buffer
	err := runEvalReport([]string{"--bogus"}, &buf)
	var exitErr *evalReportExitError
	if !errors.As(err, &exitErr) || exitErr.code != 2 || !strings.Contains(exitErr.msg, "bogus") {
		t.Fatalf("unknown flag err = %v", err)
	}
	if buf.Len() != 0 {
		t.Fatalf("unknown flag wrote to stdout: %q", buf.String())
	}
}

func TestRunEvalReportMalformedJSONNamesFile(t *testing.T) {
	bad := filepath.Join(t.TempDir(), "broken.json")
	if err := os.WriteFile(bad, []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	err := runEvalReport([]string{"--files", bad}, &buf)
	var exitErr *evalReportExitError
	if !errors.As(err, &exitErr) || exitErr.code != 1 {
		t.Fatalf("malformed JSON err = %v", err)
	}
	if !strings.Contains(exitErr.msg, bad) || !strings.Contains(exitErr.msg, "invalid JSON") {
		t.Fatalf("message = %q", exitErr.msg)
	}
}
