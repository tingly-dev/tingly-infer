package parity

import (
	"context"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLogitSummaryDetectsDrift(t *testing.T) {
	row := make([]float32, 64)
	for i := range row {
		row[i] = float32(math.Sin(float64(i)))
	}
	summary := summarizeLogits(row)
	if d, _ := compareLogitSummary("logits", row, summary, 1e-6, 1e-6); d != nil {
		t.Fatalf("identical row failed: %v", d)
	}
	// A changed top value must fail the summary comparison.
	changed := append([]float32(nil), row...)
	changed[summary.Top[0].ID] += 0.5
	if d, _ := compareLogitSummary("logits", changed, summary, 1e-6, 1e-6); d == nil {
		t.Fatal("changed top logit passed")
	}
	// A different argmax must be reported at the argmax stage.
	argmaxChanged := append([]float32(nil), row...)
	argmaxChanged[summary.Argmax] = -100
	if d, _ := compareLogitSummary("logits", argmaxChanged, summary, 1e-6, 1e-6); d == nil || !strings.HasSuffix(d.Stage, ".argmax") {
		t.Fatalf("argmax change: %v", d)
	}
}

// baselineSuite builds a one-case suite over an empty local file. The fake
// engine never reads the file, so the content only needs to exist.
func baselineSuite(t *testing.T, path string) *Suite {
	t.Helper()
	return &Suite{
		Schema: SuiteSchema, Engines: EnginePair{A: BaselineName, B: "fake"},
		Tolerance: DefaultTolerance(),
		Models:    map[string]ModelSpec{"m": {Path: path, Context: 64}},
		Cases: []Case{{
			Name: "completion", Model: "m", Kind: "completion",
			Prompt: "hello", MaxTokens: 2,
		}},
	}
}

func baselineRunner(t *testing.T, path string) Runner {
	t.Helper()
	return Runner{
		Engines: map[string]Engine{"fake": fakeEngine{name: "fake"}},
		Table:   io.Discard, Report: io.Discard,
		BaselinePath: path,
	}
}

func TestBaselineWriteThenCompare(t *testing.T) {
	model := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(model, []byte("weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	basePath := filepath.Join(t.TempDir(), "baseline.json")
	suite := baselineSuite(t, model)

	record := baselineRunner(t, basePath)
	record.WriteBaseline = true
	rep, err := record.Run(context.Background(), suite)
	if err != nil {
		t.Fatalf("record: %v", err)
	}
	if rep.Passed != 1 || rep.Failed != 0 {
		t.Fatalf("record report: %+v", rep)
	}
	if _, err := readBaseline(basePath); err != nil {
		t.Fatalf("recorded baseline: %v", err)
	}

	if rep, err = baselineRunner(t, basePath).Run(context.Background(), suite); err != nil {
		t.Fatalf("compare: %v", err)
	}
	if rep.Passed != 1 || rep.Failed != 0 {
		t.Fatalf("identical compare: %+v", rep)
	}

	// A changed logits row must fail the comparison.
	changed := baselineRunner(t, basePath)
	changed.Engines["fake"] = fakeEngine{name: "fake", bias: 1}
	rep, err = changed.Run(context.Background(), suite)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Failed != 1 {
		t.Fatalf("perturbed logits passed: %+v", rep)
	}

	// A different checkpoint digest must be refused before generation.
	if err := os.WriteFile(model, []byte("other weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	rep, err = baselineRunner(t, basePath).Run(context.Background(), suite)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Failed != 1 || len(rep.Cases) == 0 || !strings.Contains(rep.Cases[0].Reason, "model digest") {
		t.Fatalf("digest mismatch: %+v", rep)
	}
}

func TestBaselineMissingRecordFails(t *testing.T) {
	model := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(model, []byte("weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	empty := &Baseline{Schema: BaselineSchema, Cases: map[string]baselineCase{}}
	writeFile := filepath.Join(t.TempDir(), "baseline.json")
	if err := writeBaselineFile(writeFile, empty); err != nil {
		t.Fatal(err)
	}
	// readBaseline rejects an empty case map, so add a record for another
	// case to prove a named case without a record fails.
	empty.Cases["other"] = baselineCase{Kind: "completion"}
	if err := writeBaselineFile(writeFile, empty); err != nil {
		t.Fatal(err)
	}
	rep, err := baselineRunner(t, writeFile).Run(context.Background(), baselineSuite(t, model))
	if err != nil {
		t.Fatal(err)
	}
	if rep.Failed != 1 || !strings.Contains(rep.Cases[0].Reason, "no baseline record") {
		t.Fatalf("missing record: %+v", rep)
	}
}

func TestBaselineRecordWithoutCasesFails(t *testing.T) {
	model := filepath.Join(t.TempDir(), "missing.gguf")
	suite := baselineSuite(t, model)
	runner := baselineRunner(t, filepath.Join(t.TempDir(), "baseline.json"))
	runner.WriteBaseline = true
	rep, err := runner.Run(context.Background(), suite)
	if err == nil || !strings.Contains(err.Error(), "no case produced") {
		t.Fatalf("missing model: err=%v report=%+v", err, rep)
	}
}
