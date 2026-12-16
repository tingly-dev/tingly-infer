package parity

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/contracts"
)

// fakeEngine is a deterministic in-memory engine. bias shifts logits and
// therefore greedy tokens; text marks chat and media answers so a deliberate
// perturbation is caught at every stage the harness compares.
type fakeEngine struct {
	name           string
	bias           int
	text           string
	open           error
	ignoreAdapters bool
	toolArguments  string
	emptyMedia     bool
}

func (e fakeEngine) Name() string { return e.name }
func (e fakeEngine) Open(o Options) (Model, error) {
	if e.open != nil {
		return nil, e.open
	}
	return &fakeModel{engine: e, opts: o}, nil
}

type fakeModel struct {
	engine fakeEngine
	opts   Options
}

func (m *fakeModel) Info() ModelInfo {
	return ModelInfo{Backend: m.engine.name, VocabSize: 16, Context: 64,
		Embeddings: m.opts.Embeddings, Media: true, Adapters: len(m.opts.Adapters) > 0}
}

func (m *fakeModel) Chat(_ context.Context, messages []contracts.Message, opt contracts.ChatOptions, _ func(string) error) (contracts.Result, error) {
	last := ""
	if len(messages) > 0 {
		last = messages[len(messages)-1].Content
	}
	res := contracts.Result{Text: m.engine.text + last, PromptTokens: len(last), CompletionTokens: 3, FinishReason: "stop"}
	if len(opt.Tools) > 0 {
		var call contracts.ToolCall
		call.ID, call.Type = "call", "function"
		call.Function.Name, call.Function.Arguments = opt.Tools[0].Function.Name, m.engine.toolArguments
		res.ToolCalls = append(res.ToolCalls, call)
		res.Text, res.FinishReason = "", "tool_calls"
	}
	return res, nil
}

func (m *fakeModel) Tokenize(text string, addBOS, _ bool) ([]int, error) {
	var ids []int
	if addBOS {
		ids = append(ids, 1)
	}
	for i := 0; i < len(text); i++ {
		ids = append(ids, int(text[i])%13+2)
	}
	return ids, nil
}

func (m *fakeModel) Detokenize(ids []int) (string, error) {
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = fmt.Sprint(id)
	}
	return strings.Join(parts, ","), nil
}

func (m *fakeModel) IsEOG(int) bool { return false }

func (m *fakeModel) NewSession() (Session, error) { return &fakeSession{model: m}, nil }

func (m *fakeModel) Embed(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, text := range texts {
		vec := make([]float32, 4)
		for j := range vec {
			vec[j] = float32(len(text)+j) + float32(m.engine.bias)/10
		}
		out[i] = vec
	}
	return out, nil
}

func (m *fakeModel) Answer(_ context.Context, prompt string, files []string, _ int) (string, error) {
	if len(files) == 0 {
		return "", errors.New("no media")
	}
	if m.engine.emptyMedia {
		return "", nil
	}
	return m.engine.text + prompt + ":" + strings.Join(files, ","), nil
}

func (m *fakeModel) Close() error { return nil }

func (m *fakeModel) shift() int {
	shift := m.engine.bias
	if m.engine.ignoreAdapters {
		return shift
	}
	for _, a := range m.opts.Adapters {
		if a.Scale > 0 {
			shift += 5
		}
	}
	return shift
}

type fakeSession struct {
	model  *fakeModel
	pos    int
	logits []float32
	on     bool
}

func (s *fakeSession) Prefill(tokens []int) error {
	s.pos += len(tokens)
	s.on = true
	return s.capture()
}

func (s *fakeSession) Decode(int) error {
	s.pos++
	if !s.on {
		return errors.New("decode before prefill")
	}
	return s.capture()
}

func (s *fakeSession) capture() error {
	s.logits = make([]float32, 16)
	s.logits[(s.pos+s.model.shift())%8+2] = 10
	// A small side lobe makes numeric differences visible without changing
	// the argmax unless the perturbation is large.
	s.logits[15] = float32(s.model.engine.bias) / 100
	return nil
}

func (s *fakeSession) Logits() ([]float32, error) {
	if len(s.logits) == 0 {
		return nil, errors.New("no logits")
	}
	return s.logits, nil
}

func (s *fakeSession) Truncate(n int) error {
	if n < 0 || n > s.pos {
		return fmt.Errorf("truncate %d outside [0,%d]", n, s.pos)
	}
	s.pos = n
	return s.capture()
}

func (s *fakeSession) Clear() error {
	s.pos = 0
	s.logits = nil
	s.on = false
	return nil
}

func (s *fakeSession) Position() int { return s.pos }
func (s *fakeSession) Close() error  { return nil }

func testSuite(t *testing.T) *Suite {
	t.Helper()
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.gguf")
	adapterPath := filepath.Join(dir, "adapter.gguf")
	imagePath := filepath.Join(dir, "image.png")
	projectorPath := filepath.Join(dir, "projector.gguf")
	for _, p := range []string{modelPath, adapterPath, imagePath, projectorPath} {
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return &Suite{
		Schema:    SuiteSchema,
		Engines:   EnginePair{A: "a", B: "b"},
		Tolerance: DefaultTolerance(),
		Models: map[string]ModelSpec{
			"m": {Path: modelPath, Projector: projectorPath, Context: 64},
		},
		Cases: []Case{
			{Name: "chat", Model: "m", Kind: "chat", Messages: []Message{{Role: "user", Content: "hi"}}, MaxTokens: 4},
			{Name: "completion", Model: "m", Kind: "completion", Prompt: "hello", MaxTokens: 4},
			{Name: "prefix", Model: "m", Kind: "prefix", Prompt: "abcdef", ReusePrefix: "abc", MaxTokens: 4},
			{Name: "embed", Model: "m", Kind: "embed", Texts: []string{"x", "yy"}},
			{Name: "media", Model: "m", Kind: "media", Prompt: "{{media}}", Media: []string{imagePath}, MaxTokens: 4},
			{Name: "adapter", Model: "m", Kind: "completion", Prompt: "hello", MaxTokens: 4,
				Adapters: []Adapter{{Path: adapterPath, Scale: 1}}, VerifyScaleZero: true, RequireEffect: true},
		},
		Dir: dir,
	}
}

func run(t *testing.T, suite *Suite, a, b Engine) Report {
	t.Helper()
	var table bytes.Buffer
	runner := Runner{Engines: map[string]Engine{"a": a, "b": b}, Table: &table}
	report, err := runner.Run(context.Background(), suite)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(table.String()) == "" {
		t.Fatal("table is empty")
	}
	return report
}

func TestIdenticalEnginesPass(t *testing.T) {
	suite := testSuite(t)
	report := run(t, suite, fakeEngine{name: "a"}, fakeEngine{name: "a"})
	if !report.OK() || report.Failed != 0 {
		t.Fatalf("expected all pass, got %+v", report)
	}
	if report.Passed != len(suite.Cases) {
		t.Fatalf("passed=%d want %d", report.Passed, len(suite.Cases))
	}
}

func TestEmptyMediaAnswerFails(t *testing.T) {
	suite := testSuite(t)
	report := run(t, suite, fakeEngine{name: "a", emptyMedia: true}, fakeEngine{name: "b", emptyMedia: true})
	var media *CaseReport
	for i := range report.Cases {
		if report.Cases[i].Name == "media" {
			media = &report.Cases[i]
		}
	}
	if media == nil || media.Status != "fail" || media.FirstDivergence == nil || media.FirstDivergence.Stage != "answer" {
		t.Fatalf("empty media answer was not a failure: %+v", media)
	}
}

func TestDeliberatePerturbationIsDetected(t *testing.T) {
	suite := testSuite(t)
	report := run(t, suite, fakeEngine{name: "a"}, fakeEngine{name: "b", bias: 1})
	if report.OK() {
		t.Fatal("perturbed engine was not detected")
	}
	found := false
	for _, c := range report.Cases {
		if c.Name == "completion" {
			if c.Status != "fail" || c.FirstDivergence == nil {
				t.Fatalf("completion case did not fail: %+v", c)
			}
			if c.FirstDivergence.Stage != "logits" && c.FirstDivergence.Stage != "tokens" {
				t.Fatalf("unexpected first divergence: %+v", c.FirstDivergence)
			}
			found = true
		}
	}
	if !found {
		t.Fatal("completion case missing from report")
	}
}

func TestTextPerturbationIsDetected(t *testing.T) {
	suite := testSuite(t)
	report := run(t, suite, fakeEngine{name: "a", text: "A"}, fakeEngine{name: "b", text: "B"})
	var chat *CaseReport
	for i := range report.Cases {
		if report.Cases[i].Name == "chat" {
			chat = &report.Cases[i]
		}
	}
	if chat == nil || chat.Status != "fail" || chat.FirstDivergence == nil || chat.FirstDivergence.Stage != "text" {
		t.Fatalf("chat text divergence not reported: %+v", chat)
	}
}

func TestToolCallDivergenceIsDetected(t *testing.T) {
	suite := testSuite(t)
	suite.Cases = []Case{{
		Name: "tools", Model: "m", Kind: "chat", MaxTokens: 4,
		Messages: []Message{{Role: "user", Content: "hi"}},
		Tools:    []Tool{testTool("get_weather")},
	}}
	report := run(t, suite,
		fakeEngine{name: "a", toolArguments: `{"city":"Paris"}`},
		fakeEngine{name: "b", toolArguments: `{"city":"Lyon"}`})
	if report.Failed != 1 || report.Cases[0].FirstDivergence == nil || report.Cases[0].FirstDivergence.Stage != "tool_calls" {
		t.Fatalf("tool call divergence not reported: %+v", report.Cases[0])
	}
}

func testTool(name string) Tool {
	var t Tool
	t.Type = "function"
	t.Function.Name = name
	return t
}

func TestMissingModelSkips(t *testing.T) {
	suite := testSuite(t)
	suite.Models["m"] = ModelSpec{Path: filepath.Join(suite.Dir, "missing.gguf")}
	report := run(t, suite, fakeEngine{name: "a"}, fakeEngine{name: "a"})
	if report.Skipped != len(suite.Cases) || report.Failed != 0 {
		t.Fatalf("expected all skipped, got %+v", report)
	}
	if !strings.Contains(report.Cases[0].Reason, "file not found") {
		t.Fatalf("unclear skip reason %q", report.Cases[0].Reason)
	}
}

func TestUnsupportedEngineSkips(t *testing.T) {
	suite := testSuite(t)
	report := run(t, suite, fakeEngine{name: "a", open: fmt.Errorf("%w: no library", ErrUnsupported)}, fakeEngine{name: "a"})
	if report.Skipped != len(suite.Cases) || report.Failed != 0 {
		t.Fatalf("expected all skipped, got %+v", report)
	}
}

// A required case that stops running (for example because the engine now
// reports the surface unsupported) must fail the gate instead of skipping.
func TestRequiredCaseSkipFails(t *testing.T) {
	suite := testSuite(t)
	suite.Required = []string{suite.Cases[0].Name}
	report := run(t, suite, fakeEngine{name: "a", open: fmt.Errorf("%w: no library", ErrUnsupported)}, fakeEngine{name: "a"})
	if report.Failed != 1 || report.Skipped != len(suite.Cases)-1 {
		t.Fatalf("expected one failure and the rest skipped, got %+v", report)
	}
	if report.Cases[0].Status != "fail" || !strings.Contains(report.Cases[0].Reason, "required case skipped") {
		t.Fatalf("required skip was not reported as a failure: %+v", report.Cases[0])
	}
}

func TestAdapterEffectIsChecked(t *testing.T) {
	suite := testSuite(t)
	suite.Engines = EnginePair{A: "a", B: "a"}
	// A model that ignores adapters passes A-vs-B but must fail the effect check.
	report := run(t, suite, fakeEngine{name: "a", ignoreAdapters: true},
		fakeEngine{name: "a", ignoreAdapters: true})
	var adapter *CaseReport
	for i := range report.Cases {
		if report.Cases[i].Name == "adapter" {
			adapter = &report.Cases[i]
		}
	}
	if adapter == nil || adapter.Status != "fail" || adapter.FirstDivergence.Stage != "adapter_effect" {
		t.Fatalf("adapter effect not checked: %+v", adapter)
	}
}

func TestParseRejectsUnknownFields(t *testing.T) {
	_, err := Parse(strings.NewReader(`schema: tingly-infer/parity-v1
engines: {a: x, b: y}
models: {m: {path: /tmp/m.gguf}}
cases:
  - {name: c, model: m, kind: completion, prompt: hi, max_tokens: 1, surprise: true}
`))
	if err == nil || !strings.Contains(err.Error(), "field surprise") {
		t.Fatalf("expected unknown field error, got %v", err)
	}
}

func TestParseRejectsBadMaxTokens(t *testing.T) {
	_, err := Parse(strings.NewReader(`schema: tingly-infer/parity-v1
engines: {a: x, b: y}
models: {m: {path: /tmp/m.gguf}}
cases:
  - {name: c, model: m, kind: completion, prompt: hi, max_tokens: 0}
`))
	if err == nil {
		t.Fatal("expected max_tokens validation error")
	}
}

func TestParseRejectsUnknownRequiredCase(t *testing.T) {
	_, err := Parse(strings.NewReader(`schema: tingly-infer/parity-v1
engines: {a: x, b: y}
models: {m: {path: /tmp/m.gguf}}
cases:
  - {name: c, model: m, kind: completion, prompt: hi, max_tokens: 1}
required: [missing]
`))
	if err == nil || !strings.Contains(err.Error(), "not in the suite") {
		t.Fatalf("expected required-case validation error, got %v", err)
	}
}

func TestExpandMissingVariable(t *testing.T) {
	s := &Suite{}
	_, reason := s.resolve("${PARITY_TEST_UNSET_VARIABLE}/model.gguf")
	if !strings.Contains(reason, "PARITY_TEST_UNSET_VARIABLE") {
		t.Fatalf("unexpected reason %q", reason)
	}
}

func TestCaseToleranceOverlaysSuite(t *testing.T) {
	suite, err := Parse(strings.NewReader(`schema: tingly-infer/parity-v1
engines: {a: x, b: y}
tolerance: {logit_abs: 0.05, logit_rel: 0.04, cosine: 0.9}
models: {m: {path: /tmp/m.gguf}}
cases:
  - name: c
    model: m
    kind: completion
    prompt: hi
    max_tokens: 1
    tolerance: {cosine: 0.5}
`))
	if err != nil {
		t.Fatal(err)
	}
	tol := suite.Cases[0].Tolerance.overlay(suite.Tolerance)
	if tol.LogitAbs != 0.05 || tol.LogitRel != 0.04 || tol.Cosine != 0.5 {
		t.Fatalf("case tolerance overwrote suite values: %+v", tol)
	}
}

func TestParseRejectsNonFiniteTolerance(t *testing.T) {
	_, err := Parse(strings.NewReader(`schema: tingly-infer/parity-v1
engines: {a: x, b: y}
tolerance: {logit_abs: .nan}
models: {m: {path: /tmp/m.gguf}}
cases:
  - {name: c, model: m, kind: completion, prompt: hi, max_tokens: 1}
`))
	if err == nil || !strings.Contains(err.Error(), "finite") {
		t.Fatalf("expected finite tolerance error, got %v", err)
	}
}

func TestParseRejectsMissingMediaMarker(t *testing.T) {
	_, err := Parse(strings.NewReader(`schema: tingly-infer/parity-v1
engines: {a: x, b: y}
models: {m: {path: /tmp/m.gguf}}
cases:
  - {name: c, model: m, kind: media, prompt: "describe", media: [/tmp/x.png], max_tokens: 1}
`))
	if err == nil || !strings.Contains(err.Error(), "{{media}}") {
		t.Fatalf("expected media marker error, got %v", err)
	}
}

func TestEngineNamesStable(t *testing.T) {
	names := EngineNames(map[string]Engine{"z": nil, "a": nil})
	if len(names) != 2 || names[0] != "a" || names[1] != "z" {
		t.Fatalf("unexpected names %v", names)
	}
}
