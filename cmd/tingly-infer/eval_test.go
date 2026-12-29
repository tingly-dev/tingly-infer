package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"sync"
	"testing"

	"github.com/tingly-dev/tingly-infer/internal/eval"
)

type evalFakeServer struct {
	mu     sync.Mutex
	text   string
	models []string
	chats  int
	reject bool
}

func newEvalFakeServer(t *testing.T, models ...string) (*evalFakeServer, *httptest.Server) {
	t.Helper()
	f := &evalFakeServer{text: "Paris", models: models}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		data := make([]map[string]any, len(f.models))
		for i, id := range f.models {
			data[i] = map[string]any{"id": id}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		f.mu.Lock()
		f.chats++
		text := f.text
		reject := f.reject
		f.mu.Unlock()
		if reject {
			w.WriteHeader(400)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": "rejected by test server"}})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"content": text}}},
			"usage":   map[string]any{"prompt_tokens": 3, "completion_tokens": 1},
		})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return f, srv
}

func (f *evalFakeServer) setText(text string) {
	f.mu.Lock()
	f.text = text
	f.mu.Unlock()
}

func (f *evalFakeServer) setReject(reject bool) {
	f.mu.Lock()
	f.reject = reject
	f.mu.Unlock()
}

func invokeEval(t *testing.T, args ...string) (int, string, string) {
	t.Helper()
	code, out, msg, stderr := invokeEvalStderr(t, args...)
	if stderr != "" {
		t.Logf("eval stderr:\n%s", stderr)
	}
	return code, out, msg
}

// invokeEvalStderr runs eval with its stderr captured, so the human table that
// --json - moves to stderr (including the fake server's deliberate FAIL
// lines) is returned instead of printed into the package's test output.
func invokeEvalStderr(t *testing.T, args ...string) (int, string, string, string) {
	t.Helper()
	var out, stderr bytes.Buffer
	old := evalStderr
	evalStderr = &stderr
	defer func() { evalStderr = old }()
	err := runEval(args, &out)
	if err == nil {
		return 0, out.String(), "", stderr.String()
	}
	var ee *evalExitError
	if !errors.As(err, &ee) {
		t.Fatalf("runEval returned unexpected error type %T: %v", err, err)
	}
	return ee.code, out.String(), ee.msg, stderr.String()
}

const evalTestSuite = `
suite: cli_suite
version: 1
models: {catalog: qwen2.5-0.5b}
cases:
  - id: first
    tags: [text, en]
    messages: [{role: user, content: hello}]
    options: {max_tokens: 8}
    checks:
      - {type: contains, name: says Paris, value: Paris}
  - id: second
    tags: [text, en]
    messages: [{role: user, content: greet}]
    options: {max_tokens: 8}
    checks:
      - {type: contains, name: says London, value: London}
`

func writeEvalSuite(t *testing.T, dir, name, src string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestEvalCLIRecordAndCompare(t *testing.T) {
	dir := t.TempDir()
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)
	fake, srv := newEvalFakeServer(t, "served")
	baselineDir := filepath.Join(dir, "baselines")
	reportPath := filepath.Join(dir, "report.json")

	code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL,
		"--record-baseline", baselineDir, "--json", reportPath)
	if code != 0 {
		t.Fatalf("record: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "recorded baseline") || !strings.Contains(out, "1/2") {
		t.Fatalf("record output:\n%s", out)
	}
	baselinePath := filepath.Join(baselineDir, "cli_suite.served.http-unknown.json")
	data, err := os.ReadFile(baselinePath)
	if err != nil {
		t.Fatalf("baseline missing: %v", err)
	}
	var base struct {
		Schema      string `json:"schema"`
		Suite       string `json:"suite"`
		Model       string `json:"model"`
		Fingerprint struct {
			Engine string         `json:"engine"`
			Model  string         `json:"model_sha256"`
			Config map[string]any `json:"config"`
			OS     string         `json:"os"`
		} `json:"fingerprint"`
		Summary struct {
			Passed int `json:"passed"`
			Total  int `json:"total"`
			Tags   map[string]struct {
				Passed int `json:"passed"`
				Total  int `json:"total"`
			} `json:"tags"`
		} `json:"summary"`
	}
	if err := json.Unmarshal(data, &base); err != nil {
		t.Fatal(err)
	}
	if base.Schema != "tingly-infer/eval-baseline-v1" || base.Suite != "cli_suite" || base.Model != "served" {
		t.Fatalf("baseline header: %+v", base)
	}
	if base.Summary.Passed != 1 || base.Summary.Total != 2 || base.Summary.Tags["en"].Passed != 1 {
		t.Fatalf("baseline summary: %+v", base.Summary)
	}
	if base.Fingerprint.Engine != "http" || base.Fingerprint.OS == "" || base.Fingerprint.Config["mode"] != "http" || base.Fingerprint.Config["served_model"] != "served" {
		t.Fatalf("baseline fingerprint: %+v", base.Fingerprint)
	}
	var report map[string]any
	reportData, err := os.ReadFile(reportPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(reportData, &report); err != nil {
		t.Fatal(err)
	}
	if report["schema"] != "tingly-infer/eval-report-v1" {
		t.Fatalf("report schema: %v", report["schema"])
	}

	// Comparing the same run against the recorded baseline passes with no output changes.
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL,
		"--compare", "--baseline-dir", baselineDir, "--json", reportPath)
	if code != 0 {
		t.Fatalf("compare: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "comparison vs") || !strings.Contains(out, "OK") || !strings.Contains(out, "output changes 0") {
		t.Fatalf("compare output:\n%s", out)
	}
	reportData, _ = os.ReadFile(reportPath)
	var compared struct {
		Suites []struct {
			Comparison struct {
				OK            bool `json:"ok"`
				OutputChanges int  `json:"output_changes"`
				PassedCurrent int  `json:"passed_current"`
			} `json:"comparison"`
		} `json:"suites"`
	}
	if err := json.Unmarshal(reportData, &compared); err != nil {
		t.Fatal(err)
	}
	if len(compared.Suites) != 1 || !compared.Suites[0].Comparison.OK || compared.Suites[0].Comparison.OutputChanges != 0 || compared.Suites[0].Comparison.PassedCurrent != 1 {
		t.Fatalf("comparison JSON: %+v", compared)
	}

	// Explicit --baseline file works for a single suite.
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL, "--baseline", baselinePath)
	if code != 0 {
		t.Fatalf("explicit baseline: code %d msg %q out %s", code, msg, out)
	}

	// Output change is reported but is not a threshold breach.
	fake.setText("Paris and London")
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL,
		"--compare", "--baseline-dir", baselineDir)
	if code != 0 {
		t.Fatalf("improvement: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "improved") {
		t.Fatalf("improvement delta missing:\n%s", out)
	}

	// Regression: pass count drops from 1 to 0 and the command exits non-zero.
	fake.setText("nothing matches")
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL,
		"--compare", "--baseline-dir", baselineDir, "--json", reportPath)
	if code != 1 {
		t.Fatalf("regression exit = %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "BREACH") || !strings.Contains(out, "pass count dropped") || !strings.Contains(out, "regressed") {
		t.Fatalf("regression output:\n%s", out)
	}
	reportData, _ = os.ReadFile(reportPath)
	compared = struct {
		Suites []struct {
			Comparison struct {
				OK            bool `json:"ok"`
				OutputChanges int  `json:"output_changes"`
				PassedCurrent int  `json:"passed_current"`
			} `json:"comparison"`
		} `json:"suites"`
	}{}
	if err := json.Unmarshal(reportData, &compared); err != nil {
		t.Fatal(err)
	}
	if compared.Suites[0].Comparison.OK || compared.Suites[0].Comparison.PassedCurrent != 0 {
		t.Fatalf("regression JSON: %+v", compared)
	}

	// Fingerprint mismatch and missing fingerprint warn but never block.
	modified := strings.Replace(string(data), `"engine": "http"`, `"engine": "llama"`, 1)
	if modified == string(data) {
		t.Fatal("did not modify baseline fingerprint")
	}
	modPath := filepath.Join(dir, "modified.json")
	if err := os.WriteFile(modPath, []byte(modified), 0o644); err != nil {
		t.Fatal(err)
	}
	fake.setText("Paris")
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL, "--baseline", modPath)
	if code != 0 {
		t.Fatalf("fingerprint mismatch should not block: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "warning:") || !strings.Contains(out, "fingerprint engine mismatch") || !strings.Contains(out, "OK") {
		t.Fatalf("fingerprint warning output:\n%s", out)
	}
	// Actually "Paris" also makes second fail, first pass: pass count 1 == baseline 1, so OK.
}

func TestEvalCLIMissingFingerprintWarnsNotBlocks(t *testing.T) {
	dir := t.TempDir()
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)
	_, srv := newEvalFakeServer(t, "served")
	baselineDir := filepath.Join(dir, "baselines")
	if code, _, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL, "--record-baseline", baselineDir); code != 0 {
		t.Fatalf("record: %d %s", code, msg)
	}
	baselinePath := filepath.Join(baselineDir, "cli_suite.served.http-unknown.json")
	raw, err := os.ReadFile(baselinePath)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	delete(doc, "fingerprint")
	stripped, _ := json.Marshal(doc)
	if err := os.WriteFile(baselinePath, stripped, 0o644); err != nil {
		t.Fatal(err)
	}
	code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL, "--compare", "--baseline-dir", baselineDir)
	if code != 0 {
		t.Fatalf("missing fingerprint should warn, not fail: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "warning:") || !strings.Contains(out, "no fingerprint") {
		t.Fatalf("missing fingerprint warnings:\n%s", out)
	}
}

func TestEvalCLIPlainRunExitCodes(t *testing.T) {
	dir := t.TempDir()
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)
	fake, srv := newEvalFakeServer(t, "served")
	// 1 of 2 passes: plain runs exit non-zero on any case failure.
	code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL)
	if code != 1 {
		t.Fatalf("plain failing run exit = %d msg %q out %s", code, msg, out)
	}
	fake.setText("Paris London")
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL)
	if code != 0 {
		t.Fatalf("plain passing run exit = %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "2/2") || !strings.Contains(out, "100.0%") {
		t.Fatalf("table output:\n%s", out)
	}
}

func TestEvalCLIHTTPErrorResponse(t *testing.T) {
	dir := t.TempDir()
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)
	fake, srv := newEvalFakeServer(t, "served")
	fake.setReject(true)
	code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL)
	if code != 1 {
		t.Fatalf("server rejection exit = %d msg %q", code, msg)
	}
	if !strings.Contains(out, "rejected by test server") {
		t.Fatalf("error detail missing:\n%s", out)
	}
}

func TestEvalCLIRecordBaselineSingleRunnableSuiteWithSkipped(t *testing.T) {
	dir := t.TempDir()
	writeEvalSuite(t, dir, "runnable.yaml", evalTestSuite)
	writeEvalSuite(t, dir, "skipped.yaml", `
suite: lora_skip
version: 1
model_hint:
  catalog: qwen2.5-0.5b
  env: TINGLY_QWEN
  adapter_env: TINGLY_EVAL_CLI_LORA
  adapter: astro
cases:
  - id: base
    tags: [lora]
    messages: [{role: user, content: hi}]
    checks:
      - {type: contains, name: hi, value: hi}
`)
	t.Setenv("TINGLY_EVAL_CLI_LORA", "")
	t.Setenv("TINGLY_LORA", "")
	_, srv := newEvalFakeServer(t, "served")
	baselinePath := filepath.Join(dir, "recorded.json")
	code, out, msg := invokeEval(t, "--suite", "all", "--suite-dir", dir, "--model", "served",
		"--http", srv.URL, "--record-baseline", baselinePath)
	if code != 0 {
		t.Fatalf("record with skipped suite: code %d msg %q out %s", code, msg, out)
	}
	info, err := os.Stat(baselinePath)
	if err != nil {
		t.Fatalf("baseline file missing: %v\noutput:\n%s", err, out)
	}
	if !info.Mode().IsRegular() {
		t.Fatalf("single runnable suite baseline path is not a regular file: mode %v", info.Mode())
	}
	raw, err := os.ReadFile(baselinePath)
	if err != nil {
		t.Fatal(err)
	}
	var base struct {
		Schema string `json:"schema"`
		Suite  string `json:"suite"`
	}
	if err := json.Unmarshal(raw, &base); err != nil {
		t.Fatalf("baseline is not JSON: %v", err)
	}
	if base.Schema != "tingly-infer/eval-baseline-v1" || base.Suite != "cli_suite" {
		t.Fatalf("baseline header: %+v", base)
	}
	if !strings.Contains(out, "recorded baseline") || !strings.Contains(out, "skipped baseline for lora_skip") {
		t.Fatalf("record output:\n%s", out)
	}
	// Explicit --baseline with the same single-runnable-plus-skipped selection
	// must also be accepted and compare only the runnable suite.
	code, out, msg = invokeEval(t, "--suite", "all", "--suite-dir", dir, "--model", "served",
		"--http", srv.URL, "--baseline", baselinePath)
	if code != 0 {
		t.Fatalf("compare with skipped suite: code %d msg %q out %s", code, msg, out)
	}
}

func TestEvalCLISkippedAdapterSuite(t *testing.T) {
	dir := t.TempDir()
	src := `
suite: lora_skip
version: 1
model_hint:
  catalog: qwen2.5-0.5b
  env: TINGLY_QWEN
  adapter_env: TINGLY_EVAL_CLI_LORA
  adapter: astro
cases:
  - id: base
    tags: [lora]
    messages: [{role: user, content: hi}]
    checks:
      - {type: contains, name: hi, value: hi}
`
	suitePath := writeEvalSuite(t, dir, "lora_skip.yaml", src)
	t.Setenv("TINGLY_EVAL_CLI_LORA", "")
	t.Setenv("TINGLY_LORA", "")
	reportPath := filepath.Join(dir, "report.json")
	baselinePath := filepath.Join(dir, "baseline.json")
	code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "qwen2.5-0.5b",
		"--record-baseline", baselinePath, "--json", reportPath)
	if code != 0 {
		t.Fatalf("skipped suite exit = %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "skipped") || !strings.Contains(out, "TINGLY_EVAL_CLI_LORA") || !strings.Contains(out, "astro") {
		t.Fatalf("skip output:\n%s", out)
	}
	if _, err := os.Stat(baselinePath); !os.IsNotExist(err) {
		t.Fatalf("skipped suite wrote a baseline: %v", err)
	}
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		t.Fatal(err)
	}
	var rep struct {
		Suites []struct {
			Skipped    bool   `json:"skipped"`
			SkipReason string `json:"skip_reason"`
		} `json:"suites"`
	}
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.Suites) != 1 || !rep.Suites[0].Skipped || !strings.Contains(rep.Suites[0].SkipReason, "TINGLY_EVAL_CLI_LORA") {
		t.Fatalf("skip report: %+v", rep)
	}
	// Comparing a skipped suite is a no-op that succeeds.
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "qwen2.5-0.5b", "--compare", "--baseline-dir", dir)
	if code != 0 {
		t.Fatalf("compare skipped suite exit = %d msg %q out %s", code, msg, out)
	}
}

func TestEvalCLIUsageAndModelErrors(t *testing.T) {
	dir := t.TempDir()
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)

	// Without --model the suite's catalog hint is resolved automatically; with
	// an isolated empty cache and offline mode it reports unavailable (3).
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "no-install"))
	t.Setenv("HF_HUB_CACHE", filepath.Join(dir, "no-cache"))
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	t.Setenv("TINGLY_QWEN", "")
	code, _, msg := invokeEval(t, "--suite", suitePath, "--offline")
	if code != 3 || !strings.Contains(msg, "no suite could run") || !strings.Contains(msg, "qwen2.5-0.5b") {
		t.Fatalf("missing model: %d %q", code, msg)
	}
	code, _, msg = invokeEval(t, "--suite", suitePath, "--model", "m", "--http", "http://127.0.0.1:1", "--engine", "llama")
	if code != 2 || !strings.Contains(msg, "cannot be used with --http") {
		t.Fatalf("http+engine: %d %q", code, msg)
	}
	code, _, msg = invokeEval(t, "--suite", suitePath, "--model", "m", "--compare", "--record-baseline", filepath.Join(dir, "b.json"))
	if code != 2 || !strings.Contains(msg, "cannot be combined") {
		t.Fatalf("record+compare: %d %q", code, msg)
	}
	code, _, msg = invokeEval(t, "--suite", suitePath, "--model", "m", "--count", "0")
	if code != 2 || !strings.Contains(msg, "--count must be 1..100") {
		t.Fatalf("bad count: %d %q", code, msg)
	}
	code, _, msg = invokeEval(t, "--suite", suitePath+","+suitePath, "--model", "m", "--baseline", "x.json")
	if code != 2 {
		t.Fatalf("baseline with multiple suites: %d %q", code, msg)
	}
	code, _, msg = invokeEval(t, "--bogus-flag")
	if code != 2 {
		t.Fatalf("unknown flag: %d %q", code, msg)
	}
	code, _, msg = invokeEval(t, "--suite", suitePath, "--model", "m", "--http", "http://127.0.0.1:1", "--compare")
	if code != 1 {
		t.Fatalf("missing baseline: %d %q", code, msg)
	}

	// Unknown model name maps to exit status 3 (unavailable), not a generic failure.
	code, _, msg = invokeEval(t, "--suite", suitePath, "--model", "no-such-model-xyz")
	if code != 3 || !strings.Contains(msg, "no-such-model-xyz") {
		t.Fatalf("unknown model: %d %q", code, msg)
	}
}

func TestBaselineTarget(t *testing.T) {
	fp := eval.Fingerprint{Engine: "llama", EngineVersion: "b13368"}
	llamaFP := eval.Fingerprint{Engine: "llama", EngineVersion: "b13368"}
	cases := []struct {
		arg   string
		suite string
		fp    eval.Fingerprint
		n     int
		want  string
	}{
		{"/tmp/base.json", "text", fp, 1, "/tmp/base.json"},
		{"/tmp/dir", "text", fp, 1, "/tmp/dir/text.qwen2.5-0.5b.llama-b13368.json"},
		{"/tmp/dir/", "text", fp, 1, "/tmp/dir/text.qwen2.5-0.5b.llama-b13368.json"},
		{"/tmp/dir", "text", llamaFP, 2, "/tmp/dir/text.qwen2.5-0.5b.llama-b13368.json"},
	}
	for _, tc := range cases {
		got, err := baselineTarget(tc.arg, tc.suite, "qwen2.5-0.5b", tc.n, tc.fp)
		if err != nil || got != tc.want {
			t.Errorf("baselineTarget(%q, %q, %q, %d) = %q, %v; want %q", tc.arg, tc.suite, eval.BaselineEngineKey(tc.fp), tc.n, got, err, tc.want)
		}
	}
}

func TestEvalCLIJSONStdoutIsPure(t *testing.T) {
	dir := t.TempDir()
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)
	_, srv := newEvalFakeServer(t, "served")
	code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL,
		"--record-baseline", filepath.Join(dir, "base.json"), "--json", "-")
	if code != 0 {
		t.Fatalf("json stdout: code %d msg %q", code, msg)
	}
	var rep struct {
		Schema string `json:"schema"`
		Suites []any  `json:"suites"`
	}
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("stdout is not pure JSON: %v\n%s", err, out)
	}
	if rep.Schema != "tingly-infer/eval-report-v1" || len(rep.Suites) != 1 {
		t.Fatalf("report: %+v", rep)
	}
}

func TestEvalCLIJSONStdoutDiagnosticsGoToStderr(t *testing.T) {
	dir := t.TempDir()
	// A skipped suite recording a baseline prints a diagnostic note; it must
	// not land on stdout when --json - is the JSON document.
	skipSrc := `
suite: lora_diag
version: 1
model_hint:
  catalog: qwen2.5-0.5b
  env: TINGLY_QWEN
  adapter_env: TINGLY_EVAL_CLI_DIAG_LORA
  adapter: astro
cases:
  - id: base
    tags: [lora]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: hi, value: hi}]
`
	skipPath := writeEvalSuite(t, dir, "lora_diag.yaml", skipSrc)
	t.Setenv("TINGLY_EVAL_CLI_DIAG_LORA", "")
	code, out, msg := invokeEval(t, "--suite", skipPath, "--model", "qwen2.5-0.5b",
		"--record-baseline", filepath.Join(dir, "skipped-bases"), "--json", "-")
	if code != 0 {
		t.Fatalf("skipped record --json -: code %d msg %q out %s", code, msg, out)
	}
	var rep map[string]any
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("skipped-run stdout is not pure JSON: %v\n%s", err, out)
	}

	// The verbose baseline-model note for a compare run goes to stderr too.
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)
	_, srv := newEvalFakeServer(t, "served")
	basePath := filepath.Join(dir, "base.json")
	if code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL,
		"--record-baseline", basePath); code != 0 {
		t.Fatalf("record: code %d msg %q out %s", code, msg, out)
	}
	raw, err := os.ReadFile(basePath)
	if err != nil {
		t.Fatal(err)
	}
	modified := strings.Replace(string(raw), `"model": "served"`, `"model": "old-model"`, 1)
	if modified == string(raw) {
		t.Fatal("did not rewrite baseline model")
	}
	if err := os.WriteFile(basePath, []byte(modified), 0o644); err != nil {
		t.Fatal(err)
	}
	code, out, msg, stderr := invokeEvalStderr(t, "--suite", suitePath, "--model", "served", "--http", srv.URL,
		"--baseline", basePath, "--verbose", "--json", "-")
	if code != 0 {
		t.Fatalf("verbose compare --json -: code %d msg %q out %s", code, msg, out)
	}
	// The table, with the fake server's deliberate miss, is on stderr.
	if !strings.Contains(stderr, "FAIL second") {
		t.Errorf("stderr lacks the table:\n%s", stderr)
	}
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("verbose compare stdout is not pure JSON: %v\n%s", err, out)
	}
}

func catalogTestSuite(name, catalog string) string {
	return fmt.Sprintf(`
suite: %s
version: 1
models: {catalog: %s}
cases:
  - id: hello
    tags: [text]
    messages: [{role: user, content: hello}]
    checks: [{type: contains, name: says Paris, value: Paris}]
`, name, catalog)
}

func TestEvalCLISkipsMismatchedCatalogSuites(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "install"))
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	writeEvalSuite(t, dir, "a_qwen.yaml", catalogTestSuite("qwen_case", "qwen2.5-0.5b"))
	writeEvalSuite(t, dir, "b_vision.yaml", catalogTestSuite("vision_case", "smolvlm-256m"))
	fake, srv := newEvalFakeServer(t, "served")
	reportPath := filepath.Join(dir, "report.json")

	code, out, msg := invokeEval(t, "--suite", "all", "--suite-dir", dir, "--model", "qwen2.5-0.5b",
		"--http", srv.URL, "--json", reportPath)
	if code != 0 {
		t.Fatalf("all with qwen: code %d msg %q out %s", code, msg, out)
	}
	fake.mu.Lock()
	chats := fake.chats
	fake.mu.Unlock()
	if chats != 1 {
		t.Fatalf("mismatched suite ran against the model: %d chat requests", chats)
	}
	if !strings.Contains(out, "skipped") || !strings.Contains(out, "smolvlm-256m") {
		t.Fatalf("skip output:\n%s", out)
	}
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		t.Fatal(err)
	}
	var rep struct {
		Suites []struct {
			Suite      string `json:"suite"`
			Passed     int    `json:"passed"`
			Skipped    bool   `json:"skipped"`
			SkipReason string `json:"skip_reason"`
		} `json:"suites"`
	}
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.Suites) != 2 {
		t.Fatalf("suites: %+v", rep.Suites)
	}
	for _, s := range rep.Suites {
		switch s.Suite {
		case "qwen_case":
			if s.Skipped || s.Passed != 1 {
				t.Errorf("qwen suite: %+v", s)
			}
		case "vision_case":
			if !s.Skipped || s.Passed != 0 || !strings.Contains(s.SkipReason, "smolvlm-256m") || !strings.Contains(s.SkipReason, "qwen2.5-0.5b") {
				t.Errorf("vision suite should skip with a reason: %+v", s)
			}
		default:
			t.Errorf("unexpected suite: %+v", s)
		}
	}

	// Explicitly selecting a suite runs it even when the model belongs to
	// another catalog model: the mismatch skip only applies to --suite all.
	code, out, msg = invokeEval(t, "--suite", filepath.Join(dir, "b_vision.yaml"), "--model", "qwen2.5-0.5b",
		"--http", srv.URL)
	if code != 0 || !strings.Contains(out, "1/1") {
		t.Fatalf("explicit mismatched suite: code %d msg %q out %s", code, msg, out)
	}
	code, out, msg = invokeEval(t, "--suite", filepath.Join(dir, "a_qwen.yaml"), "--model", "qwen3-0.6b",
		"--http", srv.URL)
	if code != 0 || !strings.Contains(out, "1/1") {
		t.Fatalf("explicit qwen suite with another model: code %d msg %q out %s", code, msg, out)
	}
	fake.mu.Lock()
	chats = fake.chats
	fake.mu.Unlock()
	if chats != 3 {
		t.Fatalf("explicit suites should run: %d chat requests", chats)
	}
}

func ggufImageFixture(t *testing.T) []byte {
	t.Helper()
	var b bytes.Buffer
	b.WriteString("GGUF")
	for _, v := range []any{uint32(3), uint64(0), uint64(0)} {
		if err := binary.Write(&b, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	return b.Bytes()
}

func TestEvalCLIUnavailableEngineExits3(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.gguf")
	adapterPath := filepath.Join(dir, "adapter.gguf")
	projPath := filepath.Join(dir, "mmproj.gguf")
	for _, p := range []string{modelPath, adapterPath, projPath} {
		if err := os.WriteFile(p, []byte("weights"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("TINGLY_EVAL_LIB_MODEL", modelPath)
	t.Setenv("TINGLY_EVAL_LIB_ADAPTER", adapterPath)
	t.Setenv("TINGLY_EVAL_LIB_MMPROJ", projPath)

	// LoRA adapter on the default CPU backend with no library: needs llama.
	adapterSuite := writeEvalSuite(t, dir, "adapter.yaml", `
suite: adapter_lib
version: 1
models:
  env: TINGLY_EVAL_LIB_MODEL
  adapter_env: TINGLY_EVAL_LIB_ADAPTER
  adapter: astro
cases:
  - id: base
    tags: [lora]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: hi, value: hi}]
`)
	code, _, msg := invokeEval(t, "--suite", adapterSuite, "--model", modelPath, "--pull=false", "--library", "none")
	if code != 3 || !strings.Contains(msg, "llama.cpp runtime") || !strings.Contains(msg, "--library") {
		t.Fatalf("adapter without library: code %d msg %q", code, msg)
	}

	// A projector hint attached to a direct-path model needs the llama lib.
	projSuite := writeEvalSuite(t, dir, "proj.yaml", `
suite: proj_lib
version: 1
models:
  env: TINGLY_EVAL_LIB_MODEL
  projector_env: TINGLY_EVAL_LIB_MMPROJ
cases:
  - id: base
    tags: [vision]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: hi, value: hi}]
`)
	code, _, msg = invokeEval(t, "--suite", projSuite, "--model", modelPath, "--pull=false", "--library", "none")
	if code != 3 || !strings.Contains(msg, "--library") || !strings.Contains(msg, "llama.cpp") {
		t.Fatalf("projector without library: code %d msg %q", code, msg)
	}

	// A diffusion GGUF passed directly is detected as an image model and
	// asks for the stable-diffusion.cpp library instead of opening a text runtime.
	imagePath := filepath.Join(dir, "sd-turbo.gguf")
	if err := os.WriteFile(imagePath, ggufImageFixture(t), 0o644); err != nil {
		t.Fatal(err)
	}
	imageSuite := writeEvalSuite(t, dir, "image.yaml", `
suite: image_lib
version: 1
models:
  env: TINGLY_EVAL_LIB_IMAGE
cases:
  - id: cube
    tags: [image]
    kind: image
    prompt: a red cube
    width: 64
    height: 64
    steps: 1
    checks: [{type: numeric, name: width, field: width, target: 64, tolerance: 0}]
`)
	code, _, msg = invokeEval(t, "--suite", imageSuite, "--model", imagePath, "--pull=false", "--library", "none")
	if code != 3 || !strings.Contains(msg, "--library") || !strings.Contains(msg, "stable-diffusion.cpp") {
		t.Fatalf("image without library: code %d msg %q", code, msg)
	}

	// A plain text suite also needs llama.cpp now: there is no pure-Go engine.
	chatSuite := writeEvalSuite(t, dir, "chat.yaml", `
suite: chat_lib
version: 1
models:
  env: TINGLY_EVAL_LIB_MODEL
cases:
  - id: base
    tags: [text]
    messages: [{role: user, content: hi}]
    checks: [{type: contains, name: hi, value: hi}]
`)
	code, _, msg = invokeEval(t, "--suite", chatSuite, "--model", modelPath, "--pull=false", "--library", "none")
	if code != 3 || !strings.Contains(msg, "llama.cpp runtime") {
		t.Fatalf("text without library: code %d msg %q", code, msg)
	}
}

func TestResolvedModelNameUsesCatalogIdentity(t *testing.T) {
	pathRef := eval.ModelRef{Name: "model.gguf", Path: "/models/model.gguf"}
	if got := resolvedModelName(pathRef, ""); got != "model.gguf" {
		t.Fatalf("unknown path name = %q", got)
	}
	if got := resolvedModelName(pathRef, "qwen2.5-0.5b"); got != "qwen2.5-0.5b" {
		t.Fatalf("path matching catalog name = %q", got)
	}
	catalogRef := eval.ModelRef{Name: "qwen3-0.6b", Catalog: "qwen3-0.6b"}
	if got := resolvedModelName(catalogRef, "qwen2.5-0.5b"); got != "qwen3-0.6b" {
		t.Fatalf("catalog ref name = %q", got)
	}
}

func TestEngineKeyIsolatesAdaptersAndProjectors(t *testing.T) {
	base := eval.ModelRef{Name: "m", Path: "/models/m.gguf"}
	k1 := engineKey(base, "llama", "", 2048)
	if k1 != engineKey(base, "llama", "", 2048) {
		t.Fatal("identical refs produced different keys")
	}
	withAdapter := base
	withAdapter.AdapterName = "astro"
	withAdapter.AdapterPath = "/adapters/astro.gguf"
	withAdapter.AdapterSHA256 = "abc"
	if k1 == engineKey(withAdapter, "llama", "", 2048) {
		t.Fatal("adapter ref shared a key with the base model")
	}
	withProjector := base
	withProjector.ProjectorPath = "/models/mmproj.gguf"
	if k1 == engineKey(withProjector, "llama", "", 2048) {
		t.Fatal("projector ref shared a key with the base model")
	}
	if k1 == engineKey(base, "llama", "/lib", 2048) {
		t.Fatal("backend/library change shared a key")
	}
}

func TestSelectEvalSuites(t *testing.T) {
	dir := t.TempDir()
	writeEvalSuite(t, dir, "text.yaml", strings.Replace(evalTestSuite, "suite: cli_suite", "suite: text", 1))
	writeEvalSuite(t, dir, "json.yaml", strings.Replace(evalTestSuite, "suite: cli_suite", "suite: json", 1))
	all, err := selectEvalSuites("all", dir)
	if err != nil || len(all) != 2 || all[0].Name != "json" || all[1].Name != "text" {
		t.Fatalf("all: %+v %v", all, err)
	}
	one, err := selectEvalSuites("text", dir)
	if err != nil || len(one) != 1 || one[0].Name != "text" {
		t.Fatalf("by name: %+v %v", one, err)
	}
	both, err := selectEvalSuites("text,json", dir)
	if err != nil || len(both) != 2 {
		t.Fatalf("list: %+v %v", both, err)
	}
	if _, err := selectEvalSuites("text,text", dir); err == nil || !strings.Contains(err.Error(), "twice") {
		t.Fatalf("duplicate: %v", err)
	}
	if _, err := selectEvalSuites("missing", dir); err == nil {
		t.Fatal("missing suite should fail")
	}
}

func TestEvalCLIHTTPIdentityResetBetweenSuites(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "install"))
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	modelPath := filepath.Join(dir, "model.gguf")
	adapterPath := filepath.Join(dir, "adapter.gguf")
	projectorPath := filepath.Join(dir, "mmproj.gguf")
	for _, p := range []string{modelPath, adapterPath, projectorPath} {
		if err := os.WriteFile(p, []byte("weights"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("TINGLY_EVAL_HTTP_MODEL", modelPath)
	t.Setenv("TINGLY_EVAL_HTTP_ADAPTER", adapterPath)
	t.Setenv("TINGLY_EVAL_HTTP_PROJECTOR", projectorPath)
	t.Setenv("TINGLY_EVAL_HTTP_MODEL_UNSET", "")

	resolvedSuite := writeEvalSuite(t, dir, "resolved.yaml", `
suite: resolved_identity
version: 1
models:
  catalog: qwen2.5-0.5b
  env: TINGLY_EVAL_HTTP_MODEL
  adapter_env: TINGLY_EVAL_HTTP_ADAPTER
  adapter: astro
  projector_env: TINGLY_EVAL_HTTP_PROJECTOR
cases:
  - id: hello
    tags: [text]
    messages: [{role: user, content: hello}]
    checks: [{type: contains, name: says Paris, value: Paris}]
`)
	// This suite's catalog model is not installed locally and its env hint is
	// unset, so local resolution misses without an explicit override error.
	// The HTTP worker still serves the model, and this suite must not inherit
	// the previous suite's local identity.
	unresolvedSuite := writeEvalSuite(t, dir, "unresolved.yaml", `
suite: unresolved_identity
version: 1
models:
  catalog: qwen2.5-0.5b
  env: TINGLY_EVAL_HTTP_MODEL_UNSET
cases:
  - id: hello
    tags: [text]
    messages: [{role: user, content: hello}]
    checks: [{type: contains, name: says Paris, value: Paris}]
`)
	_, srv := newEvalFakeServer(t, "served")
	baselineDir := filepath.Join(dir, "baselines")
	code, out, msg := invokeEval(t, "--suite", resolvedSuite+","+unresolvedSuite, "--model", "qwen2.5-0.5b",
		"--http", srv.URL, "--record-baseline", baselineDir)
	if code != 0 {
		t.Fatalf("record baselines: code %d msg %q out %s", code, msg, out)
	}
	// The resolved suite recorded the local digest, projector and adapter.
	resolvedBase, err := eval.LoadBaseline(filepath.Join(baselineDir, "resolved_identity.qwen2.5-0.5b.http-unknown.json"))
	if err != nil {
		t.Fatal(err)
	}
	if resolvedBase.Fingerprint.ModelSHA256 == "" || resolvedBase.Fingerprint.ProjectorSHA256 == "" || resolvedBase.Fingerprint.AdapterSHA256 == "" {
		t.Fatalf("first suite should record local identity: %+v", resolvedBase.Fingerprint)
	}
	// The second suite's resolution misses; it must not inherit the first
	// suite's local identity.
	unresolvedBase, err := eval.LoadBaseline(filepath.Join(baselineDir, "unresolved_identity.served.http-unknown.json"))
	if err != nil {
		t.Fatal(err)
	}
	fp := unresolvedBase.Fingerprint
	if fp.ModelSHA256 != "" || fp.Quant != "" || fp.ProjectorSHA256 != "" || fp.AdapterSHA256 != "" {
		t.Fatalf("failed resolution leaked previous suite identity: %+v", fp)
	}
}

func TestEvalCLIHTTPExplicitOverrideErrorsExit3(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "install"))
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	modelPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(modelPath, []byte("weights"), 0o644); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(dir, "missing.gguf")
	t.Setenv("TINGLY_EVAL_HTTP_BAD_ADAPTER", missing)
	t.Setenv("TINGLY_EVAL_HTTP_BAD_PROJECTOR", missing)
	t.Setenv("TINGLY_EVAL_HTTP_BAD_MODEL", missing)
	t.Setenv("TINGLY_EVAL_HTTP_UNSET_MODEL", "")

	adapterSuite := writeEvalSuite(t, dir, "adapter.yaml", `
suite: http_adapter
version: 1
models:
  adapter_env: TINGLY_EVAL_HTTP_BAD_ADAPTER
  adapter: astro
cases:
  - id: hello
    tags: [text]
    messages: [{role: user, content: hello}]
    checks: [{type: contains, name: says Paris, value: Paris}]
`)
	projectorSuite := writeEvalSuite(t, dir, "projector.yaml", `
suite: http_projector
version: 1
models:
  projector_env: TINGLY_EVAL_HTTP_BAD_PROJECTOR
cases:
  - id: hello
    tags: [text]
    messages: [{role: user, content: hello}]
    checks: [{type: contains, name: says Paris, value: Paris}]
`)
	plainSuite := writeEvalSuite(t, dir, "plain.yaml", evalTestSuite)
	fake, srv := newEvalFakeServer(t, "served")
	cases := []struct {
		name  string
		suite string
		model string
		want  string
	}{
		{"missing adapter override", adapterSuite, modelPath, "TINGLY_EVAL_HTTP_BAD_ADAPTER"},
		{"missing projector override", projectorSuite, modelPath, "TINGLY_EVAL_HTTP_BAD_PROJECTOR"},
		{"unset env: model", plainSuite, "env:TINGLY_EVAL_HTTP_UNSET_MODEL", "TINGLY_EVAL_HTTP_UNSET_MODEL"},
		{"unset bare env model", plainSuite, "TINGLY_EVAL_HTTP_UNSET_MODEL", "TINGLY_EVAL_HTTP_UNSET_MODEL"},
		{"unreadable env: model", plainSuite, "env:TINGLY_EVAL_HTTP_BAD_MODEL", "TINGLY_EVAL_HTTP_BAD_MODEL"},
		{"unreadable bare env model", plainSuite, "TINGLY_EVAL_HTTP_BAD_MODEL", "TINGLY_EVAL_HTTP_BAD_MODEL"},
		{"missing model path", plainSuite, filepath.Join(dir, "typo.gguf"), "typo.gguf"},
		{"missing catalog with adapter override", adapterSuite, "qwen2.5-0.5b", "TINGLY_EVAL_HTTP_BAD_ADAPTER"},
		{"missing catalog with projector override", projectorSuite, "qwen2.5-0.5b", "TINGLY_EVAL_HTTP_BAD_PROJECTOR"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, _, msg := invokeEval(t, "--suite", tc.suite, "--model", tc.model, "--http", srv.URL)
			if code != 3 || !strings.Contains(msg, tc.want) {
				t.Fatalf("code %d msg %q; want exit 3 naming %s", code, msg, tc.want)
			}
		})
	}
	fake.mu.Lock()
	chats := fake.chats
	fake.mu.Unlock()
	if chats != 0 {
		t.Fatalf("override failures ran %d chat requests before exiting", chats)
	}
}

func TestBuildEvalConfigImageKind(t *testing.T) {
	info := eval.EngineInfo{Mode: "in-process", Engine: "sdcpp", ModelID: "sd-turbo", ModelSHA256: strings.Repeat("a", 64)}
	ref := &eval.ModelRef{Image: true}
	cfg := buildEvalConfig(info, 2048, 1, "/opt/sdcpp", ref)
	for _, k := range []string{"backend", "compute_quant", "context", "default_temperature", "default_max_tokens", "library"} {
		if _, ok := cfg[k]; ok {
			t.Errorf("image fingerprint recorded irrelevant field %q: %v", k, cfg)
		}
	}
	if cfg["mode"] != "in-process" || cfg["engine"] != "sdcpp" || cfg["count"] != 1 || cfg["default_seed"] != eval.DefaultSeed {
		t.Fatalf("image config fields: %v", cfg)
	}

	// Text/GGUF runs still record the backend, quantization, context and
	// chat defaults.
	textCfg := buildEvalConfig(eval.EngineInfo{Mode: "in-process", Engine: "llama"}, 2048, 2, "", nil)
	if textCfg["backend"] != "llama" || textCfg["compute_quant"] != "gguf" || textCfg["context"] != 2048 ||
		textCfg["count"] != 2 || textCfg["default_temperature"] != eval.DefaultTemperature || textCfg["default_max_tokens"] != eval.DefaultMaxTokens {
		t.Fatalf("text config fields: %v", textCfg)
	}
	// A GPU runtime records its profile (it offloads layers); cpu stays
	// unrecorded so existing CPU baselines keep an identical config.
	info = eval.EngineInfo{Mode: "in-process", Engine: "llama"}
	if cfg := buildEvalConfig(info, 2048, 1, "lib/b13368/darwin-arm64-metal", nil); cfg["profile"] != "metal" || cfg["library"] != "lib/b13368/darwin-arm64-metal" {
		t.Fatalf("metal config fields: %v", cfg)
	}
	if cfg := buildEvalConfig(info, 2048, 1, "lib/b13368/linux-amd64-cpu", nil); cfg["profile"] != nil {
		t.Fatalf("cpu config records a profile: %v", cfg)
	}

	// The committed image baseline uses exactly the image config fields so
	// comparing a fresh image run does not warn about irrelevant fields.
	base, err := eval.LoadBaseline(filepath.Join(eval.RepoRoot(""), "eval", "baselines", "image.sd-turbo.sdcpp-master-1247-bb5af6a.json"))
	if err != nil {
		t.Fatal(err)
	}
	gotJSON, _ := json.Marshal(base.Fingerprint.Config)
	wantJSON, _ := json.Marshal(cfg)
	if string(gotJSON) != string(wantJSON) {
		t.Fatalf("committed image baseline config = %s, want %s", gotJSON, wantJSON)
	}
}

func TestEvalCLICompareFallbackNote(t *testing.T) {
	dir := t.TempDir()
	suitePath := writeEvalSuite(t, dir, "cli_suite.yaml", evalTestSuite)
	_, srv := newEvalFakeServer(t, "served")
	baselineDir := filepath.Join(dir, "baselines")
	if code, _, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL, "--record-baseline", baselineDir); code != 0 {
		t.Fatalf("record: %d %s", code, msg)
	}
	exactPath := filepath.Join(baselineDir, "cli_suite.served.http-unknown.json")
	raw, err := os.ReadFile(exactPath)
	if err != nil {
		t.Fatal(err)
	}
	// Rename the recorded baseline as if it came from another engine version.
	oldFP := eval.Fingerprint{Engine: "llama", EngineVersion: "b13171"}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	doc["fingerprint"].(map[string]any)["engine"] = oldFP.Engine
	doc["fingerprint"].(map[string]any)["engine_version"] = oldFP.EngineVersion
	oldRaw, _ := json.MarshalIndent(doc, "", "  ")
	oldPath := filepath.Join(baselineDir, "cli_suite.served.llama-b13171.json")
	if err := os.WriteFile(oldPath, append(oldRaw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(exactPath); err != nil {
		t.Fatal(err)
	}

	// No exact engine-version baseline: compare falls back to the only
	// versioned baseline and prints a note naming both versions.
	code, out, msg := invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL, "--compare", "--baseline-dir", baselineDir)
	if code != 0 {
		t.Fatalf("fallback compare: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "note: no baseline for http-unknown") || !strings.Contains(out, oldPath+" (llama-b13171)") {
		t.Fatalf("fallback note missing:\n%s", out)
	}
	if !strings.Contains(out, "fingerprint engine_version mismatch") {
		t.Fatalf("engine_version fingerprint warning missing:\n%s", out)
	}

	// An exact engine-version baseline takes precedence over the fallback.
	if err := os.WriteFile(exactPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	code, out, msg = invokeEval(t, "--suite", suitePath, "--model", "served", "--http", srv.URL, "--compare", "--baseline-dir", baselineDir)
	if code != 0 {
		t.Fatalf("exact compare: code %d msg %q out %s", code, msg, out)
	}
	if strings.Contains(out, "note: no baseline") {
		t.Fatalf("exact baseline should not print fallback note:\n%s", out)
	}
}

// isolateEvalEnv points HOME, the install root and the Hugging Face caches at
// an empty temp tree so auto-resolution tests never touch host assets or the
// network.
func isolateEvalEnv(t *testing.T) {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("HOME", dir)
	t.Setenv("TINGLY_INFER_DIR", filepath.Join(dir, "install"))
	t.Setenv("HF_HUB_CACHE", filepath.Join(dir, "hub-cache"))
	t.Setenv("HF_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	t.Setenv("HF_HUB_OFFLINE", "")
	t.Setenv("TINGLY_QWEN", "")
	t.Setenv("TINGLY_QWEN3", "")
	t.Setenv("TINGLY_EMBED", "")
	t.Setenv("TINGLY_VLM", "")
	t.Setenv("TINGLY_MMPROJ", "")
	t.Setenv("TINGLY_AUDIO", "")
	t.Setenv("TINGLY_AUDIO_MMPROJ", "")
	t.Setenv("TINGLY_LORA", "")
	t.Setenv("TINGLY_SD_MODEL", "")
	t.Setenv("LLAMA_LIB", "")
	t.Setenv("YZMA_LIB", "")
	t.Setenv("INFER_LIB", "")
	t.Setenv("SDCPP_LIB", "")
	t.Setenv("MLX_LIB", "")
}

func evalSuitesDir() string    { return filepath.Join("..", "..", "eval", "suites") }
func evalBaselinesDir() string { return filepath.Join("..", "..", "eval", "baselines") }

func TestEvalCLIUnifiedAutoDryRun(t *testing.T) {
	isolateEvalEnv(t)
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	suiteDir := filepath.Join(repoRoot, "eval", "suites")
	// Run from an empty directory so managed lib/ under the checkout is not
	// discovered; this keeps the "clean host" plan deterministic.
	t.Chdir(t.TempDir())
	code, out, msg := invokeEval(t, "--suite", "all", "--suite-dir", suiteDir, "--dry-run")
	if code != 0 {
		t.Fatalf("dry-run: code %d msg %q out %s", code, msg, out)
	}
	for _, want := range []string{
		"eval plan:",
		"suite text",
		"suite embed",
		"engine=llama",
		"suite image",
		"engine=sdcpp",
		"would fetch pinned",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("dry-run output missing %q:\n%s", want, out)
		}
	}
	// On a clean host the plan names the pinned runtime targets it would install.
	for _, want := range []string{"would install pinned llama.cpp runtime", "would install pinned stable-diffusion.cpp runtime"} {
		if !strings.Contains(out, want) {
			t.Errorf("dry-run output missing %q:\n%s", want, out)
		}
	}

	// ENGINE=llama skips the sdcpp suite with an explicit reason.
	code, out, msg = invokeEval(t, "--suite", "all", "--suite-dir", suiteDir, "--engine", "llama", "--dry-run")
	if code != 0 {
		t.Fatalf("dry-run llama: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "ENGINE=llama") || !strings.Contains(out, "sdcpp") {
		t.Fatalf("llama plan should explain skipped suites:\n%s", out)
	}
}

func TestEvalCLIUnifiedPerfDryRun(t *testing.T) {
	isolateEvalEnv(t)
	code, out, msg := invokeEval(t, "--suite", "perf", "--engine", "llama", "--dry-run")
	if code != 0 {
		t.Fatalf("perf dry-run: code %d msg %q out %s", code, msg, out)
	}
	for _, want := range []string{"perf  engine=llama", "-engine llama", "-name qwen2.5-0.5b", "-model "} {
		if !strings.Contains(out, want) {
			t.Errorf("perf dry-run missing %q:\n%s", want, out)
		}
	}
	// PERF=1 alongside quality suites plans both.
	code, out, msg = invokeEval(t, "--suite", "smoke", "--suite-dir", evalSuitesDir(), "--perf", "--engine", "llama", "--dry-run")
	if code != 0 {
		t.Fatalf("eval+perf dry-run: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "suite smoke") || !strings.Contains(out, "perf  engine=llama") {
		t.Fatalf("combined plan:\n%s", out)
	}
}

// TestEvalCLIUnifiedMLXUnavailable checks that --engine mlx without a usable
// runtime or model exits 3 (unavailable) with a reason. Off macOS arm64 the
// reason is the platform; on macOS arm64 the isolated, offline HF cache holds
// no MLX model, so the reason is the missing (or unverified) runtime or the
// missing model.
func TestEvalCLIUnifiedMLXUnavailable(t *testing.T) {
	isolateEvalEnv(t)
	t.Setenv("MLX_LIB", "")
	code, _, msg := invokeEval(t, "--engine", "mlx", "--suite", "none", "--dry-run", "--pull=false")
	if code != 3 {
		t.Fatalf("mlx unavailable: code %d msg %q", code, msg)
	}
	host := goruntime.GOOS + "/" + goruntime.GOARCH
	if host != "darwin/arm64" {
		if !strings.Contains(msg, "macOS arm64") {
			t.Fatalf("mlx on %s: msg %q", host, msg)
		}
		return
	}
	// Which MLX piece is missing depends on whether this checkout ran
	// `task mlx:fetch`; either way the reason names MLX.
	if !strings.Contains(msg, "MLX") {
		t.Fatalf("mlx on darwin/arm64 with an empty offline cache: msg %q", msg)
	}
}

func TestEvalCLIUnifiedOfflineAllSkipsUnavailable(t *testing.T) {
	isolateEvalEnv(t)
	code, out, msg := invokeEval(t, "--suite", "all", "--suite-dir", evalSuitesDir(), "--offline", "--pull=false")
	if code != 3 {
		t.Fatalf("offline all: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, "skipped") || !strings.Contains(out, "qwen2.5-0.5b") {
		t.Fatalf("offline all output:\n%s", out)
	}
	if !strings.Contains(msg, "no suite could run") {
		t.Fatalf("offline all msg = %q", msg)
	}
}

func TestEvalCLIReportFlag(t *testing.T) {
	isolateEvalEnv(t)
	basePath := filepath.Join("..", "..", "eval", "baselines", "embed.bge-small.llama-b13368.json")
	code, out, msg := invokeEval(t, "--suite", "none", "--report", "json", "--report-files", basePath)
	if code != 0 {
		t.Fatalf("report: code %d msg %q out %s", code, msg, out)
	}
	if !strings.Contains(out, `"schema": "tingly-infer/eval-comparison-v1"`) {
		t.Fatalf("report output:\n%s", out)
	}
	if _, err := os.Stat(basePath); err != nil {
		t.Fatalf("committed baseline missing: %v", err)
	}
}
