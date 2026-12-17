package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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
	var out bytes.Buffer
	err := runEval(args, &out)
	if err == nil {
		return 0, out.String(), ""
	}
	var ee *evalExitError
	if !errors.As(err, &ee) {
		t.Fatalf("runEval returned unexpected error type %T: %v", err, err)
	}
	return ee.code, out.String(), ee.msg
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
	baselinePath := filepath.Join(baselineDir, "cli_suite.served.json")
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
	baselinePath := filepath.Join(baselineDir, "cli_suite.served.json")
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

	code, _, msg := invokeEval(t, "--suite", suitePath)
	if code != 2 || !strings.Contains(msg, "--model is required") {
		t.Fatalf("missing model: %d %q", code, msg)
	}
	code, _, msg = invokeEval(t, "--suite", suitePath, "--model", "m", "--http", "http://127.0.0.1:1", "--backend", "llama")
	if code != 2 || !strings.Contains(msg, "cannot be used with --http") {
		t.Fatalf("http+backend: %d %q", code, msg)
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
	cases := []struct {
		arg   string
		suite string
		n     int
		want  string
	}{
		{"/tmp/base.json", "text", 1, "/tmp/base.json"},
		{"/tmp/dir", "text", 1, "/tmp/dir/text.qwen2.5-0.5b.json"},
		{"/tmp/dir/", "text", 1, "/tmp/dir/text.qwen2.5-0.5b.json"},
		{"/tmp/dir", "text", 2, "/tmp/dir/text.qwen2.5-0.5b.json"},
	}
	for _, tc := range cases {
		got, err := baselineTarget(tc.arg, tc.suite, "qwen2.5-0.5b", tc.n)
		if err != nil || got != tc.want {
			t.Errorf("baselineTarget(%q, %q, %d) = %q, %v; want %q", tc.arg, tc.suite, tc.n, got, err, tc.want)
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

func TestEngineKeyIsolatesAdaptersAndProjectors(t *testing.T) {
	base := eval.ModelRef{Name: "m", Path: "/models/m.gguf"}
	k1 := engineKey(base, "cpu", "", "auto", 2048)
	if k1 != engineKey(base, "cpu", "", "auto", 2048) {
		t.Fatal("identical refs produced different keys")
	}
	withAdapter := base
	withAdapter.AdapterName = "astro"
	withAdapter.AdapterPath = "/adapters/astro.gguf"
	withAdapter.AdapterSHA256 = "abc"
	if k1 == engineKey(withAdapter, "cpu", "", "auto", 2048) {
		t.Fatal("adapter ref shared a key with the base model")
	}
	withProjector := base
	withProjector.ProjectorPath = "/models/mmproj.gguf"
	if k1 == engineKey(withProjector, "cpu", "", "auto", 2048) {
		t.Fatal("projector ref shared a key with the base model")
	}
	if k1 == engineKey(base, "llama", "/lib", "auto", 2048) {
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
