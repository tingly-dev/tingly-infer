package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tingly-dev/tingly-infer/internal/artifact"
)

// fakeHost records every command and answers with canned output.
type fakeHost struct {
	calls   [][]string
	serves  [][]string
	fail    map[string]bool // step log base names that fail
	devices []string        // -list-devices answer
}

func (f *fakeHost) exec(_ context.Context, _ string, _ []string, logPath string, argv []string) (string, int, error) {
	f.calls = append(f.calls, argv)
	id := strings.TrimSuffix(filepath.Base(logPath), ".log")
	if f.fail[id] {
		return "boom line 1\nboom line 2\n", 1, nil
	}
	joined := strings.Join(argv, " ")
	write := func(flag, body string) {
		if i := slices.Index(argv, flag); i >= 0 && i+1 < len(argv) {
			_ = os.MkdirAll(filepath.Dir(argv[i+1]), 0o755)
			_ = os.WriteFile(argv[i+1], []byte(body), 0o644)
		}
	}
	switch {
	case strings.Contains(joined, " test "):
		return goTestJSON("pkg", "TestX", "pass", ""), 0, nil
	case strings.Contains(joined, "setup --model qwen2.5-0.5b --profile auto --dry-run --json"):
		return `{"runtime":{"target":"darwin-arm64-metal","version":"b13368","state":"planned"},"device":{"profile":"metal","detected":true,"summary":"Apple M2 Max"}}`, 0, nil
	case strings.Contains(joined, " eval ") && strings.Contains(joined, "--json"):
		write("--json", `{"suites":[{"suite":"smoke","passed":4,"total":4,"pass_rate":1},{"suite":"thinking","passed":90,"total":96,"pass_rate":0.9375}]}`)
		return "smoke  4/4  100.0%\n", 0, nil
	case strings.Contains(joined, "--perf") || strings.Contains(joined, "--engine mlx"):
		write("--out", `{"dimensions":{"decode":{"decode_tokens_per_second":{"median":123.45}}}}`)
		return "decode 123.4 tok/s\n", 0, nil
	case strings.Contains(joined, "vdevice predict"):
		return "load 4.4s\ndecode              410.1 tok/s (2.439ms/token)\n", 0, nil
	case strings.Contains(joined, "-list-devices"):
		var b strings.Builder
		for _, d := range f.devices {
			b.WriteString(d + "  device  8 GiB\n")
		}
		return b.String(), 0, nil
	}
	return "done\n", 0, nil
}

func (f *fakeHost) serve(_ context.Context, _ *Env, args []string, _ string) (*ServeOutcome, error) {
	f.serves = append(f.serves, args)
	return &ServeOutcome{Key: []string{"chat: hi"}, Placement: "MTL0 600 MiB, offload -2"}, nil
}

func fakeDeps(t *testing.T, goos, goarch, profile string, devices []string, f *fakeHost) (Deps, string) {
	t.Helper()
	root := t.TempDir()
	f.devices = devices
	return Deps{
		GOOS: goos, GOARCH: goarch,
		DetectHost: func() (string, bool, []string) { return profile, true, devices },
		Exec:       f.exec, Serve: f.serve,
		Asset: func(k string) string {
			if k == "MLX_GO_MODELS" {
				return ""
			}
			return "/models/" + k
		},
		Root:     func() (string, error) { return root, nil },
		Commit:   func(string) (string, bool) { return "abc123", false },
		Hostname: func() string { return "studio.local" },
		Now:      func() time.Time { return time.Date(2026, 12, 28, 12, 0, 0, 0, time.UTC) },
		Host:     &artifact.Host{OS: goos, Arch: goarch, CPUModel: "Apple M2 Max", Cores: 12, RAMBytes: 32 << 30},
	}, root
}

// goTestJSON renders one test's `go test -json` events.
func goTestJSON(pkg, test, action, output string) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	_ = enc.Encode(testEvent{Action: "run", Package: pkg, Test: test})
	for _, l := range splitLines(output) {
		_ = enc.Encode(testEvent{Action: "output", Package: pkg, Test: test, Output: l + "\n"})
	}
	_ = enc.Encode(testEvent{Action: action, Package: pkg, Test: test})
	pkgAction := "pass"
	if action == "fail" {
		pkgAction = "fail"
	}
	_ = enc.Encode(testEvent{Action: pkgAction, Package: pkg})
	return b.String()
}

func readReport(t *testing.T, root string, preset ...string) (*Report, string) {
	t.Helper()
	matches, _ := filepath.Glob(filepath.Join(root, "validate-out", "validate-report.studio.local.*.abc123.json"))
	if len(preset) > 0 {
		matches = []string{filepath.Join(root, "validate-out", "validate-report.studio.local."+preset[0]+".abc123.json")}
	}
	if len(matches) != 1 {
		t.Fatalf("reports: %v", matches)
	}
	base := strings.TrimSuffix(matches[0], ".json")
	data, err := os.ReadFile(base + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var r Report
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	md, err := os.ReadFile(base + ".md")
	if err != nil {
		t.Fatal(err)
	}
	return &r, string(md)
}

func step(r *Report, id string) *Step {
	for _, s := range r.Steps {
		if s.ID == id {
			return s
		}
	}
	return nil
}

func TestMacMetalRunWithFakes(t *testing.T) {
	f := &fakeHost{}
	d, root := fakeDeps(t, "darwin", "arm64", "metal", []string{"MTL0"}, f)
	var out bytes.Buffer
	code, err := run(context.Background(), nil, &out, d)
	if err != nil || code != 0 {
		t.Fatalf("code=%d err=%v\n%s", code, err, out.String())
	}
	r, md := readReport(t, root)
	if r.Preset != "mac-metal" || !r.Detected || r.Verdict != StatusPass || r.Header.Commit != "abc123" {
		t.Fatalf("report header: %+v", r)
	}
	for _, id := range []string{"build", "check", "metal-smoke", "live-test", "tb-path", "serve", "eval", "eval-image", "eval-perf", "vdevice-calibrate", "mlx-check", "mlx-test", "eval-mlx", "vdevice-predict"} {
		if s := step(r, id); s == nil || s.Status != StatusPass {
			t.Errorf("step %s: %+v", id, s)
		}
	}
	for _, id := range []string{"multigpu-layer", "multigpu-moe"} {
		if s := step(r, id); s == nil || s.Status != StatusSkip || s.Reason == "" {
			t.Errorf("step %s should skip with a reason: %+v", id, s)
		}
	}
	var sawMetalEval, sawCalibrate, sawMLXFetch, sawBuildProfile bool
	for _, c := range f.calls {
		j := strings.Join(c, " ")
		sawMetalEval = sawMetalEval || strings.Contains(j, "eval --suite "+EvalSuites) && strings.Contains(j, "--engine metal")
		sawCalibrate = sawCalibrate || strings.Contains(j, "vdevice calibrate") && strings.Contains(j, "-scenario mac-m2max-32g") && strings.Contains(j, "-device MTL0")
		sawMLXFetch = sawMLXFetch || strings.Contains(j, "setup --model mlx-qwen2.5-0.5b --no-lib")
		sawBuildProfile = sawBuildProfile || strings.Contains(j, "-X main.deviceProfile=metal")
	}
	if !sawMetalEval || !sawCalibrate || !sawMLXFetch || !sawBuildProfile {
		t.Errorf("metal eval %v, calibrate %v, mlx fetch %v, build profile %v", sawMetalEval, sawCalibrate, sawMLXFetch, sawBuildProfile)
	}
	if len(f.serves) != 1 || !slices.Contains(f.serves[0], "-offload-layers") || !slices.Contains(f.serves[0], "-2") {
		t.Errorf("serve args: %v", f.serves)
	}
	if r.Summary.EvalPassRates["thinking"] != "90/96 (94%)" || r.Summary.TokensPerSec["decode"] != "123.5" || r.Summary.TokensPerSec["mlx"] != "123.5" {
		t.Errorf("summary: %+v", r.Summary)
	}
	for _, want := range []string{"# tingly-infer validation: PASS", "Nothing. Every step", "| metal-smoke | ✅ pass", "smoke 4/4 · thinking 90/96", "MTL0 600 MiB", "Not applicable ("} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown missing %q", want)
		}
	}
}

func TestFailureContinues(t *testing.T) {
	f := &fakeHost{fail: map[string]bool{"check": true}}
	d, root := fakeDeps(t, "linux", "amd64", "cpu", nil, f)
	code, err := run(context.Background(), []string{"--steps", "check,unit,serve"}, &bytes.Buffer{}, d)
	if err != nil || code != 1 {
		t.Fatalf("code=%d err=%v", code, err)
	}
	r, md := readReport(t, root)
	if r.Preset != "linux-cpu" || r.Verdict != StatusFail || len(r.Steps) != 4 || r.Steps[0].ID != "build" {
		t.Fatalf("report: %+v", r)
	}
	if c := step(r, "check"); c.Status != StatusFail || c.ExitCode != 1 || len(c.Tail) == 0 {
		t.Errorf("check: %+v", c)
	}
	if step(r, "unit").Status != StatusPass || step(r, "serve").Status != StatusPass {
		t.Error("steps after a failure did not run")
	}
	if !strings.Contains(md, "### ✗ check") || !strings.Contains(md, "boom line 1") || strings.Index(md, "## Needs attention") > strings.Index(md, "## Results") {
		t.Errorf("markdown does not lead with the failure:\n%s", md)
	}
}

func TestQuickAndMultiGPU(t *testing.T) {
	f := &fakeHost{}
	d, root := fakeDeps(t, "linux", "amd64", "cuda", []string{"CUDA0", "CUDA1"}, f)
	if code, err := run(context.Background(), []string{"--quick", "--fetch=false"}, &bytes.Buffer{}, d); err != nil || code != 0 {
		t.Fatal(code, err)
	}
	r, _ := readReport(t, root)
	if r.Preset != "linux-cuda" {
		t.Fatal(r.Preset)
	}
	for id, want := range map[string]string{"check": "--quick", "eval": "--quick", "live-fetch": "--fetch=false", "mlx-check": "MLX runs on the mac-metal preset only"} {
		if s := step(r, id); s.Status != StatusSkip || s.Reason != want {
			t.Errorf("%s: %+v", id, s)
		}
	}
	var split bool
	for _, a := range f.serves {
		j := strings.Join(a, " ")
		split = split || strings.Contains(j, "-devices CUDA0,CUDA1 -split 1,1 -split-mode tensor")
	}
	if !split || step(r, "multigpu-row").Status != StatusPass {
		t.Errorf("multi-GPU serves: %v", f.serves)
	}
}

func TestSingleGPUSkipsSplits(t *testing.T) {
	f := &fakeHost{}
	d, root := fakeDeps(t, "linux", "amd64", "cuda", []string{"CUDA0"}, f)
	if _, err := run(context.Background(), []string{"--quick", "--steps", "multigpu"}, &bytes.Buffer{}, d); err != nil {
		t.Fatal(err)
	}
	r, _ := readReport(t, root)
	if s := step(r, "multigpu-layer"); s.Status != StatusSkip || !strings.Contains(s.Reason, "found 1") {
		t.Errorf("layer: %+v", s)
	}
	if s := step(r, "multigpu-kv-host"); s.Status != StatusPass {
		t.Errorf("kv-host: %+v", s)
	}
}

func TestDetectPreset(t *testing.T) {
	for _, tc := range []struct{ goos, arch, profile, want string }{
		{"darwin", "arm64", "metal", "mac-metal"},
		{"linux", "amd64", "cpu", "linux-cpu"},
		{"linux", "amd64", "cuda", "linux-cuda"},
		{"linux", "arm64", "amd", "linux-vulkan"},
		{"windows", "amd64", "cuda", "windows-cuda"},
		{"windows", "amd64", "cpu", "windows-cpu"},
		{"darwin", "amd64", "cpu", ""},
	} {
		if p, _ := DetectPreset(tc.goos, tc.arch, tc.profile); p.Name != tc.want {
			t.Errorf("%s/%s/%s = %q, want %q", tc.goos, tc.arch, tc.profile, p.Name, tc.want)
		}
	}
	for _, alias := range []string{"mac", "sim", "vulkan", "linux-cuda"} {
		if _, err := LookupPreset(alias); err != nil {
			t.Error(err)
		}
	}
	if _, err := LookupPreset("nope"); err == nil {
		t.Error("unknown preset accepted")
	}
}

func TestEnvOnlySkipBecomesSkip(t *testing.T) {
	s := &Step{ID: "x"}
	e := &Env{Exec: func(context.Context, string, []string, string, []string) (string, int, error) {
		return goTestJSON("pkg", "TestA", "skip", "=== RUN   TestA\n    a_test.go:1: set TINGLY_QWEN\n--- SKIP: TestA (0.00s)"), 0, nil
	}, LogDir: t.TempDir()}
	e.goTest(context.Background(), s, "./x")
	if s.Status != StatusSkip || !strings.Contains(s.Reason, "set TINGLY_QWEN") {
		t.Fatalf("%+v", s)
	}
}

func TestPlacementSummary(t *testing.T) {
	short, raw := placement([]byte(`{"models":[{"id":"q","placement":{"devices":[{"name":"CUDA0","estimated_mib":572},{"name":"CUDA1","estimated_mib":672}],"host_mib":144,"offload_layers":-1,"split_mode":"tensor","kv_placement":"host"}}]}`))
	if short != "CUDA0 572 MiB + CUDA1 672 MiB, host 144 MiB, offload -1, split tensor, kv_placement host" || raw == "" {
		t.Fatalf("%q %q", short, raw)
	}
	if s, _ := placement([]byte(`{"status":"ok"}`)); s != "none reported (CPU only)" {
		t.Fatal(s)
	}
}

func TestChildEnvDropsOverrides(t *testing.T) {
	env := childEnv([]string{"GOOS=windows", "TINGLY_TEST_ASSETS=env", "HOME=/h", "CGO_ENABLED=1"})
	if !slices.Equal(env, []string{"HOME=/h", "CGO_ENABLED=0"}) {
		t.Fatal(env)
	}
}

func TestScrubLines(t *testing.T) {
	home, _ := os.UserHomeDir()
	e := &Env{Root: "/repo/x"}
	got := e.scrubLines([]string{"lib /repo/x/lib/a", "cache " + home + "/.cache"})
	if got[0] != "lib ./lib/a" || got[1] != "cache ~/.cache" {
		t.Fatal(got)
	}
}

// TestFetchBeforeSkip: a fresh machine has no model until live-fetch runs in
// the same invocation; the serve smoke must still run.
func TestFetchBeforeSkip(t *testing.T) {
	f := &fakeHost{}
	d, root := fakeDeps(t, "linux", "amd64", "cpu", nil, f)
	fetched := false
	exec := d.Exec
	d.Exec = func(ctx context.Context, dir string, env []string, log string, argv []string) (string, int, error) {
		if strings.Contains(strings.Join(argv, " "), "--no-config") {
			fetched = true
		}
		return exec(ctx, dir, env, log, argv)
	}
	d.Asset = func(k string) string {
		if fetched {
			return "/models/" + k
		}
		return ""
	}
	var out bytes.Buffer
	if _, err := run(context.Background(), []string{"--steps", "live-fetch,serve", "--list"}, &out, d); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "unless an earlier step installs it") {
		t.Errorf("--list hides the pending skip:\n%s", out.String())
	}
	if _, err := run(context.Background(), []string{"--steps", "live-fetch,serve"}, &bytes.Buffer{}, d); err != nil {
		t.Fatal(err)
	}
	r, _ := readReport(t, root)
	if s := step(r, "serve"); s.Status != StatusPass {
		t.Fatalf("serve after live-fetch: %+v", s)
	}
}

func TestBuildFailureSkipsBinarySteps(t *testing.T) {
	f := &fakeHost{fail: map[string]bool{"build": true}}
	d, root := fakeDeps(t, "linux", "amd64", "cpu", nil, f)
	if code, _ := run(context.Background(), []string{"--steps", "unit,serve,vdevice-predict"}, &bytes.Buffer{}, d); code != 1 {
		t.Fatal(code)
	}
	r, _ := readReport(t, root)
	if step(r, "unit").Status != StatusPass {
		t.Error("unit tests do not need the binary")
	}
	for _, id := range []string{"serve", "vdevice-predict"} {
		if s := step(r, id); s.Status != StatusSkip || !strings.Contains(s.Reason, "build failed") {
			t.Errorf("%s: %+v", id, s)
		}
	}
}

func TestListDevicesNamesDriveSplits(t *testing.T) {
	f := &fakeHost{}
	d, _ := fakeDeps(t, "linux", "amd64", "cuda", []string{"GPU-A", "GPU-B"}, f)
	exec := d.Exec
	d.Exec = func(ctx context.Context, dir string, env []string, log string, argv []string) (string, int, error) {
		if slices.Contains(argv, "-list-devices") {
			return "CUDA0  NVIDIA RTX 3090  24 GiB\nCUDA1  NVIDIA RTX 4060  8 GiB\n", 0, nil
		}
		return exec(ctx, dir, env, log, argv)
	}
	if _, err := run(context.Background(), []string{"--steps", "list-devices,multigpu-layer"}, &bytes.Buffer{}, d); err != nil {
		t.Fatal(err)
	}
	if len(f.serves) != 1 || !strings.Contains(strings.Join(f.serves[0], " "), "-devices CUDA0,CUDA1") {
		t.Fatalf("serves: %v", f.serves)
	}
}

func TestEvalKnownIssues(t *testing.T) {
	dir := t.TempDir()
	write := func(body string) string {
		p := filepath.Join(dir, "eval.json")
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	fp := `"fingerprint_warnings":["fingerprint go_version mismatch: baseline go1.27.0, current go1.26.12"]`
	knownMisses(t, map[string]string{"json-bool": "a documented miss"}, nil)
	// A known miss that breaches the pass-count gate: known, not a failure.
	s := &Step{Status: StatusFail, ExitCode: 1}
	analyzeEval(write(`{"suites":[
		{"suite":"json","cases":[{"id":"json-bool","status":"fail"},{"id":"a","status":"pass"}],`+fp+`,
		 "comparison":{"ok":false,"breaches":["passed 12 -> 11"],"pass_rate_only":true,"cases":[{"id":"json-bool","delta":"regressed"}]}},
		{"suite":"text","cases":[{"id":"b","status":"pass"}],`+fp+`,"comparison":{"ok":true}}]}`), s)
	if s.Status != StatusKnown || len(s.Excerpt) != 0 {
		t.Fatalf("known miss: %+v", s)
	}
	joined := strings.Join(s.Known, "\n")
	if strings.Count(joined, "go_version mismatch") != 1 || !strings.Contains(joined, "json/json-bool") || !strings.Contains(joined, "another host") {
		t.Errorf("known notes not de-duplicated or incomplete:\n%s", joined)
	}
	// An unknown regression stays a failure with a short excerpt.
	s = &Step{Status: StatusFail, ExitCode: 1}
	analyzeEval(write(`{"suites":[{"suite":"tools","cases":[{"id":"tool-x","status":"fail"}],
		"comparison":{"ok":false,"breaches":["hard checks 20/20 -> 19/20"],"cases":[{"id":"tool-x","delta":"regressed"}]}}]}`), s)
	if s.Status != StatusFail || len(s.Excerpt) != 2 || !strings.Contains(s.Excerpt[0], "tools/tool-x regressed") {
		t.Fatalf("regression: %+v", s)
	}
}

func TestConsoleIsCompact(t *testing.T) {
	f := &fakeHost{fail: map[string]bool{"unit": true}}
	d, _ := fakeDeps(t, "linux", "amd64", "cpu", nil, f)
	exec := d.Exec
	d.Exec = func(ctx context.Context, dir string, env []string, log string, argv []string) (string, int, error) {
		if strings.Contains(log, "unit") {
			var b strings.Builder
			for i := range 200 {
				b.WriteString(goTestJSON("pkg", fmt.Sprintf("TestOK%d", i), "pass", "noise line"))
			}
			b.WriteString(goTestJSON("pkg", "TestBroken", "fail", "=== RUN   TestBroken\n    broken_test.go:7: want 2, got 3\n--- FAIL: TestBroken (0.00s)"))
			return b.String(), 1, nil
		}
		return exec(ctx, dir, env, log, argv)
	}
	var out bytes.Buffer
	code, _ := run(context.Background(), []string{"--quick"}, &out, d)
	text := out.String()
	if code != 1 || strings.Contains(text, "noise line") || !strings.Contains(text, "broken_test.go:7: want 2, got 3") || !strings.Contains(text, "full log:") {
		t.Fatalf("console:\n%s", text)
	}
	if n := len(splitLines(text)); n > 30 {
		t.Errorf("console has %d lines:\n%s", n, text)
	}
	if !strings.Contains(text, "problems:\n  - unit:") || !strings.Contains(text, "report: ") {
		t.Errorf("final summary:\n%s", text)
	}
}

// knownMisses installs fixture entries in KnownCaseMisses and
// KnownCrossHostMisses for one test. The committed lists are empty because the
// eval cases are deterministic; the triage logic must still work for entries.
func knownMisses(t *testing.T, cases, crossHost map[string]string) {
	t.Helper()
	oldCases, oldCross := KnownCaseMisses, KnownCrossHostMisses
	t.Cleanup(func() { KnownCaseMisses, KnownCrossHostMisses = oldCases, oldCross })
	if cases != nil {
		KnownCaseMisses = cases
	}
	if crossHost != nil {
		KnownCrossHostMisses = crossHost
	}
}

func TestEvalBreachNeedsExplanation(t *testing.T) {
	knownMisses(t, map[string]string{"json-bool": "a documented miss"}, nil)
	p := filepath.Join(t.TempDir(), "eval.json")
	// A known miss plus a hard-check breach: the breach is not explained.
	body := `{"suites":[{"suite":"json","cases":[{"id":"json-bool","status":"fail"}],
		"comparison":{"ok":false,"breaches":["hard checks 4/4 -> 3/4"],"cases":[]}}]}`
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	s := &Step{Status: StatusFail, ExitCode: 1}
	analyzeEval(p, s)
	if s.Status != StatusFail {
		t.Fatalf("hard-check breach hidden as %+v", s)
	}
	// Only fingerprint notes and a non-zero exit: not downgraded to known.
	body = `{"suites":[{"suite":"smoke","cases":[{"id":"a","status":"pass"}],"fingerprint_warnings":["fingerprint os mismatch: baseline linux, current darwin"],"comparison":{"ok":true}}]}`
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	s = &Step{Status: StatusFail, ExitCode: 1}
	analyzeEval(p, s)
	if s.Status != StatusFail {
		t.Fatalf("unexplained exit downgraded: %+v", s)
	}
}

func TestGoTestBuildFailureAndCumulativeStatus(t *testing.T) {
	calls := 0
	e := &Env{LogDir: t.TempDir(), Exec: func(context.Context, string, []string, string, []string) (string, int, error) {
		calls++
		if calls == 1 {
			return `{"ImportPath":"x/setup","Action":"build-output","Output":"setup/a.go:3:2: undefined: Foo\n"}
{"ImportPath":"x/setup","Action":"build-fail"}
{"Action":"fail","Package":"x/setup"}
`, 1, nil
		}
		return goTestJSON("pkg", "TestA", "pass", ""), 0, nil
	}}
	s := &Step{ID: "b"}
	e.goTest(context.Background(), s, "./setup")
	e.goTest(context.Background(), s, "./other")
	if s.Status != StatusFail || !strings.Contains(s.Reason, "build or package failure") || !slices.ContainsFunc(s.Excerpt, func(l string) bool { return strings.Contains(l, "undefined: Foo") }) {
		t.Fatalf("build failure: %+v", s)
	}
	calls = 0
	e.Exec = func(context.Context, string, []string, string, []string) (string, int, error) {
		calls++
		if calls == 1 {
			return goTestJSON("pkg", "TestA", "skip", "    a_test.go:1: no model"), 0, nil
		}
		return goTestJSON("pkg", "TestB", "pass", ""), 0, nil
	}
	s = &Step{ID: "c"}
	e.goTest(context.Background(), s, "./a")
	e.goTest(context.Background(), s, "./b")
	if s.Status != StatusPass || s.Reason != "" {
		t.Fatalf("all-skipped then pass: %+v", s)
	}
}

// TestEvalCrossHostTriage: a near-tie case regressing against another host's
// baseline is known, host-pinned skipped checks are listed, and the cross-host
// note from several eval steps folds into one report line.
func TestEvalCrossHostTriage(t *testing.T) {
	knownMisses(t, nil, map[string]string{"off-add-zh": "qwen3-0.6b stops after \"1\" on this host"})
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	note := func(cur string) string {
		return `"fingerprint_warnings":["baseline from a different host/engine (linux/amd64 cpu vs ` + cur + `); output diffs expected, pass rate compared only"]`
	}
	thinking := `{"suites":[{"suite":"thinking","cases":[{"id":"off-add-zh","status":"fail"},{"id":"on-budget-48-add-zh","status":"fail"},{"id":"x","status":"pass"}],` + note("darwin/arm64 metal") + `,
		"comparison":{"ok":false,"breaches":["pass count dropped: baseline 19, current 18"],"pass_rate_only":true,"cases":[{"id":"off-add-zh","delta":"regressed"},{"id":"on-budget-48-add-zh","delta":"same"}]}}]}`
	evalStep := &Step{ID: "eval", Status: StatusFail, ExitCode: 1}
	analyzeEval(write("eval.json", thinking), evalStep)
	if evalStep.Status != StatusKnown {
		t.Fatalf("cross-host near-tie: %+v", evalStep)
	}
	if !strings.Contains(strings.Join(evalStep.Known, "\n"), "thinking/off-add-zh: qwen3-0.6b stops after") {
		t.Fatalf("near-tie not listed as known: %v", evalStep.Known)
	}

	// The same regression against a same-host baseline is a failure.
	same := strings.Replace(strings.Replace(thinking, note("darwin/arm64 metal")+",", "", 1), `"pass_rate_only":true,`, "", 1)
	s := &Step{Status: StatusFail, ExitCode: 1}
	analyzeEval(write("same.json", same), s)
	if s.Status != StatusFail {
		t.Fatalf("same-host regression hidden: %+v", s)
	}

	image := `{"suites":[{"suite":"image","cases":[{"id":"cat","status":"pass","checks":[{"skipped":true,"detail":"runs agree; value recorded on linux-amd64-cpu, not compared on darwin-arm64-cpu"}]},
		{"id":"fox","status":"pass","checks":[{"skipped":true,"detail":"value recorded on linux-amd64-cpu, not compared on darwin-arm64-cpu"}]}],` + note("darwin/arm64 cpu") + `,
		"comparison":{"ok":true,"pass_rate_only":true,"cases":[]}}]}`
	imageStep := &Step{ID: "eval-image", Status: StatusPass}
	analyzeEval(write("image.json", image), imageStep)
	if imageStep.Status != StatusPass || !strings.Contains(strings.Join(imageStep.Known, "\n"), "image: 2 host-pinned check(s) skipped (value recorded on linux-amd64-cpu, not compared on darwin-arm64-cpu)") {
		t.Fatalf("image step: %+v", imageStep)
	}

	r := &Report{Steps: []*Step{evalStep, imageStep}}
	r.finish(time.Now())
	var cross []string
	for _, k := range r.Known {
		if strings.Contains(k, "different host") || strings.Contains(k, "cross-host") || strings.Contains(k, "another host") {
			cross = append(cross, k)
		}
	}
	want := "cross-host baseline (linux/amd64 cpu vs darwin/arm64 metal; linux/amd64 cpu vs darwin/arm64 cpu): output diffs expected, pass rate compared only"
	if len(cross) != 1 || cross[0] != want {
		t.Fatalf("cross-host lines = %q, want one %q", cross, want)
	}
}

// liveTestStep returns the live-test step definition.
func liveTestStep(t *testing.T) StepDef {
	t.Helper()
	for _, d := range Steps() {
		if d.ID == "live-test" {
			return d
		}
	}
	t.Fatal("no live-test step")
	return StepDef{}
}

// TestLiveTestRun: --run narrows the live tests, matching image tests run in
// their own process, and a pattern that matches nothing is an unexpected skip.
func TestLiveTestRun(t *testing.T) {
	var calls [][]string
	list := "TestRealImagePreloadWarmup\nok  \tpkg\t0.1s\n"
	e := &Env{LogDir: t.TempDir(), Run: "TestActivations|TestRealImagePreloadWarmup", Exec: func(_ context.Context, _ string, _ []string, _ string, argv []string) (string, int, error) {
		calls = append(calls, argv)
		if slices.Contains(argv, "-list") {
			return list, 0, nil
		}
		if slices.Contains(argv, "^(TestRealImagePreloadWarmup)$") {
			return goTestJSON("x/runtime", "TestRealImagePreloadWarmup", "pass", ""), 0, nil
		}
		return goTestJSON("x/mlx", "TestActivations", "pass", ""), 0, nil
	}}
	s := &Step{ID: "live-test"}
	liveTestStep(t).Run(context.Background(), e, s)
	if len(calls) != 3 || !slices.Contains(calls[0], "TestActivations|TestRealImagePreloadWarmup") || !slices.Contains(calls[0], "^"+ImageTests) ||
		!slices.Contains(calls[2], "^(TestRealImagePreloadWarmup)$") || s.Status != StatusPass || s.Metrics["tests"] != "2 pass, 0 fail, 0 skip" {
		t.Fatalf("calls %q step %+v", calls, s)
	}

	calls, list = nil, "ok  \tpkg\t0.1s\n"
	e.Run = "TestNoSuch"
	e.Exec = func(_ context.Context, _ string, _ []string, _ string, argv []string) (string, int, error) {
		calls = append(calls, argv)
		if slices.Contains(argv, "-list") {
			return list, 0, nil
		}
		return `{"Action":"pass","Package":"x/mlx"}` + "\n", 0, nil
	}
	s = &Step{ID: "live-test"}
	liveTestStep(t).Run(context.Background(), e, s)
	if len(calls) != 2 || s.Status != StatusSkip || !strings.Contains(s.Reason, "TestNoSuch") {
		t.Fatalf("no match: calls %q step %+v", calls, s)
	}

	// A failed listing must not silently drop the image tests.
	list = "./internal/runtime: build failed\n"
	e.Exec = func(_ context.Context, _ string, _ []string, _ string, argv []string) (string, int, error) {
		if slices.Contains(argv, "-list") {
			return list, 1, nil
		}
		return goTestJSON("x/mlx", "TestActivations", "pass", ""), 0, nil
	}
	s = &Step{ID: "live-test"}
	liveTestStep(t).Run(context.Background(), e, s)
	if s.Status != StatusFail || !strings.Contains(s.Reason, "-list") {
		t.Fatalf("list failure: %+v", s)
	}
}

// TestFailExcerptPerTest: a noisy failed test cannot push another failed
// test's reason out of the excerpt, even across invocations.
func TestFailExcerptPerTest(t *testing.T) {
	var noisy []string
	for i := range 30 {
		noisy = append(noisy, fmt.Sprintf("    lazy_test.go:%d: prompt %d: invalid {}", 100+i, i))
	}
	noisy = append(noisy, "    lazy_test.go:190: lazy grammar produced 3 schema-invalid call(s)")
	calls := 0
	e := &Env{LogDir: t.TempDir(), Exec: func(context.Context, string, []string, string, []string) (string, int, error) {
		calls++
		if calls == 1 {
			return goTestJSON("x/runtime", "TestLazy", "fail", strings.Join(noisy, "\n")), 1, nil
		}
		return goTestJSON("x/runtime", "TestRealImagePreloadWarmup", "fail", "time=1 level=INFO msg=load\n    image_test.go:140: warm-up took 9s, want < 2s"), 1, nil
	}}
	s := &Step{ID: "live-test"}
	e.goTest(context.Background(), s, "./a")
	e.goTest(context.Background(), s, "./b")
	joined := strings.Join(s.Excerpt, "\n")
	for _, want := range []string{"--- FAIL: TestLazy", "lazy_test.go:100", "28 more line(s)", "lazy_test.go:190", "--- FAIL: TestRealImagePreloadWarmup", "warm-up took 9s"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("excerpt lacks %q:\n%s", want, joined)
		}
	}
	if len(s.Excerpt) > 12 {
		t.Fatalf("excerpt too long (%d):\n%s", len(s.Excerpt), joined)
	}
}
