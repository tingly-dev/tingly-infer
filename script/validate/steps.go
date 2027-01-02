package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"
)

// ExecFunc runs argv in dir with env, writing combined output to logPath.
// It returns the output, the exit code (-1 when the command did not start)
// and a start error.
type ExecFunc func(ctx context.Context, dir string, env []string, logPath string, argv []string) (string, int, error)

// ServeFunc starts the server with args, runs the smoke requests and stops
// it again.
type ServeFunc func(ctx context.Context, e *Env, args []string, logPath string) (*ServeOutcome, error)

// ServeOutcome is what the serve smoke observed.
type ServeOutcome struct {
	Key       []string
	Placement string
}

// Env is the shared state of one validation run.
type Env struct {
	Root, Out, LogDir, Bin string
	Preset                 Preset
	GOOS, GOARCH           string
	Devices                []string
	Quick, Fetch           bool
	// Run limits the live-test step to the tests matching this go test
	// -run pattern ("" runs them all).
	Run   string
	Exec  ExecFunc
	Serve ServeFunc
	// Asset resolves a live-test asset variable (testassets.Getenv).
	Asset func(key string) string
	// BaseEnv is the environment for child commands.
	BaseEnv []string
	// artifacts produced by earlier steps (perf report path, ...).
	files       map[string]string
	buildFailed bool
}

// StepDef declares one step.
type StepDef struct {
	ID, Title string
	// Heavy steps are skipped by --quick.
	Heavy bool
	// Fetch steps download and need --fetch.
	Fetch bool
	// NeedsBin marks steps that run the built tingly-infer binary.
	NeedsBin bool
	// Skip returns a reason to skip on this preset or host, or "". It is
	// evaluated right before the step runs.
	Skip func(e *Env) string
	Run  func(ctx context.Context, e *Env, s *Step)
}

// LivePackages are the packages `task live:test` runs.
var LivePackages = []string{".", "./internal/runtime", "./internal/backend/llamacpp", "./llama", "./gguf",
	"./internal/chat", "./internal/grammar", "./internal/sampling", "./internal/gbnf", "./internal/model",
	"./setup", "./whisper", "./sdcpp", "./mlx", "./internal/backend/mlxgo"}

// ImageTests are the in-process stable-diffusion.cpp tests that need a test
// process without llama.cpp's ggml.
const ImageTests = "TestRealImage"

// LiveModels mirrors testassets.LiveFetch.
var LiveModels = []string{"qwen2.5-0.5b", "qwen3-0.6b", "smollm2-135m", "bge-small", "smolvlm-256m"}

// MLXModels are fetched on Apple Silicon.
var MLXModels = []string{"mlx-qwen2.5-0.5b", "mlx-qwen3-0.6b", "mlx-smollm2-135m"}

// EvalSuites is the quality set compared against the committed baselines.
const EvalSuites = "smoke,tools,text,json,thinking"

func (e *Env) target() string { return e.GOOS + "-" + e.GOARCH + "-" + e.Preset.Profile }

func (e *Env) logPath(id string) string { return filepath.Join(e.LogDir, id+".log") }

func (e *Env) file(name string) string { return filepath.Join(e.LogDir, name) }

func (e *Env) qwen() string { return e.Asset("TINGLY_QWEN") }

func needQwen(e *Env) string {
	if e.qwen() == "" {
		return "qwen2.5-0.5b is not installed or in the Hugging Face cache; run `tingly-infer setup --model qwen2.5-0.5b` (or keep --fetch on)"
	}
	return ""
}

func notSimulated(e *Env) string {
	if e.Preset.Simulated {
		return "simulated preset: no native runtime is used"
	}
	return ""
}

func firstReason(fs ...func(*Env) string) func(*Env) string {
	return func(e *Env) string {
		for _, f := range fs {
			if r := f(e); r != "" {
				return r
			}
		}
		return ""
	}
}

var (
	reCheck    = regexp.MustCompile(`^(all:|\s+(PASS|FAIL|SKIP)\s)`)
	reEvalLine = regexp.MustCompile(`(?i)^(suite|smoke|tools|text|json|thinking|image|eval:|.*comparison vs|\s+passed )`)
	reAny      = regexp.MustCompile(`\S`)
)

// Steps is the ordered step table shared by every preset.
func Steps() []StepDef {
	return []StepDef{
		{ID: "build", Title: "Build tingly-infer for the preset profile", Run: runBuild},
		{ID: "check", Title: "Fast checks (script/check all)", Heavy: true, Run: func(ctx context.Context, e *Env, s *Step) {
			e.cmd(ctx, s, []string{"go", "run", "./script/check", "all"}, reCheck, nil)
		}},
		{ID: "setup-detect", NeedsBin: true, Title: "setup --dry-run auto-detection", Run: runSetupDetect},
		{ID: "llama-fetch", Title: "Install the pinned llama.cpp runtime (lib/)", Fetch: true, Skip: notSimulated, Run: func(ctx context.Context, e *Env, s *Step) {
			e.cmd(ctx, s, []string{"go", "run", "./script/llama", e.target()}, reAny, nil)
		}},
		{ID: "live-fetch", NeedsBin: true, Title: "Fetch the live-test models (setup --no-config)", Fetch: true, Skip: notSimulated, Run: runLiveFetch},
		{ID: "llama-check", NeedsBin: true, Title: "Load the llama.cpp runtime (-check-lib)", Skip: notSimulated, Run: func(ctx context.Context, e *Env, s *Step) {
			e.cmd(ctx, s, []string{e.Bin, "-lib", "auto", "-check-lib"}, reAny, nil)
		}},
		{ID: "list-devices", NeedsBin: true, Title: "List llama.cpp devices", Skip: notSimulated, Run: runListDevices},
		{ID: "metal-smoke", Title: "Native Metal smoke (TestAutoMetalPrefix)", Skip: func(e *Env) string {
			if e.Preset.Profile != "metal" {
				return "Metal smoke runs on the mac-metal preset only"
			}
			return ""
		}, Run: func(ctx context.Context, e *Env, s *Step) {
			e.goTest(ctx, s, "-run", "^TestAutoMetalPrefix$", "./internal/runtime")
		}},
		{ID: "live-test", Title: "Live tests on the default HF cache (task live:test)", Skip: notSimulated, Run: func(ctx context.Context, e *Env, s *Step) {
			// The in-process image tests load sd.cpp's ggml next to the
			// llama.cpp one the other tests loaded, which the ggml guard
			// rejects, so they run in their own test process.
			if e.Run == "" {
				e.goTest(ctx, s, append([]string{"-timeout", "60m", "-skip", "^" + ImageTests}, LivePackages...)...)
				e.goTest(ctx, s, "-timeout", "30m", "-run", "^"+ImageTests, "./internal/runtime")
				return
			}
			e.goTest(ctx, s, append([]string{"-timeout", "60m", "-run", e.Run, "-skip", "^" + ImageTests}, LivePackages...)...)
			names, err := e.imageTests(ctx)
			if err != nil {
				s.Status, s.Reason = StatusFail, "listing the image tests for --run failed: "+err.Error()
				return
			}
			if len(names) > 0 {
				e.goTest(ctx, s, "-timeout", "30m", "-run", "^("+strings.Join(names, "|")+")$", "./internal/runtime")
			}
			if c := s.tests; s.Status != StatusFail && c != nil && c.pass+c.fail+c.skip == 0 {
				s.Status, s.Reason = StatusSkip, "no live test matched --run "+e.Run
			}
		}},
		{ID: "unit", Title: "Setup, catalog, placement and device unit tests", Run: func(ctx context.Context, e *Env, s *Step) {
			pkgs := []string{"./setup", "./catalog", "./internal/placement", "./internal/metal", "./internal/testassets"}
			if e.Preset.Simulated {
				pkgs = append(pkgs, "./vdevice", "./internal/backend/sim")
			}
			e.goTest(ctx, s, pkgs...)
		}},
		{ID: "tb-path", Title: "TB path: setup.Plan → Ensure → ModelConfig → Manager → tool call → json_schema", Skip: notSimulated, Run: func(ctx context.Context, e *Env, s *Step) {
			e.goTest(ctx, s, "-run", "^TestTBPathSmokeLive$", ".")
		}},
		{ID: "serve", NeedsBin: true, Title: "Serve smoke: chat, json_object, /healthz placement", Skip: needQwen, Run: func(ctx context.Context, e *Env, s *Step) {
			args := []string{"-model", e.qwen()}
			if e.Preset.Simulated {
				args = append(args, "-vdevice", e.Preset.VDevice, "-lib", "none")
			} else {
				args = append(args, "-lib", "auto", "-offload-layers", fmt.Sprint(e.Preset.OffloadLayers))
			}
			e.serve(ctx, s, args)
		}},
		multiGPU("multigpu-layer", "Layer split across two devices", true, "-split", "1,1"),
		multiGPU("multigpu-row", "Row split request (SYCL only; CUDA falls back to layer)", true, "-split", "1,1", "-split-mode", "row"),
		multiGPU("multigpu-tensor", "Tensor split (llama.cpp tensor parallelism)", true, "-split", "1,1", "-split-mode", "tensor"),
		{ID: "multigpu-auto-plan", NeedsBin: true, Title: "Automatic split choice (plan -split-mode auto)", Skip: multiSkip(true), Run: func(ctx context.Context, e *Env, s *Step) {
			args := []string{e.Bin, "plan", "-model", e.qwen(), "-split-mode", "auto", "-context", "8192"}
			if e.Preset.Simulated {
				args = append(args, "-vdevice", e.Preset.VDevice)
			} else {
				args = append(args, "-lib", "auto")
			}
			e.cmd(ctx, s, args, reAny, func(out string, s *Step) {
				if l := lastLine(out); l != "" {
					s.metric("placement", l)
				}
			})
		}},
		multiGPU("multigpu-kv-host", "KV cache in host memory", false, "-kv-placement", "host"),
		multiGPU("multigpu-partial-offload", "Partial offload of a dense model (12 layers)", false, "-offload-layers", "12"),
		{ID: "multigpu-moe", Title: "MoE experts on the CPU (-cpu-experts)", Skip: func(e *Env) string {
			if r := multiSkip(false)(e); r != "" {
				return r
			}
			return "no MoE model in the catalog; follow multi-gpu-validation.md §5 with a local MoE GGUF"
		}},
		{ID: "eval", NeedsBin: true, Title: "Eval " + EvalSuites + " against the baselines", Heavy: true, Skip: func(e *Env) string {
			if e.Preset.Engine == "" || e.Preset.Simulated {
				return "simulated preset: quality evals need a real engine"
			}
			return ""
		}, Run: func(ctx context.Context, e *Env, s *Step) {
			e.eval(ctx, s, EvalSuites, e.Preset.Engine, true)
		}},
		{ID: "eval-image", NeedsBin: true, Title: "Eval image suite (stable-diffusion.cpp)", Heavy: true, Skip: notSimulated, Run: func(ctx context.Context, e *Env, s *Step) {
			e.eval(ctx, s, "image", "", false)
		}},
		{ID: "eval-perf", NeedsBin: true, Title: "Performance eval (decode tok/s, TTFT, load)", Heavy: true, Run: runPerf},
		{ID: "vdevice-calibrate", NeedsBin: true, Title: "vdevice calibrate from the eval-perf report", Heavy: true, Skip: func(e *Env) string {
			if e.Preset.Simulated {
				return "simulated preset: calibration needs a real eval-perf report"
			}
			if e.Preset.VDevice == "" {
				return "no simulated vdevice profile for this preset"
			}
			return ""
		}, Run: runCalibrate},
		{ID: "mlx-check", Title: "MLX runtime check (task mlx:check)", Skip: mlxSkip, Run: func(ctx context.Context, e *Env, s *Step) {
			e.cmd(ctx, s, []string{"go", "run", "./script/mlx", "-check"}, reAny, nil)
		}},
		{ID: "mlx-test", Title: "MLX tests (binding + runtime + mlxgo)", Skip: mlxSkip, Run: func(ctx context.Context, e *Env, s *Step) {
			e.goTest(ctx, s, "./mlx")
			e.goTest(ctx, s, "-run", "MLX|Parity|Engine", "./internal/runtime", "./internal/backend/mlxgo")
		}},
		{ID: "eval-mlx", NeedsBin: true, Title: "MLX benchmark (eval --engine mlx)", Heavy: true, Skip: mlxSkip, Run: func(ctx context.Context, e *Env, s *Step) {
			out := e.file("mlx-perf.json")
			e.cmd(ctx, s, []string{e.Bin, "eval", "--suite", "none", "--engine", "mlx", "--out", out}, reAny, nil)
			if v := decodeTPS(out); v != "" {
				s.metric("tok_s.mlx", v)
			}
		}},
		{ID: "vdevice-predict", NeedsBin: true, Title: "vdevice predict for the matching profile", Skip: firstReason(func(e *Env) string {
			if e.Preset.VDevice == "" {
				return "no simulated vdevice profile matches this preset"
			}
			return ""
		}, needQwen), Run: runPredict},
	}
}

func multiSkip(needTwo bool) func(*Env) string {
	return func(e *Env) string {
		if r := needQwen(e); r != "" {
			return r
		}
		if e.Preset.Simulated {
			return ""
		}
		if !e.Preset.MultiGPU {
			return "multi-GPU checks run on the linux-cuda, linux-vulkan, windows-cuda and vdevice presets"
		}
		if needTwo && len(e.Devices) < 2 {
			return fmt.Sprintf("needs two or more GPUs, found %d", len(e.Devices))
		}
		if len(e.Devices) < 1 {
			return "no GPU device detected"
		}
		return ""
	}
}

func multiGPU(id, title string, needTwo bool, extra ...string) StepDef {
	return StepDef{ID: id, Title: title, NeedsBin: true, Skip: multiSkip(needTwo), Run: func(ctx context.Context, e *Env, s *Step) {
		args := []string{"-model", e.qwen(), "-context", "8192"}
		if e.Preset.Simulated {
			args = append(args, "-vdevice", e.Preset.VDevice, "-lib", "none")
			if needTwo {
				args = append(args, "-devices", "CUDA0,CUDA1")
			}
		} else {
			args = append(args, "-lib", "auto")
			if needTwo {
				args = append(args, "-devices", strings.Join(e.Devices[:2], ","))
			} else {
				args = append(args, "-devices", e.Devices[0])
			}
		}
		e.serve(ctx, s, append(args, extra...))
	}}
}

func mlxSkip(e *Env) string {
	if !e.Preset.MLX {
		return "MLX runs on the mac-metal preset only"
	}
	if e.GOOS != "darwin" || e.GOARCH != "arm64" {
		return "MLX needs darwin/arm64"
	}
	return ""
}

func (s *Step) metric(k, v string) {
	if s.Metrics == nil {
		s.Metrics = map[string]string{}
	}
	s.Metrics[k] = v
}

// cmd runs argv from the repository root, records it on s and keeps the
// lines matching keep (at most 40). parse may refine the outcome.
func (e *Env) cmd(ctx context.Context, s *Step, argv []string, keep *regexp.Regexp, parse func(out string, s *Step)) string {
	if s.Command == "" {
		s.Command = displayCommand(e.Root, argv)
	} else {
		s.Command += " && " + displayCommand(e.Root, argv)
	}
	s.Log = relTo(e.Root, e.logPath(s.ID))
	out, code, err := e.Exec(ctx, e.Root, e.BaseEnv, e.logPath(s.ID), argv)
	s.ExitCode = code
	lines := e.scrubLines(splitLines(out))
	if keep != nil {
		s.Key = append(s.Key, keepLines(lines, keep, 40)...)
	}
	if err != nil || code != 0 {
		s.Status = StatusFail
		if err != nil {
			s.Reason = err.Error()
		}
		s.Tail = tail(lines, 40)
		s.Excerpt = excerpt(lines, 15)
	} else if s.Status == "" {
		s.Status = StatusPass
	}
	if parse != nil {
		parse(out, s)
	}
	return out
}

// testEvent is one line of `go test -json`.
type testEvent struct {
	Action, Package, Test, Output, ImportPath string
}

// testCounts accumulates go test results across invocations of one step.
type testCounts struct {
	pass, fail, skip, pkgOK, pkgFail, buildFail int
	skipReason                                  string
	// failed holds one excerpt block per failed test; other holds build
	// and package-level problems. Both accumulate across invocations.
	failed [][]string
	other  []string
}

// goTest runs `go test -count=1 -json`: nothing is streamed, the readable
// output goes to the step log, the raw events to <step>.gotest.jsonl, and
// the step records test counts, the failing tests' key lines, and turns an
// all-skipped run into an unexpected skip.
func (e *Env) goTest(ctx context.Context, s *Step, args ...string) {
	argv := append([]string{"go", "test", "-count=1", "-json"}, args...)
	if streamTo != nil { // -v: stream readable text, not JSON events
		prev := streamTo
		streamTo = &jsonText{w: prev}
		defer func() { streamTo = prev }()
	}
	if s.Command == "" {
		s.Command = displayCommand(e.Root, argv)
	} else {
		s.Command += " && " + displayCommand(e.Root, argv)
	}
	s.Log = relTo(e.Root, e.logPath(s.ID))
	raw := filepath.Join(e.LogDir, s.ID+".gotest.jsonl")
	out, code, err := e.Exec(ctx, e.Root, e.BaseEnv, raw, argv)
	if s.tests == nil {
		s.tests = &testCounts{}
	}
	c := s.tests
	var text strings.Builder
	problems := c.other
	testOut := map[string][]string{}
	pkgOut := map[string][]string{}
	for _, line := range splitLines(out) {
		var ev testEvent
		if !strings.HasPrefix(line, "{") || json.Unmarshal([]byte(line), &ev) != nil {
			// Build errors and other non-JSON output.
			text.WriteString(line + "\n")
			if strings.TrimSpace(line) != "" {
				problems = append(problems, line)
			}
			continue
		}
		key := ev.Package + " " + ev.Test
		switch ev.Action {
		case "build-output":
			text.WriteString(ev.Output)
			if t := strings.TrimSpace(ev.Output); t != "" {
				problems = append(problems, t)
			}
		case "build-fail":
			c.buildFail++
			problems = append(problems, "build failed: "+ev.ImportPath)
		case "output":
			text.WriteString(ev.Output)
			if ev.Test != "" {
				testOut[key] = append(testOut[key], strings.TrimRight(ev.Output, "\n"))
			} else {
				pkgOut[ev.Package] = append(pkgOut[ev.Package], strings.TrimRight(ev.Output, "\n"))
			}
		case "pass", "fail", "skip":
			if ev.Test == "" {
				if ev.Action == "fail" {
					c.pkgFail++
					problems = append(problems, "FAIL "+ev.Package)
					// Package-level output: panics, TestMain and setup errors.
					for _, l := range pkgOut[ev.Package] {
						if t := strings.TrimSpace(l); reRelevant.MatchString(t) && t != "FAIL" && !strings.HasPrefix(t, "FAIL\t") {
							problems = append(problems, "    "+t)
						}
					}
				} else if ev.Action == "pass" {
					c.pkgOK++
				}
				continue
			}
			switch ev.Action {
			case "pass":
				c.pass++
			case "skip":
				c.skip++
				if c.skipReason == "" {
					c.skipReason = skipMessage(testOut[key])
				}
			case "fail":
				c.fail++
				if block := failBlock(ev.Package, ev.Test, testOut[key], c.failed); block != nil {
					c.failed = append(c.failed, block)
				}
			}
			delete(testOut, key)
		}
	}
	if f, ferr := os.OpenFile(e.logPath(s.ID), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); ferr == nil {
		fmt.Fprintf(f, "$ %s\n%s", strings.Join(argv, " "), text.String())
		f.Close()
	}
	if code != 0 || s.ExitCode == 0 {
		s.ExitCode = code
	}
	s.metric("tests", fmt.Sprintf("%d pass, %d fail, %d skip", c.pass, c.fail, c.skip))
	if c.pkgOK+c.pkgFail > 1 {
		s.metric("packages", fmt.Sprintf("%d ok, %d fail", c.pkgOK, c.pkgFail))
	}
	if err != nil || code != 0 {
		// Failures are sticky across the invocations of one step.
		s.Status = StatusFail
		switch {
		case err != nil:
			s.Reason = err.Error()
		case c.fail == 0 && (c.buildFail > 0 || c.pkgFail > 0):
			s.Reason = fmt.Sprintf("build or package failure in %d package(s)", max(c.buildFail, c.pkgFail))
		default:
			s.Reason = fmt.Sprintf("%d test(s) failed in %d package(s)", c.fail, c.pkgFail)
		}
		c.other = problems
		s.Excerpt = e.scrubLines(failExcerpt(c.failed, c.other))
		s.Tail = tail(e.scrubLines(splitLines(text.String())), 40)
		return
	}
	if s.Status == StatusFail {
		return
	}
	// Decide from the cumulative counts after every invocation.
	s.Status, s.Reason = StatusPass, ""
	if c.pass == 0 && c.skip > 0 {
		s.Status = StatusSkip
		s.Reason = "every test skipped: " + firstNonEmpty(c.skipReason, "see log")
	}
}

// imageTests lists the ImageTests that match e.Run, so a --run selection
// still runs them in their own test process.
func (e *Env) imageTests(ctx context.Context) ([]string, error) {
	log := filepath.Join(e.LogDir, "live-test.list.log")
	out, code, err := e.Exec(ctx, e.Root, e.BaseEnv, log, []string{"go", "test", "-list", e.Run, "./internal/runtime"})
	if err == nil && code != 0 {
		err = fmt.Errorf("go test -list exited %d, see %s", code, relTo(e.Root, log))
	}
	if err != nil {
		return nil, err
	}
	var names []string
	for _, l := range splitLines(out) {
		if l = strings.TrimSpace(l); strings.HasPrefix(l, ImageTests) && !strings.ContainsAny(l, " \t") {
			names = append(names, l)
		}
	}
	return names, nil
}

// failBlock is the excerpt of one failed test: its --- FAIL line and its
// assertion lines, the first one and the last two when there are more (a
// t.Fatal is usually last, earlier t.Log lines give context). A parent
// test with no output of its own is dropped when a subtest already failed.
func failBlock(pkg, test string, out []string, failed [][]string) []string {
	var lines []string
	for _, l := range out {
		t := strings.TrimSpace(l)
		if reRelevant.MatchString(t) && !strings.HasPrefix(t, "=== ") && !strings.HasPrefix(t, "--- ") {
			lines = append(lines, "    "+t)
		}
	}
	if len(lines) == 0 {
		for _, b := range failed {
			if strings.HasPrefix(b[0], "--- FAIL: "+test+"/") {
				return nil
			}
		}
	}
	if len(lines) > failLines {
		lines = append([]string{lines[0], fmt.Sprintf("    … %d more line(s) in the log …", len(lines)-3)}, lines[len(lines)-2:]...)
	}
	return append([]string{"--- FAIL: " + test + " (" + pkg + ")"}, lines...)
}

// failLines and failExcerptMax bound the excerpt: every failed test gets
// its own block, so one noisy test cannot hide another's reason.
const (
	failLines      = 4
	failExcerptMax = 40
)

// failExcerpt joins the failed-test blocks and then the build and package
// problems, de-duplicated, within failExcerptMax lines.
func failExcerpt(failed [][]string, other []string) []string {
	var out []string
	for i, b := range failed {
		if len(out)+len(b) > failExcerptMax-1 && i > 0 {
			out = append(out, fmt.Sprintf("… and %d more failed test(s), see the log", len(failed)-i))
			break
		}
		out = append(out, b...)
	}
	for _, l := range other {
		if len(out) >= failExcerptMax {
			break
		}
		if !slices.Contains(out, l) {
			out = append(out, l)
		}
	}
	return out
}

// jsonText turns streamed `go test -json` events back into readable output.
type jsonText struct {
	w   io.Writer
	buf []byte
}

func (j *jsonText) Write(p []byte) (int, error) {
	j.buf = append(j.buf, p...)
	for {
		i := bytes.IndexByte(j.buf, '\n')
		if i < 0 {
			return len(p), nil
		}
		line := j.buf[:i]
		var ev testEvent
		if json.Unmarshal(line, &ev) == nil && ev.Action != "" {
			if ev.Output != "" {
				io.WriteString(j.w, ev.Output)
			}
		} else {
			j.w.Write(append(line, '\n'))
		}
		j.buf = j.buf[i+1:]
	}
}

// skipMessage is the first t.Skip message in a test's output.
func skipMessage(lines []string) string {
	for _, l := range lines {
		t := strings.TrimSpace(l)
		if t == "" || strings.HasPrefix(t, "=== ") || strings.HasPrefix(t, "--- ") {
			continue
		}
		if i := strings.Index(t, ".go:"); i >= 0 {
			if j := strings.Index(t[i:], ": "); j >= 0 {
				t = t[i+j+2:]
			}
		}
		return t
	}
	return ""
}

func runBuild(ctx context.Context, e *Env, s *Step) {
	argv := []string{"go", "build", "-trimpath", "-ldflags", "-X main.deviceProfile=" + e.Preset.Profile, "-o", e.Bin, "./cmd/tingly-infer"}
	e.cmd(ctx, s, argv, reAny, nil)
	s.metric("binary", relTo(e.Root, e.Bin))
}

func runSetupDetect(ctx context.Context, e *Env, s *Step) {
	e.cmd(ctx, s, []string{e.Bin, "setup", "--model", "qwen2.5-0.5b", "--profile", "auto", "--dry-run", "--json"}, nil, func(out string, s *Step) {
		var rep struct {
			Runtime struct{ Target, Version, State string }
			Device  *struct {
				Profile  string
				Detected bool
				Verdict  string
				Summary  string
			}
		}
		if err := json.Unmarshal([]byte(jsonObject(out)), &rep); err != nil {
			s.Key = append(s.Key, tail(splitLines(out), 10)...)
			return
		}
		s.metric("runtime", rep.Runtime.Target+" "+rep.Runtime.Version+" ("+rep.Runtime.State+")")
		if rep.Device != nil {
			s.metric("profile", fmt.Sprintf("%s (detected=%v)", rep.Device.Profile, rep.Device.Detected))
			if rep.Device.Summary != "" {
				s.Key = append(s.Key, rep.Device.Summary)
			}
		} else {
			s.metric("profile", "cpu")
		}
	})
}

func runLiveFetch(ctx context.Context, e *Env, s *Step) {
	for _, m := range LiveModels {
		e.cmd(ctx, s, []string{e.Bin, "setup", "--model", m, "--profile", e.Preset.Profile, "--no-config", "--yes"}, regexp.MustCompile(`^(model|runtime):`), nil)
	}
	if e.Preset.MLX && mlxSkip(e) == "" {
		for _, m := range MLXModels {
			e.cmd(ctx, s, []string{e.Bin, "setup", "--model", m, "--no-lib", "--no-config", "--yes"}, regexp.MustCompile(`^model:`), nil)
		}
		e.cmd(ctx, s, []string{"go", "run", "./script/mlx"}, reAny, nil)
	}
}

func runListDevices(ctx context.Context, e *Env, s *Step) {
	e.cmd(ctx, s, []string{e.Bin, "-lib", "auto", "-list-devices"}, reAny, func(out string, s *Step) {
		names := deviceNames(out)
		s.metric("devices", fmt.Sprint(len(names)))
		// The multi-GPU steps pass these names to -devices; the runtime's
		// own list is authoritative over the pre-install probe labels.
		if len(names) > 0 && !e.Preset.Simulated {
			e.Devices = names
		}
	})
}

func (e *Env) eval(ctx context.Context, s *Step, suites, engine string, withProfile bool) {
	out := e.file(s.ID + ".json")
	argv := []string{e.Bin, "eval", "--suite", suites, "--compare", "--json", out}
	if engine != "" {
		argv = append(argv, "--engine", engine)
	}
	if withProfile && engine == "llama" {
		argv = append(argv, "--profile", e.Preset.Profile)
	}
	e.cmd(ctx, s, argv, reEvalLine, nil)
	for k, v := range evalPassRates(out) {
		s.metric("pass_rate."+k, v)
	}
	analyzeEval(out, s)
}

// KnownCaseMisses are documented model-quality misses of the small default
// models that also fail in the committed baselines; they are reported as
// known, not as failures. It is empty: eval cases are deterministic by
// construction (eval/README.md, "Deterministic cases"), so the former misses
// (json-bool, en-qa-animal, on-budget-48-add-zh) were rewritten as echo-style
// cases that still test their behaviour. Add an entry only with a reason a
// case cannot be made deterministic.
var KnownCaseMisses = map[string]string{}

// KnownCrossHostMisses are cases whose greedy answer sits on a near-tie, so
// other numerics (Metal, CUDA, another CPU) can flip them. They are known only
// when the baseline came from another host or device profile; on the
// baseline's own host a regression stays a failure. It is empty for the same
// reason as KnownCaseMisses (off-add-zh now echoes its answer); measure a
// suspect case with go run ./script/evalmargin before listing it.
var KnownCrossHostMisses = map[string]string{}

// CrossHostKnownPrefix starts the known line a cross-host baseline produces;
// Report.finish merges these lines across steps into one.
const CrossHostKnownPrefix = "cross-host baseline ("

// crossHostSuffix ends that line.
const crossHostSuffix = "): output diffs expected, pass rate compared only"

// crossHostPair extracts "linux/amd64 cpu vs darwin/arm64 metal" from eval's
// one-line cross-host fingerprint note.
func crossHostPair(w string) (string, bool) {
	const head = "baseline from a different host/engine ("
	i := strings.Index(w, head)
	if i < 0 {
		return "", false
	}
	rest := w[i+len(head):]
	j := strings.Index(rest, ")")
	if j < 0 {
		return "", false
	}
	return rest[:j], true
}

// analyzeEval sorts an eval --json report into problems (unexplained
// regressions and breaches) and known issues (documented misses, cases that
// fail in the baseline too, cross-host and toolchain fingerprint drift).
func analyzeEval(path string, s *Step) {
	data, err := os.ReadFile(path)
	if err != nil {
		return
	}
	var rep struct {
		Suites []struct {
			Suite string
			Cases []struct {
				ID, Status string
				Checks     []struct {
					Skipped bool
					Detail  string
				}
			}
			FingerprintWarnings []string `json:"fingerprint_warnings"`
			Comparison          *struct {
				OK           bool
				Breaches     []string
				PassRateOnly bool `json:"pass_rate_only"`
				Cases        []struct{ ID, Delta string }
			}
		}
	}
	if json.Unmarshal(data, &rep) != nil {
		return
	}
	var problems, known, warnings []string
	explainedBreaches := 0
	addOnce := func(list *[]string, v string) {
		if !slices.Contains(*list, v) {
			*list = append(*list, v)
		}
	}
	for _, su := range rep.Suites {
		crossHost := su.Comparison != nil && su.Comparison.PassRateOnly
		skipped, skipNote := 0, ""
		for _, c := range su.Cases {
			for _, ch := range c.Checks {
				if ch.Skipped {
					skipped++
					if skipNote == "" {
						skipNote = strings.TrimPrefix(ch.Detail, "runs agree; ")
					}
				}
			}
		}
		if skipped > 0 {
			addOnce(&known, fmt.Sprintf("%s: %d host-pinned check(s) skipped (%s); size, determinism and non-blank checks still gate the cases", su.Suite, skipped, skipNote))
		}
		regressed := map[string]bool{}
		if su.Comparison != nil {
			for _, c := range su.Comparison.Cases {
				if c.Delta == "regressed" {
					regressed[c.ID] = true
				}
			}
		}
		// A breach is explained only when every non-passing case is a known
		// miss or fails in the baseline too, and the breach is about pass
		// counts; anything else (hard checks, other gates) is a problem.
		explained, nonPassing := true, 0
		for _, c := range su.Cases {
			if c.Status == "pass" {
				continue
			}
			nonPassing++
			switch {
			case KnownCaseMisses[c.ID] != "":
				addOnce(&known, fmt.Sprintf("%s/%s: %s", su.Suite, c.ID, KnownCaseMisses[c.ID]))
			case crossHost && KnownCrossHostMisses[c.ID] != "":
				addOnce(&known, fmt.Sprintf("%s/%s: %s", su.Suite, c.ID, KnownCrossHostMisses[c.ID]))
			case regressed[c.ID]:
				explained = false
				addOnce(&problems, fmt.Sprintf("%s/%s regressed (%s; passes in the baseline)", su.Suite, c.ID, c.Status))
			default:
				addOnce(&known, fmt.Sprintf("%s/%s: fails in the baseline too", su.Suite, c.ID))
			}
		}
		if cmp := su.Comparison; cmp != nil && !cmp.OK {
			for _, b := range cmp.Breaches {
				if explained && nonPassing > 0 && strings.Contains(strings.ToLower(b), "pass") && !strings.Contains(strings.ToLower(b), "hard") {
					explainedBreaches++
					addOnce(&known, fmt.Sprintf("%s: %s (explained by the known misses above)", su.Suite, b))
				} else {
					addOnce(&problems, su.Suite+": "+b)
				}
			}
		}
		noted := false
		for _, w := range su.FingerprintWarnings {
			if pair, ok := crossHostPair(w); ok {
				noted = true
				addOnce(&known, CrossHostKnownPrefix+pair+crossHostSuffix)
				continue
			}
			switch {
			case strings.Contains(w, "another host") || strings.Contains(w, "different host") || strings.HasPrefix(w, "fingerprint "):
				addOnce(&known, "baseline fingerprint differs: "+strings.TrimPrefix(w, "fingerprint "))
			default:
				addOnce(&warnings, w)
			}
		}
		if crossHost && !noted {
			addOnce(&known, "baselines were recorded on another host or device profile: only pass rates are compared, output changes are expected")
		}
	}
	s.Known = append(s.Known, known...)
	s.Warnings = append(s.Warnings, warnings...)
	switch {
	case len(problems) > 0:
		s.Status = StatusFail
		s.Reason = fmt.Sprintf("%d unexplained eval problem(s)", len(problems))
		s.Excerpt = problems
	case s.Status == StatusFail && s.ExitCode != 0 && explainedBreaches > 0 && s.Reason == "":
		s.Status = StatusKnown
		s.Reason = "eval exited non-zero only for known issues"
		s.Excerpt = nil
	}
}

func runPerf(ctx context.Context, e *Env, s *Step) {
	out := e.file("perf.json")
	if e.Preset.Simulated {
		if r := needQwen(e); r != "" {
			s.Status, s.Reason = StatusSkip, r
			return
		}
		e.cmd(ctx, s, []string{e.Bin, "eval-perf", "-vdevice", e.Preset.VDevice, "-model", e.qwen(), "-out", out}, reAny, nil)
	} else {
		argv := []string{e.Bin, "eval", "--suite", "perf", "--perf", "--out", out, "--engine", e.Preset.Engine}
		if e.Preset.Engine == "llama" {
			argv = append(argv, "--profile", e.Preset.Profile)
		}
		e.cmd(ctx, s, argv, reAny, nil)
	}
	if v := decodeTPS(out); v != "" {
		key := "tok_s.decode"
		if e.Preset.Simulated {
			key += "-simulated"
		}
		s.metric(key, v)
		e.files["perf"] = out
	}
}

func runCalibrate(ctx context.Context, e *Env, s *Step) {
	perf := e.files["perf"]
	if perf == "" {
		s.Status, s.Reason = StatusSkip, "no eval-perf report from this run (eval-perf skipped or failed)"
		return
	}
	argv := []string{e.Bin, "vdevice", "calibrate", "-from", perf, "-scenario", e.Preset.VDevice, "-model", e.qwen()}
	if e.Preset.CalibrateDevice != "" {
		argv = append(argv, "-device", e.Preset.CalibrateDevice)
	}
	e.cmd(ctx, s, argv, reAny, nil)
}

func runPredict(ctx context.Context, e *Env, s *Step) {
	profiles := []string{e.Preset.VDevice}
	if e.Preset.Simulated {
		profiles = []string{"2x-rtx4090-pcie4", "rtx4060-8g-32g", "mac-m2max-32g", "cpu-laptop-16g"}
	}
	for _, p := range profiles {
		e.cmd(ctx, s, []string{e.Bin, "vdevice", "predict", p, "-model", e.qwen(), "-devices", "all"}, regexp.MustCompile(`(?i)^(load|ttft|decode|total|placement|device)`), func(out string, s *Step) {
			for _, l := range splitLines(out) {
				if f := strings.Fields(l); len(f) >= 3 && f[0] == "decode" {
					s.metric("predict."+p, f[1]+" "+f[2])
				}
			}
		})
	}
}

func (e *Env) serve(ctx context.Context, s *Step, args []string) {
	s.Command = displayCommand(e.Root, append([]string{e.Bin}, args...))
	s.Log = relTo(e.Root, e.logPath(s.ID))
	res, err := e.Serve(ctx, e, args, e.logPath(s.ID))
	if res != nil {
		s.Key = e.scrubLines(res.Key)
		if res.Placement != "" {
			s.metric("placement", res.Placement)
		}
	}
	if err != nil {
		s.Status, s.Reason, s.ExitCode = StatusFail, err.Error(), 1
		if data, rerr := os.ReadFile(e.logPath(s.ID)); rerr == nil {
			lines := e.scrubLines(splitLines(string(data)))
			s.Tail = tail(lines, 40)
			s.Excerpt = excerpt(lines, 15)
		}
		return
	}
	s.Status = StatusPass
}

// evalPassRates reads an eval --json report.
func evalPassRates(path string) map[string]string {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var rep struct {
		Suites []struct {
			Suite         string
			Passed, Total int
		}
	}
	if json.Unmarshal(data, &rep) != nil {
		return nil
	}
	out := map[string]string{}
	for _, s := range rep.Suites {
		rate := 0.0
		if s.Total > 0 {
			rate = 100 * float64(s.Passed) / float64(s.Total)
		}
		out[s.Suite] = fmt.Sprintf("%d/%d (%.0f%%)", s.Passed, s.Total, rate)
	}
	return out
}

// decodeTPS finds the median decode tokens/s in an eval-perf or MLX report.
func decodeTPS(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	var v any
	if json.Unmarshal(data, &v) != nil {
		return ""
	}
	if f, ok := findDecode(v, false); ok {
		return fmt.Sprintf("%.1f", f)
	}
	return ""
}

func findDecode(v any, inDecode bool) (float64, bool) {
	switch t := v.(type) {
	case map[string]any:
		// Prefer dimensions.decode.decode_tokens_per_second.median.
		if d, ok := t["decode"]; ok {
			if f, ok := findDecode(d, true); ok {
				return f, true
			}
		}
		for _, k := range sortedKeys(t) {
			val := t[k]
			if strings.Contains(k, "decode") && strings.Contains(k, "per_second") || inDecode && k == "decode_tokens_per_second" {
				switch x := val.(type) {
				case float64:
					return x, true
				case map[string]any:
					if m, ok := x["median"].(float64); ok {
						return m, true
					}
				}
			}
		}
		for _, k := range sortedKeys(t) {
			if f, ok := findDecode(t[k], inDecode); ok {
				return f, true
			}
		}
	case []any:
		for _, x := range t {
			if f, ok := findDecode(x, inDecode); ok {
				return f, true
			}
		}
	}
	return 0, false
}

// streamTo, when set (-v), also receives every child command's output.
var streamTo io.Writer

// RealExec runs a command, teeing its output to logPath.
func RealExec(ctx context.Context, dir string, env []string, logPath string, argv []string) (string, int, error) {
	if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
		return "", -1, err
	}
	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return "", -1, err
	}
	defer f.Close()
	fmt.Fprintf(f, "$ %s\n", strings.Join(argv, " "))
	var buf bytes.Buffer
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	cmd.Dir = dir
	cmd.Env = env
	var w io.Writer = io.MultiWriter(&buf, f)
	if streamTo != nil {
		w = io.MultiWriter(&buf, f, streamTo)
	}
	cmd.Stdout, cmd.Stderr = w, w
	cmd.WaitDelay = 10 * time.Second
	err = cmd.Run()
	code := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			code = ee.ExitCode()
			err = nil
		} else {
			code = -1
		}
	}
	return buf.String(), code, err
}

func splitLines(s string) []string {
	var out []string
	sc := bufio.NewScanner(strings.NewReader(s))
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		out = append(out, strings.TrimRight(sc.Text(), "\r"))
	}
	return out
}

func keepLines(lines []string, re *regexp.Regexp, max int) []string {
	var out []string
	for _, l := range lines {
		if re.MatchString(l) {
			out = append(out, l)
		}
	}
	return tail(out, max)
}

func tail(lines []string, n int) []string {
	if len(lines) > n {
		return append([]string{fmt.Sprintf("… (%d earlier lines in the log)", len(lines)-n)}, lines[len(lines)-n:]...)
	}
	return lines
}

// jsonObject returns the first {...} block of out (setup --json may be
// preceded by go run noise).
func jsonObject(out string) string {
	if i := strings.Index(out, "{"); i >= 0 {
		if j := strings.LastIndex(out, "}"); j > i {
			return out[i : j+1]
		}
	}
	return out
}

func displayCommand(root string, argv []string) string {
	parts := make([]string, len(argv))
	for i, a := range argv {
		a = relTo(root, a)
		if home, err := os.UserHomeDir(); err == nil && home != "" && strings.HasPrefix(a, home+string(filepath.Separator)) {
			a = "~" + a[len(home):]
		}
		if strings.ContainsAny(a, " |*$^") {
			a = "'" + a + "'"
		}
		parts[i] = a
	}
	return strings.Join(parts, " ")
}

func relTo(root, p string) string {
	if root != "" && strings.HasPrefix(p, root+string(filepath.Separator)) {
		return "." + string(filepath.Separator) + p[len(root)+1:]
	}
	return p
}

func lastLine(s string) string {
	lines := splitLines(strings.TrimSpace(s))
	if len(lines) == 0 {
		return ""
	}
	return strings.TrimSpace(lines[len(lines)-1])
}

// scrubLines replaces the repository root with "." and the home directory
// with "~", so a report can be shared without local paths.
func (e *Env) scrubLines(lines []string) []string {
	home, _ := os.UserHomeDir()
	out := make([]string, len(lines))
	for i, l := range lines {
		if e.Root != "" {
			l = strings.ReplaceAll(l, e.Root, ".")
		}
		if home != "" && len(home) > 1 {
			l = strings.ReplaceAll(l, home, "~")
		}
		out[i] = l
	}
	return out
}

var reDeviceName = regexp.MustCompile(`^(CUDA|MTL|Vulkan|ROCm|SYCL)\d+$`)

// deviceNames returns the llama.cpp device names from -list-devices output.
func deviceNames(out string) []string {
	var names []string
	for _, l := range splitLines(out) {
		if f := strings.Fields(l); len(f) > 0 && reDeviceName.MatchString(f[0]) {
			names = append(names, f[0])
		}
	}
	return names
}
