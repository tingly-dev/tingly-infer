// Command bench compares the available inference engines (the
// self-owned llama binding and GoInfer CPU) on one model and a fixed prompt
// set. Each engine runs in its own child process so model load time, peak RSS
// and timings are not mixed between engines.
//
// The human-readable table goes to stderr and the JSON report to stdout, so
// `task bench:backends > report.json` keeps both usable.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/artifact"
	"github.com/tingly-dev/tingly-infer/internal/bench"
	"github.com/tingly-dev/tingly-infer/internal/llamapack"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "bench: "+err.Error())
		os.Exit(1)
	}
}

func run() error {
	var (
		modelFlag   = flag.String("model", envOr("INFER_MODEL", ".local/qwen.gguf"), "GGUF checkpoint to benchmark")
		libFlag     = flag.String("lib", envOr("INFER_LIB", "auto"), "trusted llama.cpp directory, auto for YZMA_LIB or lib/<version>/<target>")
		enginesFlag = flag.String("engines", "llama,cpu", "comma-separated engines: llama, cpu")
		promptsFlag = flag.String("prompts", "128,1024", "comma-separated prompt token targets")
		repsFlag    = flag.Int("reps", 3, "recorded repetitions per prompt and engine")
		tokensFlag  = flag.Int("tokens", 64, "generated tokens per request")
		contextFlag = flag.Int("context", 2048, "per-request context window")
		timeoutFlag = flag.Duration("timeout", 3*time.Minute, "per-request deadline")
		execFlag    = flag.Duration("exec-timeout", 10*time.Minute, "per-engine child process deadline")
		threadsFlag = flag.Int("threads", 8, "GOMAXPROCS for each engine child; llama.cpp caps native threads at 8")
		hostFlag    = flag.String("host", "", "label recorded in the report (default hostname)")
		jsonFlag    = flag.String("json", "", "also write the JSON report to this path")
		childCfg    = flag.String("child-config", "", "internal: run one engine measurement from a JSON config")
		childOut    = flag.String("child-out", "", "internal: write the child result JSON to this path")
	)
	flag.Parse()

	if *childCfg != "" {
		return runChild(*childCfg, *childOut)
	}
	if *repsFlag < 1 {
		return errors.New("-reps must be at least 1")
	}
	if *tokensFlag < 1 {
		return errors.New("-tokens must be at least 1")
	}
	if *threadsFlag < 1 || *threadsFlag > 8 {
		return errors.New("-threads must be between 1 and 8: llama.cpp caps native threads at 8")
	}
	if *modelFlag == "" {
		return errors.New("-model is required")
	}
	if st, err := os.Stat(*modelFlag); err != nil || st.IsDir() {
		return fmt.Errorf("model %q is not a readable file", *modelFlag)
	}
	targets, err := parseTargets(*promptsFlag)
	if err != nil {
		return err
	}
	largest := 0
	for _, target := range targets {
		largest = max(largest, target)
	}
	// Leave room for the chat template and the fixed generation budget.
	if largest+*tokensFlag+64 > *contextFlag {
		return fmt.Errorf("context %d is too small for a %d-token prompt and %d generated tokens", *contextFlag, largest, *tokensFlag)
	}
	engines, err := bench.ParseEngines(*enginesFlag)
	if err != nil {
		return err
	}
	lib := resolveLib(*libFlag)
	host := *hostFlag
	if host == "" {
		host, _ = os.Hostname()
	}

	model, err := infer.Inspect(*modelFlag)
	if err != nil {
		return fmt.Errorf("inspect model: %w", err)
	}
	hostInfo := artifact.DetectHost()
	// Both engines run CPU-only in this harness, so the engine device is none
	// even when the host has a GPU.
	gpu := "none"
	loadStart := hostInfo.LoadAvg
	if loadStart == nil {
		loadStart = artifact.LoadAvg()
	}
	machine := bench.Machine{
		Host: host, OS: runtime.GOOS, OSVersion: hostInfo.OSVersion, Arch: runtime.GOARCH, Go: runtime.Version(),
		CPU: hostInfo.CPUModel, Cores: hostInfo.Cores, RAMBytes: hostInfo.RAMBytes, GPU: gpu,
		LoadAvgStart: loadStart,
	}
	now := time.Now().UTC()
	report := bench.BackendsReport{
		Schema: bench.BackendsSchema, GeneratedAt: now.Format(time.RFC3339),
		Machine: machine, Model: model, Library: lib, Context: *contextFlag,
		Tokens: *tokensFlag, Repetitions: *repsFlag, Threads: *threadsFlag,
	}

	prompts := buildPrompts(targets, 4)
	// Calibrate the filler against the real tokenizer, using the first engine
	// that can run. The adjusted texts are still shared by every engine; only
	// the target label stays original.
	if spec, ok := calibrationEngine(engines, lib); ok {
		fmt.Fprintf(os.Stderr, "bench: calibrating prompt sizes with %s\n", spec.Name)
		if adjusted, err := calibrate(spec, *modelFlag, lib, prompts, *contextFlag, *timeoutFlag, *execFlag, *threadsFlag); err != nil {
			fmt.Fprintf(os.Stderr, "bench: prompt calibration skipped: %v\n", err)
		} else {
			prompts = adjusted
		}
	}

	for _, spec := range engines {
		cfg := bench.Config{
			Model: *modelFlag, Library: lib, Engine: spec, Prompts: prompts,
			Repetitions: *repsFlag, Tokens: *tokensFlag, Context: *contextFlag,
			TimeoutMS: int((*timeoutFlag) / time.Millisecond),
		}
		fmt.Fprintf(os.Stderr, "bench: measuring %s (reps=%d, prompts=%s)\n", spec.Name, *repsFlag, *promptsFlag)
		start := time.Now()
		result, err := runEngine(spec, cfg, *threadsFlag, *execFlag)
		if err != nil {
			// Infrastructure failures are one engine's problem; keep the rows
			// that already succeeded and report this one as failed.
			result = bench.EngineResult{
				Engine: spec.Name, Kind: spec.Kind,
				Status: bench.StatusFailed, Reason: err.Error(),
			}
		}
		fmt.Fprintf(os.Stderr, "bench: %s finished in %.1fs\n", spec.Name, time.Since(start).Seconds())
		report.Engines = append(report.Engines, result)
	}
	report.Machine.LoadAvgEnd = artifact.LoadAvg()
	if report.Machine.LoadAvgEnd == nil {
		report.Machine.LoadAvgEnd = report.Machine.LoadAvgStart
	}
	report.Fingerprint = bench.BuildBackendsFingerprint(report, report.Machine.LoadAvgStart, report.Machine.LoadAvgEnd, now)

	ok := 0
	for _, e := range report.Engines {
		if e.Status == bench.StatusOK {
			ok++
		}
	}
	fmt.Fprint(os.Stderr, bench.FormatTable(report))
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if _, err := os.Stdout.Write(data); err != nil {
		return err
	}
	if *jsonFlag != "" {
		if dir := filepath.Dir(*jsonFlag); dir != "." && dir != "" {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return fmt.Errorf("create %s: %w", dir, err)
			}
		}
		if err := os.WriteFile(*jsonFlag, data, 0o644); err != nil {
			return fmt.Errorf("write %s: %w", *jsonFlag, err)
		}
	}
	if ok == 0 {
		return errors.New("no engine completed a measurement")
	}
	return nil
}

// runChild is the per-engine process: it measures one engine and writes the
// result where the parent asked, so native library logging cannot corrupt the
// report on stdout.
func runChild(configPath, outPath string) error {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return err
	}
	var cfg bench.Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return fmt.Errorf("decode child config: %w", err)
	}
	if outPath == "" {
		return errors.New("-child-out is required with -child-config")
	}
	result := bench.Measure(cfg)
	out, err := json.Marshal(result)
	if err != nil {
		return err
	}
	return os.WriteFile(outPath, out, 0o644)
}

// runEngine executes one engine in a child process and decodes its row.
func runEngine(spec bench.EngineSpec, cfg bench.Config, threads int, execTimeout time.Duration) (bench.EngineResult, error) {
	if spec.Kind == bench.KindLlama && !libraryUsable(cfg.Library) {
		reason := "no llama.cpp library: pass -lib or set YZMA_LIB"
		if cfg.Library != "" {
			reason = fmt.Sprintf("llama.cpp library %q is not a directory", cfg.Library)
		}
		return bench.EngineResult{
			Engine: spec.Name, Kind: spec.Kind, Status: bench.StatusUnavailable,
			Reason: reason,
		}, nil
	}
	dir, err := os.MkdirTemp("", "bench-backends-")
	if err != nil {
		return bench.EngineResult{}, err
	}
	defer os.RemoveAll(dir)
	cfgPath, outPath := dir+"/config.json", dir+"/result.json"
	data, err := json.Marshal(cfg)
	if err != nil {
		return bench.EngineResult{}, err
	}
	if err := os.WriteFile(cfgPath, data, 0o600); err != nil {
		return bench.EngineResult{}, err
	}
	self, err := os.Executable()
	if err != nil {
		return bench.EngineResult{}, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), execTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, self, "-child-config", cfgPath, "-child-out", outPath)
	cmd.Env = os.Environ()
	if threads > 0 {
		cmd.Env = append(cmd.Env, "GOMAXPROCS="+strconv.Itoa(threads))
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	runErr := cmd.Run()

	var result bench.EngineResult
	if data, err := os.ReadFile(outPath); err == nil {
		if err := json.Unmarshal(data, &result); err != nil {
			return bench.EngineResult{}, fmt.Errorf("%s: decode result: %w", spec.Name, err)
		}
	}
	if result.Engine == "" {
		reason := strings.TrimSpace(stderr.String() + "\n" + stdout.String())
		if ctx.Err() == context.DeadlineExceeded {
			reason = fmt.Sprintf("engine process exceeded %s: %s", execTimeout, reason)
		} else if runErr != nil {
			reason = runErr.Error() + ": " + reason
		}
		if reason == "" {
			reason = "engine process produced no result"
		}
		return bench.EngineResult{
			Engine: spec.Name, Kind: spec.Kind,
			Status: bench.StatusFailed, Reason: tail(reason, 400),
		}, nil
	}
	return result, nil
}

// calibrate lets the first runnable engine resize the prompts against the
// real tokenizer. It returns the adjusted texts, which every engine then uses
// verbatim. A failure is not fatal: the uncalibrated texts are still
// comparable and the measured size is always reported.
func calibrate(spec bench.EngineSpec, model, lib string, prompts []bench.PromptCase, context int, timeout, execTimeout time.Duration, threads int) ([]bench.PromptCase, error) {
	cfg := bench.Config{
		Model: model, Library: lib, Engine: spec, Prompts: prompts, Calibrate: true, Tokens: 1,
		Context: context, TimeoutMS: int(timeout / time.Millisecond),
	}
	result, err := runEngine(spec, cfg, threads, execTimeout)
	if err != nil {
		return nil, err
	}
	if result.Status != bench.StatusOK || len(result.Adjusted) != len(prompts) {
		return nil, fmt.Errorf("%s: %s %s", spec.Name, result.Status, result.Reason)
	}
	for i := range result.Adjusted {
		if result.Adjusted[i].Text == "" {
			result.Adjusted[i].Text = prompts[i].Text
		}
		fmt.Fprintf(os.Stderr, "bench: prompt %s calibrated to %d tokens (target %d)\n",
			result.Adjusted[i].Name, result.Adjusted[i].MeasuredTokens, result.Adjusted[i].TargetTokens)
	}
	return result.Adjusted, nil
}

func calibrationEngine(engines []bench.EngineSpec, lib string) (bench.EngineSpec, bool) {
	for _, e := range engines {
		if e.Kind == bench.KindLlama && libraryUsable(lib) {
			return e, true
		}
	}
	for _, e := range engines {
		if e.Kind == bench.KindCPU {
			return e, true
		}
	}
	return bench.EngineSpec{}, false
}

func buildPrompts(targets []int, charsPerToken float64) []bench.PromptCase {
	prompts := make([]bench.PromptCase, len(targets))
	for i, target := range targets {
		prompts[i] = bench.PromptCase{
			Name: strconv.Itoa(target), TargetTokens: target,
			Text: bench.BuildPrompt(target, charsPerToken),
		}
	}
	return prompts
}

func parseTargets(list string) ([]int, error) {
	var targets []int
	seen := map[int]bool{}
	for _, field := range strings.Split(list, ",") {
		field = strings.TrimSpace(field)
		if field == "" {
			continue
		}
		n, err := strconv.Atoi(field)
		if err != nil || n < 64 || n > 8192 {
			return nil, fmt.Errorf("invalid prompt size %q: use 64..8192", field)
		}
		if seen[n] {
			return nil, fmt.Errorf("duplicate prompt size %d", n)
		}
		seen[n] = true
		targets = append(targets, n)
	}
	if len(targets) == 0 {
		return nil, errors.New("no prompt sizes selected")
	}
	return targets, nil
}

// resolveLib mirrors the serving path: explicit path first, then YZMA_LIB,
// then the managed lib/<version>/<os>-<arch>-<profile> pack. The build's
// device profile is not known here, so prefer the CPU pack and fall back to
// the only (or first sorted) profile for this host.
func resolveLib(value string) string {
	if value == "none" {
		return ""
	}
	if value != "" && value != "auto" {
		return value
	}
	if env := os.Getenv("YZMA_LIB"); env != "" {
		return env
	}
	pattern := filepath.Join("lib", llamapack.Version, runtime.GOOS+"-"+runtime.GOARCH+"-*")
	dirs, _ := filepath.Glob(pattern)
	sort.Strings(dirs)
	for _, dir := range dirs {
		if strings.HasSuffix(dir, "-cpu") && libraryUsable(dir) {
			return dir
		}
	}
	for _, dir := range dirs {
		if libraryUsable(dir) {
			return dir
		}
	}
	return ""
}

func libraryUsable(dir string) bool {
	if dir == "" {
		return false
	}
	st, err := os.Stat(dir)
	return err == nil && st.IsDir()
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func tail(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return "..." + s[len(s)-max:]
}
