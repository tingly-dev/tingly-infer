package main

// eval is the unified evaluation and benchmark entry point. By default it runs
// every applicable quality suite for the host, resolving each suite's catalog
// model, engine and runtime library automatically (GoInfer CPU, llama.cpp,
// stable-diffusion.cpp) and preparing missing pinned assets when allowed. It
// also runs the local performance track (--perf / --suite perf), the MLX
// Go-graph benchmark (--engine mlx) and optional baseline comparison reports.

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/eval"
	"github.com/tingly-dev/tingly-infer/internal/evalperf"
	"github.com/tingly-dev/tingly-infer/internal/evalreport"
	"github.com/tingly-dev/tingly-infer/internal/evalrun"
	"github.com/tingly-dev/tingly-infer/internal/model"
)

const (
	evalExitOK               = 0
	evalExitFail             = 1
	evalExitUsage            = 2
	evalExitModelUnavailable = 3
)

type evalExitError struct {
	code int
	msg  string
}

func (e *evalExitError) Error() string { return e.msg }

type evalSelection struct {
	suites []*eval.Suite
	perf   bool
	all    bool
	none   bool
}

// parseEvalSelection resolves "all", "perf", "none" or a comma-separated list
// of suite names/.yaml paths.
func parseEvalSelection(arg, dir string) (evalSelection, error) {
	var sel evalSelection
	arg = strings.TrimSpace(arg)
	if arg == "" {
		return sel, errors.New("--suite is required")
	}
	if arg == "all" {
		suites, err := eval.LoadDir(dir)
		if err != nil {
			return sel, err
		}
		sel.suites, sel.all = suites, true
		return sel, nil
	}
	if arg == "perf" {
		sel.perf = true
		return sel, nil
	}
	if arg == "none" {
		sel.none = true
		return sel, nil
	}
	seen := map[string]bool{}
	for _, item := range strings.Split(arg, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		switch item {
		case "all":
			return sel, errors.New("--suite all must be used alone")
		case "perf":
			sel.perf = true
			continue
		case "none":
			return sel, errors.New("--suite none must be used alone")
		}
		path := item
		if !strings.ContainsAny(item, `/\`) && !strings.HasSuffix(item, ".yaml") {
			path = filepath.Join(dir, item+".yaml")
		}
		s, err := eval.Load(path)
		if err != nil {
			return sel, err
		}
		if seen[s.Name] {
			return sel, fmt.Errorf("suite %q selected twice", s.Name)
		}
		seen[s.Name] = true
		sel.suites = append(sel.suites, s)
	}
	if len(sel.suites) == 0 && !sel.perf {
		return sel, errors.New("--suite is empty")
	}
	return sel, nil
}

func runEval(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(out)
	suiteArg := fs.String("suite", "all", "suite names separated by commas, all, perf (performance only) or none")
	modelArg := fs.String("model", "", "catalog model name, GGUF path or env:VAR (default: each suite's catalog model)")
	jsonPath := fs.String("json", "", "write the quality JSON report to this file (- writes JSON to stdout)")
	baselinePath := fs.String("baseline", "", "baseline file to compare against (implies --compare)")
	compare := fs.Bool("compare", false, "compare quality results with baselines and apply thresholds")
	httpURL := fs.String("http", "", "run quality suites against a worker at this base URL instead of in-process")
	recordPath := fs.String("record-baseline", "", "write quality baselines here (file for one suite, directory for several)")
	verbose := fs.Bool("verbose", false, "print every case and its checks")
	count := fs.Int("count", 1, "repeat each case N times; every repetition must pass")
	backend := fs.String("backend", "", "deprecated alias for --engine cpu|llama")
	engineArg := fs.String("engine", evalrun.EngineAuto, "engine: auto, cpu (GoInfer CPU), llama, metal, sdcpp or mlx")
	profileArg := fs.String("profile", "", "llama.cpp build profile override (cpu, metal, cuda, amd)")
	library := fs.String("library", "", "explicit llama.cpp / stable-diffusion.cpp / MLX library path (default: auto-detect or prepare)")
	quant := fs.String("quant", "auto", "GoInfer quantization: auto, w8a8, w4a8, w4a8-head4")
	contextSize := fs.Int("context", 0, "model context window (0 uses the runtime default)")
	suiteDir := fs.String("suite-dir", "eval/suites", "directory of YAML suites")
	baselineDir := fs.String("baseline-dir", "eval/baselines", "directory of committed baselines")
	timeout := fs.Duration("timeout", 5*time.Minute, "per-request timeout for quality suites")
	perf := fs.Bool("perf", false, "also run the local performance evaluation (or use --suite perf)")
	perfOut := fs.String("out", "", "performance or MLX report output path")
	perfCompare := fs.String("perf-compare", "", "baseline performance report JSON to compare against")
	reportFormat := fs.String("report", "", "after the run, render a baseline comparison report: auto, table, md, csv or json")
	reportOut := fs.String("report-out", "", "write the comparison report here instead of stdout")
	var reportFiles stringListFlag
	fs.Var(&reportFiles, "report-files", "baseline file or glob for --report; repeatable or comma-separated (default all committed baselines)")
	pull := fs.Bool("pull", true, "auto-prepare missing pinned models and runtime libraries")
	offline := fs.Bool("offline", false, "never download models or runtime libraries")
	dryRun := fs.Bool("dry-run", false, "print the resolved plan without downloading or running")
	endpoint := fs.String("endpoint", "", "Hugging Face mirror base URL override (HF_ENDPOINT also applies)")
	revision := fs.String("revision", "", "MLX model repo revision (commit/tag); required to download an unpinned repo")
	mlxDevice := fs.String("mlx-device", "", "MLX device: gpu (default) or cpu")
	mlxPrompts := fs.String("prompts", "", "MLX benchmark prompt token sizes, e.g. 128,1024")
	mlxSteps := fs.Int("steps", 0, "MLX benchmark decode steps")
	threads := fs.Int("threads", 0, "performance: GOMAXPROCS and worker threads (1..8)")
	reps := fs.Int("reps", 0, "performance: recorded repetitions for cheap dimensions")
	longReps := fs.Int("long-reps", 0, "performance: recorded repetitions for the 1024-token TTFT prompt")
	decodeTokens := fs.Int("decode-tokens", 0, "performance: generated tokens for the decode throughput dimension")
	ttftTokens := fs.Int("ttft-tokens", 0, "performance: generated tokens per TTFT request")
	concurrency := fs.String("concurrency", "", "performance: comma-separated concurrency levels (must include 1)")
	concurrencyRounds := fs.Int("concurrency-rounds", 0, "performance: rounds per concurrency level")
	stability := fs.Duration("stability", 0, "performance: short stability run duration")
	switchColdReps := fs.Int("switch-cold-reps", 0, "performance: cold model-switch repetitions")
	coldStartReps := fs.Int("cold-start-reps", 0, "performance: fresh-process cold-start repetitions")
	parallel := fs.Int("parallel", 0, "performance: parallel admission slots (1..4)")
	cacheParallel := fs.Int("cache-parallel", 0, "performance: cache runtime parallel slots (1..4)")
	prefixSlots := fs.Int("prefix-slots", 0, "performance: automatic prefix cache slots (1..8)")
	sharedHost := fs.Bool("shared-host", true, "performance: record that the host is shared with other work")
	scope := fs.String("scope", "", "performance: prefix-cache scope for the cache-hit dimension")
	hardware := fs.String("hardware", "", "performance: override the hardware-engine-version-thread slug")
	perfName := fs.String("perf-name", "", "performance: override the model name in the report")
	perfTimeout := fs.Duration("perf-timeout", 0, "performance: per-request deadline")
	measurementTimeout := fs.Duration("measurement-timeout", 0, "performance: overall deadline shared by measure and cold-start children")

	fs.Usage = func() {
		fmt.Fprintln(out, "usage: tingly-infer eval [--suite all|perf|names] [--engine auto|cpu|llama|metal|sdcpp|mlx] [--model <catalog|path>] [flags]")
		fmt.Fprintln(out, "Runs quality suites and benchmarks with auto-detected platform, libraries and models.")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return &evalExitError{code: evalExitUsage, msg: err.Error()}
	}
	if fs.NArg() > 0 {
		return &evalExitError{code: evalExitUsage, msg: fmt.Sprintf("unexpected arguments: %s", strings.Join(fs.Args(), " "))}
	}
	explicit := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { explicit[f.Name] = true })

	usage := func(format string, a ...any) error {
		return &evalExitError{code: evalExitUsage, msg: fmt.Sprintf(format, a...)}
	}
	if *count < 1 || *count > 100 {
		return usage("--count must be 1..100")
	}
	if *timeout <= 0 {
		return usage("--timeout must be positive")
	}
	if *contextSize < 0 {
		return usage("--context must not be negative")
	}
	if *recordPath != "" && (*compare || *baselinePath != "") {
		return usage("--record-baseline cannot be combined with --compare or --baseline")
	}
	if *httpURL != "" {
		for _, name := range []string{"backend", "engine", "profile", "library", "quant", "context", "perf", "out", "perf-compare", "mlx-device", "prompts", "steps", "revision"} {
			if explicit[name] {
				return usage("--%s cannot be used with --http", name)
			}
		}
	}
	engineVal := *engineArg
	if explicit["backend"] && explicit["engine"] {
		return usage("--backend and --engine cannot be combined; use --engine")
	}
	if explicit["backend"] {
		switch *backend {
		case "cpu", "llama":
			engineVal = *backend
		default:
			return usage("--backend must be cpu or llama")
		}
	}
	switch engineVal {
	case evalrun.EngineAuto, evalrun.EngineCPU, evalrun.EngineLlama, evalrun.EngineMetal, evalrun.EngineSDCPP, evalrun.EngineMLX:
	default:
		return usage("--engine must be auto, cpu, llama, metal, sdcpp or mlx, got %q", engineVal)
	}
	switch *profileArg {
	case "", "cpu", "metal", "cuda", "amd":
	default:
		return usage("--profile must be cpu, metal, cuda or amd, got %q", *profileArg)
	}
	if engineVal == evalrun.EngineMetal && *profileArg != "" && *profileArg != "metal" {
		return usage("--engine metal requires PROFILE=metal (got %q)", *profileArg)
	}
	if *reportFormat != "" {
		switch *reportFormat {
		case "auto", evalreport.FormatTable, evalreport.FormatMarkdown, evalreport.FormatCSV, evalreport.FormatJSON:
		default:
			return usage("--report must be auto, table, md, csv or json, got %q", *reportFormat)
		}
	}

	if *baselinePath != "" && strings.Contains(*suiteArg, ",") {
		return usage("--baseline requires a single --suite")
	}
	sel, err := parseEvalSelection(*suiteArg, *suiteDir)
	if err != nil {
		return &evalExitError{code: evalExitFail, msg: err.Error()}
	}
	if *perfOut != "" && !*perf && !sel.perf && engineVal != evalrun.EngineMLX {
		return usage("--out requires --perf, --suite perf or --engine mlx")
	}
	ctx := context.Background()
	statusOut := io.Writer(out)
	if *jsonPath == "-" {
		// Keep stdout a single JSON document.
		statusOut = os.Stderr
	}

	// Collect explicitly set performance flags so they override evalperf
	// defaults only when the caller asked.
	var perfExtra []string
	addPerf := func(name string, value any) {
		if explicit[name] {
			perfExtra = append(perfExtra, fmt.Sprintf("-%s=%v", name, value))
		}
	}
	if explicit["threads"] {
		addPerf("threads", *threads)
	}
	if explicit["context"] {
		addPerf("context", *contextSize)
	}
	if explicit["parallel"] {
		addPerf("parallel", *parallel)
	}
	if explicit["cache-parallel"] {
		addPerf("cache-parallel", *cacheParallel)
	}
	if explicit["prefix-slots"] {
		addPerf("prefix-slots", *prefixSlots)
	}
	if explicit["reps"] {
		addPerf("reps", *reps)
	}
	if explicit["long-reps"] {
		addPerf("long-reps", *longReps)
	}
	if explicit["decode-tokens"] {
		addPerf("decode-tokens", *decodeTokens)
	}
	if explicit["ttft-tokens"] {
		addPerf("ttft-tokens", *ttftTokens)
	}
	if explicit["concurrency"] {
		addPerf("concurrency", *concurrency)
	}
	if explicit["concurrency-rounds"] {
		addPerf("concurrency-rounds", *concurrencyRounds)
	}
	if explicit["stability"] {
		addPerf("stability", *stability)
	}
	if explicit["switch-cold-reps"] {
		addPerf("switch-cold-reps", *switchColdReps)
	}
	if explicit["cold-start-reps"] {
		addPerf("cold-start-reps", *coldStartReps)
	}
	if explicit["shared-host"] {
		addPerf("shared-host", *sharedHost)
	}
	if explicit["scope"] && *scope != "" {
		addPerf("scope", *scope)
	}
	if explicit["hardware"] && *hardware != "" {
		addPerf("hardware", *hardware)
	}
	if explicit["perf-name"] && *perfName != "" {
		addPerf("name", *perfName)
	}
	if explicit["perf-timeout"] {
		addPerf("timeout", *perfTimeout)
	}
	if explicit["measurement-timeout"] {
		addPerf("measurement-timeout", *measurementTimeout)
	}

	mlxModel := strings.TrimSpace(*modelArg)
	if mlxModel == "" {
		mlxModel = strings.TrimSpace(os.Getenv("MLX_MODEL"))
	}
	opts := evalrun.Options{
		Suites:    sel.suites,
		AllSuites: sel.all,
		Model:     strings.TrimSpace(*modelArg),
		Engine:    engineVal,
		Profile:   *profileArg,
		Library:   *library,
		HTTP:      *httpURL != "",
		Perf:      *perf || sel.perf,
		Offline:   *offline,
		Pull:      *pull,
		DryRun:    *dryRun,
		Endpoint:  *endpoint,
		PerfOptions: evalrun.PerfOptions{
			Out:      *perfOut,
			Compare:  *perfCompare,
			Extra:    perfExtra,
			OutGiven: explicit["out"],
		},
		MLXOptions: evalrun.MLXOptions{
			Model:    mlxModel,
			Revision: *revision,
			Device:   *mlxDevice,
			Out:      *perfOut,
			Prompts:  *mlxPrompts,
			Steps:    *mlxSteps,
			Endpoint: *endpoint,
		},
	}
	deps := evalrun.Deps{
		Root: eval.RepoRoot(""),
		Logf: func(format string, a ...any) { fmt.Fprintf(statusOut, "eval: "+format+"\n", a...) },
	}
	plan, err := evalrun.BuildPlan(ctx, opts, deps)
	if err != nil {
		var ue *evalrun.UnavailableError
		if errors.As(err, &ue) {
			return &evalExitError{code: evalExitModelUnavailable, msg: ue.Error()}
		}
		var vu *evalrun.UsageError
		if errors.As(err, &vu) {
			return &evalExitError{code: evalExitUsage, msg: vu.Error()}
		}
		return &evalExitError{code: evalExitFail, msg: err.Error()}
	}
	if *dryRun {
		writeEvalPlan(statusOut, plan)
		return nil
	}

	suites := sel.suites
	n := len(suites)
	skipReasons := make([]string, n)
	skipUnavailable := make([]bool, n)
	runnable := 0
	for i, sp := range plan.Suites {
		skipReasons[i] = sp.SkipReason
		skipUnavailable[i] = sp.SkipKind == evalrun.SkipUnavailable
		if sp.SkipKind == evalrun.SkipNone {
			runnable++
		}
	}
	if *baselinePath != "" && runnable != 1 && !(runnable == 0 && len(suites) == 1) {
		return usage("--baseline requires a single --suite")
	}

	effectiveContext := *contextSize
	if effectiveContext == 0 {
		effectiveContext = model.DefaultContext
	}
	now := time.Now()

	engines := make([]eval.Engine, n)
	modelNames := make([]string, n)
	fingerprints := make([]eval.Fingerprint, n)

	if runnable == 0 {
		info := eval.EngineInfo{Mode: "none", Engine: "none"}
		fp := eval.BuildFingerprint(info, buildEvalConfig(info, effectiveContext, *count, "cpu", "", *quant, nil), versionString(), now)
		for i := range suites {
			fingerprints[i] = fp
		}
	} else if *httpURL != "" {
		client := &http.Client{Timeout: *timeout + 30*time.Second}
		httpEngine, err := eval.NewHTTPEngine(ctx, *httpURL, strings.TrimSpace(*modelArg), client, os.Getenv("TINGLY_INFER_API_KEY"))
		if err != nil {
			return &evalExitError{code: evalExitFail, msg: err.Error()}
		}
		for i := range plan.Suites {
			if skipReasons[i] != "" {
				continue
			}
			sp := plan.Suites[i]
			httpEngine.SetLocalIdentity("", "", "", "")
			var ref *eval.ModelRef
			if sp.Model.Path != "" || sp.Model.Catalog != "" || sp.Model.Name != "" {
				r := sp.Model
				ref = &r
				sha, quantName, projSHA, adapterSHA := localIdentity(r)
				httpEngine.SetLocalIdentity(sha, quantName, projSHA, adapterSHA)
				modelNames[i] = resolvedModelName(r, plan.RequestedCatalog)
			} else {
				modelNames[i] = eval.SanitizeName(httpEngine.Info().ModelID)
			}
			engines[i] = httpEngine
			info := httpEngine.Info()
			fingerprints[i] = eval.BuildFingerprint(info, buildEvalConfig(info, effectiveContext, *count, "cpu", "", *quant, ref), versionString(), now)
		}
	} else {
		type procGroup struct {
			engine *eval.ProcessEngine
			info   eval.EngineInfo
		}
		groups := map[string]*procGroup{}
		for i := range plan.Suites {
			if skipReasons[i] != "" {
				continue
			}
			sp := plan.Suites[i]
			ref := sp.Model
			modelNames[i] = resolvedModelName(ref, plan.RequestedCatalog)
			key := engineKey(ref, sp.Backend, sp.Library, *quant, effectiveContext)
			g := groups[key]
			if g == nil {
				proc, err := eval.OpenProcessEngine(ref, sp.Backend, sp.Library, *quant, *contextSize)
				if err != nil {
					code := evalExitFail
					if eval.IsEngineUnavailable(err) {
						code = evalExitModelUnavailable
					}
					return &evalExitError{code: code, msg: fmt.Sprintf("open model %s: %v", ref.Path, err)}
				}
				defer proc.Close()
				g = &procGroup{engine: proc, info: proc.Info()}
				groups[key] = g
			}
			engines[i] = g.engine
			fingerprints[i] = eval.BuildFingerprint(g.info, buildEvalConfig(g.info, effectiveContext, *count, sp.Backend, sp.Library, *quant, &ref), versionString(), now)
		}
	}

	rep := eval.Report{
		Schema: eval.ReportSchema,
		Date:   now.UTC().Format(time.RFC3339),
		Suites: make([]eval.SuiteReport, 0, n),
	}
	var names []string
	for i := range suites {
		if skipReasons[i] == "" {
			if modelNames[i] != "" {
				if len(names) == 0 || names[len(names)-1] != modelNames[i] {
					names = appendUniqueString(names, modelNames[i])
				}
			}
			if rep.Fingerprint.IsZero() && !fingerprints[i].IsZero() {
				rep.Fingerprint = fingerprints[i]
			}
		}
	}
	sort.Strings(names)
	rep.Model = strings.Join(names, ",")
	if rep.Model == "" {
		if strings.TrimSpace(*modelArg) != "" {
			rep.Model = eval.ModelDisplayName(*modelArg, nil)
		} else {
			rep.Model = "auto"
		}
	}
	if rep.Fingerprint.IsZero() && len(fingerprints) > 0 {
		rep.Fingerprint = fingerprints[0]
	}
	for i, s := range suites {
		if skipReasons[i] != "" {
			rep.Suites = append(rep.Suites, eval.SuiteReport{
				Suite: s.Name, Tags: map[string]eval.TagSummary{},
				Skipped: true, SkipReason: skipReasons[i],
			})
			continue
		}
		runOpts := eval.RunOptions{
			Count:       *count,
			Timeout:     *timeout,
			Verbose:     *verbose,
			RepoRoot:    eval.RepoRoot(""),
			ModelName:   modelNames[i],
			Fingerprint: fingerprints[i],
		}
		rep.Suites = append(rep.Suites, eval.RunSuite(ctx, s, engines[i], runOpts))
	}

	failed := false
	compareMode := *compare || *baselinePath != ""
	if *recordPath != "" {
		for i, sr := range rep.Suites {
			if sr.Skipped {
				fmt.Fprintf(statusOut, "skipped baseline for %s: %s\n", sr.Suite, sr.SkipReason)
				continue
			}
			target, err := baselineTarget(*recordPath, suites[i].Name, modelNames[i], runnable, fingerprints[i])
			if err != nil {
				return &evalExitError{code: evalExitUsage, msg: err.Error()}
			}
			base := eval.BaselineFromReport(sr, modelNames[i], fingerprints[i])
			if err := eval.SaveBaseline(target, base); err != nil {
				return &evalExitError{code: evalExitFail, msg: fmt.Sprintf("write baseline %s: %v", target, err)}
			}
			fmt.Fprintf(statusOut, "recorded baseline: %s (%d/%d passed)\n", target, sr.Passed, sr.Total)
		}
	} else if compareMode {
		for i := range rep.Suites {
			sr := &rep.Suites[i]
			if sr.Skipped {
				continue
			}
			baseFile := *baselinePath
			if baseFile == "" {
				resolved, rerr := eval.ResolveBaseline(*baselineDir, sr.Suite, modelNames[i], fingerprints[i])
				if rerr != nil {
					return &evalExitError{code: evalExitFail, msg: rerr.Error()}
				}
				baseFile = resolved.Path
				if !resolved.Exact {
					if resolved.Legacy {
						fmt.Fprintf(statusOut, "note: no versioned baseline for %s; comparing against legacy %s\n",
							eval.BaselineEngineKey(fingerprints[i]), baseFile)
					} else {
						fmt.Fprintf(statusOut, "note: no baseline for %s; comparing against %s (%s)\n",
							eval.BaselineEngineKey(fingerprints[i]), baseFile, resolved.EngineKey)
					}
				}
			}
			base, err := eval.LoadBaseline(baseFile)
			if err != nil {
				return &evalExitError{code: evalExitFail, msg: err.Error()}
			}
			if base.Suite != "" && base.Suite != sr.Suite {
				return &evalExitError{code: evalExitFail, msg: fmt.Sprintf("baseline %s is for suite %q, not %q", baseFile, base.Suite, sr.Suite)}
			}
			sr.FingerprintWarnings = eval.CompareFingerprint(base.Fingerprint, fingerprints[i])
			if base.Model != "" && base.Model != modelNames[i] && *verbose {
				fmt.Fprintf(statusOut, "note: baseline %s was recorded for model %q, current run is %q\n", baseFile, base.Model, modelNames[i])
			}
			cmp := eval.CompareReports(*base, *sr, baseFile)
			sr.Comparison = &cmp
			if !cmp.OK {
				failed = true
			}
		}
	} else {
		for _, sr := range rep.Suites {
			if sr.Failed > 0 {
				failed = true
			}
		}
	}

	if *jsonPath == "-" {
		if err := eval.WriteJSON(out, rep); err != nil {
			return &evalExitError{code: evalExitFail, msg: err.Error()}
		}
		eval.WriteTable(os.Stderr, rep, *verbose)
	} else {
		eval.WriteTable(out, rep, *verbose)
		if *jsonPath != "" {
			if dir := filepath.Dir(*jsonPath); dir != "." && dir != "" {
				if err := os.MkdirAll(dir, 0o755); err != nil {
					return &evalExitError{code: evalExitFail, msg: err.Error()}
				}
			}
			f, err := os.Create(*jsonPath)
			if err != nil {
				return &evalExitError{code: evalExitFail, msg: err.Error()}
			}
			werr := eval.WriteJSON(f, rep)
			cerr := f.Close()
			if werr != nil {
				return &evalExitError{code: evalExitFail, msg: werr.Error()}
			}
			if cerr != nil {
				return &evalExitError{code: evalExitFail, msg: cerr.Error()}
			}
		}
	}

	exitCode := 0
	if failed {
		exitCode = evalExitFail
	}

	// Performance and MLX tracks run after the quality output so each keeps
	// its own established report format.
	secondaryOut := io.Writer(out)
	if *jsonPath == "-" {
		secondaryOut = os.Stderr
	}
	if plan.Perf.Enabled {
		code := evalperf.Main(plan.Perf.Args, secondaryOut, os.Stderr)
		if code != 0 && exitCode == 0 {
			exitCode = code
		}
	}
	if plan.MLX.Enabled {
		if err := evalrun.RunMLX(ctx, plan.MLX.Dir, plan.MLX, secondaryOut, os.Stderr); err != nil {
			return &evalExitError{code: evalExitFail, msg: fmt.Sprintf("mlx benchmark: %v", err)}
		}
	}

	if *reportFormat != "" {
		patterns := splitFileList(reportFiles)
		if err := writeEvalComparison(*reportFormat, patterns, *reportOut, secondaryOut); err != nil {
			if exitCode == 0 {
				exitCode = evalExitFail
			}
			var ee *evalReportExitError
			if errors.As(err, &ee) {
				return &evalExitError{code: ee.code, msg: ee.msg}
			}
			return &evalExitError{code: evalExitFail, msg: err.Error()}
		}
	}

	allSkipped := runnable == 0 && !plan.Perf.Enabled && !plan.MLX.Enabled
	if allSkipped {
		for i := range skipUnavailable {
			if skipUnavailable[i] {
				return &evalExitError{code: evalExitModelUnavailable, msg: fmt.Sprintf("no suite could run: %s", skipReasons[i])}
			}
		}
	}
	if exitCode != 0 {
		return &evalExitError{code: exitCode, msg: ""}
	}
	return nil
}

func appendUniqueString(list []string, v string) []string {
	for _, s := range list {
		if s == v {
			return list
		}
	}
	return append(list, v)
}

func writeEvalPlan(w io.Writer, plan *evalrun.Plan) {
	fmt.Fprintln(w, "eval plan:")
	for _, sp := range plan.Suites {
		if sp.SkipReason != "" {
			fmt.Fprintf(w, "  suite %-12s skip: %s\n", sp.Suite.Name, sp.SkipReason)
			continue
		}
		model := sp.Model.Path
		if model == "" {
			model = sp.ModelArg
		}
		line := fmt.Sprintf("  suite %-12s engine=%s model=%s", sp.Suite.Name, sp.Engine, model)
		if sp.Library != "" {
			line += " library=" + sp.Library
		}
		if sp.Model.Source != "" {
			line += " source=" + sp.Model.Source
		}
		fmt.Fprintln(w, line)
	}
	if plan.Perf.Enabled {
		fmt.Fprintf(w, "  perf  engine=%s model=%s model_source=%s library=%s\n", plan.Perf.Engine, plan.Perf.Model.Path, plan.Perf.Model.Source, plan.Perf.Library)
		fmt.Fprintf(w, "        args: %s\n", strings.Join(plan.Perf.Args, " "))
	}
	if plan.MLX.Enabled {
		out := plan.MLX.Out
		if out == "" {
			out = "(default eval/perf/<model>.<hardware>-mlx-<version>-<threads>t.json)"
		}
		fmt.Fprintf(w, "  mlx   device=%s out=%s model_dir=%s\n", plan.MLX.Device, out, plan.MLX.ModelDir)
		fmt.Fprintf(w, "        command: %s\n", strings.Join(plan.MLX.Command, " "))
		for k, v := range plan.MLX.Env {
			fmt.Fprintf(w, "        env %s=%s\n", k, v)
		}
	}
	for _, note := range plan.Notes {
		fmt.Fprintf(w, "  note: %s\n", note)
	}
}

// writeEvalComparison renders the read-only baseline comparison report used by
// --report, reusing the same loading and rendering rules as eval-report.
func writeEvalComparison(format string, patterns []string, outPath string, out io.Writer) error {
	if format == "auto" {
		format = evalreport.FormatMarkdown
		if outPath == "" || outPath == "-" {
			if isTerminalWriter(out) {
				format = evalreport.FormatTable
			}
		}
	}
	var resolved []string
	var err error
	if len(patterns) == 0 {
		resolved, err = evalreport.DefaultFiles()
	} else {
		resolved, err = evalreport.Expand(patterns, true)
	}
	if err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}
	labeled, err := evalreport.AssignLabels(resolved, nil)
	if err != nil {
		return &evalReportExitError{code: 2, msg: err.Error()}
	}
	coll, err := evalreport.Load(labeled)
	if err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}
	data, err := evalreport.Render(coll, evalreport.RenderOptions{Format: format})
	if err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}
	if outPath != "" && outPath != "-" {
		for _, in := range resolved {
			if sameEvalReportPath(in, outPath) {
				return &evalReportExitError{code: 2, msg: fmt.Sprintf("refusing to overwrite input baseline %s with --report-out; pass another path", in)}
			}
		}
		if dir := filepath.Dir(outPath); dir != "." && dir != "" {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return &evalReportExitError{code: 1, msg: err.Error()}
			}
		}
		if err := os.WriteFile(outPath, data, 0o644); err != nil {
			return &evalReportExitError{code: 1, msg: err.Error()}
		}
		return nil
	}
	_, err = out.Write(data)
	if err != nil {
		return &evalReportExitError{code: 1, msg: err.Error()}
	}
	return nil
}

// selectEvalSuites resolves "all" or a comma-separated list of suite names or
// .yaml paths. It remains the quality-suite loader used by tests; the unified
// CLI also understands the "perf" and "none" pseudo-suites in
// parseEvalSelection.
func selectEvalSuites(arg, dir string) ([]*eval.Suite, error) {
	arg = strings.TrimSpace(arg)
	if arg == "" {
		return nil, errors.New("--suite is required")
	}
	if arg == "all" {
		return eval.LoadDir(dir)
	}
	var suites []*eval.Suite
	seen := map[string]bool{}
	for _, item := range strings.Split(arg, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		path := item
		if !strings.ContainsAny(item, `/\`) && !strings.HasSuffix(item, ".yaml") {
			path = filepath.Join(dir, item+".yaml")
		}
		s, err := eval.Load(path)
		if err != nil {
			return nil, err
		}
		if seen[s.Name] {
			return nil, fmt.Errorf("suite %q selected twice", s.Name)
		}
		seen[s.Name] = true
		suites = append(suites, s)
	}
	if len(suites) == 0 {
		return nil, errors.New("--suite is empty")
	}
	return suites, nil
}

// baselineTarget resolves where a suite's baseline is written. A single suite
// with a .json path writes that exact file; otherwise recordPath is a
// directory and the versioned file is
// <suite>.<model>.<engine>-<version>.json, so a different engine version never
// overwrites an existing baseline.
func baselineTarget(recordPath, suite, modelName string, suiteCount int, fp eval.Fingerprint) (string, error) {
	recordPath = strings.TrimSpace(recordPath)
	if recordPath == "" {
		return "", errors.New("record-baseline path is empty")
	}
	file := eval.BaselineFileName(suite, modelName, fp)
	if suiteCount == 1 && strings.HasSuffix(strings.ToLower(recordPath), ".json") {
		return recordPath, nil
	}
	if suiteCount == 1 && !strings.HasSuffix(recordPath, "/") {
		if info, err := os.Stat(recordPath); err == nil && info.Mode().IsRegular() {
			return recordPath, nil
		}
	}
	return filepath.Join(recordPath, file), nil
}

// buildEvalConfig snapshots the effective run configuration for a fingerprint.
// Image (sdcpp) runs use only the fields that apply to the image kind: the
// text/GGUF backend, quantization, context window and chat sampling defaults
// are not part of what an image run measures.
func buildEvalConfig(info eval.EngineInfo, effectiveContext, count int, backend, library, quant string, ref *eval.ModelRef) map[string]any {
	imageKind := info.Engine == "sdcpp" || (ref != nil && ref.Image)
	cfg := map[string]any{
		"mode":   info.Mode,
		"engine": info.Engine,
		"count":  count,
	}
	if imageKind {
		cfg["default_seed"] = eval.DefaultSeed
	} else {
		cfg["default_temperature"] = eval.DefaultTemperature
		cfg["default_seed"] = eval.DefaultSeed
		cfg["default_max_tokens"] = eval.DefaultMaxTokens
		cfg["context"] = effectiveContext
	}
	if ref != nil && ref.AdapterName != "" {
		cfg["adapter"] = ref.AdapterName
	}
	if info.Mode == "http" {
		cfg["served_model"] = info.ModelID
	} else if info.Mode == "in-process" && !imageKind {
		if info.Engine == "llama" {
			cfg["backend"] = "llama"
			cfg["compute_quant"] = "gguf"
		} else {
			cfg["backend"] = backend
			cfg["compute_quant"] = quant
		}
		if library != "" && info.Engine == "llama" {
			cfg["library"] = library
		}
	}
	return cfg
}

// resolvedModelName picks the baseline/report model name: the catalog name
// when the model was selected by catalog name or a path/env file matching a
// pinned catalog model, otherwise the resolved file base name.
func resolvedModelName(ref eval.ModelRef, requestedCatalog string) string {
	if ref.Catalog != "" {
		return ref.Catalog
	}
	if requestedCatalog != "" {
		return requestedCatalog
	}
	return ref.Name
}

// engineKey identifies an in-process engine configuration so suites with the
// same resolved model, projector and adapter share one loaded runtime while
// suites declaring different adapters or projectors stay isolated.
func engineKey(ref eval.ModelRef, backend, library, quant string, context int) string {
	return fmt.Sprintf("%q|%q|%q|%q|%q|%d|%q|%q|%q",
		ref.Path, ref.ProjectorPath, ref.AdapterName, ref.AdapterPath, ref.AdapterSHA256,
		context, backend, library, quant)
}

// localIdentity reads the digest and quantization of a locally resolvable
// model, projector and adapter for an HTTP fingerprint.
func localIdentity(ref eval.ModelRef) (sha, quantName, projSHA, adapterSHA string) {
	if info, err := infer.Inspect(ref.Path); err == nil {
		sha = info.SHA256
		quantName = info.Quantization
	} else if s, ferr := eval.FileSHA256(ref.Path); ferr == nil {
		sha = s
	}
	if ref.ProjectorPath != "" {
		if s, err := eval.FileSHA256(ref.ProjectorPath); err == nil {
			projSHA = s
		}
	}
	return sha, quantName, projSHA, ref.AdapterSHA256
}
