package main

// eval runs declarative YAML evaluation suites in-process through the same
// runtime as serving, or against a standalone worker over HTTP. It prints a
// summary table, optionally writes the JSON report, records baselines with a
// hardware/config fingerprint and compares runs against them.

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tingly-dev/tingly-infer"
	"github.com/tingly-dev/tingly-infer/internal/eval"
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

func runEval(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(out)
	suiteArg := fs.String("suite", "all", "suite names separated by commas, or all")
	modelArg := fs.String("model", "", "catalog model name, GGUF path or env:VAR")
	jsonPath := fs.String("json", "", "write the JSON report to this file (- writes JSON to stdout)")
	baselinePath := fs.String("baseline", "", "baseline file to compare against (implies --compare)")
	compare := fs.Bool("compare", false, "compare results with baselines and apply thresholds")
	httpURL := fs.String("http", "", "run against a worker at this base URL instead of in-process")
	recordPath := fs.String("record-baseline", "", "write baselines here (file for one suite, directory for several)")
	verbose := fs.Bool("verbose", false, "print every case and its checks")
	count := fs.Int("count", 1, "repeat each case N times; every repetition must pass")
	backend := fs.String("backend", "cpu", "in-process backend: cpu (GoInfer) or llama")
	library := fs.String("library", "", "llama.cpp library directory for --backend llama or projector models")
	quant := fs.String("quant", "auto", "GoInfer quantization: auto, w8a8, w4a8, w4a8-head4")
	contextSize := fs.Int("context", 0, "model context window (0 uses the runtime default)")
	suiteDir := fs.String("suite-dir", "eval/suites", "directory of YAML suites")
	baselineDir := fs.String("baseline-dir", "eval/baselines", "directory of committed baselines")
	timeout := fs.Duration("timeout", 5*time.Minute, "per-request timeout")
	fs.Usage = func() {
		fmt.Fprintln(out, "usage: tingly-infer eval --suite <names|all> --model <catalog name or path> [flags]")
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
	if strings.TrimSpace(*modelArg) == "" {
		return usage("--model is required")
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
	switch *backend {
	case "cpu", "llama":
	default:
		return usage("--backend must be cpu or llama")
	}
	if *recordPath != "" && (*compare || *baselinePath != "") {
		return usage("--record-baseline cannot be combined with --compare or --baseline")
	}
	if *httpURL != "" {
		for _, name := range []string{"backend", "library", "quant", "context"} {
			if explicit[name] {
				return usage("--%s cannot be used with --http", name)
			}
		}
	}
	compareMode := *compare || *baselinePath != ""
	if *baselinePath != "" && strings.Contains(*suiteArg, ",") {
		return usage("--baseline requires a single --suite")
	}

	suites, err := selectEvalSuites(*suiteArg, *suiteDir)
	if err != nil {
		return &evalExitError{code: evalExitFail, msg: err.Error()}
	}
	if *baselinePath != "" && len(suites) != 1 {
		return usage("--baseline requires a single --suite")
	}
	skipReasons := make([]string, len(suites))
	runnable := 0
	hints := make([]eval.ModelHint, 0, len(suites))
	for i, s := range suites {
		skipReasons[i] = s.SkipReason()
		if skipReasons[i] == "" {
			runnable++
			hints = append(hints, s.Models)
		}
	}

	ctx := context.Background()
	var engine eval.Engine
	var localRef *eval.ModelRef
	info := eval.EngineInfo{Mode: "none", Engine: "none"}
	modelName := ""
	if runnable == 0 {
		modelName = eval.ModelDisplayName(*modelArg, nil)
	} else if *httpURL != "" {
		client := &http.Client{Timeout: *timeout + 30*time.Second}
		httpEngine, err := eval.NewHTTPEngine(ctx, *httpURL, *modelArg, client, os.Getenv("TINGLY_INFER_API_KEY"))
		if err != nil {
			return &evalExitError{code: evalExitFail, msg: err.Error()}
		}
		// A locally resolvable model fills digest and quantization fields in
		// the fingerprint; failure to resolve is fine for an HTTP worker.
		if ref, rerr := eval.ResolveModel(ctx, *modelArg, hints); rerr == nil {
			localRef = &ref
			modelName = ref.Name
			sha, projSHA := "", ""
			quantName := ""
			if info, ierr := infer.Inspect(ref.Path); ierr == nil {
				sha = info.SHA256
				quantName = info.Quantization
			} else if s, ferr := eval.FileSHA256(ref.Path); ferr == nil {
				sha = s
			}
			if ref.ProjectorPath != "" {
				if s, ferr := eval.FileSHA256(ref.ProjectorPath); ferr == nil {
					projSHA = s
				}
			}
			httpEngine.SetLocalIdentity(sha, quantName, projSHA, ref.AdapterSHA256)
		}
		if modelName == "" {
			modelName = eval.SanitizeName(httpEngine.Info().ModelID)
		}
		engine = httpEngine
		info = engine.Info()
	} else {
		ref, err := eval.ResolveModel(ctx, *modelArg, hints)
		if err != nil {
			if eval.IsModelNotFound(err) {
				return &evalExitError{code: evalExitModelUnavailable, msg: err.Error()}
			}
			return &evalExitError{code: evalExitFail, msg: err.Error()}
		}
		localRef = &ref
		proc, err := eval.OpenProcessEngine(ref, *backend, *library, *quant, *contextSize)
		if err != nil {
			return &evalExitError{code: evalExitFail, msg: fmt.Sprintf("open model %s: %v", ref.Path, err)}
		}
		defer proc.Close()
		engine = proc
		info = engine.Info()
		modelName = ref.Name
	}

	effectiveContext := *contextSize
	if effectiveContext == 0 {
		effectiveContext = model.DefaultContext
	}
	cfg := map[string]any{
		"mode":                info.Mode,
		"engine":              info.Engine,
		"default_temperature": eval.DefaultTemperature,
		"default_seed":        eval.DefaultSeed,
		"default_max_tokens":  eval.DefaultMaxTokens,
		"count":               *count,
		"context":             effectiveContext,
	}
	if localRef != nil && localRef.AdapterName != "" {
		cfg["adapter"] = localRef.AdapterName
	}
	if info.Mode == "http" {
		cfg["served_model"] = info.ModelID
	} else if info.Mode == "in-process" {
		if info.Engine == "llama" {
			cfg["backend"] = "llama"
			cfg["compute_quant"] = "gguf"
		} else {
			cfg["backend"] = *backend
			cfg["compute_quant"] = *quant
		}
		if *library != "" && info.Engine == "llama" {
			cfg["library"] = *library
		}
	}
	fingerprint := eval.BuildFingerprint(info, cfg, versionString(), time.Now())

	opts := eval.RunOptions{
		Count:       *count,
		Timeout:     *timeout,
		Verbose:     *verbose,
		RepoRoot:    eval.RepoRoot(""),
		ModelName:   modelName,
		Fingerprint: fingerprint,
	}
	rep := eval.Report{
		Schema:      eval.ReportSchema,
		Model:       modelName,
		Date:        time.Now().UTC().Format(time.RFC3339),
		Fingerprint: fingerprint,
		Suites:      make([]eval.SuiteReport, 0, len(suites)),
	}
	for i, s := range suites {
		if skipReasons[i] != "" {
			rep.Suites = append(rep.Suites, eval.SuiteReport{
				Suite: s.Name, Tags: map[string]eval.TagSummary{},
				Skipped: true, SkipReason: skipReasons[i],
			})
			continue
		}
		rep.Suites = append(rep.Suites, eval.RunSuite(ctx, s, engine, opts))
	}

	failed := false
	if *recordPath != "" {
		for i, sr := range rep.Suites {
			if sr.Skipped {
				fmt.Fprintf(out, "skipped baseline for %s: %s\n", sr.Suite, sr.SkipReason)
				continue
			}
			target, err := baselineTarget(*recordPath, suites[i].Name, modelName, len(suites))
			if err != nil {
				return &evalExitError{code: evalExitUsage, msg: err.Error()}
			}
			base := eval.BaselineFromReport(sr, modelName, fingerprint)
			if err := eval.SaveBaseline(target, base); err != nil {
				return &evalExitError{code: evalExitFail, msg: fmt.Sprintf("write baseline %s: %v", target, err)}
			}
			fmt.Fprintf(out, "recorded baseline: %s (%d/%d passed)\n", target, sr.Passed, sr.Total)
		}
	} else if compareMode {
		for i := range rep.Suites {
			sr := &rep.Suites[i]
			if sr.Skipped {
				continue
			}
			baseFile := *baselinePath
			if baseFile == "" {
				baseFile = filepath.Join(*baselineDir, fmt.Sprintf("%s.%s.json", sr.Suite, eval.SanitizeName(modelName)))
			}
			base, err := eval.LoadBaseline(baseFile)
			if err != nil {
				return &evalExitError{code: evalExitFail, msg: err.Error()}
			}
			if base.Suite != "" && base.Suite != sr.Suite {
				return &evalExitError{code: evalExitFail, msg: fmt.Sprintf("baseline %s is for suite %q, not %q", baseFile, base.Suite, sr.Suite)}
			}
			sr.FingerprintWarnings = eval.CompareFingerprint(base.Fingerprint, fingerprint)
			if base.Model != "" && base.Model != modelName && *verbose {
				fmt.Fprintf(out, "note: baseline %s was recorded for model %q, current run is %q\n", baseFile, base.Model, modelName)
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
	if failed {
		return &evalExitError{code: evalExitFail, msg: ""}
	}
	return nil
}

// selectEvalSuites resolves "all" or a comma-separated list of suite names or
// .yaml paths.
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
// directory and the file is <suite>.<model>.json.
func baselineTarget(recordPath, suite, modelName string, suiteCount int) (string, error) {
	recordPath = strings.TrimSpace(recordPath)
	if recordPath == "" {
		return "", errors.New("record-baseline path is empty")
	}
	file := fmt.Sprintf("%s.%s.json", suite, eval.SanitizeName(modelName))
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
