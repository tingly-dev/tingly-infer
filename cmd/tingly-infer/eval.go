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
	library := fs.String("library", "", "llama.cpp library directory (also for projectors/adapters), or the stable-diffusion.cpp directory or library file for image models")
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
	ctx := context.Background()
	// Resolve the requested catalog identity once so path/env models matching
	// a pinned catalog model use its name for baselines and, under --suite
	// all, suites that need a different catalog model are skipped instead of
	// run against --model. An explicitly named suite always runs.
	requestedCatalog := ""
	for _, s := range suites {
		if s.Models.Catalog != "" {
			requestedCatalog = eval.CatalogIdentity(ctx, *modelArg, nil)
			break
		}
	}
	skipCatalog := ""
	if strings.TrimSpace(*suiteArg) == "all" {
		skipCatalog = requestedCatalog
	}
	skipReasons := make([]string, len(suites))
	runnable := 0
	for i, s := range suites {
		skipReasons[i] = s.SkipReasonForModel(skipCatalog)
		if skipReasons[i] == "" {
			runnable++
		}
	}

	effectiveContext := *contextSize
	if effectiveContext == 0 {
		effectiveContext = model.DefaultContext
	}
	now := time.Now()
	statusOut := io.Writer(out)
	if *jsonPath == "-" {
		// Keep stdout a single JSON document.
		statusOut = os.Stderr
	}

	engines := make([]eval.Engine, len(suites))
	modelNames := make([]string, len(suites))
	fingerprints := make([]eval.Fingerprint, len(suites))

	if runnable == 0 {
		info := eval.EngineInfo{Mode: "none", Engine: "none"}
		fp := eval.BuildFingerprint(info, buildEvalConfig(info, effectiveContext, *count, *backend, *library, *quant, nil), versionString(), now)
		for i := range suites {
			fingerprints[i] = fp
		}
	} else if *httpURL != "" {
		client := &http.Client{Timeout: *timeout + 30*time.Second}
		httpEngine, err := eval.NewHTTPEngine(ctx, *httpURL, *modelArg, client, os.Getenv("TINGLY_INFER_API_KEY"))
		if err != nil {
			return &evalExitError{code: evalExitFail, msg: err.Error()}
		}
		for i, s := range suites {
			if skipReasons[i] != "" {
				continue
			}
			// Clear the shared engine's local identity before resolving this
			// suite so a failed resolution cannot inherit the previous
			// suite's digest, quantization, projector or adapter.
			httpEngine.SetLocalIdentity("", "", "", "")
			// Resolve this suite's hint only: one suite's adapter or projector
			// must not leak into another suite's engine or fingerprint.
			var ref *eval.ModelRef
			r, rerr := eval.ResolveModel(ctx, *modelArg, []eval.ModelHint{s.Models})
			switch {
			case rerr == nil:
				ref = &r
				sha, quantName, projSHA, adapterSHA := localIdentity(r)
				httpEngine.SetLocalIdentity(sha, quantName, projSHA, adapterSHA)
				modelNames[i] = resolvedModelName(r, requestedCatalog)
			case eval.IsModelOverride(rerr):
				// An explicit adapter, projector or env override that cannot be
				// resolved is an operator error even with --http: the worker may
				// serve the weights, but it cannot supply the local artifact the
				// run asked for. Report it like the in-process path.
				code := evalExitFail
				if eval.IsModelNotFound(rerr) {
					code = evalExitModelUnavailable
				}
				return &evalExitError{code: code, msg: rerr.Error()}
			default:
				// An HTTP worker may serve a model not resolvable locally;
				// the fingerprint then omits the digest rather than failing.
				modelNames[i] = eval.SanitizeName(httpEngine.Info().ModelID)
			}
			engines[i] = httpEngine
			info := httpEngine.Info()
			fingerprints[i] = eval.BuildFingerprint(info, buildEvalConfig(info, effectiveContext, *count, *backend, *library, *quant, ref), versionString(), now)
		}
	} else {
		type procGroup struct {
			engine *eval.ProcessEngine
			info   eval.EngineInfo
		}
		groups := map[string]*procGroup{}
		for i, s := range suites {
			if skipReasons[i] != "" {
				continue
			}
			ref, err := eval.ResolveModel(ctx, *modelArg, []eval.ModelHint{s.Models})
			if err != nil {
				if eval.IsModelNotFound(err) {
					return &evalExitError{code: evalExitModelUnavailable, msg: err.Error()}
				}
				return &evalExitError{code: evalExitFail, msg: err.Error()}
			}
			modelNames[i] = resolvedModelName(ref, requestedCatalog)
			key := engineKey(ref, *backend, *library, *quant, effectiveContext)
			g := groups[key]
			if g == nil {
				proc, err := eval.OpenProcessEngine(ref, *backend, *library, *quant, *contextSize)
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
			fingerprints[i] = eval.BuildFingerprint(g.info, buildEvalConfig(g.info, effectiveContext, *count, *backend, *library, *quant, &ref), versionString(), now)
		}
	}

	rep := eval.Report{
		Schema: eval.ReportSchema,
		Date:   now.UTC().Format(time.RFC3339),
		Suites: make([]eval.SuiteReport, 0, len(suites)),
	}
	for i := range suites {
		if skipReasons[i] == "" {
			if modelNames[i] != "" && rep.Model == "" {
				rep.Model = modelNames[i]
			}
			if rep.Fingerprint.IsZero() && !fingerprints[i].IsZero() {
				rep.Fingerprint = fingerprints[i]
			}
		}
	}
	if rep.Model == "" {
		rep.Model = eval.ModelDisplayName(*modelArg, nil)
	}
	if rep.Fingerprint.IsZero() {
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
		opts := eval.RunOptions{
			Count:       *count,
			Timeout:     *timeout,
			Verbose:     *verbose,
			RepoRoot:    eval.RepoRoot(""),
			ModelName:   modelNames[i],
			Fingerprint: fingerprints[i],
		}
		rep.Suites = append(rep.Suites, eval.RunSuite(ctx, s, engines[i], opts))
	}

	failed := false
	if *recordPath != "" {
		for i, sr := range rep.Suites {
			if sr.Skipped {
				fmt.Fprintf(statusOut, "skipped baseline for %s: %s\n", sr.Suite, sr.SkipReason)
				continue
			}
			target, err := baselineTarget(*recordPath, suites[i].Name, modelNames[i], len(suites), fingerprints[i])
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
